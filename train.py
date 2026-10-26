#!/usr/bin/env python3
# 연합학습(FedAvg)으로 모델을 학습하고 노드별 추론 결과를 CSV 로 저장한다.
#
# 합성 데이터를 노드별로 나눠 로컬 학습 -> 파라미터 평균을 반복한다. 매 라운드마다
# 테스트 구간의 지표(노드 중앙값)를 출력하고, 학습이 끝나면 모델 가중치(.pt)와
# 추론 결과 CSV 를 저장한다. 저장된 CSV 는 run.py --serve 화면에 그대로 넣을 수 있다.
#
#   python train.py                       F1, Inverted MSE 두 작업 모두 학습
#   python train.py --task f1             하나만
#   python train.py --rounds 10 --seed 3
#   python train.py --samples             결과를 samples/ 에 저장 (웹 화면의 예시 불러오기)

import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np                                               # noqa: E402
import torch                                                     # noqa: E402

from edgefl import data, fed, tasks                              # noqa: E402


def write(outdir, name, header, rows):
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, name)
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print('  저장  %-28s %6d행' % (os.path.relpath(path, HERE), len(rows)))


def save_model(outdir, name, model):
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, name)
    torch.save(model.state_dict(), path)
    print('  저장  %-28s 파라미터 %d개' % (os.path.relpath(path, HERE), model.n_params()))


def train_f1(exp, seed, rounds, outdir):
    cfg = exp['f1']
    d, t = cfg['data'], cfg['train']
    rounds = rounds or t['rounds']
    nodes = data.offload_nodes(d['n_nodes'], d['n_per_node'], d['label_noise'], seed=d['seed'] + seed)
    parts = data.split(nodes, cfg['test_frac'], shuffle=True, seed=seed)
    data.standardize(parts)
    print('[F1] 엣지 처리 가능 여부 분류  노드 %d개, 모델 %s, %d라운드'
          % (len(parts), cfg['model']['arch'], rounds))

    def node_f1(g):
        return [tasks._f1(tasks._counts(p['yt'], g.predict(p['Xt']))) for p in parts]

    def on_round(r, g, loss):
        if r == 1 or r % 5 == 0 or r == rounds:
            print('  라운드 %3d  loss %.4f  F1 중앙값 %.3f' % (r, loss, float(np.median(node_f1(g)))))

    g, info = fed.federate(parts, cfg['model']['arch'], 'clf', rounds, t['local_epochs'],
                           t['lr'], t['batch'], t['frac'], seed=seed, on_round=on_round)
    counts, preds = [], []
    for p in parts:
        yp = g.predict(p['Xt'])
        c = tasks._counts(p['yt'], yp)
        counts.append([p['id'], c['tp'], c['fp'], c['fn'], c['tn']])
        preds += [[p['id'], int(a), int(b)] for a, b in zip(p['yt'], yp)]
    print('  업링크 누적 %.1f MB' % (info['uplink_bytes'] / 1e6))
    write(outdir, 'f1_counts.csv', ['node', 'tp', 'fp', 'fn', 'tn'], counts)
    write(outdir, 'f1_predictions.csv', ['node', 'y_true', 'y_pred'], preds)
    save_model(outdir, 'model_f1.pt', g)


def train_invmse(exp, seed, rounds, outdir):
    cfg = exp['invmse']
    d, t = cfg['data'], cfg['train']
    rounds = rounds or t['rounds']
    nodes = data.channel_nodes(d['n_nodes'], d['n_sym'], d['n_sub'], d['n_tap'], d['pilot_step'],
                               d['snr_db'], tuple(d['fd_range']), d['history'], d['max_delay'],
                               seed=d['seed'] + seed)
    parts = data.split(nodes, cfg['test_frac'], shuffle=False)
    data.standardize(parts)
    ns = parts[0]['n_sub']
    arch = [parts[0]['X'].shape[1]] + cfg['model']['hidden'] + [2 * ns]
    print('[Inverted MSE] 다음 심볼 채널 예측  노드 %d개, 모델 %s, %d라운드'
          % (len(parts), arch, rounds))

    def node_inv(g):
        out = []
        for p in parts:
            e = tasks._complex_err(tasks._to_c(g.predict(p['Xt']), ns), tasks._to_c(p['yt'], ns))
            out.append(tasks._inv(e))
        return out

    def on_round(r, g, loss):
        if r == 1 or r % 5 == 0 or r == rounds:
            print('  라운드 %3d  loss %.4f  Inverted MSE 중앙값 %.3f'
                  % (r, loss, float(np.median(node_inv(g)))))

    g, info = fed.federate(parts, arch, 'reg', rounds, t['local_epochs'], t['lr'], t['batch'],
                           t['frac'], seed=seed, on_round=on_round)
    errs, preds = [], []
    for p in parts:
        est = tasks._to_c(g.predict(p['Xt']), ns)
        ref = tasks._to_c(p['yt'], ns)
        e = tasks._complex_err(est, ref)
        errs.append([p['id'], '%.6f' % e['mse'], '%.6f' % e['variance']])
        # 평가 심볼 8개 중 1개를 골라 모델 출력 64개(32 부반송파의 실수·허수) 전체를 쓴다
        yt, yp = p['yt'][::8], g.predict(p['Xt'])[::8]
        preds += [[p['id'], '%.5f' % a, '%.5f' % b] for a, b in zip(yt.ravel(), yp.ravel())]
    print('  업링크 누적 %.1f MB' % (info['uplink_bytes'] / 1e6))
    write(outdir, 'invmse_errors.csv', ['node', 'mse', 'variance'], errs)
    write(outdir, 'invmse_predictions.csv', ['node', 'y_true', 'y_pred'], preds)
    save_model(outdir, 'model_invmse.pt', g)


def main():
    ap = argparse.ArgumentParser(description='연합학습 모델 학습 및 추론 결과 저장')
    ap.add_argument('--task', choices=['f1', 'invmse', 'all'], default='all')
    ap.add_argument('--rounds', type=int, default=None, help='설정 파일의 라운드 수를 덮어쓴다')
    ap.add_argument('--seed', type=int, default=tasks.SEED)
    ap.add_argument('-c', '--config', default=os.path.join(HERE, 'config', 'experiment.json'))
    ap.add_argument('-o', '--out', default=os.path.join(HERE, 'out', 'train'))
    ap.add_argument('--samples', action='store_true', help='samples/ 에 저장한다')
    a = ap.parse_args()
    with open(a.config, encoding='utf-8') as f:
        exp = json.load(f)
    outdir = os.path.join(HERE, 'samples') if a.samples else a.out
    if a.task in ('f1', 'all'):
        train_f1(exp, a.seed, a.rounds, outdir)
    if a.task in ('invmse', 'all'):
        train_invmse(exp, a.seed, a.rounds, outdir)


if __name__ == '__main__':
    main()
