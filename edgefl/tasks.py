# 실험 실행. 설정(config/experiment.json) -> 노드별 원자료 -> 중앙값/IQR.
#
# 연합학습으로 얻은 글로벌 모델 말고 비교군 세 가지를 같이 잰다.
#   규칙/LS   학습 없는 기존 방식
#   로컬만    노드마다 혼자 학습(연합 없음). 연합이 실제로 도움이 되는지 본다
#   중앙집중  데이터를 한 곳에 모은 상한선. 프라이버시를 포기한 경우의 성능

import copy

import numpy as np

from . import data, fed, stats


class Stopped(Exception):
    """웹에서 중지를 눌렀을 때 학습 루프를 빠져나오는 데 쓴다."""


def _counts(y, p):
    t, q = (y == 1), (p == 1)
    return {'tp': int((q & t).sum()), 'fp': int((q & ~t).sum()),
            'fn': int((~q & t).sum()), 'tn': int((~q & ~t).sum())}


def _complex_err(est, ref):
    return {'mse': float(np.mean(np.abs(est - ref) ** 2)),
            'variance': float(np.mean(np.abs(ref) ** 2))}


def _to_c(a, n_sub):
    return a[:, :n_sub] + 1j * a[:, n_sub:]


def _inv(e):
    return stats.inverted_mse(e['mse'], e['variance'])


def _f1(e):
    return stats.f1(e['tp'], e['fp'], e['fn'])


def _emit(progress, **ev):
    if progress:
        progress(ev)


# ------------------------------------------------------------------ F1

def run_f1(cfg, seed, with_baselines=True, progress=None):
    """progress(dict) 를 주면 라운드마다 {'stage','round','rounds','loss','metric'} 을 보낸다."""
    d, t = cfg['data'], cfg['train']
    nodes = data.offload_nodes(d['n_nodes'], d['n_per_node'], d['label_noise'],
                               seed=d['seed'] + seed)
    # 정규화 전 값은 규칙 비교군이 쓴다. 정규화는 제자리에서 값을 바꾸므로 복사해 둔다.
    raw_parts = data.split(copy.deepcopy(nodes), cfg['test_frac'],
                           shuffle=True, seed=seed)
    parts = data.split(nodes, cfg['test_frac'], shuffle=True, seed=seed)
    data.standardize(parts)
    arch = cfg['model']['arch']

    def hook(r, g, loss):
        m = stats.percentile([stats.f1(**{k: c[k] for k in ('tp', 'fp', 'fn')})
                              for c in (_counts(p['yt'], g.predict(p['Xt']))
                                        for p in parts)], 50)
        _emit(progress, stage='federated', round=r, rounds=t['rounds'],
              loss=loss, metric=m)

    g, info = fed.federate(parts, arch, 'clf', t['rounds'], t['local_epochs'],
                           t['lr'], t['batch'], t['frac'], seed=seed,
                           on_round=hook)
    res = {'seed': seed, 'node_ids': [p['id'] for p in parts],
           'federated': [], 'curve': info['loss_curve'],
           'uplink_bytes': info['uplink_bytes'], 'n_params': g.n_params()}
    for p in parts:
        res['federated'].append(dict(label=p['id'],
                                     **_counts(p['yt'], g.predict(p['Xt']))))
    # 예측 점수 분포. 두 부류가 얼마나 갈라지는지 보인다.
    pos, neg = [], []
    for p in parts:
        score = g.proba(p['Xt'])[:, 1]
        pos.append(score[p['yt'] == 1])
        neg.append(score[p['yt'] == 0])
    bins = np.linspace(0, 1, 21)
    res['score_hist'] = {
        'bins': bins.tolist(),
        'pos': np.histogram(np.concatenate(pos), bins)[0].tolist(),
        'neg': np.histogram(np.concatenate(neg), bins)[0].tolist()}
    if not with_baselines:
        return res

    # 학습 없는 규칙: 노드 부하(세 번째 특징)가 낮으면 엣지로 보낸다.
    res['rule'] = [dict(label=p['id'],
                        **_counts(p['yt'], (p['Xt'][:, 2] < 0.30).astype(int)))
                   for p in raw_parts]
    epochs = t['rounds'] * t['local_epochs']
    _emit(progress, stage='local')
    loc = fed.local_only(parts, arch, 'clf', epochs, t['lr'], t['batch'],
                         seed=seed)
    res['local'] = [dict(label=p['id'],
                         **_counts(p['yt'], m.predict(p['Xt'])))
                    for p, m in zip(parts, loc)]
    _emit(progress, stage='central')
    cen = fed.centralized(parts, arch, 'clf', epochs, t['lr'], t['batch'],
                          seed=seed)
    res['central'] = [dict(label=p['id'],
                           **_counts(p['yt'], cen.predict(p['Xt'])))
                      for p in parts]
    return res


# ------------------------------------------------------------------ Inverted MSE

def run_invmse(cfg, seed, with_baselines=True, progress=None):
    d, t = cfg['data'], cfg['train']
    nodes = data.channel_nodes(
        d['n_nodes'], d['n_sym'], d['n_sub'], d['n_tap'], d['pilot_step'],
        d['snr_db'], tuple(d['fd_range']), d['history'], d['max_delay'],
        seed=d['seed'] + seed)
    parts = data.split(nodes, cfg['test_frac'], shuffle=False)
    data.standardize(parts)
    ns = parts[0]['n_sub']
    arch = [parts[0]['X'].shape[1]] + cfg['model']['hidden'] + [2 * ns]

    def hook(r, g, loss):
        vals = [_inv(_complex_err(_to_c(g.predict(p['Xt']), ns),
                                  _to_c(p['yt'], ns))) for p in parts]
        _emit(progress, stage='federated', round=r, rounds=t['rounds'],
              loss=loss, metric=stats.percentile(vals, 50))

    g, info = fed.federate(parts, arch, 'reg', t['rounds'], t['local_epochs'],
                           t['lr'], t['batch'], t['frac'], seed=seed,
                           on_round=hook)
    res = {'seed': seed, 'node_ids': [p['id'] for p in parts],
           'fd': [p['fd'] for p in parts],
           'curve': info['loss_curve'], 'uplink_bytes': info['uplink_bytes'],
           'n_params': g.n_params()}

    def err_of(fn):
        return [dict(label=p['id'],
                     **_complex_err(_to_c(fn(p), ns), _to_c(p['yt'], ns)))
                for p in parts]

    res['federated'] = err_of(lambda p: g.predict(p['Xt']))

    k = np.arange(ns)

    def ls(p):
        """현재 심볼 파일럿에서 LS, 사이는 선형 보간. 학습 없음."""
        pil = p['pilots']
        est = np.array([np.interp(k, pil, y.real) + 1j * np.interp(k, pil, y.imag)
                        for y in p['Y_last_t']])
        return np.concatenate([est.real, est.imag], axis=1)

    # 평가 구간의 한 심볼을 골라 실제 채널과 두 추정을 나란히 보인다
    p0 = parts[0]
    i = len(p0['yt']) // 2
    truth = _to_c(p0['yt'][i:i + 1], ns)[0]
    est_m = _to_c(g.predict(p0['Xt'][i:i + 1]), ns)[0]
    est_l = _to_c(ls(p0)[i:i + 1], ns)[0]
    res['example'] = {
        'node': p0['id'], 'pilots': [int(x) for x in p0['pilots']],
        'true': np.abs(truth).tolist(), 'model': np.abs(est_m).tolist(),
        'ls': np.abs(est_l).tolist(),
        'nmse_model': float(np.sum(np.abs(est_m - truth) ** 2) / np.sum(np.abs(truth) ** 2)),
        'nmse_ls': float(np.sum(np.abs(est_l - truth) ** 2) / np.sum(np.abs(truth) ** 2))}
    if not with_baselines:
        return res

    epochs = t['rounds'] * t['local_epochs']
    res['rule'] = err_of(ls)
    _emit(progress, stage='local')
    loc = fed.local_only(parts, arch, 'reg', epochs, t['lr'], t['batch'],
                         seed=seed)
    res['local'] = [dict(label=p['id'],
                         **_complex_err(_to_c(m.predict(p['Xt']), ns),
                                        _to_c(p['yt'], ns)))
                    for p, m in zip(parts, loc)]
    _emit(progress, stage='central')
    cen = fed.centralized(parts, arch, 'reg', epochs, t['lr'], t['batch'],
                          seed=seed)
    res['central'] = err_of(lambda p: cen.predict(p['Xt']))
    return res


# ------------------------------------------------------------------ 요약

SEED = 0


def summarize(metric, run):
    """노드별 값에서 중앙값/IQR 을 뽑는다. 리스트로 주면 첫 번째만 쓴다."""
    run = run[0] if isinstance(run, list) else run
    conv = (lambda rows: [_f1(r) for r in rows]) if metric == 'f1' \
        else (lambda rows: [_inv(r) for r in rows])
    out = {'node_ids': run['node_ids'], 'n_params': run['n_params'],
           'uplink_bytes': run['uplink_bytes'], 'curve': run['curve']}
    for extra in ('score_hist', 'example'):
        if extra in run:
            out[extra] = run[extra]
    for key in ('federated', 'rule', 'local', 'central'):
        if key in run:
            out[key] = stats.summarize(conv(run[key]))
    if 'fd' in run:
        out['fd'] = run['fd']
    return out


def run_all(exp, progress=None):
    say = progress or (lambda *_: None)
    out = {}
    for metric, runner in (('f1', run_f1), ('invmse', run_invmse)):
        say(metric)
        out[metric] = summarize(metric, runner(exp[metric], SEED))
        out[metric]['config'] = exp[metric]
    return out
