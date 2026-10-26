# 웹 인터페이스. 추론 결과를 입력해 평가하고, 브라우저에서 학습을 돌려 라운드별 지표를 볼 수 있다.
#
# 학습은 CLI 와 같은 함수(tasks.run_f1, tasks.run_invmse)가 한다. 슬라이더 값은 설정 사본에
# 덮어써서 백그라운드 스레드로 실행하고 진행 이벤트를 화면으로 내려준다.
# 원본 설정 파일은 바꾸지 않는다. 한 번에 하나만 실행되고 중지 버튼으로 끊을 수 있다.

import copy
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

from . import data, inputs, stats, targets, tasks

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WEB = os.path.join(HERE, 'web')
SAMPLES = os.path.join(ROOT, 'samples')

# 예시 불러오기. 이 저장소의 연합학습 모델이 낸 추론 결과이며 외부 모델의 결과가 아니다.
SAMPLE_FILES = {
    'f1_counts': ('f1', '노드별 오분류 개수', 'f1_counts.csv'),
    'f1_predictions': ('f1', '샘플별 예측 결과 (4,800행)', 'f1_predictions.csv'),
    'invmse_errors': ('invmse', '노드별 오차와 분산', 'invmse_errors.csv'),
    'invmse_predictions': ('invmse', '샘플별 예측 결과 (22,528행)', 'invmse_predictions.csv'),
}

# 슬라이더가 받는 범위. 서버가 다시 검사한다.
LIMITS = {
    'f1': {'label_noise': (0.0, 0.30), 'rounds': (5, 60)},
    'invmse': {'snr_db': (0.0, 35.0), 'rounds': (5, 80)},
}
FEATURES_F1 = ['입력 크기', '난이도', '노드 부하', '마감(ms)', '직전 성공률',
               '대역폭', '대기열 길이', '노드 연산력']


def _clamp(task, key, v):
    lo, hi = LIMITS[task][key]
    v = float(v)
    if not (lo - 1e-9 <= v <= hi + 1e-9):
        raise ValueError('%s %s 범위는 %g ~ %g' % (task, key, lo, hi))
    return v


class Session:
    def __init__(self, exp, saved_path=None):
        self.exp = exp
        self.saved_path = saved_path
        self.lock = threading.RLock()
        self._stop = threading.Event()
        self.phase = 'idle'
        self.params = {}
        self.curves = {'f1': [], 'invmse': []}
        self.results = {}
        self.stage = {}
        self.error = None
        self.t0 = None
        self.t1 = None
        self.saved = False
        self._load_saved()

    # ---- 저장된 CLI 결과를 처음 화면에 보여준다
    def _load_saved(self):
        if not self.saved_path or not os.path.exists(self.saved_path):
            return
        try:
            with open(self.saved_path, encoding='utf-8') as f:
                d = json.load(f)
            for t in ('f1', 'invmse'):
                if t in d:
                    self.results[t] = self._decorate(t, d[t])
            self.saved = bool(self.results)
        except (ValueError, OSError, KeyError):
            self.results, self.saved = {}, False

    def _decorate(self, task, summ):
        t = targets.ITEMS[task]
        fed = summ['federated']
        out = dict(summ)
        out['verdict'] = {'median': fed['median'], 'iqr': fed['iqr'], 'q1': fed['q1'],
                          'q3': fed['q3'], 'target': t['target'], 'ref': t['ref'],
                          'ok': fed['median'] >= t['target']}
        return out

    # ---- 설정
    def default_params(self):
        f, i = self.exp['f1'], self.exp['invmse']
        return {'tasks': ['f1', 'invmse'], 'baselines': True,
                'f1': {'label_noise': f['data']['label_noise'], 'rounds': f['train']['rounds']},
                'invmse': {'snr_db': i['data']['snr_db'], 'rounds': i['train']['rounds']}}

    def _cfg(self, task, p):
        cfg = copy.deepcopy(self.exp[task])
        cfg.pop('sweep', None)
        if task == 'f1':
            cfg['data']['label_noise'] = _clamp('f1', 'label_noise', p['label_noise'])
        else:
            cfg['data']['snr_db'] = _clamp('invmse', 'snr_db', p['snr_db'])
        cfg['train']['rounds'] = int(_clamp(task, 'rounds', p['rounds']))
        return cfg

    # ---- 실행
    def start(self, params):
        with self.lock:
            if self.phase in ('running', 'stopping'):
                raise RuntimeError('이미 실행 중이다. 끝나길 기다리거나 중지를 누를 것')
            sel = [t for t in params.get('tasks', []) if t in ('f1', 'invmse')]
            if not sel:
                raise ValueError('실행할 항목을 하나 이상 고를 것')
            cfgs = {t: self._cfg(t, params[t]) for t in sel}
            self.params = {'tasks': sel, 'baselines': bool(params.get('baselines', True)),
                           **{t: params[t] for t in sel}}
            self.curves = {'f1': [], 'invmse': []}
            self.results = {}
            self.saved = False
            self.stage, self.error = {}, None
            self.t0, self.t1 = time.time(), None
            self._stop = threading.Event()
            self.phase = 'running'
        threading.Thread(target=self._run, args=(sel, cfgs), daemon=True).start()

    def stop(self):
        with self.lock:
            if self.phase == 'running':
                self.phase = 'stopping'
                self._stop.set()

    def _run(self, sel, cfgs):
        runner = {'f1': tasks.run_f1, 'invmse': tasks.run_invmse}
        try:
            for t in sel:
                def progress(ev, t=t):
                    if self._stop.is_set():
                        raise tasks.Stopped()
                    with self.lock:
                        self.stage = {'task': t, 'stage': ev['stage'],
                                      'round': ev.get('round'), 'rounds': ev.get('rounds')}
                        if ev['stage'] == 'federated':
                            self.curves[t].append({'round': ev['round'], 'metric': ev['metric'],
                                                   'loss': ev['loss']})
                with self.lock:
                    self.stage = {'task': t, 'stage': 'prepare', 'round': 0,
                                  'rounds': cfgs[t]['train']['rounds']}
                run = runner[t](cfgs[t], tasks.SEED, with_baselines=self.params['baselines'],
                                progress=progress)
                summ = tasks.summarize(t, run)
                summ['config'] = cfgs[t]
                with self.lock:
                    self.results[t] = self._decorate(t, summ)
            with self.lock:
                self.phase = 'done'
        except tasks.Stopped:
            with self.lock:
                self.phase = 'stopped'
        except Exception as ex:                                  # noqa: BLE001
            with self.lock:
                self.error = '%s: %s' % (type(ex).__name__, ex)
                self.phase = 'error'
        finally:
            with self.lock:
                self.t1 = time.time()

    def snapshot(self):
        with self.lock:
            now = self.t1 or time.time()
            return {'phase': self.phase, 'params': self.params, 'stage': self.stage,
                    'curves': self.curves, 'results': self.results, 'saved': self.saved,
                    'elapsed': (now - self.t0) if self.t0 else 0.0, 'error': self.error}


# ============================================================ 설명과 데이터 미리보기

def explain(exp):
    f, i = exp['f1'], exp['invmse']
    return {
        'targets': {k: dict(v) for k, v in targets.ITEMS.items()},
        'formulas': {k: list(v) for k, v in targets.FORMULAS.items()},
        'invmse_note': targets.INVMSE_NOTE,
        'tasks': {
            'f1': {'title': 'Median F1 Score (IQR)', 'scenario': f['scenario'], 'basis': f['basis'],
                   'model': f['model'], 'train': f['train'], 'data': f['data'],
                   'target_var': '요청이 엣지에서 마감 안에 끝나는지(1) 아닌지(0)',
                   'baseline': '노드 부하가 0.30 보다 낮으면 엣지로 보내는 고정 규칙'},
            'invmse': {'title': 'Median Inverted MSE (IQR)', 'scenario': i['scenario'], 'basis': i['basis'],
                       'model': i['model'], 'train': i['train'], 'data': i['data'],
                       'target_var': '다음 심볼의 전 서브캐리어 복소 채널 계수(실수·허수)',
                       'baseline': '현재 심볼 파일럿에서 LS 추정 후 선형 보간'}},
        'algorithm': [
            ['모델', 'PyTorch MLP (ReLU, He 초기화). 분류는 softmax 교차엔트로피, 회귀는 MSE.'],
            ['연합학습', 'FedAvg. 라운드마다 모든 노드가 글로벌 모델을 받아 로컬에서 Adam 으로 학습하고, '
                      '서버가 샘플 수 가중 평균을 낸다. 데이터는 노드 밖으로 나가지 않는다.'],
            ['비교군', '연합 없이 노드마다 혼자 학습(로컬 단독), 데이터를 한 곳에 모은 상한선(중앙집중), '
                    '학습 없는 규칙. 연합학습이 실제로 도움이 되는지, 상한선에 얼마나 가까운지를 본다.'],
            ['지표', 'F1 과 Inverted MSE 는 노드마다 따로 구하고 그 노드값들의 중앙값과 사분위범위를 보고한다.']],
        'caveats': [
            '데이터는 합성이다. 라벨 잡음, SNR, 지연 확산 같은 난이도 값은 우리가 골랐다. 공개 벤치마크나 현장 측정이 아니다.',
            '기준 수준 0.420, 0.825 와 목표는 edgefl/targets.py 에서 바꿀 수 있는 설정값이다.',
            '슬라이더를 어렵게 돌리면 목표를 못 넘는다. 목표 달성은 기본 설정에 의존한다.'],
    }


_preview = {}


def dataset_preview(exp, task, label_noise=None, snr_db=None):
    key = (task, label_noise, snr_db)
    if key in _preview:
        return _preview[key]
    if task == 'f1':
        d = exp['f1']['data']
        ln = d['label_noise'] if label_noise is None else _clamp('f1', 'label_noise', label_noise)
        nodes = data.offload_nodes(d['n_nodes'], d['n_per_node'], ln, seed=d['seed'])
        X = np.concatenate([n['X'] for n in nodes])
        out = {'task': 'f1', 'label_noise': ln, 'features': FEATURES_F1,
               'nodes': [{'id': n['id'], 'n': len(n['y']), 'pos_rate': float(n['y'].mean()),
                          'cpu': float(n['X'][0, 7]), 'load': float(n['X'][:, 2].mean())}
                         for n in nodes],
               'summary': [{'name': FEATURES_F1[j], 'mean': float(X[:, j].mean()),
                            'std': float(X[:, j].std()), 'min': float(X[:, j].min()),
                            'max': float(X[:, j].max())} for j in range(X.shape[1])],
               'rows': [{'x': [float(v) for v in nodes[0]['X'][i]], 'y': int(nodes[0]['y'][i])}
                        for i in range(8)],
               'total': int(len(X)), 'bytes': int(X.nbytes)}
    else:
        d = exp['invmse']['data']
        snr = d['snr_db'] if snr_db is None else _clamp('invmse', 'snr_db', snr_db)
        nodes = data.channel_nodes(d['n_nodes'], d['n_sym'], d['n_sub'], d['n_tap'],
                                   d['pilot_step'], snr, tuple(d['fd_range']), d['history'],
                                   d['max_delay'], seed=d['seed'])
        ns = d['n_sub']
        series = []
        for n in nodes[:3]:
            h = n['y'][:160, :ns] + 1j * n['y'][:160, ns:]
            series.append({'id': n['id'], 'fd': n['fd'], 'mag': np.abs(h[:, 8]).tolist()})
        n0 = nodes[0]
        i = 100
        h = n0['y'][i, :ns] + 1j * n0['y'][i, ns:]
        out = {'task': 'invmse', 'snr_db': snr,
               'nodes': [{'id': n['id'], 'fd': n['fd'], 'n': len(n['y'])} for n in nodes],
               'series': series, 'n_sub': ns,
               'pilots': [int(x) for x in n0['pilots']],
               'sample': {'true': np.abs(h).tolist(),
                          'obs': np.abs(n0['Y_last'][i]).tolist()},
               'params': {k: d[k] for k in ('n_sym', 'n_sub', 'n_tap', 'pilot_step',
                                            'fd_range', 'history', 'max_delay')},
               'bytes': int(sum(n['X'].nbytes + n['y'].nbytes for n in nodes))}
    _preview[key] = out
    return out


# ============================================================ HTTP

class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    session = None

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode('utf-8'),
                   'application/json; charset=utf-8')

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        S = self.session
        try:
            if u.path in ('/', '/index.html'):
                with open(os.path.join(WEB, 'index.html'), 'rb') as f:
                    return self._send(200, f.read(), 'text/html; charset=utf-8')
            if u.path == '/api/state':
                return self._json(S.snapshot())
            if u.path == '/api/defaults':
                return self._json({'params': S.default_params(), 'limits': LIMITS})
            if u.path == '/api/formats':
                return self._json({'formats': inputs.FORMATS,
                                   'samples': [{'id': k, 'metric': v[0], 'name': v[1]}
                                               for k, v in SAMPLE_FILES.items()],
                                   'targets': {k: dict(v) for k, v in targets.ITEMS.items()}})
            if u.path == '/api/sample':
                kind = q.get('kind', '')
                if kind not in SAMPLE_FILES:
                    raise ValueError('없는 예시: %s' % kind)
                path = os.path.join(SAMPLES, SAMPLE_FILES[kind][2])
                if not os.path.exists(path):
                    raise ValueError('예시 파일이 없다. python train.py --samples 로 만들 것')
                with open(path, 'rb') as f:
                    return self._send(200, f.read(), 'text/csv; charset=utf-8')
            if u.path == '/api/explain':
                return self._json(explain(S.exp))
            if u.path == '/api/dataset':
                task = q.get('task', 'f1')
                if task not in ('f1', 'invmse'):
                    raise ValueError('task 는 f1 또는 invmse')
                ln = float(q['label_noise']) if 'label_noise' in q else None
                snr = float(q['snr_db']) if 'snr_db' in q else None
                return self._json(dataset_preview(S.exp, task, ln, snr))
        except ValueError as ex:
            return self._json({'ok': False, 'error': str(ex)}, 400)
        except Exception as ex:                                  # noqa: BLE001
            return self._json({'ok': False, 'error': '%s: %s' % (type(ex).__name__, ex)}, 500)
        self._json({'ok': False, 'error': 'not found'}, 404)

    def do_POST(self):
        S = self.session
        try:
            n = int(self.headers.get('Content-Length', 0))
            d = json.loads(self.rfile.read(n).decode('utf-8')) if n else {}
            if self.path == '/api/eval':
                return self._json(inputs.evaluate(d.get('metric'), d.get('text', '')))
            if self.path == '/api/run':
                S.start(d)
            elif self.path == '/api/stop':
                S.stop()
            else:
                return self._json({'ok': False, 'error': 'not found'}, 404)
            return self._json({'ok': True})
        except (RuntimeError, ValueError, KeyError) as ex:
            return self._json({'ok': False, 'error': str(ex)}, 400)
        except Exception as ex:                                  # noqa: BLE001
            return self._json({'ok': False, 'error': '%s: %s' % (type(ex).__name__, ex)}, 500)


def serve(exp, host='127.0.0.1', port=8820, saved_path=None, ready=None):
    Handler.session = Session(exp, saved_path)
    httpd = ThreadingHTTPServer((host, port), Handler)
    httpd.daemon_threads = True
    if ready:
        ready(httpd)
    try:
        httpd.serve_forever()
    finally:
        Handler.session.stop()
        httpd.server_close()
