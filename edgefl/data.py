# 합성 벤치마크 데이터. 설정값은 모두 인자로 받고 보고서에 표시된다.
# 공개 벤치마크가 아니라 이 프로젝트에서 만든 시나리오이며, 난이도를 정하는 값
# (라벨 잡음, SNR 등)은 config/experiment.json 에 있다.

import numpy as np


# ------------------------------------------------------------ 분류: 엣지 처리 가능 여부

OFFLOAD_FEATURES = ['입력크기', '난이도', '노드부하', '마감ms', '직전성공률',
                    '대역폭', '대기열', '노드연산력']


def offload_nodes(n_nodes=8, n_per_node=2400, label_noise=0.04, seed=1):
    """요청마다 엣지에서 마감 안에 끝낼 수 있는지(1)/없는지(0).

    노드마다 연산력과 부하 분포가 달라서 non-IID 다. 노드 연산력은 장비 사양이라
    특징으로 들어간다. 라벨의 label_noise 비율은 무작위로 뒤집는다.
    """
    rng = np.random.default_rng(seed)
    nodes = []
    for b in range(n_nodes):
        cpu = rng.uniform(0.6, 1.8)
        load_bias = rng.uniform(0.0, 0.25)
        n = n_per_node
        size = rng.lognormal(1.0, 0.6, n)
        cx = rng.uniform(0.0, 1.0, n)
        load = np.clip(rng.beta(2, 5, n) + load_bias, 0, 0.98)
        dl = rng.uniform(40, 260, n)
        prev = np.clip(rng.beta(5, 2, n), 0, 1)
        bw = rng.lognormal(0.0, 0.4, n)
        q = rng.poisson(2.0 + 4.0 * load).astype(float)

        t_edge = (14.0 * size * (0.4 + cx) / (cpu * (1.0 - load))
                  + 6.0 * q + 8.0 / np.maximum(bw, 0.2))
        y = (t_edge < dl * (0.55 + 0.35 * prev)).astype(np.int64)
        flip = rng.random(n) < label_noise
        y = np.where(flip, 1 - y, y)
        X = np.stack([size, cx, load, dl, prev, bw, q,
                      np.full(n, cpu)], axis=1)
        nodes.append({'id': 'EDGE-%02d' % (b + 1), 'X': X, 'y': y})
    return nodes


# ------------------------------------------------------------ 회귀: 채널 예측

def _ar1_channel(rng, n_sym, n_sub, n_tap, fd, max_delay):
    k = np.arange(n_sub)
    delays = np.sort(rng.choice(np.arange(1, max_delay + 1), size=n_tap,
                                replace=False))
    power = np.exp(-0.6 * np.arange(n_tap))
    power /= power.sum()
    phase = rng.uniform(0, 2 * np.pi, n_tap)
    rho = float(np.cos(2 * np.pi * fd))
    g = np.sqrt(power / 2) * (rng.normal(size=n_tap) + 1j * rng.normal(size=n_tap))
    steer = np.exp(-2j * np.pi * np.outer(delays, k) / n_sub)
    H = np.zeros((n_sym, n_sub), dtype=np.complex128)
    for t in range(n_sym):
        innov = np.sqrt(power / 2) * (rng.normal(size=n_tap)
                                      + 1j * rng.normal(size=n_tap))
        g = rho * g + np.sqrt(max(0.0, 1 - rho ** 2)) * innov
        gt = g * np.exp(1j * (2 * np.pi * fd * t + phase))
        H[t] = (gt[:, None] * steer).sum(axis=0)
    return H


def channel_nodes(n_nodes=8, n_sym=1400, n_sub=32, n_tap=4, pilot_step=4,
                  snr_db=15.0, fd_range=(0.004, 0.02), history=2, max_delay=6,
                  seed=3):
    """직전 `history` 개 심볼의 파일럿 관측으로 다음 심볼의 전 서브캐리어 채널을 맞춘다.

    파일럿 간격이 pilot_step 이면 지연이 n_sub/pilot_step 샘플 이상인 경로는
    파일럿만으로 구분이 안 된다(주파수 영역 앨리어싱). max_delay 는 그 안쪽으로 둔다.
    노드(기지국)마다 도플러가 달라서 non-IID 다. 특징은 파일럿 관측(실수·허수)이고
    정답은 다음 심볼의 전 서브캐리어 채널 계수(실수·허수)다.
    """
    rng = np.random.default_rng(seed)
    pil = np.arange(0, n_sub, pilot_step)
    sigma = np.sqrt(10 ** (-snr_db / 10.0) / 2.0)
    nodes = []
    for b in range(n_nodes):
        fd = rng.uniform(*fd_range)
        H = _ar1_channel(rng, n_sym, n_sub, n_tap, fd, max_delay)
        Y = H[:, pil] + sigma * (rng.normal(size=(n_sym, len(pil)))
                                 + 1j * rng.normal(size=(n_sym, len(pil))))
        feats, tgt, ref = [], [], []
        for t in range(history - 1, n_sym - 1):
            win = Y[t - history + 1:t + 1]                  # (history, pilots)
            feats.append(np.concatenate([win.real.ravel(), win.imag.ravel()]))
            tgt.append(np.concatenate([H[t + 1].real, H[t + 1].imag]))
            ref.append((t, win[-1]))
        nodes.append({'id': 'BS-%02d' % (b + 1), 'X': np.array(feats),
                      'y': np.array(tgt), 'fd': float(fd),
                      'pilots': pil, 'n_sub': n_sub, 'Y_last':
                      np.array([r[1] for r in ref])})
    return nodes


def split(nodes, test_frac=0.25, shuffle=False, seed=0):
    """노드마다 시간 순서로 앞은 학습, 뒤는 평가. 분류는 섞어서 자른다."""
    rng = np.random.default_rng(seed)
    out = []
    for nd in nodes:
        n = len(nd['X'])
        cut = int(n * (1 - test_frac))
        idx = rng.permutation(n) if shuffle else np.arange(n)
        tr, te = idx[:cut], idx[cut:]
        d = {k: v for k, v in nd.items() if k not in ('X', 'y', 'Y_last')}
        d.update({'X': nd['X'][tr], 'y': nd['y'][tr],
                  'Xt': nd['X'][te], 'yt': nd['y'][te]})
        if 'Y_last' in nd:
            d['Y_last_t'] = nd['Y_last'][te]
        out.append(d)
    return out


def standardize(parts, mask=None):
    """학습 데이터 전체의 평균·표준편차로 정규화한다.

    연합학습에서는 노드가 합계·제곱합만 올리면 서버가 계산할 수 있어서 원본은
    나가지 않는다. 여기서는 그 결과와 같은 값을 직접 계산한다.
    """
    Xall = np.concatenate([p['X'] for p in parts])
    mu, sd = Xall.mean(axis=0), Xall.std(axis=0) + 1e-8
    if mask is not None:
        mu, sd = np.where(mask, mu, 0.0), np.where(mask, sd, 1.0)
    for p in parts:
        p['X'] = (p['X'] - mu) / sd
        p['Xt'] = (p['Xt'] - mu) / sd
    return mu, sd
