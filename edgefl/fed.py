# 연합학습 FedAvg. 데이터는 노드 밖으로 안 나가고 파라미터만 서버로 올라간다.

import numpy as np
import torch

from .nn import MLP, train_local


def fedavg(param_lists, sizes):
    """샘플 수로 가중 평균."""
    w = torch.as_tensor(sizes, dtype=torch.float64)
    w = w / w.sum()
    out = []
    for k in range(len(param_lists[0])):
        st = torch.stack([p[k].double() for p in param_lists])
        out.append(torch.tensordot(w, st, dims=1).to(param_lists[0][k].dtype))
    return out


def federate(clients, sizes_arch, task, rounds, local_epochs, lr, batch,
             frac=1.0, seed=0, on_round=None):
    """clients: [{'X','y'}]. 글로벌 모델과 라운드별 손실 곡선을 돌려준다."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    g = MLP(sizes_arch, task=task, seed=seed)
    curve, uplink = [], 0
    for r in range(1, rounds + 1):
        k = max(1, int(round(len(clients) * frac)))
        pick = rng.choice(len(clients), size=k, replace=False)
        ups, ns, losses = [], [], []
        for ci in pick:
            m = MLP(sizes_arch, task=task, seed=seed)
            m.set(g.get())
            c = clients[ci]
            losses.append(train_local(m, c['X'], c['y'], local_epochs, lr,
                                      batch, rng))
            ups.append(m.get())
            ns.append(len(c['X']))
            uplink += sum(p.numel() * p.element_size() for p in ups[-1])
        g.set(fedavg(ups, ns))
        curve.append(float(np.average(losses, weights=ns)))
        if on_round:
            on_round(r, g, curve[-1])
    return g, {'loss_curve': curve, 'uplink_bytes': uplink}


def local_only(clients, sizes_arch, task, epochs, lr, batch, seed=0):
    """연합 없이 노드마다 혼자 학습. 연합학습이 실제로 도움이 되는지 보려는 비교군."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    out = []
    for c in clients:
        m = MLP(sizes_arch, task=task, seed=seed)
        train_local(m, c['X'], c['y'], epochs, lr, batch, rng)
        out.append(m)
    return out


def centralized(clients, sizes_arch, task, epochs, lr, batch, seed=0):
    """모든 데이터를 한 곳에 모은 상한선. 프라이버시를 포기한 경우의 성능."""
    X = np.concatenate([c['X'] for c in clients])
    y = np.concatenate([c['y'] for c in clients])
    torch.manual_seed(seed)
    m = MLP(sizes_arch, task=task, seed=seed)
    train_local(m, X, y, epochs, lr, batch, np.random.default_rng(seed))
    return m
