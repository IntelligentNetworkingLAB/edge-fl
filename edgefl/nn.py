# PyTorch 로 구현한 MLP. 은닉층을 여러 개 쌓을 수 있고 Adam 으로 학습한다.
#
# 설정 파일(config/experiment.json)의 arch 로 은닉층 크기와 개수를 정한다.
# 데이터와 지표 계산은 numpy 이고, 모델 경계(predict, train_local)에서만 텐서로 바꾼다.

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# 모델이 작아서(배치 64) 스레드를 많이 쓰면 동기화 비용이 연산보다 크다.
torch.set_num_threads(min(torch.get_num_threads(), 4))


class MLP(nn.Module):
    def __init__(self, sizes, task='reg', seed=0):
        super().__init__()
        if len(sizes) < 2:
            raise ValueError('sizes 는 최소 [입력, 출력]')
        self.sizes, self.task = list(sizes), task
        self.layers = nn.ModuleList(nn.Linear(a, b)
                                    for a, b in zip(sizes[:-1], sizes[1:]))
        # 같은 seed 면 같은 초기값. 전역 난수 상태는 건드리지 않는다.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            for lin in self.layers:
                nn.init.kaiming_normal_(lin.weight, nonlinearity='relu')   # He 초기화
                nn.init.zeros_(lin.bias)

    # ---- 파라미터 입출력 (연합학습에서 주고받는 단위)
    def get(self):
        return [p.detach().clone() for p in self.parameters()]

    def set(self, params):
        with torch.no_grad():
            for p, q in zip(self.parameters(), params):
                p.copy_(q)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    # ---- 순전파. 분류는 softmax 이전의 값(logits)을 돌려준다.
    def forward(self, x):
        for i, lin in enumerate(self.layers):
            x = lin(x)
            if i < len(self.layers) - 1:
                x = F.relu(x)
        return x

    def loss(self, out, y):
        if self.task == 'clf':
            return F.cross_entropy(out, y)
        return F.mse_loss(out, y)

    def _run(self, X):
        was = self.training
        self.eval()
        with torch.no_grad():
            out = self(torch.as_tensor(np.asarray(X), dtype=torch.float32))
        self.train(was)
        return out

    def proba(self, X):
        """분류에서 클래스별 확률 (numpy)."""
        return F.softmax(self._run(X), dim=1).numpy().astype(np.float64)

    def predict(self, X):
        """numpy 를 받아 numpy 를 돌려준다. 분류는 클래스 번호, 회귀는 출력값."""
        out = self._run(X)
        if self.task == 'clf':
            return out.argmax(dim=1).numpy()
        return out.numpy().astype(np.float64)

    def evaluate_loss(self, X, y):
        out = self._run(X)
        return float(self.loss(out, _target(y, self.task)))


def _target(y, task):
    if task == 'clf':
        return torch.as_tensor(np.asarray(y), dtype=torch.long)
    return torch.as_tensor(np.asarray(y), dtype=torch.float32)


def train_local(model, X, y, epochs, lr, batch, rng):
    """로컬 학습. 라운드마다 옵티마이저 상태를 새로 만든다(FedAvg 표준)."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt = torch.as_tensor(np.asarray(X), dtype=torch.float32)
    yt = _target(y, model.task)
    n, last = Xt.shape[0], 0.0
    model.train()
    for _ in range(epochs):
        idx = torch.as_tensor(rng.permutation(n))
        for s in range(0, n, batch):
            bi = idx[s:s + batch]
            opt.zero_grad()
            loss = model.loss(model(Xt[bi]), yt[bi])
            loss.backward()
            opt.step()
            last = loss.item()
    return last
