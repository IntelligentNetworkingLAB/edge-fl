# 학습 지표 2개의 기준 수준(ref)과 목표(target). 값은 이 파일에서 바꿀 수 있다.

ITEMS = {
    'f1': {'label': 'Median F1 Score (IQR)', 'ref': 0.420, 'target': 0.82},
    'invmse': {'label': 'Median Inverted MSE (IQR)', 'ref': 0.825, 'target': 0.95},
}

FORMULAS = {
    'f1': ('F1 Score', '2 / (precision^-1 + recall^-1)'),
    'mse': ('Mean Squared Error (MSE)', '(1/n) * sum (y - yhat)^2'),
    'invmse': ('Inverted MSE', '1 - MSE / Var(y)'),
}

INVMSE_NOTE = (
    'Inverted MSE = 1 − MSE/Var(y). 분산으로 정규화하며 평균만 예측하는 모델은 0, '
    '완벽한 모델은 1 이다.'
)
