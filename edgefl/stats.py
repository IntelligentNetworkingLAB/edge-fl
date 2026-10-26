# 학습 지표 계산. 표준 라이브러리로 구현했다.
#
# 지표는 Median ... (IQR) 로 분포를 보고한다. 모집단은 측정 단위
# (연합학습 엣지 노드 또는 벤치마크 데이터셋)이다.


def f1(tp, fp, fn):
    """F1 = 2 / (precision^-1 + recall^-1). precision, recall 의 조화평균."""
    if tp == 0:
        return 0.0
    precision = tp / float(tp + fp)
    recall = tp / float(tp + fn)
    return 2.0 / (1.0 / precision + 1.0 / recall)


def inverted_mse(mse, variance):
    """Inverted MSE = 1 - 정규화MSE. 정의는 targets.INVMSE_NOTE 참고.

    분산으로 나눠 목표 변수의 스케일에 영향받지 않게 한다.
    평균만 내놓는 모델은 0, 완벽한 모델은 1 이다.
    """
    if variance <= 0:
        raise ValueError('목표 변수의 분산이 0 이다. 측정 단위를 확인할 것')
    return 1.0 - mse / float(variance)


def percentile(values, q):
    """선형 보간 백분위수. numpy.percentile 의 기본 방식과 같다."""
    v = sorted(values)
    if not v:
        raise ValueError('값이 없다')
    if len(v) == 1:
        return float(v[0])
    pos = (len(v) - 1) * (q / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    frac = pos - lo
    return float(v[lo] * (1.0 - frac) + v[hi] * frac)


def summarize(values):
    v = [float(x) for x in values]
    q1, med, q3 = (percentile(v, 25), percentile(v, 50), percentile(v, 75))
    return {'n': len(v), 'median': med, 'q1': q1, 'q3': q3, 'iqr': q3 - q1,
            'min': min(v), 'max': max(v), 'values': v}


# ------------------------------------------------------ 입력 형식 해석

def samples_from(block, metric):
    """측정 파일 한 덩어리를 노드별 값 목록으로 바꾼다.

    세 가지 입력을 받는다. 어느 쪽이든 산식은 이 프로그램이 돌린다.
      values    이미 계산된 지표값 목록
      counts    [{label, tp, fp, fn}]           -> F1 을 여기서 계산
      errors    [{label, mse, variance}]        -> Inverted MSE 를 여기서 계산
    """
    if 'counts' in block:
        if metric != 'f1':
            raise ValueError('counts 는 f1 에만 쓴다')
        return [(c.get('label', '#%d' % i), f1(c['tp'], c['fp'], c['fn']))
                for i, c in enumerate(block['counts'])]
    if 'errors' in block:
        if metric != 'invmse':
            raise ValueError('errors 는 invmse 에만 쓴다')
        return [(e.get('label', '#%d' % i),
                 inverted_mse(e['mse'], e['variance']))
                for i, e in enumerate(block['errors'])]
    if 'values' in block:
        return [(v.get('label', '#%d' % i), float(v['value']))
                if isinstance(v, dict) else ('#%d' % i, float(v))
                for i, v in enumerate(block['values'])]
    raise ValueError('values / counts / errors 중 하나는 있어야 한다')
