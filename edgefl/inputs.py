# 추론 결과를 받아 F1 과 Inverted MSE 를 계산한다.
#
# 모델이 낸 추론 결과를 CSV 로 넣으면 노드별로 지표를 구해 중앙값과 사분위범위를 내고
# 목표 대비 판정한다. 모델은 실행하지 않고 산식만 적용한다.
#
# 형식은 헤더 이름으로 판별한다. 노드 열이 없으면 노드 1개로 본다.
#
#   F1
#     counts       node, tp, fp, fn [, tn]
#     predictions  node, y_true, y_pred            (0/1, true/false)
#     values       node, f1
#   Inverted MSE
#     errors       node, mse, variance
#     nmse         node, nmse
#     predictions  node, y_true, y_pred            (실수)
#     values       node, inv_mse

import csv
import io

from . import stats, targets

MAX_BYTES = 8 * 1024 * 1024
MAX_ROWS = 400000

ALIASES = {
    'node': ('node', 'node_id', 'id', '노드', 'bs', 'bs_id'),
    'tp': ('tp',), 'fp': ('fp',), 'fn': ('fn',), 'tn': ('tn',),
    'y_true': ('y_true', 'label', 'actual', 'truth', 'target', '정답', '라벨'),
    'y_pred': ('y_pred', 'pred', 'prediction', 'predicted', '예측'),
    'f1': ('f1', 'f1_score'),
    'mse': ('mse',), 'variance': ('variance', 'var', '분산'),
    'nmse': ('nmse',),
    'inv_mse': ('inv_mse', 'invmse', 'inverted_mse', 'inverted mse'),
}

FORMATS = {
    'f1': [
        {'id': 'counts', 'name': '노드별 오분류 개수', 'columns': 'node, tp, fp, fn (tn 은 있으면)',
         'example': 'node,tp,fp,fn\nEDGE-01,310,22,40'},
        {'id': 'predictions', 'name': '샘플별 예측 결과', 'columns': 'node, y_true, y_pred (0/1)',
         'example': 'node,y_true,y_pred\nEDGE-01,1,1\nEDGE-01,0,1'},
        {'id': 'values', 'name': '이미 계산한 F1', 'columns': 'node, f1',
         'example': 'node,f1\nEDGE-01,0.91'}],
    'invmse': [
        {'id': 'errors', 'name': '노드별 오차와 분산', 'columns': 'node, mse, variance',
         'example': 'node,mse,variance\nBS-01,0.0034,1.00'},
        {'id': 'nmse', 'name': '노드별 정규화 MSE', 'columns': 'node, nmse',
         'example': 'node,nmse\nBS-01,0.035'},
        {'id': 'predictions', 'name': '샘플별 예측 결과', 'columns': 'node, y_true, y_pred (실수)',
         'example': 'node,y_true,y_pred\nBS-01,0.82,0.80'},
        {'id': 'values', 'name': '이미 계산한 Inverted MSE', 'columns': 'node, inv_mse',
         'example': 'node,inv_mse\nBS-01,0.965'}],
}


def _norm(h):
    return h.strip().lower().lstrip('﻿')


def _canon(headers):
    out = {}
    for i, h in enumerate(headers):
        key = _norm(h)
        for canon, names in ALIASES.items():
            if key in names and canon not in out:
                out[canon] = i
    return out


def parse(text):
    """CSV 텍스트를 (정규화된 열 위치, 데이터 행)으로 바꾼다."""
    if len(text.encode('utf-8')) > MAX_BYTES:
        raise ValueError('입력이 너무 크다 (%d MB 까지)' % (MAX_BYTES // 1048576))
    text = text.strip('﻿\r\n ')
    if not text:
        raise ValueError('입력이 비어 있다')
    sample = text[:2000]
    delim = ','
    if sample.count('\t') > sample.count(','):
        delim = '\t'
    elif sample.count(';') > sample.count(','):
        delim = ';'
    rows = list(csv.reader(io.StringIO(text), delimiter=delim))
    rows = [r for r in rows if any(c.strip() for c in r)]
    if len(rows) < 2:
        raise ValueError('헤더 한 줄과 데이터가 한 줄 이상 있어야 한다')
    if len(rows) - 1 > MAX_ROWS:
        raise ValueError('행이 너무 많다 (%d 행까지)' % MAX_ROWS)
    return _canon(rows[0]), rows[0], rows[1:]


def _num(cell, line, col):
    try:
        return float(cell.strip())
    except (ValueError, AttributeError):
        raise ValueError('%d번째 줄의 %s 값이 숫자가 아니다: %r' % (line, col, cell))


def _bin(cell, line, col):
    v = cell.strip().lower()
    if v in ('1', '1.0', 'true', 't', 'yes', 'y', 'pos', 'positive'):
        return 1
    if v in ('0', '0.0', 'false', 'f', 'no', 'n', 'neg', 'negative'):
        return 0
    raise ValueError('%d번째 줄의 %s 값은 0/1 이어야 한다: %r' % (line, col, cell))


def _node(cols, row):
    if 'node' in cols and cols['node'] < len(row):
        return row[cols['node']].strip() or 'all'
    return 'all'


def _need(cols, headers, names, fmt):
    missing = [n for n in names if n not in cols]
    if missing:
        raise ValueError('%s 형식에는 %s 열이 필요하다. 받은 헤더: %s'
                         % (fmt, ', '.join(missing), ', '.join(h.strip() for h in headers)))


def _verdict(metric, med):
    t = targets.ITEMS[metric]
    return {'median': med, 'target': t['target'], 'ref': t['ref'],
            'ok': med >= t['target'],
            'margin_pct': 100.0 * (med / t['target'] - 1.0)}


def _finish(metric, fmt, nodes, values, warnings, n_rows):
    if len(nodes) == 1:
        warnings.append('노드가 1개다. Median (IQR) 은 노드 여러 개의 값에서 뽑는 지표라서 이 결과는 '
                        '중앙값이 곧 그 노드의 값이고 IQR 은 0 이다. node 열을 넣으면 노드별로 계산한다.')
    elif len(nodes) < 4:
        warnings.append('노드가 %d개뿐이라 사분위범위가 크게 흔들릴 수 있다.' % len(nodes))
    s = stats.summarize(values)
    return {'metric': metric, 'format': fmt, 'n_rows': n_rows, 'n_nodes': len(nodes),
            'nodes': nodes, 'summary': {k: v for k, v in s.items() if k != 'values'},
            'values': s['values'], 'verdict': _verdict(metric, s['median']),
            'warnings': warnings, 'formula': _formula(metric)}


def _formula(metric):
    if metric == 'f1':
        return [list(targets.FORMULAS['f1'])]
    return [list(targets.FORMULAS['mse']), list(targets.FORMULAS['invmse'])]


# ------------------------------------------------------------------ F1

def evaluate_f1(text):
    cols, headers, rows = parse(text)
    warnings = []
    per = {}

    def add(node, tp=0, fp=0, fn=0, tn=0):
        d = per.setdefault(node, {'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0})
        d['tp'] += tp; d['fp'] += fp; d['fn'] += fn; d['tn'] += tn

    direct = {}
    if all(k in cols for k in ('tp', 'fp', 'fn')):
        fmt = 'counts'
        for i, r in enumerate(rows, 2):
            if len(r) <= max(cols.values()):
                raise ValueError('%d번째 줄의 열 수가 헤더보다 적다' % i)
            add(_node(cols, r), int(_num(r[cols['tp']], i, 'tp')), int(_num(r[cols['fp']], i, 'fp')),
                int(_num(r[cols['fn']], i, 'fn')),
                int(_num(r[cols['tn']], i, 'tn')) if 'tn' in cols else 0)
    elif 'y_true' in cols and 'y_pred' in cols:
        fmt = 'predictions'
        for i, r in enumerate(rows, 2):
            if len(r) <= max(cols['y_true'], cols['y_pred']):
                raise ValueError('%d번째 줄의 열 수가 헤더보다 적다' % i)
            t, p = _bin(r[cols['y_true']], i, 'y_true'), _bin(r[cols['y_pred']], i, 'y_pred')
            add(_node(cols, r), tp=int(t and p), fp=int((not t) and p), fn=int(t and (not p)),
                tn=int((not t) and (not p)))
    elif 'f1' in cols:
        fmt = 'values'
        for i, r in enumerate(rows, 2):
            v = _num(r[cols['f1']], i, 'f1')
            if not 0.0 <= v <= 1.0:
                raise ValueError('%d번째 줄의 f1 은 0~1 이어야 한다: %s' % (i, v))
            direct[_node(cols, r)] = v
    else:
        raise ValueError('F1 입력으로 알아볼 수 없다. tp/fp/fn, y_true/y_pred, f1 중 하나의 열이 '
                         '필요하다. 받은 헤더: %s' % ', '.join(h.strip() for h in headers))

    nodes, values = [], []
    if fmt == 'values':
        for n, v in direct.items():
            nodes.append({'node': n, 'f1': v})
            values.append(v)
    else:
        for n, c in per.items():
            tp, fp, fn = c['tp'], c['fp'], c['fn']
            if tp + fp + fn == 0:
                warnings.append('%s: 양성 정답도 양성 예측도 없어 F1 을 정의할 수 없어 뺐다.' % n)
                continue
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            f = stats.f1(tp, fp, fn)
            if tp == 0:
                warnings.append('%s: 맞게 잡은 양성이 0 개라 F1 이 0 이다.' % n)
            nodes.append({'node': n, 'tp': tp, 'fp': fp, 'fn': fn, 'tn': c['tn'],
                          'precision': prec, 'recall': rec, 'f1': f})
            values.append(f)
    if not values:
        raise ValueError('F1 을 계산할 수 있는 노드가 없다')
    res = _finish('f1', fmt, nodes, values, warnings, len(rows))
    if fmt != 'values':
        tp = sum(c['tp'] for c in per.values()); fp = sum(c['fp'] for c in per.values())
        fn = sum(c['fn'] for c in per.values()); tn = sum(c['tn'] for c in per.values())
        res['pooled'] = {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
                         'f1': stats.f1(tp, fp, fn) if tp else 0.0}
    return res


# ------------------------------------------------------------------ Inverted MSE

def evaluate_invmse(text):
    cols, headers, rows = parse(text)
    warnings = []
    nodes, values = [], []

    def need_len(r, i, idxs):
        if len(r) <= max(idxs):
            raise ValueError('%d번째 줄의 열 수가 헤더보다 적다' % i)

    if 'mse' in cols and 'variance' in cols:
        fmt = 'errors'
        for i, r in enumerate(rows, 2):
            need_len(r, i, [cols['mse'], cols['variance']])
            mse, var = _num(r[cols['mse']], i, 'mse'), _num(r[cols['variance']], i, 'variance')
            n = _node(cols, r)
            if var <= 0:
                raise ValueError('%s 의 variance 가 0 이하다. 정규화할 수 없다' % n)
            if mse < 0:
                raise ValueError('%d번째 줄의 mse 가 음수다' % i)
            v = stats.inverted_mse(mse, var)
            nodes.append({'node': n, 'mse': mse, 'variance': var, 'nmse': mse / var, 'inv_mse': v})
            values.append(v)
    elif 'nmse' in cols:
        fmt = 'nmse'
        for i, r in enumerate(rows, 2):
            need_len(r, i, [cols['nmse']])
            nm = _num(r[cols['nmse']], i, 'nmse')
            if nm < 0:
                raise ValueError('%d번째 줄의 nmse 가 음수다' % i)
            v = 1.0 - nm
            nodes.append({'node': _node(cols, r), 'nmse': nm, 'inv_mse': v})
            values.append(v)
    elif 'y_true' in cols and 'y_pred' in cols:
        fmt = 'predictions'
        per = {}
        for i, r in enumerate(rows, 2):
            need_len(r, i, [cols['y_true'], cols['y_pred']])
            per.setdefault(_node(cols, r), []).append(
                (_num(r[cols['y_true']], i, 'y_true'), _num(r[cols['y_pred']], i, 'y_pred')))
        for n, pairs in per.items():
            if len(pairs) < 2:
                warnings.append('%s: 샘플이 1개라 분산을 못 구해서 뺐다.' % n)
                continue
            m = len(pairs)
            mean = sum(t for t, _ in pairs) / m
            var = sum((t - mean) ** 2 for t, _ in pairs) / m
            mse = sum((t - p) ** 2 for t, p in pairs) / m
            if var <= 0:
                raise ValueError('%s 의 정답 값이 전부 같아서 분산이 0 이다. 정규화할 수 없다' % n)
            v = stats.inverted_mse(mse, var)
            nodes.append({'node': n, 'n': m, 'mse': mse, 'variance': var, 'nmse': mse / var,
                          'inv_mse': v})
            values.append(v)
    elif 'inv_mse' in cols:
        fmt = 'values'
        for i, r in enumerate(rows, 2):
            need_len(r, i, [cols['inv_mse']])
            v = _num(r[cols['inv_mse']], i, 'inv_mse')
            nodes.append({'node': _node(cols, r), 'inv_mse': v})
            values.append(v)
    else:
        raise ValueError('Inverted MSE 입력으로 알아볼 수 없다. mse/variance, nmse, y_true/y_pred, '
                         'inv_mse 중 하나의 열이 필요하다. 받은 헤더: %s'
                         % ', '.join(h.strip() for h in headers))
    if not values:
        raise ValueError('Inverted MSE 를 계산할 수 있는 노드가 없다')
    for nd in nodes:
        if nd['inv_mse'] < 0:
            warnings.append('%s: 값이 음수다. 평균만 내놓는 모델보다 나쁘다는 뜻이다.' % nd['node'])
    return _finish('invmse', fmt, nodes, values, warnings, len(rows))


def evaluate(metric, text):
    if metric == 'f1':
        return evaluate_f1(text)
    if metric == 'invmse':
        return evaluate_invmse(text)
    raise ValueError('metric 은 f1 또는 invmse')
