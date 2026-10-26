# 보고서. 계산은 tasks.py 가 끝냈고 여기서는 그리기만 한다.
# 콘솔 / 마크다운 / 단독 HTML(외부 파일 참조 없음).

import html as _html
import textwrap
import time
import unicodedata

from . import targets

W = 88
METHODS = [('federated', '연합학습'), ('rule', None),
           ('local', '로컬 단독 (연합 없음)'),
           ('central', '중앙집중 (상한선, 프라이버시 포기)')]
RULE_NAME = {'f1': '고정 규칙 (노드 부하 < 0.30, 학습 없음)',
             'invmse': 'LS 추정 + 선형 보간 (학습 없음)'}


def dw(s):
    return sum(2 if unicodedata.east_asian_width(c) in 'WF' else 1
               for c in str(s))


def pad(s, n, right=False):
    s = str(s)
    fill = ' ' * max(0, n - dw(s))
    return fill + s if right else s + fill


def wrap(text, indent='    '):
    return textwrap.fill(str(text), width=W, initial_indent=indent,
                         subsequent_indent=indent) if text else ''


def mark(ok):
    return '충족' if ok else '미달'


def judge(metric, res):
    t = targets.ITEMS[metric]
    v = res[metric]['federated']['median']
    return v, v >= t['target']


def caveats(res):
    """보고서 끝에 붙는 확인 사항."""
    return ['데이터는 합성이다. 라벨 잡음, SNR, 지연 확산 같은 난이도 값은 우리가 '
            '골랐고 값마다 근거를 적었다. 공개 벤치마크나 현장 측정이 아니다.',
            '기준 수준 0.420, 0.825 와 목표는 edgefl/targets.py 에서 바꿀 수 있는 '
            '설정값이다.']


# ==================================================================== 콘솔

def text(res, meta):
    o = []

    def head(t, ch='='):
        o.extend(['', ch * W, ' ' + t, ch * W])

    def sub(t):
        o.extend(['', t, '-' * W])

    head('AI 성능 평가')
    o.append(' Median F1 Score (IQR), Median Inverted MSE (IQR)')
    o.append(' 생성 %s / %s' % (time.strftime('%Y-%m-%d %H:%M:%S'),
                              meta.get('elapsed', '')))
    o.append(' 합성 데이터, numpy %s, PyTorch %s' % (meta.get('numpy', ''), meta.get('torch', '')))

    head('1. 종합')
    o.append('  %s %s %s %s %s'
             % (pad('항목', 28), pad('기준 수준', 10, True),
                pad('목표', 8, True), pad('실측 중앙값', 12, True),
                pad('판정', 6, True)))
    o.append('  ' + '-' * (W - 2))
    for m in ('f1', 'invmse'):
        t = targets.ITEMS[m]
        v, ok = judge(m, res)
        s = res[m]['federated']
        o.append('  %s %s %s %s %s'
                 % (pad(t['label'], 28), pad('%.3f' % t['ref'], 10, True),
                    pad('%.3f' % t['target'], 8, True),
                    pad('%.3f' % v, 12, True), pad(mark(ok), 6, True)))
        o.append('      IQR %.3f [%.3f, %.3f]' % (s['iqr'], s['q1'], s['q3']))

    for n, m in enumerate(('f1', 'invmse'), 1):
        t, r = targets.ITEMS[m], res[m]
        c = r['config']
        head('2.%d %s' % (n, t['label']), '-')
        k, expr = targets.FORMULAS['f1' if m == 'f1' else 'invmse']
        o.append('  산식')
        if m == 'invmse':
            o.append('    %s = %s' % targets.FORMULAS['mse'])
        o.append('    %s = %s' % (k, expr))
        if m == 'invmse':
            o.append(wrap('해석: ' + targets.INVMSE_NOTE))
        o.append('')
        o.append('  시나리오: %s' % c['scenario'])
        o.append(wrap(c['basis']))
        o.append('')
        o.append('  데이터 설정 (합성)')
        for key, val in c['data'].items():
            if key.endswith('_basis') or key == 'seed':
                continue
            o.append('    %-12s %s' % (key, val))
        for key, val in c['data'].items():
            if key.endswith('_basis'):
                o.append(wrap('[%s] %s' % (key[:-6], val)))
        o.append('')
        o.append('  모델   %s  (파라미터 %s개)'
                 % (c['model'].get('arch') if c['model']['arch'] != 'auto'
                    else c['model']['hidden'], format(r['n_params'], ',')))
        o.append(wrap(c['model']['basis']))
        tr = c['train']
        o.append('  학습   FedAvg, %d라운드, 로컬 %d에폭, Adam lr %g, 배치 %d, '
                 '라운드당 참여 %.0f%%' % (tr['rounds'], tr['local_epochs'],
                                       tr['lr'], tr['batch'], 100 * tr['frac']))
        o.append('  통신   파라미터 업링크 누적 %s'
                 % ('%.1f MB' % (r['uplink_bytes'] / 1e6)))
        o.append('')
        o.append('  방법별 비교 (노드 %d개)' % len(r['node_ids']))
        o.append('    %s %s %s %s'
                 % (pad('방법', 40), pad('중앙값', 8, True), pad('IQR', 8, True),
                    pad('최소', 8, True)))
        for key, name in METHODS:
            if key not in r:
                continue
            s = r[key]
            o.append('    %s %s %s %s'
                     % (pad(name or RULE_NAME[m], 40),
                        pad('%.3f' % s['median'], 8, True),
                        pad('%.3f' % s['iqr'], 8, True),
                        pad('%.3f' % s['min'], 8, True)))
        gain_loc = r['federated']['median'] - r['local']['median']
        gap_cen = r['federated']['median'] - r['central']['median']
        if gain_loc > 0 and gap_cen > -0.03:
            verdict = ('연합이 실제로 도움이 되고, 프라이버시를 지키고도 상한선에 '
                       '가깝다는 뜻이다.')
        elif gain_loc > 0:
            verdict = '연합은 도움이 되지만 상한선과 차이가 남는다.'
        else:
            verdict = '이 설정에서는 연합이 로컬 단독보다 나은 점이 보이지 않는다.'
        o.append(wrap('연합학습은 로컬 단독보다 %+.3f, 중앙집중보다 %+.3f 다. %s'
                      % (gain_loc, gap_cen, verdict)))
        o.append('')
        o.append('  노드별 (연합학습)')
        for i, (nid, v) in enumerate(zip(r['node_ids'],
                                         r['federated']['values'])):
            extra = ('  fd=%.4f' % r['fd'][i]) if 'fd' in r else ''
            o.append('    %s %s  %s%s' % (pad(nid, 10), pad('%.3f' % v, 7, True),
                                          '#' * int(round(30 * max(0, v))),
                                          extra))

    head('3. 확인할 것')
    for w_ in caveats(res):
        o.append(wrap('- ' + w_, '  '))
    o.append('')
    return '\n'.join(o)


# ================================================================ 마크다운

def markdown(res, meta):
    L = ['# AI 성능 평가', '',
         'Median F1 Score (IQR), Median Inverted MSE (IQR).',
         '`run.py` 출력본이다. 손으로 고치지 말고 다시 돌릴 것.', '',
         '| 항목 | 기준 수준 | 목표 | 실측 중앙값 | IQR | 판정 |',
         '|---|---|---|---|---|---|']
    for m in ('f1', 'invmse'):
        t = targets.ITEMS[m]
        v, ok = judge(m, res)
        L.append('| %s | %.3f | %.3f | **%.3f** | %.3f | %s |'
                 % (t['label'], t['ref'], t['target'], v,
                    res[m]['federated']['iqr'], mark(ok)))
    L += ['', '## 확인할 것', ''] + ['- ' + w for w in caveats(res)]
    L += ['', '## 전체 출력', '', '```', text(res, meta), '```', '']
    return '\n'.join(L)


# ==================================================================== HTML

CSS = """
:root{--bg:#eef1f6;--panel:#fff;--surface:#f7f9fc;--line:#dde3ec;--line2:#c8d1de;
--ink:#16202e;--ink2:#55637a;--ink3:#8b98ab;--head:#0d2c54;--blue:#1f5fa8;
--green:#15754f;--green-lt:#e7f3ed;--amber:#96690f;--amber-lt:#fbf2e0;
--red:#ad3a30;--red-lt:#faedec;--mono:Consolas,"D2Coding",Menlo,monospace}
@media(prefers-color-scheme:dark){:root{--bg:#161a21;--panel:#1d222b;
--surface:#222834;--line:#2c3440;--line2:#3a4453;--ink:#e4e9f0;--ink2:#a8b3c4;
--ink3:#7a8699;--head:#cfe0f5;--blue:#6ba3e8;--green:#5bbd8f;--green-lt:#16302a;
--amber:#d4a53f;--amber-lt:#332a16;--red:#e0796d;--red-lt:#331f1e}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
font:13px/1.55 -apple-system,"Segoe UI","Malgun Gothic",sans-serif}
.wrap{max-width:1100px;margin:0 auto;padding:0 16px 56px}
header{padding:20px 0 13px;border-bottom:2px solid var(--head);margin-bottom:18px}
h1{margin:0;font-size:19px;color:var(--head)}
header p{margin:5px 0 0;font-size:11px;color:var(--ink3)}
h2{font-size:14px;color:var(--head);margin:30px 0 10px;padding-bottom:6px;
border-bottom:1px solid var(--line2)}
h3{font-size:12.5px;margin:18px 0 6px}
table{width:100%;border-collapse:collapse;background:var(--panel);
border:1px solid var(--line);margin:8px 0}
th,td{padding:7px 10px;text-align:left;border-bottom:1px solid var(--line);
font-size:11.5px;vertical-align:top}
th{background:var(--surface);color:var(--ink3);font-size:10px;white-space:nowrap}
tr:last-child td{border-bottom:none}
td.n,th.n{text-align:right;font-family:var(--mono);white-space:nowrap}
td.big{font-size:15px;font-weight:700;color:var(--head)}
.ok{color:var(--green);font-weight:700}.no{color:var(--red);font-weight:700}
.why{font-size:11px;color:var(--ink2);margin:4px 0}
.f{font-family:var(--mono);font-size:11px;background:var(--surface);
border-left:3px solid var(--line2);padding:7px 11px;margin:6px 0;color:var(--ink2)}
.note{border-left:3px solid var(--amber);background:var(--amber-lt);
padding:10px 13px;font-size:11.5px;margin:12px 0;color:var(--ink2)}
.bar{display:inline-block;height:9px;background:var(--blue);vertical-align:middle}
.bar.over{background:var(--green)}.bar.under{background:var(--red)}
@media(max-width:760px){th,td{padding:6px}table{display:block;overflow-x:auto}}
@media print{body{background:#fff}}
"""


def _e(s):
    return _html.escape(str(s))


def html(res, meta):
    rows = ''
    for m in ('f1', 'invmse'):
        t = targets.ITEMS[m]
        v, ok = judge(m, res)
        rows += ('<tr><td><b>%s</b></td><td class="n">%.3f</td>'
                 '<td class="n">%.3f</td>'
                 '<td class="n big">%.3f</td><td class="n">%.3f</td>'
                 '<td class="%s">%s</td></tr>'
                 % (_e(t['label']), t['ref'],
                    t['target'], v, res[m]['federated']['iqr'],
                    'ok' if ok else 'no', mark(ok)))
    body = ''
    for m in ('f1', 'invmse'):
        t, r = targets.ITEMS[m], res[m]
        c = r['config']
        k, expr = targets.FORMULAS['f1' if m == 'f1' else 'invmse']
        mse = ('<div class="f">%s = %s</div>' % targets.FORMULAS['mse']
               if m == 'invmse' else '')
        interp = ('<p class="why"><b>해석:</b> %s</p>' % _e(targets.INVMSE_NOTE)
                  if m == 'invmse' else '')
        data_rows = ''.join('<tr><td>%s</td><td>%s</td></tr>' % (_e(a), _e(b))
                            for a, b in c['data'].items()
                            if not a.endswith('_basis') and a != 'seed')
        basis = ''.join('<p class="why"><b>%s</b> — %s</p>' % (_e(a[:-6]), _e(b))
                        for a, b in c['data'].items() if a.endswith('_basis'))
        cmp_rows = ''
        for key, name in METHODS:
            if key not in r:
                continue
            s = r[key]
            cmp_rows += ('<tr><td>%s</td><td class="n">%.3f</td>'
                         '<td class="n">%.3f</td><td class="n">%.3f</td></tr>'
                         % (_e(name or RULE_NAME[m]), s['median'], s['iqr'],
                            s['min']))
        node_rows = ''.join(
            '<tr><td>%s</td><td class="n">%.3f</td><td style="width:55%%">'
            '<span class="bar %s" style="width:%.1f%%"></span></td></tr>'
            % (_e(n), v, 'over' if v >= t['target'] else '', 100 * max(0, v))
            for n, v in zip(r['node_ids'], r['federated']['values']))
        body += (
            '<h2>%s</h2><div class="f">%s = %s</div>%s%s'
            '<p class="why"><b>시나리오:</b> %s. %s</p>'
            '<h3>데이터 설정 (합성)</h3><table><tbody>%s</tbody></table>%s'
            '<p class="why"><b>모델:</b> %s — %s · 파라미터 %s개 · '
            'FedAvg %d라운드, 로컬 %d에폭, Adam lr %g, 배치 %d</p>'
            '<h3>방법별 비교 (노드 %d개)</h3><table><thead><tr><th>방법</th>'
            '<th class="n">중앙값</th><th class="n">IQR</th><th class="n">최소</th>'
            '</tr></thead><tbody>%s</tbody></table>'
            '<h3>노드별 (연합학습)</h3><table><tbody>%s</tbody></table>'
            % (_e(t['label']), _e(k), _e(expr), mse, interp, _e(c['scenario']),
               _e(c['basis']), data_rows, basis,
               _e(c['model'].get('arch') if c['model']['arch'] != 'auto'
                  else c['model']['hidden']), _e(c['model']['basis']),
               format(r['n_params'], ','), c['train']['rounds'],
               c['train']['local_epochs'], c['train']['lr'], c['train']['batch'],
               len(r['node_ids']), cmp_rows, node_rows))
    notes = ''.join('<p>· %s</p>' % _e(w) for w in caveats(res))
    summary = (
        '<h2>1. 종합</h2><table><thead><tr><th>항목</th>'
        '<th class="n">기준 수준</th>'
        '<th class="n">목표</th><th class="n">실측 중앙값</th>'
        '<th class="n">IQR</th><th>판정</th></tr></thead><tbody>%s</tbody>'
        '</table>' % rows)
    return ('<!DOCTYPE html>\n<html lang="ko"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>AI 성능 평가</title><style>%s</style>'
            '</head><body><div class="wrap"><header><h1>AI 성능 평가</h1>'
            '<p>합성 데이터 · 생성 %s</p></header>'
            '%s%s<h2>확인할 것</h2><div class="note">%s</div></div></body></html>'
            % (CSS, time.strftime('%Y-%m-%d %H:%M:%S'), summary, body, notes))
