#!/usr/bin/env python3
# AI 성능 평가: Median F1, Median Inverted MSE.
#
# 합성 데이터에서 연합학습을 돌려 노드별 지표를 재고, 중앙값/IQR 로 목표 대비
# 판정한다. 난이도를 정하는 설정(config/experiment.json)은 보고서에 함께 표시한다.
# 필요한 패키지는 numpy 와 PyTorch 이고 모델은 PyTorch MLP 로 구현했다.
#
#   python run.py                 콘솔 보고서 (약 2분)
#   python run.py --all           HTML, 마크다운, JSON 을 out/ 에 저장
#   python run.py --check         판정만 출력. 미달이면 종료 코드 1
#   python run.py --serve         웹 인터페이스
#   python run.py -c config.json

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np                                               # noqa: E402
import torch                                                     # noqa: E402

from edgefl import render, tasks, targets                        # noqa: E402

OUT = os.path.join(HERE, 'out')
DEF_CFG = os.path.join(HERE, 'config', 'experiment.json')


def save(path, body):
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(body)
    return os.path.relpath(path, HERE)


def main(argv=None):
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding='utf-8')
        except Exception:
            pass
    ap = argparse.ArgumentParser(description='AI 지표 2개 성능시험')
    ap.add_argument('-c', '--config', default=DEF_CFG)
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--html', nargs='?', const=os.path.join(OUT, 'report.html'))
    ap.add_argument('--md', nargs='?', const=os.path.join(OUT, 'report.md'))
    ap.add_argument('--json', nargs='?', const=os.path.join(OUT, 'result.json'))
    ap.add_argument('--quiet', action='store_true')
    ap.add_argument('--serve', action='store_true',
                    help='웹 인터페이스. 브라우저에서 학습을 돌리고 라운드마다 지표를 본다')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8820)
    ap.add_argument('--open', action='store_true', help='브라우저를 자동으로 연다')
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args(argv)

    with open(args.config, encoding='utf-8') as f:
        exp = json.load(f)
    if args.serve:
        from edgefl import web
        url = 'http://%s:%d' % (args.host, args.port)
        print('웹 인터페이스 %s  (종료: Ctrl+C)' % url)
        if args.host not in ('127.0.0.1', 'localhost'):
            print('주의: 인증이 없고 접속하는 누구나 CPU 를 쓰는 학습을 시킬 수 있다. 신뢰할 수 있는 망에서만 열 것.')
        if args.open:
            import webbrowser
            webbrowser.open(url)
        try:
            web.serve(exp, args.host, args.port, os.path.join(OUT, 'result.json'))
        except KeyboardInterrupt:
            print('종료')
        return 0

    t0 = time.time()
    res = tasks.run_all(exp, progress=lambda m: sys.stderr.write('  ' + m + '\n'))
    meta = {'elapsed': '%.0f초' % (time.time() - t0), 'numpy': np.__version__,
            'torch': torch.__version__.split('+')[0]}

    if args.check:
        ok_all = True
        for m in ('f1', 'invmse'):
            v, ok = render.judge(m, res)
            ok_all &= ok
            print('%-30s %.3f / 목표 %.2f  %s'
                  % (targets.ITEMS[m]['label'], v, targets.ITEMS[m]['target'],
                     render.mark(ok)))
        return 0 if ok_all else 1

    if not args.quiet:
        print(render.text(res, meta))
    wrote = []
    if args.all or args.html:
        wrote.append(save(args.html or os.path.join(OUT, 'report.html'),
                          render.html(res, meta)))
    if args.all or args.md:
        wrote.append(save(args.md or os.path.join(OUT, 'report.md'),
                          render.markdown(res, meta)))
    if args.all or args.json:
        wrote.append(save(args.json or os.path.join(OUT, 'result.json'),
                          json.dumps(res, ensure_ascii=False, indent=2)))
    for p in wrote:
        print('-> %s' % p)
    return 0


if __name__ == '__main__':
    sys.exit(main())
