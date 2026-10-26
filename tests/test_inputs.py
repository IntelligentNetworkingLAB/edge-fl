import json
import os
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from edgefl import inputs, stats, web                           # noqa: E402

SAMPLES = os.path.join(ROOT, 'samples')


def sample(name):
    with open(os.path.join(SAMPLES, name), encoding='utf-8') as f:
        return f.read()


class F1(unittest.TestCase):
    def test_counts_give_the_harmonic_mean_per_node(self):
        r = inputs.evaluate_f1('node,tp,fp,fn\nA,2,1,1\nB,4,0,0\n')
        by = {n['node']: n for n in r['nodes']}
        self.assertAlmostEqual(by['A']['f1'], 2.0 / 3.0)
        self.assertAlmostEqual(by['A']['precision'], 2.0 / 3.0)
        self.assertAlmostEqual(by['B']['f1'], 1.0)
        self.assertEqual(r['format'], 'counts')

    def test_median_and_iqr_come_from_the_node_values(self):
        csv = 'node,f1\n' + ''.join('n%d,%s\n' % (i, v) for i, v in enumerate([0.8, 0.9, 0.7, 0.85]))
        r = inputs.evaluate_f1(csv)
        self.assertAlmostEqual(r['summary']['median'], 0.825)
        self.assertAlmostEqual(r['summary']['iqr'], r['summary']['q3'] - r['summary']['q1'])

    def test_predictions_and_counts_agree(self):
        pred = 'node,y_true,y_pred\n' + '\n'.join(
            ['A,1,1'] * 5 + ['A,1,0'] * 2 + ['A,0,1'] * 3 + ['A,0,0'] * 9)
        counts = 'node,tp,fp,fn,tn\nA,5,3,2,9'
        a, b = inputs.evaluate_f1(pred), inputs.evaluate_f1(counts)
        self.assertAlmostEqual(a['nodes'][0]['f1'], b['nodes'][0]['f1'])
        self.assertEqual(a['nodes'][0]['tn'], 9)

    def test_boolean_words_and_korean_headers(self):
        r = inputs.evaluate_f1('노드,정답,예측\nA,true,true\nA,false,true\nA,true,false\nA,true,true\n')
        self.assertEqual((r['nodes'][0]['tp'], r['nodes'][0]['fp'], r['nodes'][0]['fn']), (2, 1, 1))

    def test_other_delimiters_and_bom(self):
        for sep in (';', '\t'):
            r = inputs.evaluate_f1('﻿node%stp%sfp%sfn\nA%s2%s1%s1' % ((sep,) * 6))
            self.assertAlmostEqual(r['nodes'][0]['f1'], 2.0 / 3.0)

    def test_single_node_is_flagged(self):
        r = inputs.evaluate_f1('tp,fp,fn\n10,2,3')
        self.assertEqual(r['n_nodes'], 1)
        self.assertTrue(any('노드가 1개' in w for w in r['warnings']))

    def test_zero_true_positives_gives_zero_with_a_warning(self):
        r = inputs.evaluate_f1('node,tp,fp,fn\nA,0,5,5\nB,5,0,0')
        self.assertEqual(next(n for n in r['nodes'] if n['node'] == 'A')['f1'], 0.0)
        self.assertTrue(any('F1 이 0' in w for w in r['warnings']))

    def test_verdict_uses_the_target_and_is_inclusive(self):
        ok = inputs.evaluate_f1('node,f1\nA,0.82\nB,0.82\nC,0.82')
        self.assertTrue(ok['verdict']['ok'])
        self.assertEqual(ok['verdict']['target'], 0.82)
        self.assertEqual(ok['verdict']['ref'], 0.420)
        no = inputs.evaluate_f1('node,f1\nA,0.81\nB,0.81\nC,0.81')
        self.assertFalse(no['verdict']['ok'])
        self.assertLess(no['verdict']['margin_pct'], 0)

    def test_bad_input_names_the_problem(self):
        with self.assertRaises(ValueError) as c:
            inputs.evaluate_f1('node,x\nA,1')
        self.assertIn('받은 헤더', str(c.exception))
        with self.assertRaises(ValueError) as c:
            inputs.evaluate_f1('node,tp,fp,fn\nA,2,x,1')
        self.assertIn('2번째 줄', str(c.exception))
        with self.assertRaises(ValueError):
            inputs.evaluate_f1('node,y_true,y_pred\nA,2,1')
        with self.assertRaises(ValueError):
            inputs.evaluate_f1('node,f1\nA,1.5')
        with self.assertRaises(ValueError):
            inputs.evaluate_f1('')
        with self.assertRaises(ValueError):
            inputs.evaluate_f1('node,tp,fp,fn\n')

    def test_too_large_input_is_refused(self):
        with self.assertRaises(ValueError):
            inputs.evaluate_f1('node,f1\n' + 'A,0.9\n' * 2000000)


class InvertedMSE(unittest.TestCase):
    def test_errors_normalise_by_variance(self):
        r = inputs.evaluate_invmse('node,mse,variance\nA,0.5,2.0\nB,0.0,1.0')
        by = {n['node']: n for n in r['nodes']}
        self.assertAlmostEqual(by['A']['inv_mse'], 0.75)
        self.assertAlmostEqual(by['B']['inv_mse'], 1.0)

    def test_a_mean_predictor_scores_zero(self):
        ys = [1.0, 2.0, 3.0, 4.0]
        mean = sum(ys) / 4
        csv = 'node,y_true,y_pred\n' + ''.join('A,%s,%s\n' % (y, mean) for y in ys)
        r = inputs.evaluate_invmse(csv)
        self.assertAlmostEqual(r['nodes'][0]['inv_mse'], 0.0)

    def test_perfect_predictions_score_one(self):
        r = inputs.evaluate_invmse('node,y_true,y_pred\nA,1,1\nA,2,2\nA,5,5')
        self.assertAlmostEqual(r['nodes'][0]['inv_mse'], 1.0)

    def test_nmse_and_direct_values(self):
        self.assertAlmostEqual(inputs.evaluate_invmse('node,nmse\nA,0.035')['nodes'][0]['inv_mse'], 0.965)
        self.assertAlmostEqual(inputs.evaluate_invmse('node,inv_mse\nA,0.97')['summary']['median'], 0.97)

    def test_worse_than_the_mean_is_flagged(self):
        r = inputs.evaluate_invmse('node,mse,variance\nA,3,1\nB,0.1,1')
        self.assertTrue(any('음수' in w for w in r['warnings']))

    def test_degenerate_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            inputs.evaluate_invmse('node,mse,variance\nA,0.1,0')
        with self.assertRaises(ValueError):
            inputs.evaluate_invmse('node,y_true,y_pred\nA,1,1\nA,1,2')      # 정답이 전부 같다
        with self.assertRaises(ValueError):
            inputs.evaluate_invmse('node,mse,variance\nA,-1,1')
        with self.assertRaises(ValueError):
            inputs.evaluate_invmse('node,foo\nA,1')

    def test_verdict_uses_the_target(self):
        r = inputs.evaluate_invmse('node,inv_mse\nA,0.95\nB,0.95\nC,0.95')
        self.assertTrue(r['verdict']['ok'])
        self.assertEqual(r['verdict']['ref'], 0.825)
        self.assertFalse(inputs.evaluate_invmse('node,inv_mse\nA,0.94')['verdict']['ok'])

    def test_interpretation_matches_the_stats_module(self):
        self.assertAlmostEqual(stats.inverted_mse(0.5, 2.0), 0.75)


class Samples(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.exists(os.path.join(SAMPLES, 'f1_counts.csv')):
            raise unittest.SkipTest('예시 파일이 없다. python train.py --samples')

    def test_two_f1_formats_of_the_same_run_agree(self):
        a = inputs.evaluate_f1(sample('f1_counts.csv'))
        b = inputs.evaluate_f1(sample('f1_predictions.csv'))
        self.assertAlmostEqual(a['summary']['median'], b['summary']['median'], places=9)
        self.assertEqual(a['n_nodes'], b['n_nodes'])

    def test_channel_errors_and_predictions_agree_closely(self):
        a = inputs.evaluate_invmse(sample('invmse_errors.csv'))
        b = inputs.evaluate_invmse(sample('invmse_predictions.csv'))
        self.assertLess(abs(a['summary']['median'] - b['summary']['median']), 0.01)

    def test_samples_are_consistent_with_the_earlier_full_run(self):
        self.assertAlmostEqual(inputs.evaluate_f1(sample('f1_counts.csv'))['summary']['median'], 0.915, places=2)
        self.assertAlmostEqual(inputs.evaluate_invmse(sample('invmse_errors.csv'))['summary']['median'], 0.968, places=2)


def call(base, path, body=None):
    data = None if body is None else json.dumps(body).encode('utf-8')
    req = urllib.request.Request(base + path, data=data, method='POST' if body is not None else 'GET')
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            raw = r.read()
            return r.status, (json.loads(raw.decode('utf-8')) if 'json' in r.headers.get('Content-Type', '') else raw)
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode('utf-8'))
        finally:
            e.close()


class Http(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(ROOT, 'config', 'experiment.json'), encoding='utf-8') as f:
            exp = json.load(f)
        web.Handler.session = web.Session(exp)
        cls.httpd = ThreadingHTTPServer(('127.0.0.1', 0), web.Handler)
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        cls.base = 'http://127.0.0.1:%d' % cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_eval_endpoint_good_and_bad(self):
        code, d = call(self.base, '/api/eval', {'metric': 'f1', 'text': 'node,tp,fp,fn\nA,9,1,1\nB,8,2,2'})
        self.assertEqual(code, 200)
        self.assertEqual(d['n_nodes'], 2)
        code, d = call(self.base, '/api/eval', {'metric': 'f1', 'text': 'node,zzz\nA,1'})
        self.assertEqual(code, 400)
        self.assertFalse(d['ok'])
        code, d = call(self.base, '/api/eval', {'metric': 'nope', 'text': 'a,b\n1,2'})
        self.assertEqual(code, 400)

    def test_formats_and_sample_endpoints(self):
        code, d = call(self.base, '/api/formats')
        self.assertEqual(code, 200)
        self.assertEqual({s['id'] for s in d['samples']},
                         {'f1_counts', 'f1_predictions', 'invmse_errors', 'invmse_predictions'})
        code, raw = call(self.base, '/api/sample?kind=f1_counts')
        self.assertEqual(code, 200)
        self.assertTrue(raw.startswith(b'node,tp,fp,fn'))
        self.assertEqual(call(self.base, '/api/sample?kind=../../etc/passwd')[0], 400)

    def test_page_has_the_input_first_layout(self):
        code, raw = call(self.base, '/')
        self.assertEqual(code, 200)
        text = raw.decode('utf-8')
        self.assertLess(text.index('추론 결과 입력'), text.index('예시 모델 직접 학습'))


if __name__ == '__main__':
    unittest.main()
