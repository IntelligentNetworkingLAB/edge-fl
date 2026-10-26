import json
import os
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from edgefl import tasks, web                                   # noqa: E402

with open(os.path.join(ROOT, 'config', 'experiment.json'), encoding='utf-8') as f:
    EXP = json.load(f)


def wait_for(S, phases, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        snap = S.snapshot()
        if snap['phase'] in phases:
            return snap
        time.sleep(0.1)
    raise AssertionError('시간 안에 %s 가 안 됐다: %s' % (phases, S.snapshot()['phase']))


def quick(task='f1', rounds=5, **kw):
    p = {'tasks': [task], 'baselines': False,
         'f1': {'label_noise': 0.08, 'rounds': rounds},
         'invmse': {'snr_db': 20.0, 'rounds': rounds}}
    p.update(kw)
    return p


class Progress(unittest.TestCase):
    def test_progress_events_arrive_once_per_round(self):
        cfg = json.loads(json.dumps(EXP['f1']))
        cfg['train']['rounds'] = 4
        ev = []
        tasks.run_f1(cfg, 0, with_baselines=False, progress=ev.append)
        fed = [e for e in ev if e['stage'] == 'federated']
        self.assertEqual([e['round'] for e in fed], [1, 2, 3, 4])
        self.assertTrue(all(0.0 <= e['metric'] <= 1.0 for e in fed))

    def test_baseline_stages_are_announced(self):
        cfg = json.loads(json.dumps(EXP['f1']))
        cfg['train']['rounds'] = 2
        ev = []
        tasks.run_f1(cfg, 0, with_baselines=True, progress=ev.append)
        self.assertEqual([e['stage'] for e in ev if e['stage'] != 'federated'],
                         ['local', 'central'])

    def test_a_raising_progress_callback_stops_training(self):
        cfg = json.loads(json.dumps(EXP['f1']))

        def stop(ev):
            if ev.get('round') == 2:
                raise tasks.Stopped()
        with self.assertRaises(tasks.Stopped):
            tasks.run_f1(cfg, 0, with_baselines=False, progress=stop)

    def test_results_carry_the_extras_the_screen_draws(self):
        cfg = json.loads(json.dumps(EXP['invmse']))
        cfg['train']['rounds'] = 3
        r = tasks.run_invmse(cfg, 0, with_baselines=False)
        e = r['example']
        self.assertEqual(len(e['true']), cfg['data']['n_sub'])
        self.assertEqual(len(e['pilots']), cfg['data']['n_sub'] // cfg['data']['pilot_step'])
        cfg = json.loads(json.dumps(EXP['f1']))
        cfg['train']['rounds'] = 3
        r = tasks.run_f1(cfg, 0, with_baselines=False)
        self.assertGreater(sum(r['score_hist']['pos']), 0)
        self.assertIn('tn', r['federated'][0])


class Session(unittest.TestCase):
    def test_run_to_completion_fills_curve_and_verdict(self):
        S = web.Session(EXP)
        S.start(quick('f1', 6))
        snap = wait_for(S, ('done', 'error'))
        self.assertEqual(snap['phase'], 'done', snap['error'])
        self.assertEqual(len(snap['curves']['f1']), 6)
        v = snap['results']['f1']['verdict']
        self.assertEqual(v['target'], 0.82)
        self.assertIn(v['ok'], (True, False))
        self.assertEqual(snap['results']['f1']['config']['train']['rounds'], 6)

    def test_slider_values_reach_the_experiment(self):
        S = web.Session(EXP)
        S.start(quick('f1', 5, f1={'label_noise': 0.25, 'rounds': 5}))
        snap = wait_for(S, ('done', 'error'))
        self.assertEqual(snap['results']['f1']['config']['data']['label_noise'], 0.25)
        S2 = web.Session(EXP)
        S2.start(quick('f1', 5, f1={'label_noise': 0.0, 'rounds': 5}))
        clean = wait_for(S2, ('done', 'error'))
        self.assertGreater(clean['results']['f1']['verdict']['median'],
                           snap['results']['f1']['verdict']['median'])

    def test_second_start_while_running_is_refused(self):
        S = web.Session(EXP)
        S.start(quick('f1', 30))
        with self.assertRaises(RuntimeError):
            S.start(quick('f1', 5))
        S.stop()
        wait_for(S, ('stopped', 'done'))

    def test_stop_ends_the_run_and_keeps_no_partial_result(self):
        S = web.Session(EXP)
        S.start(quick('f1', 60))
        end = time.time() + 30
        while time.time() < end and not S.snapshot()['curves']['f1']:
            time.sleep(0.05)
        S.stop()
        snap = wait_for(S, ('stopped', 'done'))
        self.assertEqual(snap['phase'], 'stopped')
        self.assertEqual(snap['results'], {})
        self.assertLess(len(snap['curves']['f1']), 60)
        # 멈춘 뒤 다시 돌릴 수 있다
        S.start(quick('f1', 5))
        self.assertEqual(wait_for(S, ('done', 'error'))['phase'], 'done')

    def test_out_of_range_and_empty_selection_are_rejected(self):
        S = web.Session(EXP)
        with self.assertRaises(ValueError):
            S.start(quick('f1', 5, f1={'label_noise': 0.9, 'rounds': 5}))
        with self.assertRaises(ValueError):
            S.start(quick('f1', 1000))
        with self.assertRaises(ValueError):
            S.start({'tasks': [], 'f1': {}, 'invmse': {}})
        self.assertEqual(S.snapshot()['phase'], 'idle')

    def test_saved_cli_result_is_shown_and_marked_as_saved(self):
        path = os.path.join(ROOT, 'out', 'result.json')
        if not os.path.exists(path):
            self.skipTest('저장된 결과가 없다')
        S = web.Session(EXP, path)
        snap = S.snapshot()
        self.assertTrue(snap['saved'])
        self.assertIn('verdict', snap['results']['f1'])
        S.start(quick('f1', 5))
        self.assertFalse(S.snapshot()['saved'])
        wait_for(S, ('done', 'error'))

    def test_config_file_is_not_modified_by_a_run(self):
        before = json.dumps(EXP, sort_keys=True)
        S = web.Session(EXP)
        S.start(quick('f1', 5, f1={'label_noise': 0.3, 'rounds': 5}))
        wait_for(S, ('done', 'error'))
        self.assertEqual(json.dumps(EXP, sort_keys=True), before)


class Preview(unittest.TestCase):
    def test_f1_preview_describes_nodes_and_rows(self):
        d = web.dataset_preview(EXP, 'f1')
        self.assertEqual(len(d['nodes']), EXP['f1']['data']['n_nodes'])
        self.assertEqual(len(d['features']), 8)
        self.assertEqual(len(d['rows'][0]['x']), 8)
        self.assertTrue(all(0 < n['pos_rate'] < 1 for n in d['nodes']))

    def test_channel_preview_has_pilots_and_doppler_per_node(self):
        d = web.dataset_preview(EXP, 'invmse')
        self.assertEqual(len(d['pilots']), 8)
        self.assertEqual(len(d['sample']['obs']), 8)
        self.assertEqual(len(d['sample']['true']), 32)
        self.assertEqual(len(set(round(n['fd'], 6) for n in d['nodes'])), len(d['nodes']))

    def test_explain_states_the_synthetic_nature(self):
        x = web.explain(EXP)
        self.assertIn('합성', ' '.join(x['caveats']))
        self.assertIn('기준 수준', ' '.join(x['caveats']))
        self.assertEqual(x['targets']['f1']['ref'], 0.420)
        self.assertEqual(x['targets']['invmse']['ref'], 0.825)
        self.assertNotIn('yearly', x['targets']['f1'])


def call(base, path, body=None):
    data = None if body is None else json.dumps(body).encode('utf-8')
    req = urllib.request.Request(base + path, data=data,
                                 method='POST' if body is not None else 'GET')
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, json.loads(r.read().decode('utf-8')) if r.headers.get(
                'Content-Type', '').startswith('application/json') else r.read()
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode('utf-8'))
        finally:
            e.close()


class Http(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        web.Handler.session = web.Session(EXP)
        cls.httpd = ThreadingHTTPServer(('127.0.0.1', 0), web.Handler)
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        cls.base = 'http://127.0.0.1:%d' % cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        web.Handler.session.stop()
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_page_and_defaults(self):
        code, raw = call(self.base, '/')
        self.assertEqual(code, 200)
        self.assertIn('합성 데이터'.encode('utf-8'), raw)
        code, d = call(self.base, '/api/defaults')
        self.assertEqual(code, 200)
        self.assertEqual(d['params']['f1']['label_noise'], EXP['f1']['data']['label_noise'])
        self.assertIn('rounds', d['limits']['invmse'])

    def test_run_over_http_and_validation(self):
        code, d = call(self.base, '/api/run', {'tasks': ['f1'], 'baselines': False,
                                               'f1': {'label_noise': 0.9, 'rounds': 5}})
        self.assertEqual(code, 400)
        self.assertFalse(d['ok'])
        code, d = call(self.base, '/api/run', {'tasks': ['f1'], 'baselines': False,
                                               'f1': {'label_noise': 0.1, 'rounds': 5}})
        self.assertEqual((code, d['ok']), (200, True))
        end = time.time() + 40
        while time.time() < end:
            st = call(self.base, '/api/state')[1]
            if st['phase'] in ('done', 'error'):
                break
            time.sleep(0.2)
        self.assertEqual(st['phase'], 'done')
        self.assertEqual(len(st['curves']['f1']), 5)

    def test_unknown_routes_and_bad_dataset_task(self):
        self.assertEqual(call(self.base, '/api/nothing')[0], 404)
        self.assertEqual(call(self.base, '/api/dataset?task=zzz')[0], 400)


if __name__ == '__main__':
    unittest.main()
