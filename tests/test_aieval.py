# python -m unittest discover -s tests -v
#
# 목표치 달성 여부는 테스트하지 않는다. 산식, 학습이 실제로 진행되는지, 연합학습이
# 비교군보다 나은지, 설정이 결과에 반영되는지를 확인한다.

import copy
import json
import os
import sys
import unittest

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from edgefl import data, fed, render, stats, targets, tasks   # noqa: E402
from edgefl.nn import MLP, train_local                       # noqa: E402

with open(os.path.join(ROOT, 'config', 'experiment.json'), encoding='utf-8') as f:
    EXP = json.load(f)


def small(cfg):
    c = copy.deepcopy(cfg)
    c['train']['rounds'] = 6
    return c


class Stats(unittest.TestCase):
    def test_f1_is_the_harmonic_mean(self):
        self.assertAlmostEqual(stats.f1(2, 1, 1), 2.0 / 3.0)
        self.assertAlmostEqual(stats.f1(4, 0, 0), 1.0)
        self.assertEqual(stats.f1(0, 3, 5), 0.0)

    def test_inverted_mse_is_zero_for_a_mean_predictor(self):
        self.assertAlmostEqual(stats.inverted_mse(2.0, 2.0), 0.0)
        self.assertAlmostEqual(stats.inverted_mse(0.5, 2.0), 0.75)
        with self.assertRaises(ValueError):
            stats.inverted_mse(1.0, 0.0)

    def test_percentile_and_summary(self):
        self.assertAlmostEqual(stats.percentile([1, 2, 3, 4], 50), 2.5)
        s = stats.summarize([1, 2, 3, 4])
        self.assertAlmostEqual(s['iqr'], s['q3'] - s['q1'])


class Network(unittest.TestCase):
    def test_parameters_round_trip_and_init_is_reproducible(self):
        a = MLP([4, 6, 3], task='clf', seed=1)
        b = MLP([4, 6, 3], task='clf', seed=1)
        c = MLP([4, 6, 3], task='clf', seed=2)
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(a.get(), b.get())))
        self.assertFalse(all(torch.equal(x, y) for x, y in zip(a.get(), c.get())))
        c.set(a.get())
        X = np.random.default_rng(0).normal(size=(5, 4))
        self.assertTrue(np.array_equal(a.predict(X), c.predict(X)))
        self.assertEqual(a.n_params(), 4 * 6 + 6 + 6 * 3 + 3)

    def test_he_init_scale(self):
        m = MLP([400, 300, 2], task='reg', seed=0)
        w = m.layers[0].weight.detach()
        self.assertAlmostEqual(float(w.std()), (2.0 / 400) ** 0.5, delta=0.003)
        self.assertEqual(float(m.layers[0].bias.detach().abs().sum()), 0.0)

    def test_predict_takes_and_returns_numpy(self):
        X = np.random.default_rng(0).normal(size=(7, 4))
        clf = MLP([4, 6, 3], task='clf', seed=1)
        reg = MLP([4, 6, 3], task='reg', seed=1)
        self.assertEqual(clf.predict(X).shape, (7,))
        self.assertTrue(set(clf.predict(X).tolist()) <= {0, 1, 2})
        self.assertTrue(np.allclose(clf.proba(X).sum(axis=1), 1.0))
        self.assertEqual(reg.predict(X).shape, (7, 3))
        self.assertIsInstance(reg.predict(X), np.ndarray)

    def test_training_lowers_the_loss(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(300, 3))
        y = (X[:, :1] * 2 - X[:, 1:2])
        m = MLP([3, 16, 1], task='reg', seed=0)
        before = m.evaluate_loss(X, y)
        train_local(m, X, y, 20, 1e-2, 32, rng)
        self.assertLess(m.evaluate_loss(X, y), before * 0.2)

    def test_classifier_learns_a_separable_problem(self):
        rng = np.random.default_rng(3)
        X = rng.normal(size=(400, 2))
        y = (X[:, 0] + X[:, 1] > 0).astype(int)
        m = MLP([2, 16, 2], task='clf', seed=0)
        before = m.evaluate_loss(X, y)
        train_local(m, X, y, 20, 1e-2, 32, rng)
        self.assertLess(m.evaluate_loss(X, y), before * 0.5)
        self.assertGreater(float(np.mean(m.predict(X) == y)), 0.9)

    def test_fedavg_weights_by_sample_count(self):
        a = [torch.zeros(2, 2)]
        b = [torch.ones(2, 2)]
        self.assertTrue(torch.allclose(fed.fedavg([a, b], [1, 3])[0], torch.tensor(0.75)))

    def test_federate_runs_and_counts_uplink(self):
        rng = np.random.default_rng(4)
        clients = []
        for _ in range(3):
            X = rng.normal(size=(60, 3))
            clients.append({'X': X, 'y': X[:, :1] - X[:, 1:2]})
        seen = []
        g, info = fed.federate(clients, [3, 8, 1], 'reg', 4, 1, 1e-2, 16,
                               seed=0, on_round=lambda r, m, loss: seen.append(r))
        self.assertEqual(seen, [1, 2, 3, 4])
        self.assertEqual(len(info['loss_curve']), 4)
        self.assertLess(info['loss_curve'][-1], info['loss_curve'][0])
        self.assertEqual(info['uplink_bytes'], 4 * 3 * g.n_params() * 4)   # float32


class Data(unittest.TestCase):
    def test_offload_labels_are_binary_and_balanced_enough(self):
        nodes = data.offload_nodes(4, 1500, 0.05, seed=1)
        y = np.concatenate([n['y'] for n in nodes])
        self.assertEqual(set(np.unique(y).tolist()), {0, 1})
        self.assertTrue(0.2 < y.mean() < 0.8)

    def test_label_noise_changes_labels(self):
        a = data.offload_nodes(2, 2000, 0.0, seed=1)
        b = data.offload_nodes(2, 2000, 0.3, seed=1)
        flipped = np.mean(a[0]['y'] != b[0]['y'])
        self.assertTrue(0.2 < flipped < 0.4)

    def test_delay_spread_stays_inside_pilot_nyquist(self):
        # 파일럿이 8개면 지연 8샘플 이상의 경로는 앨리어싱으로 구분되지 않는다.
        # 생성기가 그 영역을 쓰면 일부 노드의 이론 상한이 낮아진다.
        # 정수 지연 d 의 경로는 부반송파 축 역푸리에에서 d 번 빈에만 전력을 남긴다.
        for seed in range(6):
            rng = np.random.default_rng(seed)
            H = data._ar1_channel(rng, 200, 32, 4, 0.01, max_delay=6)
            power = (np.abs(np.fft.ifft(H, axis=1)) ** 2).mean(axis=0)
            outside = power[0] + power[7:].sum()
            self.assertLess(outside / power.sum(), 1e-12)

    def test_channel_is_time_correlated(self):
        rng = np.random.default_rng(4)
        H = data._ar1_channel(rng, 400, 16, 4, 0.01, max_delay=6)
        c = abs(np.vdot(H[:-1].ravel(), H[1:].ravel())) / np.sum(np.abs(H) ** 2)
        self.assertGreater(c, 0.5)

    def test_split_keeps_time_order_for_channel(self):
        nodes = data.channel_nodes(2, 300, seed=1)
        parts = data.split(nodes, 0.25, shuffle=False)
        n = len(nodes[0]['X'])
        self.assertTrue(np.array_equal(parts[0]['Xt'], nodes[0]['X'][int(n * .75):]))

    def test_standardize_uses_training_statistics_only(self):
        nodes = data.offload_nodes(3, 600, 0.05, seed=1)
        parts = data.split(nodes, 0.25, shuffle=True)
        data.standardize(parts)
        X = np.concatenate([p['X'] for p in parts])
        self.assertTrue(np.allclose(X.mean(axis=0), 0, atol=1e-8))


class Experiments(unittest.TestCase):
    def test_federated_beats_the_non_learning_baseline_f1(self):
        r = tasks.run_f1(small(EXP['f1']), 0)
        out = tasks.summarize('f1', [r])
        self.assertGreater(out['federated']['median'], out['rule']['median'])

    def test_federated_beats_ls_interpolation_for_channel(self):
        c = small(EXP['invmse'])
        c['train']['rounds'] = 20
        r = tasks.run_invmse(c, 0)
        out = tasks.summarize('invmse', [r])
        self.assertGreater(out['federated']['median'], out['rule']['median'])

    def test_snr_setting_reaches_the_result(self):
        lo, hi = copy.deepcopy(EXP['invmse']), copy.deepcopy(EXP['invmse'])
        for c, snr in ((lo, 5.0), (hi, 25.0)):
            c['data']['snr_db'] = snr
            c['train']['rounds'] = 15
        a = tasks.summarize('invmse', [tasks.run_invmse(lo, 0, False)])
        b = tasks.summarize('invmse', [tasks.run_invmse(hi, 0, False)])
        self.assertLess(a['federated']['median'], b['federated']['median'])

    def test_label_noise_setting_reaches_the_result(self):
        lo, hi = copy.deepcopy(EXP['f1']), copy.deepcopy(EXP['f1'])
        lo['data']['label_noise'] = 0.02
        hi['data']['label_noise'] = 0.30
        for c in (lo, hi):
            c['train']['rounds'] = 10
        a = tasks.summarize('f1', [tasks.run_f1(lo, 0, False)])
        b = tasks.summarize('f1', [tasks.run_f1(hi, 0, False)])
        self.assertGreater(a['federated']['median'], b['federated']['median'])


class Report(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        exp = copy.deepcopy(EXP)
        for m in ('f1', 'invmse'):
            exp[m]['train']['rounds'] = 5
        cls.res = tasks.run_all(exp)

    def test_text_lists_both_items_and_the_synthetic_disclosure(self):
        out = render.text(self.res, {})
        for m in ('f1', 'invmse'):
            self.assertIn(targets.ITEMS[m]['label'], out)
        self.assertIn('합성', out)
        page = render.html(self.res, {})
        self.assertIn('기준 수준', page)
        for m in ('f1', 'invmse'):
            self.assertIn('%.3f' % targets.ITEMS[m]['ref'], page)
            self.assertIn('%.3f' % targets.ITEMS[m]['target'], page)

    def test_html_is_self_contained(self):
        out = render.html(self.res, {})
        self.assertTrue(out.startswith('<!DOCTYPE html>'))
        self.assertNotIn('<link', out)
        self.assertNotIn('<script', out)

    def test_every_setting_basis_is_printed(self):
        out = render.text(self.res, {})
        self.assertIn('label_noise', out)
        self.assertIn('snr', out)

    def test_report_has_no_seed_or_sweep_clutter(self):
        out = render.text(self.res, {})
        self.assertNotIn('seed', out)
        self.assertNotIn('민감도', out)

    def test_json_round_trips(self):
        s = json.dumps(self.res, ensure_ascii=False)
        self.assertIn('federated', json.loads(s)['f1'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
