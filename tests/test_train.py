# train.py 가 실제로 학습하고 평가기가 읽을 수 있는 결과를 저장하는지 확인한다.
#   python -m unittest discover -s tests -v
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import torch                                                     # noqa: E402

from edgefl import inputs                                        # noqa: E402


class TrainScript(unittest.TestCase):
    def test_f1_saves_model_and_evaluable_predictions(self):
        with tempfile.TemporaryDirectory() as out:
            r = subprocess.run([sys.executable, os.path.join(ROOT, 'train.py'),
                                '--task', 'f1', '--rounds', '3', '-o', out],
                               capture_output=True, text=True, encoding='utf-8', cwd=ROOT)
            self.assertEqual(r.returncode, 0, r.stderr)
            sd = torch.load(os.path.join(out, 'model_f1.pt'), weights_only=True)
            self.assertEqual(len(sd), 6)                  # 은닉 2층 + 출력층의 weight, bias
            with open(os.path.join(out, 'f1_predictions.csv'), encoding='utf-8') as f:
                res = inputs.evaluate_f1(f.read())
            self.assertGreater(res['verdict']['median'], 0.5)        # 3라운드만으로도 무작위보다 낫다


if __name__ == '__main__':
    unittest.main()
