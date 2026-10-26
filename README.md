# Edge FL — Federated Learning for Edge Nodes

Federated learning (FedAvg) on data scattered across edge nodes, implemented in PyTorch. Each node trains locally, only parameters are sent to the server and averaged, and per-node metrics (F1 Score and Inverted MSE, summarized as median and IQR over nodes) are reported after every round.

Two tasks are included: classifying whether a request can be finished at the edge within its deadline (inference offloading), and predicting the next-symbol channel from pilot observations (channel estimation). Local-only, centralized and rule-based baselines are trained or computed alongside.

## Getting started

```bash
pip install -r requirements.txt
python train.py                    # federated training, outputs in out/train/ (--task f1|invmse, --rounds, --seed)
python run.py --serve              # web UI at http://127.0.0.1:8820
python run.py                      # training run with a console report (about 2 minutes on CPU)
python run.py --all                # also writes HTML, Markdown and JSON reports to out/
```

`train.py` saves the model weights (`.pt`) and per-node predictions as CSV. In the web UI, predictions from any model can be pasted or uploaded as CSV to get the same per-node metrics; `예시 불러오기` loads a sample.

## Input format

The format is detected from the header. With a `node` column, metrics are computed per node; otherwise the data is treated as a single node.

| Metric | Accepted formats |
|---|---|
| F1 | `node,tp,fp,fn` · `node,y_true,y_pred` (0/1) · `node,f1` |
| Inverted MSE | `node,mse,variance` · `node,nmse` · `node,y_true,y_pred` (real) · `node,inv_mse` |

```
node,tp,fp,fn
EDGE-01,316,33,20
EDGE-02,365,79,12
```

Sample files are in `samples/`; regenerate them with `python train.py --samples`.

## Metrics

- F1 = 2 / (precision⁻¹ + recall⁻¹)
- Inverted MSE = 1 − MSE / Var(y). The error is normalized by the variance, so a model that predicts the mean scores 0 and a perfect model scores 1.
- Reference levels and targets are set in `edgefl/targets.py`.

## Project layout

```
train.py          federated training; saves weights and prediction CSVs
run.py            training run, reports and web server
edgefl/           PyTorch MLP, FedAvg, data generation, metrics, web UI
config/           experiment settings
samples/          sample inputs
tests/            unittest suite
```

## Tests

```bash
python -m unittest discover -s tests
```

## Acknowledgement

This work was supported by Institute of Information & communications Technology Planning & Evaluation (IITP) grant funded by the Korea government(MSIT) (No.RS-2022-00155911, Artificial Intelligence Convergence Innovation Human Resources Development (Kyung Hee University)),(No.2019-0-01287, Evolvable Deep Learning Model Generation Platform for Edge Computing)

## License

Apache-2.0
