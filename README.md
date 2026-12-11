# PALM

**Phase-Aware Learning for Multitask Fermentation** uses early measurements from a fermentation batch to estimate product quality and forecast later process variables. This is the implementation accompanying *A Unified Time Series Framework via Phase-Aware Mapping for Industrial Fermentation* by **Shifan Chen and Xinggao Liu**, accepted for publication in *Expert Systems with Applications*.

![PALM framework showing the static and dynamic stages, orthogonal representations, static completion, and downstream prediction](framework.png)

## What the model learns

At the start of a batch, measurements change slowly and some readings can be missing. PALM splits each batch at a dataset-specific time and fits separate temporal bases for the early and later stages using training batches. A GP–UKF-guided update estimates missing early measurements. A trainable adapter refines those estimates, and a mechanism-guided graph network uses the completed early state to condition its predictions.

| Task | What is estimated |
| --- | --- |
| Static completion | Measurements hidden in the early stage. The training loss couples reconstruction with the selected downstream task. |
| Soft sensing | The quality trajectory over the dynamic stage, given the other measured variables in that stage. |
| Target forecasting | Future values of the quality variable from an observed historical window in the same batch. |
| All-variable forecasting | Future values of every measured variable from a historical window in the same batch. |

The three downstream tasks use separate model fits. The paper reports an RMSE of **0.7657** for PPAPC soft sensing (S1) and **0.0095** for three-step EP target forecasting (F2).

## Data and installation

Use Python 3.10 or later. From the repository root, install the dependencies and create the data directory.

```bash
python -m pip install -r requirements.txt
mkdir -p datasets
```

To check the installation immediately, run the self-contained example below. It generates 12 synthetic batches shaped like the EP input, trains each downstream task for one CPU epoch, and saves predictions and metrics under a new `results/demo-*/` directory. The demonstration uses generated signals and its scores have no scientific interpretation.

```bash
python demo.py
```

The industrial datasets used for the paper are available from the authors on request. For the paper experiments, place the supplied CSVs directly under `datasets/`, for example `datasets/EP.csv`. Preserve the original batch identifiers, sampling times and variable order. Use `Batch`, `Time(h)`, then `X1` through `X15` for EP or `X1` through `X11` for the penicillin datasets. The last variable is the quality target.

| Dataset | Last static observation (hours) |
| --- | ---: |
| EP | 68.0 |
| PPR | 5.8 |
| PPO | 6.4 |
| PPAPC | 6.0 |

## Run an experiment

The following commands prepare EP with reproducible 10% static-stage masking, train the soft sensor with setting S1, and run three-step target and all-variable forecasting with setting F2.

```bash
python prepare_data.py --datasets EP --missing-ratio 0.10 --seed 42
python train.py --dataset EP --mode ss
python train.py --dataset EP --mode forecast --task target_forecast --horizons 3
python train.py --dataset EP --mode forecast --task all_forecast --horizons 3
```

For PPAPC soft sensing, use `PPAPC` in the first two commands. For all reported forecast horizons, use `--horizons 3,6,12`. For a short CPU check, add `--ss-epochs 1` or `--forecast-epochs 1`. Training defaults to CPU. The mask seed (`--mask-seed`) and training seed (`--seed`) both default to 42 and can be set independently in `train.py`.

Batches are sorted by identifier and split approximately 70/20/10 into training, validation and test sets. Forecast windows stay inside a single batch. Under `results/`, each task writes its training history, test predictions, batch-level metrics and summary CSVs. Use a separate `--output-dir` for each training seed to retain earlier results.

## Implementation

| Files | Purpose |
| --- | --- |
| `prepare_data.py`, `batch_data.py`, `windows.py` | Build static masks, split batches and form within-batch windows. |
| `phase.py`, `prior.py`, `packing.py` | Fit the phase bases, complete static measurements and assemble model inputs. |
| `model.py`, `layers.py`, `graphs.py` | Define the predictive model, loss, graph layers and process-specific connectivity. |
| `settings.py`, `train.py` | Configure and run the paper's downstream tasks. |

## Citation

Shifan Chen and Xinggao Liu. “A Unified Time Series Framework via Phase-Aware Mapping for Industrial Fermentation.” *Expert Systems with Applications*. Accepted for publication in 2026. A DOI has not yet been assigned.

```bibtex
@article{chen_palm,
  author  = {Chen, Shifan and Liu, Xinggao},
  title   = {A Unified Time Series Framework via Phase-Aware Mapping for Industrial Fermentation},
  journal = {Expert Systems with Applications},
  note    = {Accepted for publication in 2026}
}
```
