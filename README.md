# PALM

[![DOI: 10.1016/j.eswa.2026.135469](https://img.shields.io/badge/DOI-10.1016%2Fj.eswa.2026.135469-blue)](https://doi.org/10.1016/j.eswa.2026.135469)

**Phase-Aware Learning for Multitask Fermentation** uses early measurements from a fermentation batch to estimate product quality and forecast later process variables. This repository accompanies the paper [*A Unified Time Series Framework via Phase-Aware Mapping for Industrial Fermentation*](https://doi.org/10.1016/j.eswa.2026.135469) by **Shifan Chen and Xinggao Liu** in *Expert Systems with Applications*.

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
```

To check the installation immediately, run the self-contained example below. It generates 12 synthetic batches shaped like the EP input, trains each downstream task for one CPU epoch, and saves predictions and metrics under a new `results/demo-*/` directory.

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


## Citation

Chen, S., & Liu, X. (2026). A Unified Time Series Framework via Phase-Aware Mapping for Industrial Fermentation. *Expert Systems with Applications*, Article 135469. https://doi.org/10.1016/j.eswa.2026.135469

```bibtex
@article{chen_palm,
  author  = {Chen, Shifan and Liu, Xinggao},
  title   = {A Unified Time Series Framework via Phase-Aware Mapping for Industrial Fermentation},
  journal = {Expert Systems with Applications},
  year    = {2026},
  pages   = {135469},
  doi     = {10.1016/j.eswa.2026.135469}
}
```
