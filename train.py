"""Training and evaluation for batch soft sensing and multi-horizon forecasts."""
from __future__ import annotations
import argparse
from dataclasses import asdict, replace
from pathlib import Path
from typing import Iterable
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from settings import DEFAULT_DATASETS, ROOT, RunConfig
from prior import ratio_tag
from phase import set_seed
from batch_data import (
    BATCH_COL,
    collect_arrays,
    common_lengths,
    complete_static_with_train_prior,
    fit_dynamic_basis,
    load_dataset,
    split_batch_ids,
)
from windows import (
    FORECAST_WINDOWS,
    ForecastTask,
    collect_forecast_arrays,
    horizon_list,
    make_windows,
    task_list,
)
from packing import pack_forecast_arrays, pack_ss_arrays, prepare_model_ortho
from model import (
    ModelConfig,
    PALMLoss,
    LossWeights,
    build_model,
)
from graphs import get_task_graph


def build_config() -> RunConfig:
    return RunConfig()


def dataset_list(dataset: str) -> Iterable[str]:
    if dataset.upper() == "ALL":
        return DEFAULT_DATASETS
    return [dataset.upper()]


def make_loader(
    static_missing: np.ndarray,
    static_true: np.ndarray,
    static_mask: np.ndarray,
    static_gpukf: np.ndarray,
    dynamic_raw: np.ndarray,
    y_norm: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    dataset = TensorDataset(
        torch.tensor(static_missing, dtype=torch.float32),
        torch.tensor(static_true, dtype=torch.float32),
        torch.tensor(static_mask.astype(bool), dtype=torch.bool),
        torch.tensor(static_gpukf, dtype=torch.float32),
        torch.tensor(dynamic_raw, dtype=torch.float32),
        torch.tensor(y_norm, dtype=torch.float32),
    )
    return DataLoader(dataset, batch_size=min(batch_size, len(dataset)), shuffle=shuffle)


def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    y_mean: np.ndarray,
    y_std: np.ndarray,
    device: torch.device,
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    model.eval()
    preds = []
    trues = []
    with torch.no_grad():
        for static_missing, _, static_mask, static_gpukf, dynamic_raw, y_norm in loader:
            out = model(
                static_missing.to(device),
                static_gpukf.to(device),
                static_mask.to(device),
                dynamic_raw.to(device),
            )
            pred = out["prediction"].cpu().numpy() * y_std + y_mean
            true = y_norm.cpu().numpy() * y_std + y_mean
            preds.append(pred)
            trues.append(true)
    pred_all = np.concatenate(preds, axis=0)
    true_all = np.concatenate(trues, axis=0)
    err = pred_all - true_all
    mse = float(np.mean(err * err))
    return mse, float(np.sqrt(mse)), float(np.mean(np.abs(err))), pred_all, true_all


def train_model(
    dataset: str,
    task: str,
    fold_name: str,
    data_cols: list[str],
    target_col: str,
    ortho,
    graph_prior_np: np.ndarray,
    train_pack: dict[str, np.ndarray],
    val_pack: dict[str, np.ndarray],
    test_pack: dict[str, np.ndarray],
    y_mean: np.ndarray,
    y_std: np.ndarray,
    horizon: int,
    config: RunConfig,
    out_dim: int | None = None,
    target_index: int | None = None,
) -> tuple[dict[str, object], pd.DataFrame, np.ndarray, np.ndarray]:
    device = torch.device(config.device)
    if out_dim is None:
        out_dim = 1 if task == "target_forecast" else len(data_cols)
    if target_index is None and task == "target_forecast":
        target_index = data_cols.index(target_col)

    train_loader = make_loader(
        train_pack["static_missing"],
        train_pack["static_true"],
        train_pack["static_mask"],
        train_pack["static_gpukf"],
        train_pack["dynamic_raw"],
        train_pack["y_norm"],
        config.batch_size,
        shuffle=True,
    )
    val_loader = make_loader(
        val_pack["static_missing"],
        val_pack["static_true"],
        val_pack["static_mask"],
        val_pack["static_gpukf"],
        val_pack["dynamic_raw"],
        val_pack["y_norm"],
        config.batch_size,
        shuffle=False,
    )
    test_loader = make_loader(
        test_pack["static_missing"],
        test_pack["static_true"],
        test_pack["static_mask"],
        test_pack["static_gpukf"],
        test_pack["dynamic_raw"],
        test_pack["y_norm"],
        config.batch_size,
        shuffle=False,
    )

    model_config = ModelConfig(
        static_steps=int(train_pack["static_true"].shape[1]),
        dynamic_steps=int(train_pack["dynamic_raw"].shape[1]),
        static_components=int(ortho.q_static.shape[0]),
        dynamic_components=int(ortho.q_dynamic.shape[0]),
        n_nodes=len(data_cols),
        pred_len=horizon,
        out_dim=out_dim,
        target_index=target_index,
        hidden_dim=config.hidden_dim,
        graph_emb_dim=config.graph_emb_dim,
        random_feature_dim=config.random_feature_dim,
        graph_hops=config.graph_hops,
        dropout=config.dropout,
        orthogonal_init_weight=config.orthogonal_init_weight,
    )
    model = build_model(model_config, ortho, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    loss_fn = PALMLoss(
        LossWeights(
            pred=config.pred_weight,
            raw=config.raw_weight,
            comp=config.comp_weight,
            graph=config.graph_weight,
            z_recon=config.z_recon_weight,
        )
    )
    graph_prior = torch.tensor(graph_prior_np, dtype=torch.float32, device=device)

    if task == "soft_sensing":
        max_epochs = config.ss_epochs
        patience = config.ss_patience
    else:
        max_epochs = config.forecast_epochs
        patience = config.forecast_patience
    best_state = None
    best_val = float("inf")
    best_epoch = 0
    wait = 0
    history_rows = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_losses = []
        components = {"L_pred": [], "L_raw": [], "L_comp": [], "L_graph": [], "L_z": []}
        for static_missing, static_true, static_mask, static_gpukf, dynamic_raw, y_norm in train_loader:
            static_missing = static_missing.to(device)
            static_true = static_true.to(device)
            static_mask = static_mask.to(device)
            static_gpukf = static_gpukf.to(device)
            dynamic_raw = dynamic_raw.to(device)
            y_norm = y_norm.to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(static_missing, static_gpukf, static_mask, dynamic_raw)
            losses = loss_fn(out, static_true, static_mask, y_norm, graph_prior)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            train_losses.append(float(losses["loss"].detach().cpu()))
            for key in components:
                components[key].append(float(losses[key].detach().cpu()))

        val_mse, val_rmse, val_mae, _, _ = evaluate_model(model, val_loader, y_mean, y_std, device)
        history_row = {
            "dataset": dataset,
            "task": task,
            "fold": fold_name,
            "model": config.model_name,
            "setting": config.setting_name,
            "horizon": horizon,
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_MSE": val_mse,
            "val_RMSE": val_rmse,
            "val_MAE": val_mae,
        }
        for key, values in components.items():
            history_row[key] = float(np.mean(values))
        history_rows.append(history_row)

        if val_mse < best_val:
            best_val = val_mse
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    train_mse, train_rmse, train_mae, _, _ = evaluate_model(model, train_loader, y_mean, y_std, device)
    val_mse, val_rmse, val_mae, _, _ = evaluate_model(model, val_loader, y_mean, y_std, device)
    test_mse, test_rmse, test_mae, test_pred, test_true = evaluate_model(model, test_loader, y_mean, y_std, device)
    result = {
        "dataset": dataset,
        "task": task,
        "fold": fold_name,
        "model": config.model_name,
        "setting": config.setting_name,
        "target_col": target_col if task in ("target_forecast", "soft_sensing") else "ALL",
        "input_features": len(data_cols),
        "output_dim": out_dim,
        "horizon": horizon,
        "static_steps": int(train_pack["static_true"].shape[1]),
        "dynamic_steps": int(train_pack["dynamic_raw"].shape[1]),
        "static_ortho_components": int(ortho.q_static.shape[0]),
        "dynamic_ortho_components": int(ortho.q_dynamic.shape[0]),
        "graph_edges": int(np.asarray(graph_prior_np).sum()),
        "orthogonal_init_weight": config.orthogonal_init_weight,
        "pred_weight": config.pred_weight,
        "raw_weight": config.raw_weight,
        "comp_weight": config.comp_weight,
        "graph_weight": config.graph_weight,
        "z_recon_weight": config.z_recon_weight,
        "best_epoch": int(best_epoch),
        "train_MSE": train_mse,
        "train_RMSE": train_rmse,
        "train_MAE": train_mae,
        "val_MSE": val_mse,
        "val_RMSE": val_rmse,
        "val_MAE": val_mae,
        "test_MSE": test_mse,
        "test_RMSE": test_rmse,
        "test_MAE": test_mae,
    }
    return result, pd.DataFrame(history_rows), test_pred, test_true


def run_one_fold(
    dataset: str,
    task: ForecastTask,
    horizon: int,
    fold: dict[str, object],
    complete_df: pd.DataFrame,
    missing_df: pd.DataFrame,
    mask_df: pd.DataFrame,
    phase_df: pd.DataFrame,
    data_cols: list[str],
    config: RunConfig,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    all_fold_ids = list(fold["train"]) + list(fold["val"]) + list(fold["test"])
    static_len, dynamic_len = common_lengths(complete_df, phase_df, all_fold_ids)
    train_arrays = collect_forecast_arrays(
        complete_df, missing_df, mask_df, phase_df, list(fold["train"]), data_cols, static_len, dynamic_len
    )
    val_arrays = None
    if fold["val"]:
        val_arrays = collect_forecast_arrays(
            complete_df, missing_df, mask_df, phase_df, list(fold["val"]), data_cols, static_len, dynamic_len
        )
    test_arrays = collect_forecast_arrays(
        complete_df, missing_df, mask_df, phase_df, list(fold["test"]), data_cols, static_len, dynamic_len
    )

    ortho, completed, comp_metrics = complete_static_with_train_prior(train_arrays, val_arrays, test_arrays, config)
    target_col = data_cols[-1]
    target_idx = data_cols.index(target_col)
    window_cfg = FORECAST_WINDOWS[dataset]
    lookback = int(window_cfg["lookback"])
    stride = int(window_cfg["stride"])

    train_x, train_y, train_offsets, _ = make_windows(
        train_arrays["dynamic_full"], list(fold["train"]), lookback, horizon, stride, task, target_idx
    )
    test_x, test_y, test_offsets, test_meta = make_windows(
        test_arrays["dynamic_full"], list(fold["test"]), lookback, horizon, stride, task, target_idx
    )
    if val_arrays is not None and fold["val"]:
        val_x, val_y, val_offsets, _ = make_windows(
            val_arrays["dynamic_full"], list(fold["val"]), lookback, horizon, stride, task, target_idx
        )
    else:
        val_x, val_y, val_offsets = train_x, train_y, train_offsets

    dynamic_basis_mode, dynamic_components = fit_dynamic_basis(ortho, train_x, config)
    y_mean = np.mean(train_y, axis=(0, 1), keepdims=True)
    y_std = np.std(train_y, axis=(0, 1), keepdims=True) + 1e-8
    train_pack = pack_forecast_arrays(
        train_arrays,
        completed["train_static"],
        train_x,
        train_offsets,
        (train_y - y_mean) / y_std,
        config.max_model_static_steps,
    )
    if val_arrays is not None and fold["val"]:
        val_pack = pack_forecast_arrays(
            val_arrays,
            completed["val_static"],
            val_x,
            val_offsets,
            (val_y - y_mean) / y_std,
            config.max_model_static_steps,
        )
    else:
        val_pack = train_pack
    test_pack = pack_forecast_arrays(
        test_arrays,
        completed["test_static"],
        test_x,
        test_offsets,
        (test_y - y_mean) / y_std,
        config.max_model_static_steps,
    )
    model_ortho, model_static_basis_mode, model_static_components = prepare_model_ortho(
        ortho, train_pack["static_true"], config
    )
    graph = get_task_graph(
        dataset,
        task="forecast",
        model_columns=data_cols,
        add_self_loops=False,
        symmetrize=False,
    )
    result, history, test_pred, test_true = train_model(
        dataset=dataset,
        task=task,
        fold_name=str(fold["fold"]),
        data_cols=data_cols,
        target_col=target_col,
        ortho=model_ortho,
        graph_prior_np=graph.adjacency,
        train_pack=train_pack,
        val_pack=val_pack,
        test_pack=test_pack,
        y_mean=y_mean,
        y_std=y_std,
        horizon=horizon,
        config=config,
    )
    result.update(
        {
            "lookback": lookback,
            "stride": stride,
            "train_windows": len(train_x),
            "val_windows": len(val_x),
            "test_windows": len(test_x),
            "train_batches": len(fold["train"]),
            "val_batches": len(fold["val"]),
            "test_batches": len(fold["test"]),
            "dynamic_basis_mode": dynamic_basis_mode,
            "dynamic_basis_components": int(dynamic_components),
            "model_static_basis_mode": model_static_basis_mode,
            "model_static_basis_components": int(model_static_components),
            "model_static_steps": int(train_pack["static_true"].shape[1]),
            **comp_metrics,
        }
    )

    batch_metric_rows = []
    prediction_rows = []
    variable_names = [target_col] if task in ("target_forecast", "soft_sensing") else data_cols
    test_meta = test_meta.reset_index(drop=True)
    for batch_id, row_indices in test_meta.groupby("batch").groups.items():
        idx = np.asarray(list(row_indices), dtype=int)
        err = test_pred[idx] - test_true[idx]
        mse = float(np.mean(err * err))
        batch_metric_rows.append(
            {
                "dataset": dataset,
                "task": task,
                "fold": fold["fold"],
                "batch": batch_id,
                "windows": int(len(idx)),
                "MSE": mse,
                "RMSE": float(np.sqrt(mse)),
                "MAE": float(np.mean(np.abs(err))),
            }
        )

    for sample_idx, meta in test_meta.iterrows():
        for h in range(horizon):
            future_step = int(meta["future_start"]) + h
            for var_idx, var_name in enumerate(variable_names):
                prediction_rows.append(
                    {
                        "dataset": dataset,
                        "task": task,
                        "fold": fold["fold"],
                        "batch": meta["batch"],
                        "window_start": int(meta["window_start"]),
                        "forecast_origin": int(meta["forecast_origin"]),
                        "future_step": future_step,
                        "horizon_step": h,
                        "variable": var_name,
                        "y_true": float(test_true[sample_idx, h, var_idx]),
                        "y_pred": float(test_pred[sample_idx, h, var_idx]),
                    }
                )
    return result, history, pd.DataFrame(prediction_rows), pd.DataFrame(batch_metric_rows)


def run_one_dataset_task(dataset: str, task: ForecastTask, horizon: int, config: RunConfig) -> dict[str, object]:
    set_seed(config.seed)
    out_dir = config.output_dir / "forecast"
    out_dir.mkdir(parents=True, exist_ok=True)
    complete_df, missing_df, mask_df, phase_df, data_cols = load_dataset(dataset, config)
    folds = split_batch_ids(list(phase_df[BATCH_COL]), dataset, config)

    result_rows = []
    histories = []
    predictions = []
    batch_metrics = []
    for fold in folds:
        result, history, pred, batch_metric = run_one_fold(
            dataset, task, horizon, fold, complete_df, missing_df, mask_df, phase_df, data_cols, config
        )
        result_rows.append(result)
        histories.append(history)
        predictions.append(pred)
        batch_metrics.append(batch_metric)
        print(
            f"{config.model_name} {dataset} {task} h={horizon} {fold['fold']}: test MSE={result['test_MSE']:.6f}, "
            f"RMSE={result['test_RMSE']:.6f}, MAE={result['test_MAE']:.6f}, best_epoch={result['best_epoch']}"
        )

    result_df = pd.DataFrame(result_rows)
    history_df = pd.concat(histories, ignore_index=True)
    pred_df = pd.concat(predictions, ignore_index=True)
    batch_metric_df = pd.concat(batch_metrics, ignore_index=True)

    prefix = f"{dataset}_{task}_h{horizon}"
    result_path = out_dir / f"{prefix}_results.csv"
    history_path = out_dir / f"{prefix}_history.csv"
    pred_path = out_dir / f"{prefix}_predictions.csv"
    batch_metric_path = out_dir / f"{prefix}_batch_metrics.csv"
    result_df.to_csv(result_path, index=False)
    history_df.to_csv(history_path, index=False)
    pred_df.to_csv(pred_path, index=False)
    batch_metric_df.to_csv(batch_metric_path, index=False)

    return {
        "dataset": dataset,
        "task": task,
        "horizon": horizon,
        "model": config.model_name,
        "setting": config.setting_name,
        "folds": int(len(result_df)),
        "target_col": data_cols[-1] if task == "target_forecast" else "ALL",
        "pred_weight": config.pred_weight,
        "raw_weight": config.raw_weight,
        "comp_weight": config.comp_weight,
        "graph_weight": config.graph_weight,
        "z_recon_weight": config.z_recon_weight,
        "orthogonal_init_weight": config.orthogonal_init_weight,
        "MSE": float(result_df["test_MSE"].mean()),
        "RMSE": float(result_df["test_RMSE"].mean()),
        "MAE": float(result_df["test_MAE"].mean()),
        "std_MSE": float(result_df["test_MSE"].std(ddof=0)),
        "std_RMSE": float(result_df["test_RMSE"].std(ddof=0)),
        "std_MAE": float(result_df["test_MAE"].std(ddof=0)),
        "results_csv": str(result_path),
        "history_csv": str(history_path),
        "predictions_csv": str(pred_path),
        "batch_metrics_csv": str(batch_metric_path),
    }


def run_ss_fold(
    dataset: str,
    fold: dict[str, object],
    complete_df: pd.DataFrame,
    missing_df: pd.DataFrame,
    mask_df: pd.DataFrame,
    phase_df: pd.DataFrame,
    data_cols: list[str],
    config: RunConfig,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    target_col = data_cols[-1]
    input_cols = data_cols[:-1]
    all_fold_ids = list(fold["train"]) + list(fold["val"]) + list(fold["test"])
    static_len, dynamic_len = common_lengths(complete_df, phase_df, all_fold_ids)

    train_arrays = collect_arrays(
        complete_df, missing_df, mask_df, phase_df, list(fold["train"]), input_cols, target_col, static_len, dynamic_len
    )
    val_arrays = None
    if fold["val"]:
        val_arrays = collect_arrays(
            complete_df, missing_df, mask_df, phase_df, list(fold["val"]), input_cols, target_col, static_len, dynamic_len
        )
    test_arrays = collect_arrays(
        complete_df, missing_df, mask_df, phase_df, list(fold["test"]), input_cols, target_col, static_len, dynamic_len
    )

    ortho, completed, comp_metrics = complete_static_with_train_prior(train_arrays, val_arrays, test_arrays, config)
    dynamic_basis_mode, dynamic_components = fit_dynamic_basis(ortho, train_arrays["dynamic_input"], config)

    y_mean = float(np.mean(train_arrays["dynamic_target"]))
    y_std = float(np.std(train_arrays["dynamic_target"]) + 1e-8)
    train_pack = pack_ss_arrays(train_arrays, completed["train_static"], y_mean, y_std, config.max_model_static_steps)
    if val_arrays is not None:
        val_pack = pack_ss_arrays(val_arrays, completed["val_static"], y_mean, y_std, config.max_model_static_steps)
    else:
        val_pack = train_pack
    test_pack = pack_ss_arrays(test_arrays, completed["test_static"], y_mean, y_std, config.max_model_static_steps)
    model_ortho, model_static_basis_mode, model_static_components = prepare_model_ortho(
        ortho, train_pack["static_true"], config
    )

    graph = get_task_graph(
        dataset,
        task="soft_sensing",
        model_columns=input_cols,
        target_col=target_col,
        add_self_loops=False,
        symmetrize=False,
    )
    result, history, test_pred, test_true = train_model(
        dataset=dataset,
        task="soft_sensing",
        fold_name=str(fold["fold"]),
        data_cols=input_cols,
        target_col=target_col,
        ortho=model_ortho,
        graph_prior_np=graph.adjacency,
        train_pack=train_pack,
        val_pack=val_pack,
        test_pack=test_pack,
        y_mean=y_mean,
        y_std=y_std,
        horizon=int(train_arrays["dynamic_target"].shape[1]),
        config=config,
        out_dim=1,
        target_index=None,
    )
    result.update(
        {
            "input_features": len(input_cols),
            "train_batches": len(fold["train"]),
            "val_batches": len(fold["val"]),
            "test_batches": len(fold["test"]),
            "static_steps_original": static_len,
            "dynamic_steps_original": dynamic_len,
            "dynamic_basis_mode": dynamic_basis_mode,
            "dynamic_basis_components": int(dynamic_components),
            "model_static_basis_mode": model_static_basis_mode,
            "model_static_basis_components": int(model_static_components),
            "model_static_steps": int(train_pack["static_true"].shape[1]),
            **comp_metrics,
        }
    )

    pred_rows = []
    batch_metric_rows = []
    test_batch_ids = list(fold["test"])
    for batch_offset in range(test_pred.shape[0]):
        batch_err = test_pred[batch_offset] - test_true[batch_offset]
        batch_mse = float(np.mean(batch_err * batch_err))
        batch_metric_rows.append(
            {
                "dataset": dataset,
                "task": "soft_sensing",
                "fold": fold["fold"],
                "batch": test_batch_ids[batch_offset],
                "MSE": batch_mse,
                "RMSE": float(np.sqrt(batch_mse)),
                "MAE": float(np.mean(np.abs(batch_err))),
            }
        )
        for step in range(test_pred.shape[1]):
            pred_rows.append(
                {
                    "dataset": dataset,
                    "task": "soft_sensing",
                    "fold": fold["fold"],
                    "batch": test_batch_ids[batch_offset],
                    "dynamic_step": step,
                    "variable": target_col,
                    "y_true": float(test_true[batch_offset, step, 0]),
                    "y_pred": float(test_pred[batch_offset, step, 0]),
                }
            )
    return result, history, pd.DataFrame(pred_rows), pd.DataFrame(batch_metric_rows)


def run_ss_dataset(dataset: str, config: RunConfig) -> dict[str, object]:
    set_seed(config.seed)
    out_dir = config.output_dir / "soft_sensing"
    out_dir.mkdir(parents=True, exist_ok=True)
    complete_df, missing_df, mask_df, phase_df, data_cols = load_dataset(dataset, config)
    folds = split_batch_ids(list(phase_df[BATCH_COL]), dataset, config)

    result_rows = []
    histories = []
    predictions = []
    batch_metrics = []
    for fold in folds:
        result, history, pred, batch_metric = run_ss_fold(
            dataset, fold, complete_df, missing_df, mask_df, phase_df, data_cols, config
        )
        result_rows.append(result)
        histories.append(history)
        predictions.append(pred)
        batch_metrics.append(batch_metric)
        print(
            f"{config.model_name} {dataset} soft_sensing {fold['fold']}: test MSE={result['test_MSE']:.6f}, "
            f"RMSE={result['test_RMSE']:.6f}, MAE={result['test_MAE']:.6f}, best_epoch={result['best_epoch']}"
        )

    result_df = pd.DataFrame(result_rows)
    history_df = pd.concat(histories, ignore_index=True)
    pred_df = pd.concat(predictions, ignore_index=True)
    batch_metric_df = pd.concat(batch_metrics, ignore_index=True)

    result_path = out_dir / f"{dataset}_ss_results.csv"
    history_path = out_dir / f"{dataset}_ss_history.csv"
    pred_path = out_dir / f"{dataset}_ss_predictions.csv"
    batch_metric_path = out_dir / f"{dataset}_ss_batch_metrics.csv"
    result_df.to_csv(result_path, index=False)
    history_df.to_csv(history_path, index=False)
    pred_df.to_csv(pred_path, index=False)
    batch_metric_df.to_csv(batch_metric_path, index=False)

    return {
        "dataset": dataset,
        "task": "soft_sensing",
        "model": config.model_name,
        "setting": config.setting_name,
        "folds": int(len(result_df)),
        "target_col": data_cols[-1],
        "pred_weight": config.pred_weight,
        "raw_weight": config.raw_weight,
        "comp_weight": config.comp_weight,
        "graph_weight": config.graph_weight,
        "z_recon_weight": config.z_recon_weight,
        "orthogonal_init_weight": config.orthogonal_init_weight,
        "MSE": float(result_df["test_MSE"].mean()),
        "RMSE": float(result_df["test_RMSE"].mean()),
        "MAE": float(result_df["test_MAE"].mean()),
        "std_MSE": float(result_df["test_MSE"].std(ddof=0)),
        "std_RMSE": float(result_df["test_RMSE"].std(ddof=0)),
        "std_MAE": float(result_df["test_MAE"].std(ddof=0)),
        "results_csv": str(result_path),
        "history_csv": str(history_path),
        "predictions_csv": str(pred_path),
        "batch_metrics_csv": str(batch_metric_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=str.upper, choices=[*DEFAULT_DATASETS, "ALL"], default=None, help="Dataset: EP, PPAPC, PPO, PPR, or ALL.")
    parser.add_argument("--mode", choices=["all", "ss", "forecast"], default=None)
    parser.add_argument("--task", choices=["target_forecast", "all_forecast", "both"], default=None)
    parser.add_argument("--horizons", default=None)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--setting-name", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--missing-ratio", type=float, default=None)
    parser.add_argument("--mask-seed", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--forecast-epochs", type=int, default=None)
    parser.add_argument("--ss-epochs", type=int, default=None)
    parser.add_argument("--forecast-patience", type=int, default=None)
    parser.add_argument("--ss-patience", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--pred-weight", type=float, default=None)
    parser.add_argument("--raw-weight", type=float, default=None)
    parser.add_argument("--comp-weight", type=float, default=None)
    parser.add_argument("--graph-weight", type=float, default=None)
    parser.add_argument("--z-recon-weight", type=float, default=None)
    parser.add_argument("--orthogonal-init-weight", type=float, default=None)
    parser.add_argument("--max-model-static-steps", type=int, default=None)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def apply_overrides(config: RunConfig, args: argparse.Namespace) -> RunConfig:
    updates = {}
    if args.output_dir is not None:
        output_dir = Path(args.output_dir)
        if not output_dir.is_absolute():
            output_dir = ROOT / output_dir
        updates["output_dir"] = output_dir.resolve()
    mapping = {
        "dataset": "dataset",
        "mode": "mode",
        "task": "task",
        "horizons": "horizons",
        "model_name": "model_name",
        "setting_name": "setting_name",
        "missing_ratio": "missing_ratio",
        "seed": "seed",
        "mask_seed": "mask_seed",
        "forecast_epochs": "forecast_epochs",
        "ss_epochs": "ss_epochs",
        "forecast_patience": "forecast_patience",
        "ss_patience": "ss_patience",
        "batch_size": "batch_size",
        "hidden_dim": "hidden_dim",
        "learning_rate": "learning_rate",
        "dropout": "dropout",
        "pred_weight": "pred_weight",
        "raw_weight": "raw_weight",
        "comp_weight": "comp_weight",
        "graph_weight": "graph_weight",
        "z_recon_weight": "z_recon_weight",
        "orthogonal_init_weight": "orthogonal_init_weight",
        "max_model_static_steps": "max_model_static_steps",
        "device": "device",
    }
    for arg_name, field_name in mapping.items():
        value = getattr(args, arg_name, None)
        if value is not None:
            updates[field_name] = value
    return replace(config, **updates)


def main() -> None:
    args = parse_args()
    base = build_config()
    ss_config = apply_overrides(replace(base, setting_name="S1", comp_weight=0.30, graph_weight=0.005, z_recon_weight=0.05, orthogonal_init_weight=0.35), args)
    config = apply_overrides(replace(base, setting_name="F2"), args)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    model_slug = config.model_name.lower().replace("-", "_")
    if config.mode in ("all", "ss"):
        print("Soft-sensing configuration:", asdict(ss_config))
    if config.mode in ("all", "forecast"):
        print("Forecast configuration:", asdict(config))
    print(f"Missing data tag: {ratio_tag(config.missing_ratio)}")

    ss_rows = []
    forecast_rows = []
    for dataset in dataset_list(config.dataset):
        if config.mode in ("all", "ss"):
            ss_rows.append(run_ss_dataset(dataset, ss_config))
        if config.mode in ("all", "forecast"):
            for task in task_list(config.task):
                for horizon in horizon_list(config.horizons):
                    forecast_rows.append(run_one_dataset_task(dataset, task, horizon, config))

    if ss_rows:
        ss_summary_path = config.output_dir / f"{model_slug}_ss_summary.csv"
        pd.DataFrame(ss_rows).to_csv(ss_summary_path, index=False)
        print(f"Wrote SS summary: {ss_summary_path}")
    if forecast_rows:
        forecast_summary_path = config.output_dir / f"{model_slug}_forecast_summary.csv"
        pd.DataFrame(forecast_rows).to_csv(forecast_summary_path, index=False)
        print(f"Wrote forecast summary: {forecast_summary_path}")


if __name__ == "__main__":
    main()
