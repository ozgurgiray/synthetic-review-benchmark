from __future__ import annotations

from typing import Any, Dict, Iterable

import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def map_prediction(prediction: str) -> str:
    if prediction == "yes":
        return "ai"
    if prediction == "no":
        return "human"
    return "uncertain"


def compute_strategy_metrics(results_df: pd.DataFrame, strategies: Iterable[str]) -> Dict[str, Any]:
    y_true = results_df["origin"]
    strategy_metrics: Dict[str, Any] = {}

    for strategy in strategies:
        pred_col = f"{strategy}_prediction"
        y_pred = results_df[pred_col].map(map_prediction)
        valid_mask = y_pred.isin(["ai", "human"])
        valid_y_true = y_true[valid_mask]
        valid_y_pred = y_pred[valid_mask]
        uncertain_count = int((~valid_mask).sum())
        total = int(len(results_df))

        if len(valid_y_pred) == 0:
            continue

        labels = ["human", "ai"]
        cm = confusion_matrix(valid_y_true, valid_y_pred, labels=labels)
        tn, fp, fn, tp = cm.ravel()

        accuracy_valid = (tp + tn) / (tp + tn + fp + fn)
        accuracy_strict = (tp + tn) / total
        precision, recall, f1, _ = precision_recall_fscore_support(
            valid_y_true,
            valid_y_pred,
            average="binary",
            pos_label="ai",
            zero_division=0,
        )
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

        strategy_metrics[strategy] = {
            "cm": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "accuracy_valid": float(accuracy_valid),
            "accuracy_strict": float(accuracy_strict),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "specificity": float(specificity),
            "uncertain": uncertain_count,
            "total": total,
        }

    return strategy_metrics


def build_metrics_export(
    results_df: pd.DataFrame,
    *,
    detector_model: str,
    detector_id: str,
    strategies: Iterable[str],
) -> Dict[str, Any]:
    strategies = tuple(strategies)
    metrics_export: Dict[str, Any] = {
        "detector_model": detector_model,
        "detector_id": detector_id,
        "dataset_size": {
            "total": int(len(results_df)),
            "human": int((results_df["origin"] == "human").sum()),
            "ai": int((results_df["origin"] == "ai").sum()),
        },
        "overall": compute_strategy_metrics(results_df, strategies),
        "per_scenario": {},
        "per_generator": {},
    }

    ai_mask = results_df["origin"] == "ai"
    for strategy in strategies:
        pred_col = f"{strategy}_prediction"
        metrics_export["per_scenario"][strategy] = {}
        for scenario in ["scenario_1", "scenario_2", "scenario_3"]:
            scen_mask = ai_mask & (results_df["scenario"] == scenario)
            scen_pred = results_df.loc[scen_mask, pred_col].map(map_prediction)
            valid = scen_pred.isin(["ai", "human"])
            detected = int(((scen_pred == "ai") & valid).sum())
            missed = int(((scen_pred == "human") & valid).sum())
            uncertain = int((~valid).sum())
            total = int(len(scen_pred))
            metrics_export["per_scenario"][strategy][scenario] = {
                "detected": detected,
                "missed": missed,
                "uncertain": uncertain,
                "total": total,
                "detection_rate": round(detected / total, 4) if total > 0 else 0,
            }

    for strategy in strategies:
        pred_col = f"{strategy}_prediction"
        metrics_export["per_generator"][strategy] = {}
        for model in sorted(results_df[ai_mask]["source_model"].unique()):
            model_mask = ai_mask & (results_df["source_model"] == model)
            model_pred = results_df.loc[model_mask, pred_col].map(map_prediction)
            valid = model_pred.isin(["ai", "human"])
            detected = int(((model_pred == "ai") & valid).sum())
            missed = int(((model_pred == "human") & valid).sum())
            uncertain = int((~valid).sum())
            total = int(len(model_pred))
            metrics_export["per_generator"][strategy][model] = {
                "detected": detected,
                "missed": missed,
                "uncertain": uncertain,
                "total": total,
                "detection_rate": round(detected / total, 4) if total > 0 else 0,
            }

    return metrics_export

