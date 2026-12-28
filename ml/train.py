"""Full MLRan ML training, ablation, drift evaluation, and artifact generation pipeline."""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neural_network import MLPClassifier

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from ml import plots


def feature_category(feature_name: str) -> str:
    return feature_name.split(":", 1)[0] if ":" in feature_name else "OTHER"


def load_mlran() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, str], List[str]]:
    train_df = pd.read_csv(config.TRAIN_CSV)
    test_df = pd.read_csv(config.TEST_CSV)
    meta_df = pd.read_csv(config.METADATA_CSV)
    with open(config.FEATURE_MAP_JSON, "r", encoding="utf-8") as fh:
        feature_map = json.load(fh)
    feature_cols = [c for c in train_df.columns if c not in config.ID_AND_LABEL_COLS]
    return train_df, test_df, meta_df, feature_map, feature_cols


def build_models(seed: int = config.RANDOM_STATE) -> Dict[str, object]:
    return {
        "LogisticRegression": LogisticRegression(max_iter=2000, C=1.0, random_state=seed),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, random_state=seed, n_jobs=-1, min_samples_leaf=1
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=300, random_state=seed, n_jobs=-1, min_samples_leaf=1
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.08, max_depth=4, random_state=seed
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.08, max_depth=6, random_state=seed
        ),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            max_iter=40,
            early_stopping=True,
            random_state=seed,
        ),
    }


def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) else 0.0
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": fpr,
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def evaluate_suite(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    dedup_mask: np.ndarray,
    suite_label: str,
) -> Tuple[List[Dict], Dict[str, object], Dict[str, np.ndarray], Dict[str, Dict]]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
    results: List[Dict] = []
    fitted_models: Dict[str, object] = {}
    test_probs: Dict[str, np.ndarray] = {}
    curves: Dict[str, Dict] = {}

    for name, model in build_models().items():
        t0 = time.perf_counter()
        cv_scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=["f1", "roc_auc", "accuracy"],
            n_jobs=-1,
        )
        model.fit(X_train, y_train)
        train_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_prob = model.predict_proba(X_test)[:, 1]
        infer_ms_per_sample = ((time.perf_counter() - t1) / len(X_test)) * 1000.0
        y_pred = (y_prob >= 0.5).astype(int)

        metrics = compute_binary_metrics(y_test, y_pred, y_prob)
        dedup_metrics = compute_binary_metrics(
            y_test[dedup_mask], y_pred[dedup_mask], y_prob[dedup_mask]
        )

        fpr_arr, tpr_arr, _ = roc_curve(y_test, y_prob)
        prec_arr, rec_arr, _ = precision_recall_curve(y_test, y_prob)

        # Downsample curves slightly for compact JSON storage
        def _thin(arr: np.ndarray, max_pts: int = 160) -> List[float]:
            if len(arr) <= max_pts:
                return [round(float(v), 5) for v in arr]
            idx = np.linspace(0, len(arr) - 1, max_pts, dtype=int)
            return [round(float(arr[i]), 5) for i in idx]

        curves[name] = {
            "fpr": _thin(fpr_arr),
            "tpr": _thin(tpr_arr),
            "precision": _thin(prec_arr),
            "recall": _thin(rec_arr),
            "roc_auc": metrics["roc_auc"],
            "pr_auc": metrics["pr_auc"],
        }

        row = {
            "suite": suite_label,
            "model": name,
            "cv_f1_mean": float(np.mean(cv_scores["test_f1"])),
            "cv_f1_std": float(np.std(cv_scores["test_f1"])),
            "cv_auc_mean": float(np.mean(cv_scores["test_roc_auc"])),
            "cv_acc_mean": float(np.mean(cv_scores["test_accuracy"])),
            "test_accuracy": metrics["accuracy"],
            "test_precision": metrics["precision"],
            "test_recall": metrics["recall"],
            "test_f1": metrics["f1"],
            "test_fpr": metrics["fpr"],
            "test_roc_auc": metrics["roc_auc"],
            "test_pr_auc": metrics["pr_auc"],
            "tn": metrics["tn"],
            "fp": metrics["fp"],
            "fn": metrics["fn"],
            "tp": metrics["tp"],
            "dedup_test_f1": dedup_metrics["f1"],
            "dedup_test_auc": dedup_metrics["roc_auc"],
            "dedup_test_fpr": dedup_metrics["fpr"],
            "train_seconds": round(train_sec, 2),
            "infer_ms_per_sample": round(infer_ms_per_sample, 4),
        }
        results.append(row)
        fitted_models[name] = model
        test_probs[name] = y_prob

        print(
            f"  [{suite_label}] {name:<21s} "
            f"CV-F1={row['cv_f1_mean']:.4f}±{row['cv_f1_std']:.4f} | "
            f"Test F1={row['test_f1']:.4f} AUC={row['test_roc_auc']:.4f} "
            f"FPR={row['test_fpr']*100:.2f}% | Dedup-F1={row['dedup_test_f1']:.4f}"
        )

    results.sort(key=lambda r: (r["test_f1"], r["test_roc_auc"]), reverse=True)
    return results, fitted_models, test_probs, curves


def compute_feature_importances(
    model: object,
    feature_cols: List[str],
    feature_map: Dict[str, str],
) -> Tuple[List[Dict], Dict[str, float]]:
    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        importances = np.abs(np.asarray(model.coef_, dtype=float)).ravel()
    else:
        return [], {}

    total = importances.sum() or 1.0
    norm = importances / total

    cat_totals: Dict[str, float] = {}
    items: List[Dict] = []
    for col, raw_imp, share in zip(feature_cols, importances, norm):
        name = feature_map.get(col, col)
        cat = feature_category(name)
        cat_totals[cat] = cat_totals.get(cat, 0.0) + float(share)
        items.append(
            {
                "id": col,
                "name": name,
                "category": cat,
                "importance": float(raw_imp),
                "share": float(share),
            }
        )
    items.sort(key=lambda x: x["importance"], reverse=True)
    return items, cat_totals


def compute_operating_points(y_true: np.ndarray, y_prob: np.ndarray) -> List[Dict]:
    thresholds = [0.20, 0.30, 0.40, 0.50, 0.55, 0.65, 0.75, 0.85, 0.90, 0.95]
    rows: List[Dict] = []
    for th in thresholds:
        y_pred = (y_prob >= th).astype(int)
        m = compute_binary_metrics(y_true, y_pred, y_prob)
        condition = (
            "Analyst watch"
            if th < 0.50
            else "Balanced"
            if th < 0.55
            else "Suspend (SIGSTOP)"
            if th < 0.75
            else "Kill / Isolate"
        )
        rows.append(
            {
                "threshold": th,
                "tpr": m["recall"],
                "fpr": m["fpr"],
                "precision": m["precision"],
                "f1": m["f1"],
                "fp": m["fp"],
                "fn": m["fn"],
                "condition": condition,
            }
        )
    return rows


def run_multiclass_type_classifier(
    X_train: np.ndarray,
    y_type_train: np.ndarray,
    X_test: np.ndarray,
    y_type_test: np.ndarray,
) -> Tuple[object, Dict]:
    clf = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced_subsample",
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )
    clf.fit(X_train, y_type_train)
    y_pred = clf.predict(X_test)
    labels = sorted(config.TYPE_LABEL_NAMES.keys())
    class_names = [config.TYPE_LABEL_NAMES[i] for i in labels]
    cm = confusion_matrix(y_type_test, y_pred, labels=labels)
    report = classification_report(
        y_type_test, y_pred, labels=labels, target_names=class_names, output_dict=True, zero_division=0
    )
    return clf, {
        "model": "RandomForest (balanced_subsample)",
        "accuracy": float(accuracy_score(y_type_test, y_pred)),
        "macro_f1": float(f1_score(y_type_test, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_type_test, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
        "per_class": {
            name: {
                "precision": float(report[name]["precision"]),
                "recall": float(report[name]["recall"]),
                "f1": float(report[name]["f1-score"]),
                "support": int(report[name]["support"]),
            }
            for name in class_names
        },
    }


def run_temporal_drift_check(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    feature_cols: List[str],
    cutoff_year: int = config.TEMPORAL_SPLIT_CUTOFF_YEAR,
) -> Dict:
    full = pd.concat([train_df, test_df], ignore_index=True)
    merged = full.merge(
        meta_df[["sample_id", "first_submission_date_year"]], on="sample_id", how="left"
    )
    old_df = merged[merged["first_submission_date_year"] <= cutoff_year]
    new_df = merged[merged["first_submission_date_year"] > cutoff_year]

    X_old = old_df[feature_cols].to_numpy(dtype=np.float32)
    y_old = old_df["sample_type"].to_numpy(dtype=int)
    X_new = new_df[feature_cols].to_numpy(dtype=np.float32)
    y_new = new_df["sample_type"].to_numpy(dtype=int)

    clf = RandomForestClassifier(
        n_estimators=300, random_state=config.RANDOM_STATE, n_jobs=-1
    )
    clf.fit(X_old, y_old)
    y_prob = clf.predict_proba(X_new)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    m = compute_binary_metrics(y_new, y_pred, y_prob)

    return {
        "cutoff_year": cutoff_year,
        "train_period": f"<= {cutoff_year}",
        "test_period": f">= {cutoff_year + 1}",
        "train_count": int(len(old_df)),
        "train_ransomware": int(y_old.sum()),
        "train_goodware": int(len(y_old) - y_old.sum()),
        "test_count": int(len(new_df)),
        "test_ransomware": int(y_new.sum()),
        "test_goodware": int(len(new_df) - y_new.sum()),
        "model": "RandomForest",
        **m,
    }


def main() -> None:
    config.ensure_directories()
    print("Loading MLRan dataset...")
    train_df, test_df, meta_df, feature_map, feature_cols = load_mlran()
    behav_cols = [c for c in feature_cols if feature_category(feature_map[c]) != "STRING"]

    # Data audit
    train_tuples = set(map(tuple, train_df[feature_cols].values))
    dedup_mask = np.array(
        [tuple(row) not in train_tuples for row in test_df[feature_cols].values],
        dtype=bool,
    )
    overlap_count = int((~dedup_mask).sum())

    full_meta = meta_df["ransomware_type"].value_counts().to_dict()
    cat_counts = dict(Counter(feature_category(feature_map[c]) for c in feature_cols))
    behav_cat_counts = dict(Counter(feature_category(feature_map[c]) for c in behav_cols))

    audit = {
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "total_rows": int(len(train_df) + len(test_df)),
        "num_features_all": int(len(feature_cols)),
        "num_features_behavioral": int(len(behav_cols)),
        "num_features_string": int(len(feature_cols) - len(behav_cols)),
        "missing_values": int(train_df.isna().sum().sum() + test_df.isna().sum().sum()),
        "sample_id_overlap": int(len(set(train_df["sample_id"]) & set(test_df["sample_id"]))),
        "exact_feature_overlap_test_rows": overlap_count,
        "dedup_test_rows": int(dedup_mask.sum()),
        "type_counts": {k: int(v) for k, v in full_meta.items()},
        "category_counts": cat_counts,
        "behavioral_category_counts": behav_cat_counts,
        "num_ransomware_families": int(meta_df.loc[meta_df["sample_type"] == 1, "ransomware_family"].nunique()),
    }
    print(
        f"Audit: train={audit['train_rows']}, test={audit['test_rows']}, "
        f"all_feats={audit['num_features_all']}, behav_feats={audit['num_features_behavioral']}, "
        f"exact_row_overlap={overlap_count}"
    )

    X_tr_all = train_df[feature_cols].to_numpy(dtype=np.float32)
    X_te_all = test_df[feature_cols].to_numpy(dtype=np.float32)
    X_tr_behav = train_df[behav_cols].to_numpy(dtype=np.float32)
    X_te_behav = test_df[behav_cols].to_numpy(dtype=np.float32)
    y_train = train_df["sample_type"].to_numpy(dtype=int)
    y_test = test_df["sample_type"].to_numpy(dtype=int)

    print("\n--- Suite 1: Binary Classification (All 483 RFE Features) ---")
    res_all, models_all, probs_all, curves_all = evaluate_suite(
        X_tr_all, y_train, X_te_all, y_test, dedup_mask, "all_483"
    )

    print("\n--- Suite 2: Ablation (Behavioral-Only: 260 non-STRING Features) ---")
    behav_train_tuples = set(map(tuple, train_df[behav_cols].values))
    behav_dedup_mask = np.array(
        [tuple(row) not in behav_train_tuples for row in test_df[behav_cols].values],
        dtype=bool,
    )
    res_behav, models_behav, probs_behav, curves_behav = evaluate_suite(
        X_tr_behav, y_train, X_te_behav, y_test, behav_dedup_mask, "behavioral_260"
    )

    best_all_name = res_all[0]["model"]
    best_all_model = models_all[best_all_name]
    best_all_prob = probs_all[best_all_name]
    best_behav_name = res_behav[0]["model"]
    best_behav_model = models_behav[best_behav_name]

    # Feature importance (prefer tree model if best doesn't expose feature_importances_)
    fi_model_name = best_all_name
    fi_model = best_all_model
    if not hasattr(fi_model, "feature_importances_") and not hasattr(fi_model, "coef_"):
        fi_model_name = "RandomForest"
        fi_model = models_all["RandomForest"]
    top_feats_all, cat_shares_all = compute_feature_importances(fi_model, feature_cols, feature_map)

    fi_behav_name = best_behav_name
    fi_behav_model = best_behav_model
    if not hasattr(fi_behav_model, "feature_importances_") and not hasattr(fi_behav_model, "coef_"):
        fi_behav_name = "RandomForest"
        fi_behav_model = models_behav["RandomForest"]
    top_feats_behav, cat_shares_behav = compute_feature_importances(fi_behav_model, behav_cols, feature_map)

    # Operating points
    operating_points = compute_operating_points(y_test, best_all_prob)

    # Multi-class ransomware type classifier
    print("\n--- Suite 3: Multi-Class Ransomware Type Classifier ---")
    y_type_tr = train_df["type_label"].to_numpy(dtype=int)
    y_type_te = test_df["type_label"].to_numpy(dtype=int)
    type_clf, type_summary = run_multiclass_type_classifier(X_tr_all, y_type_tr, X_te_all, y_type_te)
    print(
        f"  Type Classifier: accuracy={type_summary['accuracy']:.4f}, "
        f"macro_f1={type_summary['macro_f1']:.4f}, weighted_f1={type_summary['weighted_f1']:.4f}"
    )

    # Temporal concept-drift evaluation
    print("\n--- Suite 4: Temporal Concept-Drift Evaluation (<=2020 -> >=2021) ---")
    drift_all = run_temporal_drift_check(train_df, test_df, meta_df, feature_cols)
    drift_behav = run_temporal_drift_check(train_df, test_df, meta_df, behav_cols)
    print(
        f"  All 483 features drift:  F1={drift_all['f1']:.4f}, Recall={drift_all['recall']:.4f}, "
        f"FPR={drift_all['fpr']*100:.2f}%, AUC={drift_all['roc_auc']:.4f}"
    )
    print(
        f"  Behavioral 260 drift:    F1={drift_behav['f1']:.4f}, Recall={drift_behav['recall']:.4f}, "
        f"FPR={drift_behav['fpr']*100:.2f}%, AUC={drift_behav['roc_auc']:.4f}"
    )

    # Save trained artifacts
    joblib.dump(
        {
            "model_name": best_all_name,
            "model": best_all_model,
            "feature_cols": feature_cols,
            "feature_map": feature_map,
        },
        config.MODELS_DIR / "binary_best_all.joblib",
    )
    joblib.dump(
        {
            "model_name": best_behav_name,
            "model": best_behav_model,
            "feature_cols": behav_cols,
            "feature_map": feature_map,
        },
        config.MODELS_DIR / "binary_best_behavioral.joblib",
    )
    joblib.dump(
        {
            "model_name": type_summary["model"],
            "model": type_clf,
            "feature_cols": feature_cols,
            "feature_map": feature_map,
            "type_label_names": config.TYPE_LABEL_NAMES,
        },
        config.MODELS_DIR / "multiclass_type_rf.joblib",
    )

    # Save CSV summary & JSON report
    comparison_df = pd.DataFrame(res_all + res_behav)
    comparison_df.to_csv(config.REPORTS_DIR / "model_comparison.csv", index=False)

    summary = {
        "audit": audit,
        "best_binary_all": res_all[0],
        "best_binary_behavioral": res_behav[0],
        "results_all": res_all,
        "results_behavioral": res_behav,
        "curves_all": curves_all,
        "operating_points": operating_points,
        "importance_model_all": fi_model_name,
        "top_features_all": top_feats_all[:35],
        "category_shares_all": cat_shares_all,
        "importance_model_behavioral": fi_behav_name,
        "top_features_behavioral": top_feats_behav[:35],
        "category_shares_behavioral": cat_shares_behav,
        "multiclass_type": type_summary,
        "temporal_drift": {
            "all_483": drift_all,
            "behavioral_260": drift_behav,
        },
    }
    with open(config.REPORTS_DIR / "ml_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    # Save plots
    print("\nGenerating plots...")
    plots.plot_dataset_overview(
        audit["type_counts"],
        audit["category_counts"],
        config.PLOTS_DIR / "dataset_overview.png",
    )
    plots.plot_model_comparison(res_all, config.PLOTS_DIR / "model_comparison.png")
    plots.plot_ablation_comparison(res_all, res_behav, config.PLOTS_DIR / "ablation_comparison.png")
    plots.plot_roc_pr_curves(curves_all, config.PLOTS_DIR / "roc_pr_curves.png")
    best_cm = np.array(
        [[res_all[0]["tn"], res_all[0]["fp"]], [res_all[0]["fn"], res_all[0]["tp"]]]
    )
    plots.plot_confusion_matrix(
        best_cm,
        ["Goodware", "Ransomware"],
        f"Binary Confusion Matrix — {best_all_name} (Test Set)",
        config.PLOTS_DIR / "confusion_matrix_binary.png",
    )
    plots.plot_confusion_matrix(
        np.array(type_summary["confusion_matrix"]),
        type_summary["class_names"],
        "Multi-Class Ransomware Type Confusion Matrix (Test Set)",
        config.PLOTS_DIR / "confusion_matrix_type.png",
        cmap="Purples",
    )
    plots.plot_feature_importance(
        top_feats_all,
        cat_shares_all,
        f"Top 20 Behavioral & String Features ({fi_model_name})",
        config.PLOTS_DIR / "feature_importance_all.png",
    )
    plots.plot_feature_importance(
        top_feats_behav,
        cat_shares_behav,
        f"Top 20 Behavioral-Only Features ({fi_behav_name}, no STRING)",
        config.PLOTS_DIR / "feature_importance_behavioral.png",
    )
    plots.plot_operating_points(operating_points, config.PLOTS_DIR / "operating_points.png")

    print(f"\nDone! Artifacts saved to:\n  - {config.MODELS_DIR}\n  - {config.REPORTS_DIR}")


if __name__ == "__main__":
    main()
