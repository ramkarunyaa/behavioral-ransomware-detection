"""Reusable inference & explainable risk-scoring wrapper for trained MLRan models."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

import joblib
import numpy as np

import config


def _category(feature_name: str) -> str:
    return feature_name.split(":", 1)[0] if ":" in feature_name else "OTHER"


@lru_cache(maxsize=4)
def load_bundle(bundle_name: str = "binary_best_all") -> Dict:
    path: Path = config.MODELS_DIR / f"{bundle_name}.joblib"
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {path}. Run `python ml/train.py` first."
        )
    return joblib.load(path)


def risk_tier(probability: float) -> str:
    score = probability * 100.0
    if score >= config.RISK_HIGH_THRESHOLD:
        return "CRITICAL"
    if score >= config.RISK_MEDIUM_THRESHOLD:
        return "HIGH"
    if score >= config.RISK_LOW_THRESHOLD:
        return "MEDIUM"
    return "LOW"


def _top_contributing_indicators(
    model: object,
    x_vec: np.ndarray,
    feature_cols: Sequence[str],
    feature_map: Mapping[str, str],
    top_k: int = 10,
) -> List[Dict]:
    """Return active (value == 1) indicators ranked by model weight/importance."""
    active_idx = np.where(x_vec > 0.5)[0]
    if len(active_idx) == 0:
        return []

    if hasattr(model, "feature_importances_"):
        weights = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        weights = np.asarray(model.coef_, dtype=float).ravel()
    else:
        return []

    ranked = sorted(active_idx, key=lambda i: abs(weights[i]), reverse=True)[:top_k]
    indicators: List[Dict] = []
    for i in ranked:
        col = feature_cols[i]
        fname = feature_map.get(col, col)
        indicators.append(
            {
                "id": col,
                "name": fname,
                "category": _category(fname),
                "weight": float(weights[i]),
            }
        )
    return indicators


def score_feature_vector(
    values: Mapping[str, int] | Sequence[int],
    mode: str = "all",
) -> Dict:
    """Score a single sample using binary + multi-class type models.

    Parameters
    ----------
    values:
        Mapping `{feature_id: 0/1}` or sequence aligned to `feature_cols`.
    mode:
        `"all"` for 483-feature model or `"behavioral"` for 260-feature model.
    """
    bundle_name = "binary_best_all" if mode == "all" else "binary_best_behavioral"
    bin_bundle = load_bundle(bundle_name)
    feature_cols: List[str] = bin_bundle["feature_cols"]
    feature_map: Dict[str, str] = bin_bundle["feature_map"]
    model = bin_bundle["model"]

    if isinstance(values, Mapping):
        x_vec = np.array([float(values.get(c, 0)) for c in feature_cols], dtype=np.float32)
    else:
        x_vec = np.asarray(values, dtype=np.float32)
        if x_vec.shape[0] != len(feature_cols):
            raise ValueError(f"Expected {len(feature_cols)} features, got {x_vec.shape[0]}.")

    prob = float(model.predict_proba(x_vec.reshape(1, -1))[0, 1])
    pred = int(prob >= 0.5)
    result = {
        "mode": mode,
        "model_name": bin_bundle["model_name"],
        "prediction": "ransomware" if pred == 1 else "goodware",
        "prediction_code": pred,
        "probability": prob,
        "risk_score": round(prob * 100.0, 2),
        "risk_tier": risk_tier(prob),
        "active_feature_count": int(np.sum(x_vec > 0.5)),
        "top_indicators": _top_contributing_indicators(model, x_vec, feature_cols, feature_map),
    }

    # Include multi-class type prediction when full 483-feature input is available
    type_path = config.MODELS_DIR / "multiclass_type_rf.joblib"
    if mode == "all" and type_path.exists():
        type_bundle = load_bundle("multiclass_type_rf")
        type_model = type_bundle["model"]
        type_names = type_bundle["type_label_names"]
        type_probs = type_model.predict_proba(x_vec.reshape(1, -1))[0]
        type_idx = int(np.argmax(type_probs))
        result["type_prediction"] = type_names[type_idx]
        result["type_probabilities"] = {
            type_names[int(cls)]: round(float(p), 4)
            for cls, p in zip(type_model.classes_, type_probs)
        }
    return result
