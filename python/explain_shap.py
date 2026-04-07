"""Tree SHAP values for the RF camp model (shared by /explain and raster pixel explain)."""
from __future__ import annotations

import numpy as np


def compute_tree_shap(
    model,
    X: np.ndarray,
    feature_cols: list[str],
):
    """
    X shape (1, n_features). Returns (p_camp, list of {feature, shap} sorted by |shap|).
    """
    import shap

    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X)
    if hasattr(shap_vals, "values"):
        arr = np.array(shap_vals.values)
        if arr.ndim == 3:
            sv = arr[0, :, 1]
        else:
            sv = arr[0]
    elif isinstance(shap_vals, list) and len(shap_vals) == 2:
        sv = np.array(shap_vals[1][0])
    else:
        sv = np.array(shap_vals[0])

    sv = np.ravel(sv).astype(float)
    p_camp = float(model.predict_proba(X)[0][1])
    contributions = sorted(
        [{"feature": feature_cols[i], "shap": float(sv[i])} for i in range(len(feature_cols))],
        key=lambda x: abs(x["shap"]),
        reverse=True,
    )
    return p_camp, contributions
