import numpy as np
def arr(images):
    S = np.array([[s.get("score", 0.0) for s in im["slots"]] for im in images], float)
    C = np.array([[s["correct"] for s in im["slots"]] for im in images], bool)
    V = np.array([[s["assessable"] for s in im["slots"]] for im in images], bool)
    G = np.array([im["group"] for im in images])
    return S, C, V, G
def metrics(S, C, V, th):
    auto = (S >= th) & V
    wrong = auto & ~C
    n_auto, n_wrong, n_v = auto.sum(1), wrong.sum(1), V.sum(1)
    return {"threshold": float(th), "n_images": int(len(S)),
            "error_per_assessable_position": float((n_wrong / np.maximum(n_v, 1)).mean()),        # what CRC bounds
            "error_among_filled_pooled": float(n_wrong.sum() / max(n_auto.sum(), 1)),
            "error_among_filled_image_mean": float(np.where(n_auto > 0, n_wrong / np.maximum(n_auto, 1), 0).mean()),  # what LTT bounds
            "charts_with_any_filled_error": float((n_wrong > 0).mean()),                         # chart-level CRC bounds this
            "coverage": float((n_auto / np.maximum(n_v, 1)).mean()),
            "charts_with_no_fill": float((n_auto == 0).mean())}
