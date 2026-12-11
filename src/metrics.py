import numpy as np


def compute_steering_metrics(preds: np.ndarray, targets: np.ndarray) -> dict:
    """Compute regression accuracy and temporal smoothness metrics for steering predictions."""
    preds = np.asarray(preds, dtype=np.float64).reshape(-1)
    targets = np.asarray(targets, dtype=np.float64).reshape(-1)

    diff = preds - targets
    mse = float(np.mean(diff ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(diff)))

    # Temporal smoothness on ordered frames: 1st diff (jitter) and 2nd diff (jerk)
    pred_jitter = float(np.mean(np.abs(np.diff(preds)))) if len(preds) > 1 else 0.0
    target_jitter = float(np.mean(np.abs(np.diff(targets)))) if len(targets) > 1 else 0.0
    pred_jerk = float(np.mean(np.abs(np.diff(preds, n=2)))) if len(preds) > 2 else 0.0

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "pred_jitter": pred_jitter,
        "target_jitter": target_jitter,
        "pred_jerk": pred_jerk,
    }

