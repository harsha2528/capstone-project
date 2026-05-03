from pathlib import Path
import numpy as np
from scipy.io import loadmat

def minmax01(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    mn, mx = float(x.min()), float(x.max())
    if mx - mn < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return (x - mn) / (mx - mn)

def per_second_from_dense(scores_dense: np.ndarray, fps: float) -> np.ndarray:
    """
    Convert dense per-frame scores (length ~ num_frames) to per-second scores.
    """
    scores_dense = scores_dense.squeeze()
    T = int(np.ceil(len(scores_dense) / fps))
    out = np.zeros((T,), dtype=np.float32)
    for sec in range(T):
        a = int(sec * fps)
        b = int(min((sec + 1) * fps, len(scores_dense)))
        if a >= b:
            break
        out[sec] = float(scores_dense[a:b].mean())
    return out

def binarize(scores_01: np.ndarray, thr: float = 0.5) -> np.ndarray:
    return (scores_01 >= thr).astype(np.int64)

def save_labels(
    out_labels: str,
    out_scores01: str,
    secs: np.ndarray,
    per_sec_scores: np.ndarray,
    thr: float = 0.5,
):
    per_sec_scores_01 = minmax01(per_sec_scores)
    labels = binarize(per_sec_scores_01, thr=thr)
    np.save(out_labels, labels)
    np.save(out_scores01, per_sec_scores_01)
    np.save(Path(out_labels).with_suffix(".secs.npy"), secs.astype(np.int32))
    print("Saved labels shape:", labels.shape, " positives:", int(labels.sum()))
    print("Saved:", out_labels)
    print("Saved:", out_scores01)
    print("Saved:", Path(out_labels).with_suffix(".secs.npy"))

if __name__ == "__main__":
    """
    IMPORTANT:
    This script is dataset-format dependent because TVSum/SumMe mat keys differ.
    For this step, we only verify the pipeline works once you tell me:
      - Which dataset file you have (.mat path)
      - The keys inside it (we'll print them next)
    """
    mat_path = "data/annotations/PUT_YOUR_MAT_FILE_HERE.mat"
    mat = loadmat(mat_path)
    print("MAT keys:", [k for k in mat.keys() if not k.startswith("__")])