from pathlib import Path
import numpy as np
import scipy.io as sio

# =========================================================
# PATHS
# =========================================================
ANN_DIR = Path("data/annotations/summe")
FEATURES_DIR = Path("data/features_clip/summe")
OUT_DIR = Path("data/labels/summe")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def minmax01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    mn = float(x.min())
    mx = float(x.max())
    if mx - mn < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - mn) / (mx - mn)).astype(np.float32)


def load_summe_mat(mat_path: Path):
    data = sio.loadmat(str(mat_path))

    gt_score = np.asarray(data["gt_score"], dtype=np.float32).reshape(-1)
    user_score = np.asarray(data["user_score"], dtype=np.float32)
    nframes = int(np.asarray(data["nFrames"]).reshape(-1)[0])
    fps = float(np.asarray(data["FPS"]).reshape(-1)[0])

    return {
        "gt_score": gt_score,
        "user_score": user_score,
        "nframes": nframes,
        "fps": fps,
        "raw": data,
    }


def align_scores_to_times(gt_score: np.ndarray, times: np.ndarray, fps: float) -> np.ndarray:
    """
    Map sampled times (2 fps sequence) to original frame-level gt_score.
    """
    frame_idx = np.round(times * fps).astype(np.int64)
    frame_idx = np.clip(frame_idx, 0, len(gt_score) - 1)
    aligned = gt_score[frame_idx]
    return aligned.astype(np.float32)


def main():
    feat_files = sorted(FEATURES_DIR.glob("*_features.npy"))
    print("Feature files found:", len(feat_files))

    for feat_path in feat_files:
        vid = feat_path.name.replace("_features.npy", "")

        times_path = FEATURES_DIR / f"{vid}_times.npy"
        mat_path = ANN_DIR / f"{vid}.mat"

        if not times_path.exists():
            print(f"[SKIP] Missing times: {times_path.name}")
            continue

        if not mat_path.exists():
            print(f"[SKIP] Missing annotation: {mat_path.name}")
            continue

        feats = np.load(feat_path)
        times = np.load(times_path).astype(np.float32).reshape(-1)
        info = load_summe_mat(mat_path)

        gt_score = info["gt_score"]
        user_score = info["user_score"]
        fps = info["fps"]
        nframes = info["nframes"]

        if len(gt_score) != nframes:
            print(f"[WARN] {vid}: len(gt_score)={len(gt_score)} but nFrames={nframes}")

        if len(times) != len(feats):
            print(f"[WARN] {vid}: len(times)={len(times)} != len(features)={len(feats)}")

        aligned_raw = align_scores_to_times(gt_score, times, fps)
        scores01 = minmax01(aligned_raw)

        # IMPORTANT:
        # continuous soft labels for BCEWithLogitsLoss
        labels = scores01.astype(np.float32)

        # main training targets
        np.save(OUT_DIR / f"{vid}_labels.npy", labels)
        np.save(OUT_DIR / f"{vid}_scores01.npy", scores01)
        np.save(OUT_DIR / f"{vid}_mean_scores_raw.npy", aligned_raw)

        # extra metadata for later evaluation/debugging
        np.save(OUT_DIR / f"{vid}_gt_score_full.npy", gt_score.astype(np.float32))
        np.save(OUT_DIR / f"{vid}_user_score_full.npy", user_score.astype(np.float32))
        np.save(OUT_DIR / f"{vid}_fps.npy", np.array([fps], dtype=np.float32))
        np.save(OUT_DIR / f"{vid}_nframes.npy", np.array([nframes], dtype=np.int64))

        print(
            f"{vid}: features={feats.shape}, times={times.shape}, "
            f"aligned={aligned_raw.shape}, label_range=({labels.min():.4f}, {labels.max():.4f})"
        )

    print("Done.")


if __name__ == "__main__":
    main()