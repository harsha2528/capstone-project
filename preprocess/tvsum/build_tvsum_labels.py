from pathlib import Path
import numpy as np
import pandas as pd

ANNO_TSV = Path("data/annotations/tvsum/ydata-tvsum50-anno.tsv")
FEATURES_DIR = Path("data/features_clip/tvsum")
OUT_DIR = Path("data/labels/tvsum")
OUT_DIR.mkdir(parents=True, exist_ok=True)

THR = 0.5  # keep this; requirement form explicitly says binary labels with threshold 0.5


def parse_score_list(s: str) -> np.ndarray:
    s = str(s).strip().replace(" ", "")
    vals = [float(x) for x in s.split(",") if x != ""]
    return np.array(vals, dtype=np.float32)


def minmax01(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    if x.size == 0:
        return x
    mn, mx = float(x.min()), float(x.max())
    if mx - mn < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return (x - mn) / (mx - mn)


def resample_scores_to_feature_times(scores: np.ndarray, feat_times: np.ndarray) -> np.ndarray:
    """
    Resample annotation scores onto the exact feature timestamps.

    Assumption:
    - TVSum annotation sequence is uniformly sampled over time.
    - Existing pipeline / old requirement effectively treats annotations as 1 value per second-like timeline.
    """
    scores = np.asarray(scores, dtype=np.float32).squeeze()
    feat_times = np.asarray(feat_times, dtype=np.float32).squeeze()

    L = len(scores)
    T = len(feat_times)

    if T == 0:
        return np.zeros((0,), dtype=np.float32)

    if L == 0:
        return np.zeros((T,), dtype=np.float32)

    if L == 1:
        return np.full((T,), float(scores[0]), dtype=np.float32)

    # Old annotation timeline: 0, 1, 2, ..., L-1
    anno_times = np.arange(L, dtype=np.float32)

    # Clamp feature times so interpolation doesn't extrapolate weirdly at the tail
    feat_times_clamped = np.clip(feat_times, anno_times[0], anno_times[-1])

    resampled = np.interp(feat_times_clamped, anno_times, scores).astype(np.float32)
    return resampled


def main():
    df = pd.read_csv(ANNO_TSV, sep="\t", header=None, dtype=str)
    df.columns = ["video_id", "category", "scores"] + [f"extra_{i}" for i in range(df.shape[1] - 3)]

    feature_files = sorted(FEATURES_DIR.glob("*_features.npy"))
    print("Feature videos found:", len(feature_files))

    done = 0
    for fp in feature_files:
        video_id = fp.name.replace("_features.npy", "")
        times_fp = FEATURES_DIR / f"{video_id}_times.npy"

        if not times_fp.exists():
            print(f"Skipping {video_id}: missing times file")
            continue

        features = np.load(fp).astype(np.float32)
        feat_times = np.load(times_fp).astype(np.float32)

        if features.ndim != 2:
            print(f"Skipping {video_id}: unexpected feature shape {features.shape}")
            continue

        T = len(features)
        if len(feat_times) != T:
            print(f"Skipping {video_id}: features/time mismatch {T} vs {len(feat_times)}")
            continue

        sub = df[df["video_id"] == video_id]
        if len(sub) == 0:
            print("Skipping, no annotation:", video_id)
            continue

        per_annotator = []
        raw_lengths = []

        for s in sub["scores"].tolist():
            arr = parse_score_list(s)
            raw_lengths.append(len(arr))
            arr_T = resample_scores_to_feature_times(arr, feat_times)
            per_annotator.append(arr_T)

        stacked = np.stack(per_annotator, axis=0)   # (A, T)
        mean_scores = stacked.mean(axis=0)          # (T,)
        scores01 = minmax01(mean_scores)
        labels = (scores01 >= THR).astype(np.int64)

        np.save(OUT_DIR / f"{video_id}_labels.npy", labels)
        np.save(OUT_DIR / f"{video_id}_scores01.npy", scores01)
        np.save(OUT_DIR / f"{video_id}_mean_scores_raw.npy", mean_scores)

        done += 1
        if done <= 10:
            print(
                f"{video_id}: "
                f"T={T}, annotators={stacked.shape[0]}, "
                f"raw_len_range=({min(raw_lengths)}, {max(raw_lengths)}), "
                f"positives={int(labels.sum())}"
            )

    print("Saved labels for videos:", done)
    print("Output folder:", OUT_DIR)


if __name__ == "__main__":
    main()