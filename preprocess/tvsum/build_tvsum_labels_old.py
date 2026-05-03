from pathlib import Path
import numpy as np
import pandas as pd

def parse_score_list(s: str) -> np.ndarray:
    s = str(s).strip().replace(" ", "")
    return np.array([float(x) for x in s.split(",") if x != ""], dtype=np.float32)

def minmax01(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    mn, mx = float(x.min()), float(x.max())
    if mx - mn < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return (x - mn) / (mx - mn)

def resample_to_T(scores: np.ndarray, T: int) -> np.ndarray:
    scores = scores.astype(np.float32).squeeze()
    L = len(scores)
    if L == T:
        return scores
    if L < 2:
        return np.full((T,), float(scores[0]) if L == 1 else 0.0, dtype=np.float32)

    x_old = np.linspace(0, T - 1, num=L, dtype=np.float32)
    x_new = np.arange(T, dtype=np.float32)
    return np.interp(x_new, x_old, scores).astype(np.float32)

def main():
    anno_tsv = Path("data/annotations/tvsum/ydata-tvsum50-anno.tsv")
    features_dir = Path("data/features_clip/tvsum")
    out_labels_dir = Path("data/labels/tvsum")
    out_labels_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(anno_tsv, sep="\t", header=None, dtype=str)
    df.columns = ["video_id", "category", "scores"] + [f"extra_{i}" for i in range(df.shape[1] - 3)]

    # Detect all available feature files => list of video_ids we can process
    video_ids = sorted({p.name.replace("_features.npy", "") for p in features_dir.glob("*_features.npy")})
    print("Feature videos found:", len(video_ids))

    done = 0
    for vid in video_ids:
        feat_path = features_dir / f"{vid}_features.npy"
        secs_path = features_dir / f"{vid}_secs.npy"
        if not secs_path.exists():
            print("Skipping (missing secs):", vid)
            continue

        feats = np.load(feat_path)
        secs = np.load(secs_path).astype(np.int32)
        T = len(secs)

        sub = df[df["video_id"] == vid]
        if len(sub) == 0:
            print("Skipping (no anno):", vid)
            continue

        per_annotator = []
        for s in sub["scores"].tolist():
            arr = parse_score_list(s)
            arr_T = resample_to_T(arr, T)
            per_annotator.append(arr_T)

        stacked = np.stack(per_annotator, axis=0)
        mean_scores = stacked.mean(axis=0)
        scores01 = minmax01(mean_scores)
        labels = (scores01 >= 0.5).astype(np.int64)

        np.save(out_labels_dir / f"{vid}_labels.npy", labels)
        np.save(out_labels_dir / f"{vid}_scores01.npy", scores01)

        done += 1
        if done <= 3:
            print(f"[OK] {vid}: T={T}, annotators={stacked.shape[0]}, positives={int(labels.sum())}")

    print("Saved labels for videos:", done)
    print("Labels folder:", out_labels_dir)

if __name__ == "__main__":
    main()