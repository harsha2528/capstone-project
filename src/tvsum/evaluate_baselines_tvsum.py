import time
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# ---------- CONFIG ----------
FEATURES_DIR = Path("data/features_clip/tvsum")
LABELS_DIR = Path("data/labels/tvsum")
SPLIT_TEST = Path("data/splits/tvsum_test.txt")

OUT_DIR = Path("outputs/tvsum_eval/tvsum_baselines")
OUT_DIR.mkdir(parents=True, exist_ok=True)

THR = 0.5
K_KEYFRAMES = 12
DIVERSITY_GAP_SEC = 5

# SCS weights
W_FLOW, W_DIV, W_COV = 0.4, 0.3, 0.3


def select_uniform(T: int, k: int) -> list[int]:
    if T <= k:
        return list(range(T))
    idx = np.linspace(0, T - 1, num=k, dtype=int)
    return sorted(np.unique(idx).tolist())


def select_kmeans(features: np.ndarray, k: int) -> list[int]:
    T = len(features)
    if T <= k:
        return list(range(T))

    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(features)
    centers = km.cluster_centers_

    selected = []
    for c in range(k):
        members = np.where(labels == c)[0]
        if len(members) == 0:
            continue
        d = np.linalg.norm(features[members] - centers[c], axis=1)
        selected.append(int(members[np.argmin(d)]))

    return sorted(np.unique(selected).tolist())


def select_diversity(features: np.ndarray, secs: np.ndarray, k: int, gap_sec: int = 5) -> list[int]:
    T = len(features)
    if T <= k:
        return list(range(T))

    norms = np.linalg.norm(features, axis=1, keepdims=True)
    feats = features / np.clip(norms, 1e-8, None)

    selected = [int(T // 2)]

    while len(selected) < k:
        best_i = None
        best_score = -1e9

        for i in range(T):
            if i in selected:
                continue
            if not all(abs(int(secs[i]) - int(secs[j])) > gap_sec for j in selected):
                continue

            sims = feats[i] @ feats[selected].T
            min_dist = float((1.0 - sims).min())

            if min_dist > best_score:
                best_score = min_dist
                best_i = i

        if best_i is None:
            break
        selected.append(int(best_i))

    return sorted(selected)


def select_max_entropy(features: np.ndarray, secs: np.ndarray, k: int, gap_sec: int = 5) -> list[int]:
    T = len(features)
    if T <= k:
        return list(range(T))

    # proxy entropy score from feature dispersion per second
    scores = np.var(features, axis=1)
    order = np.argsort(scores)[::-1]

    selected = []
    for i in order:
        if all(abs(int(secs[i]) - int(secs[j])) > gap_sec for j in selected):
            selected.append(int(i))
        if len(selected) == k:
            break

    return sorted(selected)


def indices_to_binary(T: int, idx: list[int]) -> np.ndarray:
    y = np.zeros((T,), dtype=np.int64)
    y[idx] = 1
    return y


def scs_flow(features: np.ndarray, sel_idx: list[int]) -> float:
    if len(sel_idx) < 2:
        return 0.0
    X = features[sel_idx]
    X = X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-8, None)
    sim = (X[:-1] * X[1:]).sum(axis=1)
    return float(np.clip(sim.mean(), 0.0, 1.0))


def scs_diversity(features: np.ndarray, sel_idx: list[int]) -> float:
    K = len(sel_idx)
    if K < 2:
        return 0.0
    X = features[sel_idx]
    X = X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-8, None)
    sims = X @ X.T
    dists = 1.0 - sims[np.triu_indices(K, k=1)]
    return float(np.clip(dists.mean(), 0.0, 1.0))


def scs_coverage(features: np.ndarray, sel_idx: list[int]) -> float:
    if len(sel_idx) == 0:
        return 0.0
    X = features / np.clip(np.linalg.norm(features, axis=1, keepdims=True), 1e-8, None)
    S = X[sel_idx]
    sims = X @ S.T
    max_sim = sims.max(axis=1)
    return float(np.clip(max_sim.mean(), 0.0, 1.0))


def compute_scs(features: np.ndarray, sel_idx: list[int]) -> tuple[float, float, float, float]:
    flow = scs_flow(features, sel_idx)
    div = scs_diversity(features, sel_idx)
    cov = scs_coverage(features, sel_idx)
    scs = W_FLOW * flow + W_DIV * div + W_COV * cov
    return float(scs), float(flow), float(div), float(cov)


def compute_prf1(y_pred: np.ndarray, y_true: np.ndarray) -> tuple[float, float, float, int, int, int]:
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    p = tp / (tp + fp + 1e-9)
    r = tp / (tp + fn + 1e-9)
    f1 = 2 * p * r / (p + r + 1e-9)
    return p, r, f1, tp, fp, fn


def plot_binary_curve(video_id: str, gt01: np.ndarray, pred_bin: np.ndarray, out_png: Path, title: str):
    plt.figure(figsize=(10, 4))
    plt.plot(gt01, label="Ground Truth", linewidth=1.5)
    plt.plot(pred_bin, label=title, linewidth=1.2)
    plt.legend()
    plt.xlabel("Seconds")
    plt.ylabel("Importance")
    plt.title(video_id)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


def evaluate_method(method_name: str):
    test_ids = [l.strip() for l in SPLIT_TEST.read_text().splitlines() if l.strip()]
    out_dir = OUT_DIR / method_name
    out_dir.mkdir(parents=True, exist_ok=True)

    TP = FP = FN = 0
    times = []
    rows = []

    for vid in test_ids:
        feat_path = FEATURES_DIR / f"{vid}_features.npy"
        secs_path = FEATURES_DIR / f"{vid}_secs.npy"
        gt01_path = LABELS_DIR / f"{vid}_scores01.npy"
        lab_path = LABELS_DIR / f"{vid}_labels.npy"

        features = np.load(feat_path).astype(np.float32)
        secs = np.load(secs_path).astype(np.int32)
        gt01 = np.load(gt01_path).astype(np.float32)
        y_true = np.load(lab_path).astype(np.int64)

        t0 = time.perf_counter()

        if method_name == "uniform":
            sel_idx = select_uniform(len(features), K_KEYFRAMES)
        elif method_name == "kmeans":
            sel_idx = select_kmeans(features, K_KEYFRAMES)
        elif method_name == "diversity":
            sel_idx = select_diversity(features, secs, K_KEYFRAMES, DIVERSITY_GAP_SEC)
        elif method_name == "max_entropy":
            sel_idx = select_max_entropy(features, secs, K_KEYFRAMES, DIVERSITY_GAP_SEC)
        else:
            raise ValueError(f"Unknown method: {method_name}")

        t1 = time.perf_counter()
        times.append(t1 - t0)

        y_pred = indices_to_binary(len(features), sel_idx)
        p, r, f1, tp, fp, fn = compute_prf1(y_pred, y_true)

        TP += tp
        FP += fp
        FN += fn

        scs, flow, div, cov = compute_scs(features, sel_idx)

        rows.append({
            "video_id": vid,
            "T": len(features),
            "time_sec": t1 - t0,
            "f1_video": f1,
            "scs": scs,
            "flow": flow,
            "diversity": div,
            "coverage": cov,
            "k_keyframes": len(sel_idx),
        })

        plot_binary_curve(
            vid,
            gt01,
            y_pred,
            out_dir / f"{vid}_curve.png",
            title=method_name
        )

        print(f"[{method_name}] {vid} | F1={f1:.3f} | SCS={scs:.3f} | time={t1-t0:.3f}s")

    precision = TP / (TP + FP + 1e-9)
    recall = TP / (TP + FN + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)

    avg_time = float(np.mean(times))
    avg_scs = float(np.mean([r["scs"] for r in rows]))

    import csv
    csv_path = out_dir / f"{method_name}_per_video.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary_path = out_dir / f"{method_name}_summary.txt"
    summary_path.write_text(
        f"Method={method_name}\n"
        f"TP={TP} FP={FP} FN={FN}\n"
        f"Precision={precision:.4f}\n"
        f"Recall={recall:.4f}\n"
        f"F1={f1:.4f}\n"
        f"Avg time/video={avg_time:.4f}s\n"
        f"Avg SCS={avg_scs:.4f}\n",
        encoding="utf-8"
    )

    print(f"\n==== {method_name.upper()} GLOBAL METRICS ====")
    print(f"Precision={precision:.3f} Recall={recall:.3f} F1={f1:.3f}")
    print(f"Avg time/video={avg_time:.3f}s | Avg SCS={avg_scs:.3f}")
    print("Saved:", summary_path)

    return precision, recall, f1, avg_scs, avg_time


def main():
    results = {}

    for method in ["uniform", "kmeans", "diversity", "max_entropy"]:
        print("\n" + "=" * 60)
        results[method] = evaluate_method(method)

    print("\n" + "=" * 60)
    print("FINAL BASELINE SUMMARY")
    for method, (p, r, f1, scs, t) in results.items():
        print(f"{method:12s} | P={p:.3f} R={r:.3f} F1={f1:.3f} | SCS={scs:.3f} | time={t:.3f}s")


if __name__ == "__main__":
    main()