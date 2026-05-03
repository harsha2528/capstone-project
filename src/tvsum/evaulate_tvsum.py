import time
import csv
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from model_htan_new import HTAN


# ---------------- CONFIG ----------------
RUN_NAME = "htan_w15"   # change manually: htan_local_only, htan_h4, htan_w15, etc.

FEATURES_DIR = Path("data/features_clip/tvsum")
LABELS_DIR = Path("data/labels/tvsum")
SPLITS_DIR = Path("data/splits/tvsum")
CKPTS_DIR = Path("checkpoints/tvsum") / RUN_NAME
OUT_ROOT = Path("outputs/tvsum_eval_5fold") / RUN_NAME

OUT_ROOT.mkdir(parents=True, exist_ok=True)

THR = 0.5
BUDGET_RATIO = 0.15

# SCS weights
W_FLOW = 0.4
W_DIV = 0.3
W_COV = 0.3


# ---------------- SMALL STATS HELPERS ----------------
def average_ranks(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    order = np.argsort(x)
    ranks = np.empty(len(x), dtype=np.float64)

    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    if len(a) < 2 or len(b) < 2:
        return 0.0

    a_mean = a.mean()
    b_mean = b.mean()
    a_center = a - a_mean
    b_center = b - b_mean

    denom = np.sqrt((a_center ** 2).sum() * (b_center ** 2).sum())
    if denom < 1e-12:
        return 0.0
    return float((a_center * b_center).sum() / denom)


def spearman_rho(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    rt = average_ranks(np.asarray(y_true))
    rp = average_ranks(np.asarray(y_pred))
    return pearson_corr(rt, rp)


def kendall_tau(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    n = len(y_true)
    if n < 2:
        return 0.0

    concordant = 0
    discordant = 0

    for i in range(n):
        for j in range(i + 1, n):
            a = y_true[i] - y_true[j]
            b = y_pred[i] - y_pred[j]
            prod = a * b
            if prod > 0:
                concordant += 1
            elif prod < 0:
                discordant += 1

    denom = n * (n - 1) / 2.0
    if denom == 0:
        return 0.0

    return float((concordant - discordant) / denom)


# ---------------- MODEL ----------------
def load_model(ckpt_path: Path):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(ckpt_path, map_location=device)

    if isinstance(ckpt, dict) and "config" in ckpt:
        cfg = ckpt["config"]
        input_dim = cfg.get("input_dim", 768)
        d_model = cfg.get("d_model", 768)
        num_heads = cfg.get("num_heads", 2)
        window_size = cfg.get("window_size", 10)
        dropout = cfg.get("dropout", 0.1)
        use_local = cfg.get("use_local", True)
        use_global = cfg.get("use_global", True)
    else:
        # fallback defaults if checkpoint has no config
        input_dim = 768
        d_model = 768
        num_heads = 2
        window_size = 10
        dropout = 0.1
        use_local = True
        use_global = True

    model = HTAN(
        input_dim=input_dim,
        d_model=d_model,
        num_heads=num_heads,
        window_size=window_size,
        dropout=dropout,
        use_local=use_local,
        use_global=use_global,
    )

    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    print(
        f"Loaded model from {ckpt_path}\n"
        f"config: input_dim={input_dim}, d_model={d_model}, num_heads={num_heads}, "
        f"window_size={window_size}, dropout={dropout}, "
        f"use_local={use_local}, use_global={use_global}"
    )

    return model, device


def predict_scores(model, device, features: np.ndarray) -> np.ndarray:
    x = torch.from_numpy(features.astype(np.float32)).unsqueeze(0).to(device)

    valid_mask = torch.ones((1, x.shape[1]), dtype=torch.bool, device=device)

    with torch.no_grad():
        logits = model(x, mask=valid_mask)
        scores = torch.sigmoid(logits).cpu().numpy()[0]

    return scores.astype(np.float32)


# ---------------- KNAPSACK ----------------
def estimate_frame_durations(times: np.ndarray) -> np.ndarray:
    times = np.asarray(times, dtype=np.float32)

    if len(times) == 0:
        return np.zeros((0,), dtype=np.float32)

    if len(times) == 1:
        return np.array([0.5], dtype=np.float32)

    durations = np.diff(times)
    step = float(np.median(durations)) if len(durations) > 0 else 0.5
    durations = np.concatenate([durations, [step]]).astype(np.float32)
    durations = np.clip(durations, 1e-6, None)
    return durations


def knapsack_selection(scores: np.ndarray, times: np.ndarray, budget_ratio: float = 0.15) -> list[int]:
    scores = np.asarray(scores, dtype=np.float32)
    times = np.asarray(times, dtype=np.float32)

    T = len(scores)
    if T == 0:
        return []

    durations = estimate_frame_durations(times)
    total_duration = float(durations.sum())
    budget = budget_ratio * total_duration

    weights = np.maximum(1, np.round(durations * 100).astype(np.int32))
    values = np.maximum(0, np.round(scores * 1000).astype(np.int32))
    capacity = max(1, int(round(budget * 100)))

    dp = np.zeros((T + 1, capacity + 1), dtype=np.int32)

    for i in range(1, T + 1):
        wi = weights[i - 1]
        vi = values[i - 1]
        prev = dp[i - 1]
        curr = dp[i]

        for w in range(capacity + 1):
            if wi <= w:
                take = prev[w - wi] + vi
                skip = prev[w]
                curr[w] = take if take > skip else skip
            else:
                curr[w] = prev[w]

    selected = []
    w = capacity
    for i in range(T, 0, -1):
        if dp[i, w] != dp[i - 1, w]:
            selected.append(i - 1)
            w -= weights[i - 1]
            if w <= 0:
                break

    selected.sort()
    return selected


# ---------------- SCS ----------------
def scs_flow(features: np.ndarray, sel_idx: list[int]) -> float:
    if len(sel_idx) < 2:
        return 0.0
    X = features[sel_idx]
    sim = (X[:-1] * X[1:]).sum(axis=1)
    return float(np.clip(sim.mean(), 0.0, 1.0))


def scs_diversity(features: np.ndarray, sel_idx: list[int]) -> float:
    K = len(sel_idx)
    if K < 2:
        return 0.0
    X = features[sel_idx]
    sims = X @ X.T
    dists = 1.0 - sims[np.triu_indices(K, k=1)]
    return float(np.clip(dists.mean(), 0.0, 1.0))


def scs_coverage(features: np.ndarray, sel_idx: list[int]) -> float:
    if len(sel_idx) == 0:
        return 0.0
    X = features
    S = features[sel_idx]
    sims = X @ S.T
    max_sim = sims.max(axis=1)
    return float(np.clip(max_sim.mean(), 0.0, 1.0))


def compute_scs(features: np.ndarray, sel_idx: list[int]) -> tuple[float, float, float, float]:
    flow = scs_flow(features, sel_idx)
    div = scs_diversity(features, sel_idx)
    cov = scs_coverage(features, sel_idx)
    scs = W_FLOW * flow + W_DIV * div + W_COV * cov
    return float(scs), float(flow), float(div), float(cov)


# ---------------- PLOTTING ----------------
def plot_curve(video_id: str, gt01: np.ndarray, pred: np.ndarray, out_png: Path):
    plt.figure(figsize=(10, 4))
    plt.plot(gt01, label="Ground Truth")
    plt.plot(pred, label="Predicted")
    plt.legend()
    plt.xlabel("Frame Index")
    plt.ylabel("Importance (0-1)")
    plt.title(video_id)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


# ---------------- FOLD EVAL ----------------
def evaluate_one_fold(fold_idx: int):
    fold_dir = OUT_ROOT / f"fold{fold_idx}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    test_split = SPLITS_DIR / f"fold{fold_idx}_test.txt"
    ckpt_path = CKPTS_DIR / f"fold{fold_idx}" / "best_htan.pth"

    if not test_split.exists():
        raise FileNotFoundError(f"Missing split file: {test_split}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    test_ids = [line.strip() for line in test_split.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(test_ids) == 0:
        raise ValueError(f"No test IDs found in {test_split}")

    model, device = load_model(ckpt_path)

    TP = FP = FN = 0
    inference_times = []
    rows = []

    for vid in test_ids:
        feat_path = FEATURES_DIR / f"{vid}_features.npy"
        times_path = FEATURES_DIR / f"{vid}_times.npy"
        gt01_path = LABELS_DIR / f"{vid}_scores01.npy"
        lab_path = LABELS_DIR / f"{vid}_labels.npy"

        if not feat_path.exists() or not times_path.exists() or not gt01_path.exists() or not lab_path.exists():
            print(f"Skipping {vid}: missing required file(s)")
            continue

        features = np.load(feat_path).astype(np.float32)
        times_arr = np.load(times_path).astype(np.float32)
        gt01 = np.load(gt01_path).astype(np.float32)
        y = np.load(lab_path).astype(np.int64)

        T = len(features)
        if len(times_arr) != T or len(gt01) != T or len(y) != T:
            print(f"Skipping {vid}: length mismatch")
            continue

        t0 = time.perf_counter()
        pred = predict_scores(model, device, features)
        t1 = time.perf_counter()

        inference_time = t1 - t0
        inference_times.append(inference_time)

        pred_bin = (pred >= THR).astype(np.int64)

        TP += int(((pred_bin == 1) & (y == 1)).sum())
        FP += int(((pred_bin == 1) & (y == 0)).sum())
        FN += int(((pred_bin == 0) & (y == 1)).sum())

        tau = kendall_tau(gt01, pred)
        rho = spearman_rho(gt01, pred)

        sel_idx = knapsack_selection(pred, times_arr, budget_ratio=BUDGET_RATIO)
        scs, flow, div, cov = compute_scs(features, sel_idx)

        durations = estimate_frame_durations(times_arr)
        selected_duration = float(durations[sel_idx].sum()) if len(sel_idx) > 0 else 0.0
        total_duration = float(durations.sum())
        budget_used = selected_duration / (total_duration + 1e-9)

        plot_curve(vid, gt01, pred, fold_dir / f"{vid}_curve.png")

        tp_v = int(((pred_bin == 1) & (y == 1)).sum())
        fp_v = int(((pred_bin == 1) & (y == 0)).sum())
        fn_v = int(((pred_bin == 0) & (y == 1)).sum())

        precision_v = tp_v / (tp_v + fp_v + 1e-9)
        recall_v = tp_v / (tp_v + fn_v + 1e-9)
        f1_v = 2 * precision_v * recall_v / (precision_v + recall_v + 1e-9)

        rows.append({
            "run_name": RUN_NAME,
            "fold": fold_idx,
            "video_id": vid,
            "T": T,
            "time_sec": inference_time,
            "precision_video": precision_v,
            "recall_video": recall_v,
            "f1_video": f1_v,
            "kendall_tau": tau,
            "spearman_rho": rho,
            "scs": scs,
            "flow": flow,
            "diversity": div,
            "coverage": cov,
            "selected_frames": len(sel_idx),
            "selected_duration_sec": selected_duration,
            "total_duration_sec": total_duration,
            "budget_ratio_used": budget_used,
        })

        print(
            f"[{RUN_NAME} | Fold {fold_idx} | {vid}] "
            f"F1v={f1_v:.3f} Tau={tau:.3f} Rho={rho:.3f} "
            f"SCS={scs:.3f} Budget={budget_used:.3f} Time={inference_time:.3f}s"
        )

    precision = TP / (TP + FP + 1e-9)
    recall = TP / (TP + FN + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)

    avg_time = float(np.mean(inference_times)) if len(inference_times) > 0 else 0.0
    avg_tau = float(np.mean([r["kendall_tau"] for r in rows])) if len(rows) > 0 else 0.0
    avg_rho = float(np.mean([r["spearman_rho"] for r in rows])) if len(rows) > 0 else 0.0
    avg_scs = float(np.mean([r["scs"] for r in rows])) if len(rows) > 0 else 0.0
    avg_budget = float(np.mean([r["budget_ratio_used"] for r in rows])) if len(rows) > 0 else 0.0

    csv_path = fold_dir / f"fold{fold_idx}_per_video.csv"
    if len(rows) > 0:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    summary_path = fold_dir / f"fold{fold_idx}_summary.txt"
    summary_path.write_text(
        f"TVSum Fold {fold_idx} evaluation\n"
        f"RUN_NAME={RUN_NAME}\n"
        f"Videos evaluated={len(rows)}\n"
        f"THR={THR}\n"
        f"BUDGET_RATIO={BUDGET_RATIO}\n"
        f"TP={TP} FP={FP} FN={FN}\n"
        f"Precision={precision:.4f}\n"
        f"Recall={recall:.4f}\n"
        f"F1={f1:.4f}\n"
        f"Avg Kendall tau={avg_tau:.4f}\n"
        f"Avg Spearman rho={avg_rho:.4f}\n"
        f"Avg SCS={avg_scs:.4f}\n"
        f"Avg time/video={avg_time:.4f}s\n"
        f"Avg budget used={avg_budget:.4f}\n",
        encoding="utf-8",
    )

    print(f"\n{RUN_NAME} | Fold {fold_idx} summary:")
    print(f"Precision={precision:.4f} Recall={recall:.4f} F1={f1:.4f}")
    print(f"Avg Tau={avg_tau:.4f} Avg Rho={avg_rho:.4f} Avg SCS={avg_scs:.4f}")
    print(f"Avg time/video={avg_time:.4f}s Avg budget={avg_budget:.4f}")

    return {
        "run_name": RUN_NAME,
        "fold": fold_idx,
        "videos": len(rows),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "kendall_tau": avg_tau,
        "spearman_rho": avg_rho,
        "scs": avg_scs,
        "time_sec": avg_time,
        "budget_ratio_used": avg_budget,
        "csv_path": str(csv_path),
        "summary_path": str(summary_path),
    }, rows


# ---------------- MAIN ----------------
def main():
    print(f"Evaluating RUN_NAME = {RUN_NAME}")
    print(f"Checkpoint root = {CKPTS_DIR}")
    print(f"Output root = {OUT_ROOT}")

    fold_summaries = []
    all_rows = []

    for fold_idx in range(1, 6):
        summary, rows = evaluate_one_fold(fold_idx)
        fold_summaries.append(summary)
        all_rows.extend(rows)

    fold_csv = OUT_ROOT / "all_fold_summaries.csv"
    with fold_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "run_name", "fold", "videos", "precision", "recall", "f1",
            "kendall_tau", "spearman_rho", "scs", "time_sec",
            "budget_ratio_used", "csv_path", "summary_path"
        ])
        w.writeheader()
        w.writerows(fold_summaries)

    merged_csv = OUT_ROOT / "all_videos_5fold.csv"
    if len(all_rows) > 0:
        with merged_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)

    mean_f1 = float(np.mean([r["f1"] for r in fold_summaries]))
    std_f1 = float(np.std([r["f1"] for r in fold_summaries]))

    mean_tau = float(np.mean([r["kendall_tau"] for r in fold_summaries]))
    std_tau = float(np.std([r["kendall_tau"] for r in fold_summaries]))

    mean_rho = float(np.mean([r["spearman_rho"] for r in fold_summaries]))
    std_rho = float(np.std([r["spearman_rho"] for r in fold_summaries]))

    mean_scs = float(np.mean([r["scs"] for r in fold_summaries]))
    std_scs = float(np.std([r["scs"] for r in fold_summaries]))

    mean_time = float(np.mean([r["time_sec"] for r in fold_summaries]))
    mean_budget = float(np.mean([r["budget_ratio_used"] for r in fold_summaries]))

    final_summary = OUT_ROOT / "final_5fold_summary.txt"
    final_summary.write_text(
        f"TVSum 5-Fold Evaluation Summary\n"
        f"RUN_NAME={RUN_NAME}\n"
        f"Folds={len(fold_summaries)}\n"
        f"THR={THR}\n"
        f"BUDGET_RATIO={BUDGET_RATIO}\n\n"
        f"F1 mean±std = {mean_f1:.4f} ± {std_f1:.4f}\n"
        f"Kendall tau mean±std = {mean_tau:.4f} ± {std_tau:.4f}\n"
        f"Spearman rho mean±std = {mean_rho:.4f} ± {std_rho:.4f}\n"
        f"SCS mean±std = {mean_scs:.4f} ± {std_scs:.4f}\n"
        f"Avg time/video = {mean_time:.4f}s\n"
        f"Avg budget used = {mean_budget:.4f}\n",
        encoding="utf-8",
    )

    print("\n========== FINAL 5-FOLD SUMMARY ==========")
    print(f"RUN_NAME = {RUN_NAME}")
    print(f"F1 mean±std = {mean_f1:.4f} ± {std_f1:.4f}")
    print(f"Kendall tau mean±std = {mean_tau:.4f} ± {std_tau:.4f}")
    print(f"Spearman rho mean±std = {mean_rho:.4f} ± {std_rho:.4f}")
    print(f"SCS mean±std = {mean_scs:.4f} ± {std_scs:.4f}")
    print(f"Avg time/video = {mean_time:.4f}s")
    print(f"Avg budget used = {mean_budget:.4f}")
    print(f"Saved: {fold_csv}")
    print(f"Saved: {merged_csv}")
    print(f"Saved: {final_summary}")


if __name__ == "__main__":
    main()