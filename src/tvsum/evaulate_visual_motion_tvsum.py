import time
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt

from model_htan import HTAN

# --------- CONFIG ----------
FEATURES_DIR = Path("data/features_visual_motion/tvsum")
LABELS_DIR = Path("data/labels/tvsum")   # uses *_labels.npy and *_scores01.npy
SPLIT_TEST = Path("data/splits/tvsum_test.txt")
CKPT_PATH = Path("checkpoints/tvsum/htan_visual_motion_tvsum.pth")

OUT_DIR = Path("outputs/tvsum_eval/tvsum_htan_visual_motion_htan")
OUT_DIR.mkdir(parents=True, exist_ok=True)

THR = 0.5
K_KEYFRAMES = 12
DIVERSITY_GAP_SEC = 5  # min seconds between selected frames

# SCS weights
W_FLOW, W_DIV, W_COV = 0.4, 0.3, 0.3


def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = HTAN(d_model=768,input_dim=769, num_heads=2, dropout=0.1, window_size=10, max_len=5000,use_local=True,use_global=True)
    ckpt = torch.load(CKPT_PATH, map_location=device)
    model.load_state_dict(ckpt["model"])
    model = model.to(device)
    model.eval()
    return model, device


def predict_scores(model, device, features: np.ndarray) -> np.ndarray:
    x = torch.from_numpy(features.astype(np.float32)).unsqueeze(0).to(device)  # (1,T,768)
    mask = torch.zeros((1, x.shape[1]), dtype=torch.bool, device=device)       # no padding here
    with torch.no_grad():
        logits = model(x, key_padding_mask=mask)
        scores = torch.sigmoid(logits).cpu().numpy()[0]  # (T,)
    return scores.astype(np.float32)


def select_keyframes(scores: np.ndarray, secs: np.ndarray, k=12, gap_sec=5):
    idx_sorted = np.argsort(scores)[::-1]
    selected = []
    for i in idx_sorted:
        t = int(secs[i])
        if all(abs(t - int(secs[j])) > gap_sec for j in selected):
            selected.append(i)
        if len(selected) >= k:
            break
    return sorted(selected)


def scs_flow(features: np.ndarray, sel_idx: list[int]) -> float:
    if len(sel_idx) < 2:
        return 0.0
    X = features[sel_idx]  # (K,768) already normalized in your extraction
    sim = (X[:-1] * X[1:]).sum(axis=1)  # cosine if normalized
    return float(np.clip(sim.mean(), 0.0, 1.0))


def scs_diversity(features: np.ndarray, sel_idx: list[int]) -> float:
    K = len(sel_idx)
    if K < 2:
        return 0.0
    X = features[sel_idx]
    # cosine distance = 1 - cosine similarity
    sims = X @ X.T
    # take upper triangle without diagonal
    dists = 1.0 - sims[np.triu_indices(K, k=1)]
    return float(np.clip(dists.mean(), 0.0, 1.0))


def scs_coverage(features: np.ndarray, sel_idx: list[int]) -> float:
    # Coverage: how well selected frames represent all frames
    if len(sel_idx) == 0:
        return 0.0
    X = features  # (T,768)
    S = features[sel_idx]  # (K,768)
    sims = X @ S.T          # (T,K)
    max_sim = sims.max(axis=1)  # (T,)
    return float(np.clip(max_sim.mean(), 0.0, 1.0))


def compute_scs(features: np.ndarray, sel_idx: list[int]) -> float:
    flow = scs_flow(features, sel_idx)
    div = scs_diversity(features, sel_idx)
    cov = scs_coverage(features, sel_idx)
    scs = W_FLOW * flow + W_DIV * div + W_COV * cov
    return float(scs), float(flow), float(div), float(cov)


def plot_curve(video_id: str, gt01: np.ndarray, pred: np.ndarray, out_png: Path):
    plt.figure(figsize=(10, 4))
    plt.plot(gt01, label="Ground Truth")
    plt.plot(pred, label="Predicted")
    plt.legend()
    plt.xlabel("Seconds")
    plt.ylabel("Importance (0-1)")
    plt.title(video_id)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


def main():
    test_ids = [l.strip() for l in SPLIT_TEST.read_text().splitlines() if l.strip()]
    assert len(test_ids) == 10, f"Expected 10 test videos, got {len(test_ids)}"

    model, device = load_model()

    # Global TP/FP/FN across ALL test seconds
    TP = FP = FN = 0
    times = []
    
    rows = []

    for vid in test_ids:
        feat_path = FEATURES_DIR / f"{vid}_features.npy"
        secs_path = FEATURES_DIR / f"{vid}_secs.npy"
        gt01_path = LABELS_DIR / f"{vid}_scores01.npy"
        lab_path = LABELS_DIR / f"{vid}_labels.npy"

        features = np.load(feat_path).astype(np.float32)    # (T,768)
        secs = np.load(secs_path).astype(np.int32)          # (T,)
        gt01 = np.load(gt01_path).astype(np.float32)        # (T,)
        y = np.load(lab_path).astype(np.int64)              # (T,)

        t0 = time.perf_counter()
        pred = predict_scores(model, device, features)
        t1 = time.perf_counter()

        times.append(t1 - t0)
        
        pred_bin = (pred >= THR).astype(np.int64)
        
        TP += int(((pred_bin == 1) & (y == 1)).sum())
        FP += int(((pred_bin == 1) & (y == 0)).sum())
        FN += int(((pred_bin == 0) & (y == 1)).sum())

        # Keyframes + SCS
        sel_idx = select_keyframes(pred,secs,k=K_KEYFRAMES, gap_sec=DIVERSITY_GAP_SEC)
        scs,flow,div,cov = compute_scs(features, sel_idx)

        # Save curve
        plot_curve(vid, gt01, pred, OUT_DIR / f"{vid}_curve.png")

        rows.append({
            "video_id": vid,
            "T": len(pred),
            "time_sec": t1 - t0,
            "scs": scs,
            "flow": flow,
            "diversity": div,
            "coverage": cov,
            "k_keyframes": len(sel_idx),
        })
        print(f"[{vid}] T={len(pred)} time={t1-t0:.3f}s SCS={scs:.3f} (F={flow:.3f},D={div:.3f},C={cov:.3f})")
    
    precision = TP / (TP + FP + 1e-9)
    recall = TP / (TP + FN + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)

    avg_time = float(np.mean(times))
    avg_scs = float(np.mean([r["scs"] for r in rows]))
    
    # Save CSV
    import csv
    csv_path = OUT_DIR / "tvsum_htan_per_video.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Save summary
    summary_path = OUT_DIR / "tvsum_htan_visual_motion_summary.txt"
    summary_path.write_text(
        f"HTAN TVSum test (10 videos)\n"
        f"THR={THR}\n"
        f"TP={TP} FP={FP} FN={FN}\n"
        f"Precision={precision:.4f}\n"
        f"Recall={recall:.4f}\n"
        f"F1={f1:.4f}\n"
        f"Avg time/video={avg_time:.4f}s\n"
        f"Avg SCS={avg_scs:.4f}\n",
        encoding="utf-8"
    )
    print("\n==== BEST GLOBAL TEST METRICS ====")
    print(f"Precision={precision:.3f} Recall={recall:.3f} F1={f1:.3f}")
    print(f"Avg time/video={avg_time:.3f}s | Avg SCS={avg_scs:.3f}")
    print("Saved:", csv_path)
    print("Saved:", summary_path)
    print("Curves saved in:", OUT_DIR)


if __name__ == "__main__":
    main()