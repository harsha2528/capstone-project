import time
import csv
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy.stats import kendalltau
from model_htan import HTAN
from datasets_seq import VideoSeqDataset, collate_pad

# ================= CONFIG =================
RUN_NAME = "summe_to_tvsum"
TRAIN_RUN_NAME = "htan_summe_full"

NUM_HEADS = 2
WINDOW_SIZE = 10
USE_LOCAL = True
USE_GLOBAL = True

BATCH_SIZE = 1

FEATURES_DIR = Path("data/features_clip/tvsum")
LABELS_DIR = Path("data/labels/tvsum")
SPLIT_FILE = Path("data/splits/cross_dataset/tvsum_all.txt")
CKPT_PATH = Path("checkpoints/cross_dataset") / TRAIN_RUN_NAME / "best.pt"
OUT_ROOT = Path("outputs/cross_dataset_eval") / RUN_NAME

OUT_ROOT.mkdir(parents=True, exist_ok=True)

THR = 0.5
BUDGET_RATIO = 0.15

W_FLOW = 0.4
W_DIV = 0.3
W_COV = 0.3


def spearman_rho(a, b):
    return np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1]


def kendall_tau(a,b):
    tau = kendalltau(a,b).correlation
    if tau is None or np.isnan(tau):
        return 0.0
    return float(tau)    




def compute_scs(features, sel):
    if len(sel) < 2:
        return 0.0, 0.0, 0.0, 0.0

    X = features[sel]
    flow = np.mean(np.sum(X[:-1] * X[1:], axis=1))
    div = np.mean(1 - (X @ X.T)[np.triu_indices(len(sel), 1)])
    cov = np.mean(np.max(features @ X.T, axis=1))
    scs = W_FLOW * flow + W_DIV * div + W_COV * cov
    return scs, flow, div, cov


def knapsack(scores, budget):
    idx = np.argsort(scores)[::-1]
    return idx[:budget]


def build_model(device):
    return HTAN(
        input_dim=768,
        d_model=768,
        num_heads=NUM_HEADS,
        window_size=WINDOW_SIZE,
        dropout=0.1,
        use_local=USE_LOCAL,
        use_global=USE_GLOBAL,
    ).to(device)


def main():
    print(f"Evaluating RUN_NAME = {RUN_NAME}")
    print(f"Checkpoint = {CKPT_PATH}")
    print(f"Output root = {OUT_ROOT}")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds = VideoSeqDataset(FEATURES_DIR, LABELS_DIR, str(SPLIT_FILE))
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_pad)

    ckpt = torch.load(CKPT_PATH, map_location=device)
    model = build_model(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    TP = FP = FN = 0
    rows = []
    times = []
    taus = []
    rhos = []
    scs_list = []
    budgets = []

    for x, y, mask, vids in loader:
        vid = vids[0]

        x = x.to(device)
        y = y.to(device)
        mask = mask.to(device)

        t0 = time.time()
        with torch.no_grad():
            logits = model(x, mask=mask)
            probs = torch.sigmoid(logits)
        t1 = time.time()

        probs = probs[~mask].cpu().numpy()
        gt = y[~mask].cpu().numpy()

        pred_bin = (probs >= THR).astype(int)
        gt_bin = (gt >= 0.5).astype(int)

        tp = ((pred_bin == 1) & (gt_bin == 1)).sum()
        fp = ((pred_bin == 1) & (gt_bin == 0)).sum()
        fn = ((pred_bin == 0) & (gt_bin == 1)).sum()

        TP += tp
        FP += fp
        FN += fn

        tau = kendall_tau(gt, probs)
        rho = spearman_rho(gt, probs)

        budget = int(len(probs) * BUDGET_RATIO)
        sel = knapsack(probs, budget)

        feat_valid = x[0][~mask[0]].cpu().numpy()
        scs, flow, div, cov = compute_scs(feat_valid, sel)

        budget_used = len(sel) / len(probs)
        f1_v = (2 * tp) / (2 * tp + fp + fn + 1e-9)

        rows.append({
            "run_name": RUN_NAME,
            "video_id": vid,
            "f1_video": f1_v,
            "kendall_tau": tau,
            "spearman_rho": rho,
            "scs": scs,
            "flow": flow,
            "diversity": div,
            "coverage": cov,
            "time_sec": t1 - t0,
            "budget_ratio_used": budget_used,
        })

        times.append(t1 - t0)
        taus.append(tau)
        rhos.append(rho)
        scs_list.append(scs)
        budgets.append(budget_used)

        print(
            f"[{RUN_NAME} | {vid}] "
            f"F1v={f1_v:.3f} Tau={tau:.3f} Rho={rho:.3f} "
            f"SCS={scs:.3f} Budget={budget_used:.3f} Time={t1-t0:.3f}s"
        )

    precision = TP / (TP + FP + 1e-9)
    recall = TP / (TP + FN + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)

    avg_tau = float(np.mean(taus))
    avg_rho = float(np.mean(rhos))
    avg_scs = float(np.mean(scs_list))
    avg_time = float(np.mean(times))
    avg_budget = float(np.mean(budgets))

    per_video_csv = OUT_ROOT / "all_videos.csv"
    with per_video_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summary_txt = OUT_ROOT / "summary.txt"
    summary_txt.write_text(
        f"Cross-Dataset Evaluation Summary\n"
        f"RUN_NAME={RUN_NAME}\n"
        f"TrainOn=SumMe\n"
        f"TestOn=TVSum\n"
        f"THR={THR}\n"
        f"BUDGET_RATIO={BUDGET_RATIO}\n\n"
        f"Precision={precision:.4f}\n"
        f"Recall={recall:.4f}\n"
        f"F1={f1:.4f}\n"
        f"Kendall tau={avg_tau:.4f}\n"
        f"Spearman rho={avg_rho:.4f}\n"
        f"SCS={avg_scs:.4f}\n"
        f"Avg time/video={avg_time:.4f}s\n"
        f"Avg budget used={avg_budget:.4f}\n",
        encoding="utf-8",
    )

    print("\n========== CROSS-DATASET SUMMARY ==========")
    print(f"RUN_NAME = {RUN_NAME}")
    print(f"Train on = SumMe")
    print(f"Test on = TVSum")
    print(f"F1 = {f1:.4f}")
    print(f"Kendall tau = {avg_tau:.6f}")
    print(f"Spearman rho = {avg_rho:.4f}")
    print(f"SCS = {avg_scs:.4f}")
    print(f"Avg time/video = {avg_time:.4f}s")
    print(f"Avg budget used = {avg_budget:.4f}")
    print(f"Saved: {per_video_csv}")
    print(f"Saved: {summary_txt}")


if __name__ == "__main__":
    main()