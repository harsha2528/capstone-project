import time
import csv
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from model_htan import HTAN
from datasets_seq import VideoSeqDataset, collate_pad

# ================= CONFIG =================
RUN_NAME = "htan_summe_bin_baseline"

NUM_HEADS = 2
WINDOW_SIZE = 10
USE_LOCAL = True
USE_GLOBAL = True

BATCH_SIZE = 1

FEATURES_DIR = Path("data/features_clip/summe")
LABELS_DIR = Path("data/labels/summe_bin")
SPLITS_DIR = Path("data/splits/summe")
CKPTS_DIR = Path("checkpoints/summe") / RUN_NAME
OUT_ROOT = Path("outputs/summe_eval_5fold") / RUN_NAME

OUT_ROOT.mkdir(parents=True, exist_ok=True)

THR = 0.5
BUDGET_RATIO = 0.15

W_FLOW = 0.4
W_DIV = 0.3
W_COV = 0.3


# ================= RANKING =================
def spearman_rho(a, b):
    return np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1]


def kendall_tau(a, b):
    n = len(a)
    c = d = 0
    for i in range(n):
        for j in range(i+1, n):
            prod = (a[i]-a[j])*(b[i]-b[j])
            if prod > 0: c += 1
            elif prod < 0: d += 1
    denom = n*(n-1)/2
    return 0 if denom == 0 else (c-d)/denom


# ================= SCS =================
def compute_scs(features, sel):
    if len(sel) < 2:
        return 0.0, 0.0, 0.0, 0.0

    X = features[sel]
    flow = np.mean(np.sum(X[:-1] * X[1:], axis=1))
    div = np.mean(1 - (X @ X.T)[np.triu_indices(len(sel), 1)])
    cov = np.mean(np.max(features @ X.T, axis=1))

    scs = W_FLOW*flow + W_DIV*div + W_COV*cov
    return scs, flow, div, cov


# ================= KNAPSACK =================
def knapsack(scores, budget):
    idx = np.argsort(scores)[::-1]
    return idx[:budget]


# ================= MODEL =================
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


# ================= EVAL =================
def evaluate_one_fold(fold):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\n========== FOLD {fold} ==========")

    split = SPLITS_DIR / f"fold{fold}_test.txt"
    ckpt = CKPTS_DIR / f"fold_{fold}" / "best.pt"

    ds = VideoSeqDataset(FEATURES_DIR, LABELS_DIR, str(split))
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_pad)

    model = build_model(device)
    model.load_state_dict(torch.load(ckpt, map_location=device)["model"])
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

        tp = ((pred_bin==1)&(gt_bin==1)).sum()
        fp = ((pred_bin==1)&(gt_bin==0)).sum()
        fn = ((pred_bin==0)&(gt_bin==1)).sum()

        TP += tp; FP += fp; FN += fn

        tau = kendall_tau(gt, probs)
        rho = spearman_rho(gt, probs)

        budget = int(len(probs)*BUDGET_RATIO)
        sel = knapsack(probs, budget)

        scs, flow, div, cov = compute_scs(x[0][~mask[0]].cpu().numpy(), sel)

        budget_used = len(sel)/len(probs)

        f1_v = (2*tp)/(2*tp+fp+fn+1e-9)

        rows.append({
            "run_name": RUN_NAME,
            "fold": fold,
            "video_id": vid,
            "f1_video": f1_v,
            "kendall_tau": tau,
            "spearman_rho": rho,
            "scs": scs,
            "flow": flow,
            "diversity": div,
            "coverage": cov,
            "time_sec": t1-t0,
            "budget_ratio_used": budget_used,
        })

        times.append(t1-t0)
        taus.append(tau)
        rhos.append(rho)
        scs_list.append(scs)
        budgets.append(budget_used)

        print(f"[{RUN_NAME} | Fold {fold} | {vid}] "
              f"F1v={f1_v:.3f} Tau={tau:.3f} Rho={rho:.3f} "
              f"SCS={scs:.3f} Budget={budget_used:.3f} Time={t1-t0:.3f}s")

    precision = TP/(TP+FP+1e-9)
    recall = TP/(TP+FN+1e-9)
    f1 = 2*precision*recall/(precision+recall+1e-9)

    summary = {
        "run_name": RUN_NAME,
        "fold": fold,
        "videos": len(rows),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "kendall_tau": np.mean(taus),
        "spearman_rho": np.mean(rhos),
        "scs": np.mean(scs_list),
        "time_sec": np.mean(times),
        "budget_ratio_used": np.mean(budgets),
    }

    # save per-video CSV
    csv_path = OUT_ROOT / f"fold{fold}_per_video.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    return summary, rows


# ================= MAIN =================
def main():
    fold_results = []
    all_rows = []

    for f in range(1,6):
        s, r = evaluate_one_fold(f)
        fold_results.append(s)
        all_rows.extend(r)

    # save fold summaries
    fold_csv = OUT_ROOT / "all_fold_summaries.csv"
    with open(fold_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fold_results[0].keys())
        writer.writeheader()
        writer.writerows(fold_results)

    # save all videos
    merged_csv = OUT_ROOT / "all_videos_5fold.csv"
    with open(merged_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)

    # final stats
    mean_f1 = np.mean([x["f1"] for x in fold_results])
    std_f1 = np.std([x["f1"] for x in fold_results])

    mean_tau = np.mean([x["kendall_tau"] for x in fold_results])
    std_tau = np.std([x["kendall_tau"] for x in fold_results])

    mean_rho = np.mean([x["spearman_rho"] for x in fold_results])
    std_rho = np.std([x["spearman_rho"] for x in fold_results])

    mean_scs = np.mean([x["scs"] for x in fold_results])
    std_scs = np.std([x["scs"] for x in fold_results])

    mean_time = np.mean([x["time_sec"] for x in fold_results])
    mean_budget = np.mean([x["budget_ratio_used"] for x in fold_results])

    # save final summary
    final_txt = OUT_ROOT / "final_5fold_summary.txt"
    final_txt.write_text(
        f"SumMe 5-Fold Evaluation Summary\n"
        f"RUN_NAME={RUN_NAME}\n"
        f"Folds=5\n"
        f"THR={THR}\n"
        f"BUDGET_RATIO={BUDGET_RATIO}\n\n"
        f"F1 mean±std = {mean_f1:.4f} ± {std_f1:.4f}\n"
        f"Kendall tau mean±std = {mean_tau:.4f} ± {std_tau:.4f}\n"
        f"Spearman rho mean±std = {mean_rho:.4f} ± {std_rho:.4f}\n"
        f"SCS mean±std = {mean_scs:.4f} ± {std_scs:.4f}\n"
        f"Avg time/video = {mean_time:.4f}s\n"
        f"Avg budget used = {mean_budget:.4f}\n"
    )

    print("\n========== FINAL 5-FOLD SUMMARY ==========")
    print(f"RUN_NAME = {RUN_NAME}")
    print(f"F1 mean±std = {mean_f1:.4f} ± {std_f1:.4f}")
    print(f"Kendall tau mean±std = {mean_tau:.4f} ± {std_tau:.4f}")
    print(f"Spearman rho mean±std = {mean_rho:.4f} ± {std_rho:.4f}")
    print(f"SCS mean±std = {mean_scs:.4f} ± {std_scs:.4f}")
    print(f"Avg time/video = {mean_time:.4f}s")
    print(f"Avg budget used = {mean_budget:.4f}")
    print(f"Saved: {final_txt}")


if __name__ == "__main__":
    main()