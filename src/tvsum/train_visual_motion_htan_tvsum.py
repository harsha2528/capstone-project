"""
HTAN Training Script (TVSum) — stable (no NaNs), class-imbalance aware, correct global evaluation.

Matches requirement form defaults:
- Local attention window: 10
- Heads: 2
- Dropout: 0.1
- Loss: BCE (with pos_weight for imbalance)
- Optimizer: AdamW (lr=5e-5 by default, safer)
- Scheduler: CosineAnnealing
- Epochs: 50
- Batch size: 4
- Early stopping: patience=10

Expected folder layout:
data/features_clip/tvsum/<video_id>_features.npy   (T,768) float32
data/labels/tvsum/<video_id>_labels.npy           (T,)    int/float (0/1)
data/splits/tvsum_train.txt
data/splits/tvsum_test.txt

Also requires:
src/model_htan.py (with HTAN class)
src/datasets_seq.py (VideoSeqDataset + collate_pad)

Run:
  python src/train_htan_tvsum.py
"""

from pathlib import Path
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model_htan import HTAN
from datasets_seq import VideoSeqDataset, collate_pad

def set_seed(seed=42):
    random.seed(42)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    #reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

@torch.no_grad()
def eval_model_global(model, loader, device, thr=0.5):
    """Aggregate TP/FP/FN over entire test set then compute P/R/F1 once."""
    model.eval()
    tp = fp = fn = 0

    for x, y, mask, _ in loader:
        x = x.to(device)
        y = y.to(device)
        mask = mask.to(device)

        logits = model(x, key_padding_mask=mask)   # (B,T)
        probs = torch.sigmoid(logits)

        probs = probs[~mask]                       # (N,)
        yv = y[~mask].long()                       # (N,)
        pred = (probs >= thr).long()

        tp += int(((pred == 1) & (yv == 1)).sum().item())
        fp += int(((pred == 1) & (yv == 0)).sum().item())
        fn += int(((pred == 0) & (yv == 1)).sum().item())

    p = tp / (tp + fp + 1e-9)
    r = tp / (tp + fn + 1e-9)
    f1 = 2 * p * r / (p + r + 1e-9)
    return p, r, f1, tp, fp, fn


def compute_pos_weight(train_loader, device):
    """Compute pos_weight = neg/pos from the padded batches (ignoring padding)."""
    pos = 0
    neg = 0
    for _, y, mask, _ in train_loader:
        yv = y[~mask]  # valid positions
        pos += int((yv == 1).sum().item())
        neg += int((yv == 0).sum().item())

    pw = (neg / max(pos, 1))
    return torch.tensor([pw], dtype=torch.float32, device=device), pos, neg


def main():
    # -------- paths --------
    NUM_HEADS = 2
    USE_LOCAL=True
    USE_GLOBAL=True
    D_MODEL= 768
    INPUT_DIM = 769
    RUN_NAME = f"htan_visual_motion_tvsum"
    
    features_dir = "data/features_visual_motion/tvsum"
    labels_dir = "data/labels/tvsum"
    train_split = "data/splits/tvsum_train.txt"
    test_split = "data/splits/tvsum_test.txt"
    out_ckpt = Path(f"checkpoints/{RUN_NAME}.pth")
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)

    # -------- device --------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    # -------- data --------
    train_ds = VideoSeqDataset(features_dir, labels_dir, train_split)
    test_ds = VideoSeqDataset(features_dir, labels_dir, test_split)
    
    g = torch.Generator()
    g.manual_seed(42)
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=0, collate_fn=collate_pad,generator=g)
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False, num_workers=0, collate_fn=collate_pad)

    # -------- model --------
    model = HTAN(d_model=D_MODEL,input_dim=INPUT_DIM, num_heads=NUM_HEADS, dropout=0.1, window_size=10, max_len=5000,use_local=USE_LOCAL,use_global=USE_GLOBAL).to(device)

    # -------- loss (imbalance aware) --------
    pos_weight, pos, neg = compute_pos_weight(train_loader, device)
    print(f"Train label counts -> pos={pos}, neg={neg}, pos_weight={float(pos_weight.item()):.4f}")

    loss_fn = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)

    # -------- optim/sched --------
    lr = 1e-4
    optim = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=50)

    # -------- training loop --------
    best_f1 = -1.0
    patience = 10
    bad = 0

    for epoch in range(1, 51):
        model.train()
        total_loss = 0.0
        total_valid = 0

        for x, y, mask, _ in train_loader:
            x = x.to(device)
            y = y.to(device)
            mask = mask.to(device)

            optim.zero_grad(set_to_none=True)

            logits = model(x, key_padding_mask=mask)   # (B,T)
            loss_raw = loss_fn(logits, y)              # (B,T)

            valid = ~mask
            if valid.sum().item() == 0:
                continue

            loss = loss_raw[valid].mean()
            if not torch.isfinite(loss):
                print("Non-finite loss encountered; skipping batch.")
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()

            n = int(valid.sum().item())
            total_loss += float(loss.item()) * n
            total_valid += n

        scheduler.step()

        train_loss = total_loss / max(total_valid, 1)

        # -------- eval (global aggregation) --------
        p, r, f1, tp, fp, fn = eval_model_global(model, test_loader, device, thr=0.5)

        print(f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | "
              f"P={p:.3f} R={r:.3f} F1={f1:.3f} | TP={tp} FP={fp} FN={fn}")

        if f1 > best_f1:
            best_f1 = f1
            bad = 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "best_f1": best_f1},out_ckpt)
        else:
            bad += 1
            if bad >= patience:
                print("Early stopping.")
                break

    print("Best F1:", best_f1)
    print("Saved best ckpt:", out_ckpt)


if __name__ == "__main__":
    main()
