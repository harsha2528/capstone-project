import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from datasets_seq import VideoSeqDataset, collate_pad
from model_htan import HTAN

# =========================================================
# RUN / ABLATION CONFIG
# =========================================================
RUN_NAME = "htan_summe_baseline"

# HTAN ablation controls
NUM_HEADS = 2
WINDOW_SIZE = 10
USE_LOCAL = True
USE_GLOBAL = True

# =========================================================
# DATA / PATHS
# =========================================================
FEATURES_DIR = Path("data/features_clip/summe")
LABELS_DIR = Path("data/labels/summe")
SPLITS_DIR = Path("data/splits/summe")

CHECKPOINTS_ROOT = Path("checkpoints/summe")
RUN_DIR = CHECKPOINTS_ROOT / RUN_NAME

# =========================================================
# TRAINING CONFIG
# =========================================================
N_FOLDS = 5
BATCH_SIZE = 4
EPOCHS = 50
LR = 1e-4
PATIENCE = 10
SEED = 42

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =========================================================
# REPRODUCIBILITY
# =========================================================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =========================================================
# METRICS
# =========================================================
@torch.no_grad()
def compute_binary_f1_from_soft_targets(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    pred_thr: float = 0.5,
    gt_thr: float = 0.5,
):
    """
    Train with soft labels in [0,1], but report thresholded F1 for monitoring.
    mask convention from dataset:
      True  = pad
      False = real token
    """
    probs = torch.sigmoid(logits)

    pred = (probs >= pred_thr).float()
    gt = (targets >= gt_thr).float()

    valid = (~mask).float()
    pred = pred * valid
    gt = gt * valid

    tp = (pred * gt).sum().item()
    fp = (pred * (1.0 - gt)).sum().item()
    fn = ((1.0 - pred) * gt).sum().item()

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    return precision, recall, f1, tp, fp, fn


# =========================================================
# TRAIN / VALIDATE
# =========================================================
def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0.0
    total_count = 0

    for feats, labels, mask, _names in loader:
        feats = feats.to(DEVICE)
        labels = labels.to(DEVICE)
        mask = mask.to(DEVICE)

        optimizer.zero_grad()

        logits = model(feats, mask=mask)          # [B, T]
        loss_all = criterion(logits, labels)      # [B, T]

        valid_mask = (~mask).float()
        loss = (loss_all * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * feats.size(0)
        total_count += feats.size(0)

    return total_loss / max(total_count, 1)


@torch.no_grad()
def validate_one_epoch(model, loader, criterion, pred_thr=0.5, gt_thr=0.5):
    model.eval()

    total_loss = 0.0
    total_count = 0

    agg_tp = 0.0
    agg_fp = 0.0
    agg_fn = 0.0

    for feats, labels, mask, _names in loader:
        feats = feats.to(DEVICE)
        labels = labels.to(DEVICE)
        mask = mask.to(DEVICE)

        logits = model(feats, mask=mask)
        loss_all = criterion(logits, labels)

        valid_mask = (~mask).float()
        loss = (loss_all * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)

        total_loss += loss.item() * feats.size(0)
        total_count += feats.size(0)

        _, _, _, tp, fp, fn = compute_binary_f1_from_soft_targets(
            logits, labels, mask, pred_thr=pred_thr, gt_thr=gt_thr
        )
        agg_tp += tp
        agg_fp += fp
        agg_fn += fn

    precision = agg_tp / (agg_tp + agg_fp + 1e-8)
    recall = agg_tp / (agg_tp + agg_fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    return total_loss / max(total_count, 1), precision, recall, f1, agg_tp, agg_fp, agg_fn


# =========================================================
# MAIN
# =========================================================
def main():
    set_seed(SEED)
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print("RUN CONFIG")
    print("=" * 100)
    print(f"RUN_NAME    : {RUN_NAME}")
    print(f"FEATURES_DIR: {FEATURES_DIR}")
    print(f"LABELS_DIR  : {LABELS_DIR}")
    print(f"SPLITS_DIR  : {SPLITS_DIR}")
    print(f"RUN_DIR     : {RUN_DIR}")
    print(f"DEVICE      : {DEVICE}")
    print(f"NUM_HEADS   : {NUM_HEADS}")
    print(f"WINDOW_SIZE : {WINDOW_SIZE}")
    print(f"USE_LOCAL   : {USE_LOCAL}")
    print(f"USE_GLOBAL  : {USE_GLOBAL}")
    print("=" * 100)

    for fold in range(1, N_FOLDS + 1):
        print("\n" + "=" * 100)
        print(f"FOLD {fold}")
        print("=" * 100)

        train_ds = VideoSeqDataset(
            str(FEATURES_DIR),
            str(LABELS_DIR),
            str(SPLITS_DIR / f"fold{fold}_train.txt"),
        )
        val_ds = VideoSeqDataset(
            str(FEATURES_DIR),
            str(LABELS_DIR),
            str(SPLITS_DIR / f"fold{fold}_val.txt"),
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0,
            collate_fn=collate_pad,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_pad,
        )

        model = HTAN(
            input_dim=768,
            d_model=768,
            num_heads=NUM_HEADS,
            window_size=WINDOW_SIZE,
            dropout=0.1,
            use_local=USE_LOCAL,
            use_global=USE_GLOBAL,
        ).to(DEVICE)

        optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
        criterion = nn.BCEWithLogitsLoss(reduction="none")

        best_val_loss = float("inf")
        best_epoch = -1
        bad_epochs = 0

        fold_dir = RUN_DIR / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        best_ckpt = fold_dir / "best.pt"
        last_ckpt = fold_dir / "last.pt"

        for epoch in range(1, EPOCHS + 1):
            train_loss = train_one_epoch(model, train_loader, optimizer, criterion)
            val_loss, val_p, val_r, val_f1, tp, fp, fn = validate_one_epoch(
                model, val_loader, criterion, pred_thr=0.5, gt_thr=0.5
            )

            print(
                f"Fold {fold} | Epoch {epoch:02d} | "
                f"train_loss={train_loss:.4f} | "
                f"val_loss={val_loss:.4f} | "
                f"Val P={val_p:.3f} R={val_r:.3f} F1={val_f1:.3f} | "
                f"TP={tp:.0f} FP={fp:.0f} FN={fn:.0f}"
            )

            torch.save(
                {
                    "fold": fold,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "last_val_loss": val_loss,
                    "last_val_f1": val_f1,
                    "run_name": RUN_NAME,
                    "num_heads": NUM_HEADS,
                    "window_size": WINDOW_SIZE,
                    "use_local": USE_LOCAL,
                    "use_global": USE_GLOBAL,
                },
                last_ckpt,
            )

            # BEST CHECKPOINT = LOWEST VAL LOSS
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                bad_epochs = 0

                torch.save(
                    {
                        "fold": fold,
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_val_loss": best_val_loss,
                        "val_f1_at_best_loss": val_f1,
                        "run_name": RUN_NAME,
                        "num_heads": NUM_HEADS,
                        "window_size": WINDOW_SIZE,
                        "use_local": USE_LOCAL,
                        "use_global": USE_GLOBAL,
                    },
                    best_ckpt,
                )
            else:
                bad_epochs += 1

            if bad_epochs >= PATIENCE:
                print(
                    f"Early stopping at epoch {epoch}. "
                    f"Best epoch: {best_epoch}, best val_loss={best_val_loss:.4f}"
                )
                break

        print(f"[FOLD {fold}] Best epoch={best_epoch}, best val_loss={best_val_loss:.4f}")

    print("\nTraining complete.")


if __name__ == "__main__":
    main()