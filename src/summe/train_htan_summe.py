from pathlib import Path
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model_htan import HTAN
from datasets_seq import VideoSeqDataset, collate_pad


# =========================
# MANUAL CONFIG
# =========================
RUN_NAME = "htan_summe_bin_baseline"   # change manually

NUM_HEADS = 2
WINDOW_SIZE = 10
USE_LOCAL = True
USE_GLOBAL = True

BATCH_SIZE = 4
EPOCHS = 50
LR = 1e-4
PATIENCE = 10

FEATURES_DIR = "data/features_clip/summe"
LABELS_DIR = "data/labels/summe_bin"
SPLITS_DIR = "data/splits/summe"
CHECKPOINTS_ROOT = "checkpoints/summe"


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(42)


@torch.no_grad()
def eval_model_global(model, loader, device, thr=0.5):
    model.eval()
    tp = fp = fn = 0

    for x, y, pad_mask, _ in loader:
        x = x.to(device)
        y = y.to(device)
        pad_mask = pad_mask.to(device)

        logits = model(x, mask=pad_mask)
        probs = torch.sigmoid(logits)

        valid_mask = ~pad_mask

        probs = probs[valid_mask]
        yv = y[valid_mask].long()
        pred = (probs >= thr).long()

        tp += int(((pred == 1) & (yv == 1)).sum().item())
        fp += int(((pred == 1) & (yv == 0)).sum().item())
        fn += int(((pred == 0) & (yv == 1)).sum().item())

    p = tp / (tp + fp + 1e-9)
    r = tp / (tp + fn + 1e-9)
    f1 = 2 * p * r / (p + r + 1e-9)
    return p, r, f1, tp, fp, fn


def compute_pos_weight(train_loader, device):
    pos = 0
    neg = 0

    for _, y, pad_mask, _ in train_loader:
        yv = y[~pad_mask]
        pos += int((yv == 1).sum().item())
        neg += int((yv == 0).sum().item())

    pw = neg / max(pos, 1)
    return torch.tensor([pw], dtype=torch.float32, device=device), pos, neg


def make_loaders(features_dir, labels_dir, train_split, val_split, batch_size=4):
    train_ds = VideoSeqDataset(features_dir, labels_dir, train_split)
    val_ds = VideoSeqDataset(features_dir, labels_dir, val_split)

    g = torch.Generator()
    g.manual_seed(42)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_pad,
        generator=g,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_pad,
    )

    return train_ds, val_ds, train_loader, val_loader


def train_one_fold(fold_idx: int):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\n========== FOLD {fold_idx} ==========")
    print("RUN_NAME:", RUN_NAME)
    print("Device:", device)
    print(
        f"heads={NUM_HEADS}, window={WINDOW_SIZE}, "
        f"use_local={USE_LOCAL}, use_global={USE_GLOBAL}, "
        f"batch_size={BATCH_SIZE}, lr={LR}"
    )

    train_split = str(Path(SPLITS_DIR) / f"fold{fold_idx}_train.txt")
    val_split = str(Path(SPLITS_DIR) / f"fold{fold_idx}_val.txt")

    train_ds, val_ds, train_loader, val_loader = make_loaders(
        features_dir=FEATURES_DIR,
        labels_dir=LABELS_DIR,
        train_split=train_split,
        val_split=val_split,
        batch_size=BATCH_SIZE,
    )

    print(f"Train videos: {len(train_ds)}")
    print(f"Val videos:   {len(val_ds)}")

    model = HTAN(
        input_dim=768,
        d_model=768,
        num_heads=NUM_HEADS,
        window_size=WINDOW_SIZE,
        dropout=0.1,
        use_local=USE_LOCAL,
        use_global=USE_GLOBAL,
    ).to(device)

    pos_weight, pos, neg = compute_pos_weight(train_loader, device)
    print(f"Train label counts -> pos={pos}, neg={neg}, pos_weight={float(pos_weight.item()):.4f}")

    loss_fn = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)
    optim = torch.optim.AdamW(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=EPOCHS)

    fold_ckpt_dir = Path(CHECKPOINTS_ROOT) / RUN_NAME / f"fold_{fold_idx}"
    fold_ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = fold_ckpt_dir / "best.pt"
    last_ckpt_path = fold_ckpt_dir / "last.pt"

    best_f1 = -1.0
    bad = 0
    best_epoch = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_valid = 0

        for x, y, pad_mask, _ in train_loader:
            x = x.to(device)
            y = y.to(device)
            pad_mask = pad_mask.to(device)

            optim.zero_grad(set_to_none=True)

            logits = model(x, mask=pad_mask)
            loss_raw = loss_fn(logits, y)

            valid_mask = ~pad_mask
            if valid_mask.sum().item() == 0:
                continue

            loss = loss_raw[valid_mask].mean()

            if not torch.isfinite(loss):
                print("Non-finite loss encountered; skipping batch.")
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()

            n = int(valid_mask.sum().item())
            total_loss += float(loss.item()) * n
            total_valid += n

        scheduler.step()
        train_loss = total_loss / max(total_valid, 1)

        p, r, f1, tp, fp, fn = eval_model_global(model, val_loader, device, thr=0.5)

        print(
            f"Fold {fold_idx} | Epoch {epoch:02d} | "
            f"train_loss={train_loss:.4f} | "
            f"Val P={p:.3f} R={r:.3f} F1={f1:.3f} | "
            f"TP={tp} FP={fp} FN={fn}"
        )

        torch.save(
            {
                "model": model.state_dict(),
                "fold": fold_idx,
                "epoch": epoch,
                "last_val_f1": f1,
                "run_name": RUN_NAME,
                "config": {
                    "input_dim": 768,
                    "d_model": 768,
                    "num_heads": NUM_HEADS,
                    "window_size": WINDOW_SIZE,
                    "dropout": 0.1,
                    "use_local": USE_LOCAL,
                    "use_global": USE_GLOBAL,
                    "lr": LR,
                    "batch_size": BATCH_SIZE,
                    "epochs": EPOCHS,
                    "patience": PATIENCE,
                },
            },
            last_ckpt_path,
        )

        if f1 > best_f1:
            best_f1 = f1
            best_epoch = epoch
            bad = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "fold": fold_idx,
                    "epoch": epoch,
                    "best_val_f1": best_f1,
                    "run_name": RUN_NAME,
                    "config": {
                        "input_dim": 768,
                        "d_model": 768,
                        "num_heads": NUM_HEADS,
                        "window_size": WINDOW_SIZE,
                        "dropout": 0.1,
                        "use_local": USE_LOCAL,
                        "use_global": USE_GLOBAL,
                        "lr": LR,
                        "batch_size": BATCH_SIZE,
                        "epochs": EPOCHS,
                        "patience": PATIENCE,
                    },
                },
                best_ckpt_path,
            )
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"Early stopping on fold {fold_idx}.")
                break

    print(f"Fold {fold_idx} best val F1: {best_f1:.4f} at epoch {best_epoch}")
    print(f"Saved best checkpoint: {best_ckpt_path}")

    return {
        "fold": fold_idx,
        "best_val_f1": best_f1,
        "best_epoch": best_epoch,
        "ckpt_path": str(best_ckpt_path),
    }


def main():
    all_results = []

    for fold_idx in range(1, 6):
        result = train_one_fold(fold_idx=fold_idx)
        all_results.append(result)

    print("\n========== TRAINING SUMMARY ==========")
    for r in all_results:
        print(
            f"Fold {r['fold']} | "
            f"best_val_f1={r['best_val_f1']:.4f} | "
            f"best_epoch={r['best_epoch']} | "
            f"ckpt={r['ckpt_path']}"
        )

    mean_f1 = np.mean([r["best_val_f1"] for r in all_results])
    std_f1 = np.std([r["best_val_f1"] for r in all_results])
    print(f"\nMean best val F1 across folds: {mean_f1:.4f} ± {std_f1:.4f}")


if __name__ == "__main__":
    main()