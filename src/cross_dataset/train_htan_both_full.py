from pathlib import Path
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model_htan import HTAN
from datasets_seq_both import VideoSeqDatasetBoth, collate_pad

# =========================
# MANUAL CONFIG
# =========================
RUN_NAME = "htan_both_full"

NUM_HEADS = 2
WINDOW_SIZE = 10
USE_LOCAL = True
USE_GLOBAL = True

BATCH_SIZE = 4
EPOCHS = 50
LR = 1e-4
PATIENCE = 10

TVSUM_FEATURES_DIR = "data/features_clip/tvsum"
TVSUM_LABELS_DIR = "data/labels/tvsum"

SUMME_FEATURES_DIR = "data/features_clip/summe"
SUMME_LABELS_DIR = "data/labels/summe_bin"

SPLIT_FILE = "data/splits/cross_dataset/both_all.txt"
CHECKPOINTS_ROOT = "checkpoints/cross_dataset"


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(42)


def make_loader(split_txt, batch_size=4, shuffle=True):
    ds = VideoSeqDatasetBoth(
        tvsum_features_dir=TVSUM_FEATURES_DIR,
        tvsum_labels_dir=TVSUM_LABELS_DIR,
        summe_features_dir=SUMME_FEATURES_DIR,
        summe_labels_dir=SUMME_LABELS_DIR,
        split_txt=split_txt,
    )

    g = torch.Generator()
    g.manual_seed(42)

    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        collate_fn=collate_pad,
        generator=g if shuffle else None,
    )
    return ds, loader


def compute_pos_weight(loader, device):
    pos = 0
    neg = 0

    for _, y, pad_mask, _ in loader:
        yv = y[~pad_mask]
        pos += int((yv == 1).sum().item())
        neg += int((yv == 0).sum().item())

    pw = neg / max(pos, 1)
    return torch.tensor([pw], dtype=torch.float32, device=device), pos, neg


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


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("========== TRAIN ON TVSUM + SUMME ==========")
    print("RUN_NAME:", RUN_NAME)
    print("Device:", device)
    print(
        f"heads={NUM_HEADS}, window={WINDOW_SIZE}, "
        f"use_local={USE_LOCAL}, use_global={USE_GLOBAL}, "
        f"batch_size={BATCH_SIZE}, lr={LR}"
    )

    train_ds, train_loader = make_loader(SPLIT_FILE, batch_size=BATCH_SIZE, shuffle=True)
    val_ds, val_loader = make_loader(SPLIT_FILE, batch_size=BATCH_SIZE, shuffle=False)

    print(f"Train videos: {len(train_ds)}")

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

    run_dir = Path(CHECKPOINTS_ROOT) / RUN_NAME
    run_dir.mkdir(parents=True, exist_ok=True)

    best_ckpt_path = run_dir / "best.pt"
    last_ckpt_path = run_dir / "last.pt"

    best_f1 = -1.0
    best_epoch = 0
    bad = 0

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
            f"Epoch {epoch:02d} | "
            f"train_loss={train_loss:.4f} | "
            f"P={p:.3f} R={r:.3f} F1={f1:.3f} | "
            f"TP={tp} FP={fp} FN={fn}"
        )

        torch.save(
            {
                "model": model.state_dict(),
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
                print("Early stopping.")
                break

    print(f"\nBest F1 = {best_f1:.4f} at epoch {best_epoch}")
    print(f"Saved best checkpoint: {best_ckpt_path}")


if __name__ == "__main__":
    main()