import os
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ---------- Dataset ----------
class TVSumFrameDataset(Dataset):
    """
    Returns per-second samples across all videos:
      x: (768,)
      y: (1,)
    """
    def __init__(self, features_dir, labels_dir, split_txt):
        self.features_dir = Path(features_dir)
        self.labels_dir = Path(labels_dir)

        video_ids = [line.strip() for line in Path(split_txt).read_text().splitlines() if line.strip()]
        self.samples = []  # (video_id, t_index)

        for vid in video_ids:
            feat_path = self.features_dir / f"{vid}_features.npy"
            lab_path = self.labels_dir / f"{vid}_labels.npy"
            if not feat_path.exists() or not lab_path.exists():
                raise FileNotFoundError(f"Missing for {vid}: {feat_path} or {lab_path}")

            feats = np.load(feat_path)   # (T,768)
            labs = np.load(lab_path)     # (T,)
            if len(feats) != len(labs):
                raise RuntimeError(f"Length mismatch {vid}: feats={len(feats)} labs={len(labs)}")

            for t in range(len(labs)):
                self.samples.append((vid, t))

        # Cache arrays for fast access
        self._feats_cache = {}
        self._labs_cache = {}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        vid, t = self.samples[idx]

        if vid not in self._feats_cache:
            self._feats_cache[vid] = np.load(self.features_dir / f"{vid}_features.npy").astype(np.float32)
            self._labs_cache[vid] = np.load(self.labels_dir / f"{vid}_labels.npy").astype(np.int64)

        x = self._feats_cache[vid][t]            # (768,)
        y = self._labs_cache[vid][t]             # scalar

        return torch.from_numpy(x), torch.tensor([float(y)], dtype=torch.float32)

# ---------- Model ----------
class ClipMLP(nn.Module):
    def __init__(self, in_dim=768, hid=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hid, 1)
        )

    def forward(self, x):
        return self.net(x)  # logits

# ---------- Metrics ----------
@torch.no_grad()
def compute_prf1(logits, y_true, thr=0.5):
    probs = torch.sigmoid(logits).cpu().numpy().reshape(-1)
    y = y_true.cpu().numpy().reshape(-1)

    y_pred = (probs >= thr).astype(np.int64)

    tp = int(((y_pred == 1) & (y == 1)).sum())
    fp = int(((y_pred == 1) & (y == 0)).sum())
    fn = int(((y_pred == 0) & (y == 1)).sum())

    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    return precision, recall, f1

# ---------- Train/Eval ----------
def train_one_epoch(model, loader, optim, device):
    model.train()
    loss_fn = nn.BCEWithLogitsLoss()

    total_loss = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optim.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        optim.step()
        total_loss += float(loss.item()) * x.size(0)

    return total_loss / len(loader.dataset)

@torch.no_grad()
def eval_model(model, loader, device):
    model.eval()
    all_logits, all_y = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        all_logits.append(logits.detach().cpu())
        all_y.append(y.detach().cpu())

    all_logits = torch.cat(all_logits, dim=0)
    all_y = torch.cat(all_y, dim=0)
    p, r, f1 = compute_prf1(all_logits, all_y, thr=0.5)
    return p, r, f1

def main():
    # ---- paths ----
    features_dir = "data/features_clip/tvsum"
    labels_dir = "data/labels/tvsum"
    train_split = "data/splits/tvsum_train.txt"
    test_split = "data/splits/tvsum_test.txt"
    out_ckpt = "checkpoints/clip_baseline_tvsum.pth"

    # ---- loaders ----
    train_ds = TVSumFrameDataset(features_dir, labels_dir, train_split)
    test_ds  = TVSumFrameDataset(features_dir, labels_dir, test_split)

    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, num_workers=0)
    test_loader  = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=0)

    # ---- model ----
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ClipMLP().to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-4)

    best_f1 = -1.0
    for epoch in range(1, 21):  # start with 20 epochs for baseline
        tr_loss = train_one_epoch(model, train_loader, optim, device)
        p, r, f1 = eval_model(model, test_loader, device)

        print(f"Epoch {epoch:02d} | loss={tr_loss:.4f} | P={p:.3f} R={r:.3f} F1={f1:.3f}")

        if f1 > best_f1:
            best_f1 = f1
            Path(out_ckpt).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict()}, out_ckpt)

    print("Best F1:", best_f1)
    print("Saved best ckpt:", out_ckpt)

if __name__ == "__main__":
    main()