from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

class VideoSeqDataset(Dataset):
    def __init__(self, features_dir, labels_dir, split_txt):
        self.features_dir = Path(features_dir)
        self.labels_dir = Path(labels_dir)
        self.video_ids = [l.strip() for l in Path(split_txt).read_text().splitlines() if l.strip()]

    def __len__(self):
        return len(self.video_ids)

    def __getitem__(self, idx):
        vid = self.video_ids[idx]
        x = np.load(self.features_dir / f"{vid}_features.npy").astype(np.float32)  # (T,768)
        y = np.load(self.labels_dir / f"{vid}_labels.npy").astype(np.float32)
        y = np.clip(y, 0, 1)     # (T,)
        return torch.from_numpy(x), torch.from_numpy(y), vid

def collate_pad(batch):
    xs, ys, vids = zip(*batch)
    lengths = [x.shape[0] for x in xs]
    maxT = max(lengths)

    B = len(xs)
    D = xs[0].shape[1]

    x_pad = torch.zeros((B, maxT, D), dtype=torch.float32)
    y_pad = torch.zeros((B, maxT), dtype=torch.float32)
    mask = torch.ones((B, maxT), dtype=torch.bool)  # True = pad

    for i, (x, y) in enumerate(zip(xs, ys)):
        T = x.shape[0]
        x_pad[i, :T] = x
        y_pad[i, :T] = y
        mask[i, :T] = False  # False = real token

    return x_pad, y_pad, mask, vids