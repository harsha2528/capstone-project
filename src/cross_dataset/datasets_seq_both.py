from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


class VideoSeqDatasetBoth(Dataset):
    def __init__(
        self,
        tvsum_features_dir,
        tvsum_labels_dir,
        summe_features_dir,
        summe_labels_dir,
        split_txt,
    ):
        self.tvsum_features_dir = Path(tvsum_features_dir)
        self.tvsum_labels_dir = Path(tvsum_labels_dir)
        self.summe_features_dir = Path(summe_features_dir)
        self.summe_labels_dir = Path(summe_labels_dir)

        self.items = []
        for line in Path(split_txt).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            ds_name, vid = line.split(",", 1)
            self.items.append((ds_name.strip(), vid.strip()))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        ds_name, vid = self.items[idx]

        if ds_name == "tvsum":
            x = np.load(self.tvsum_features_dir / f"{vid}_features.npy").astype(np.float32)
            y = np.load(self.tvsum_labels_dir / f"{vid}_labels.npy").astype(np.float32)
        elif ds_name == "summe":
            x = np.load(self.summe_features_dir / f"{vid}_features.npy").astype(np.float32)
            y = np.load(self.summe_labels_dir / f"{vid}_labels.npy").astype(np.float32)
        else:
            raise ValueError(f"Unknown dataset name: {ds_name}")

        y = np.clip(y, 0, 1)
        return torch.from_numpy(x), torch.from_numpy(y), f"{ds_name}:{vid}"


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
        mask[i, :T] = False  # False = real

    return x_pad, y_pad, mask, vids