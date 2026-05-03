import numpy as np
from pathlib import Path

videos = [
    "Excavators river crossing",
    "Kids_playing_in_leaves",
    "Statue of Liberty",
]

for vid in videos:
    y = np.load(Path("data/labels/summe") / f"{vid}_labels.npy")
    print(vid)
    print("min =", y.min(), "max =", y.max(), "mean =", y.mean())
    print("first20 =", y[:20])
    print("-" * 60)