from pathlib import Path

TVSUM_FEATURES = Path("data/features_clip/tvsum")
SUMME_FEATURES = Path("data/features_clip/summe")
OUT_PATH = Path("data/splits/cross_dataset/both_all.txt")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

tvsum_ids = sorted({
    p.name.replace("_features.npy", "")
    for p in TVSUM_FEATURES.glob("*_features.npy")
})

summe_ids = sorted({
    p.name.replace("_features.npy", "")
    for p in SUMME_FEATURES.glob("*_features.npy")
})

lines = []
lines += [f"tvsum,{vid}" for vid in tvsum_ids]
lines += [f"summe,{vid}" for vid in summe_ids]

OUT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

print("Saved:", OUT_PATH)
print("TVSum videos:", len(tvsum_ids))
print("SumMe videos:", len(summe_ids))
print("Total:", len(lines))