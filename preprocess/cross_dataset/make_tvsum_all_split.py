from pathlib import Path

FEATURES_DIR = Path("data/features_clip/tvsum")
OUT_PATH = Path("data/splits/cross_dataset/tvsum_all.txt")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

video_ids = sorted({
    p.name.replace("_features.npy", "")
    for p in FEATURES_DIR.glob("*_features.npy")
})

OUT_PATH.write_text("\n".join(video_ids) + "\n", encoding="utf-8")

print("Saved:", OUT_PATH)
print("Videos:", len(video_ids))