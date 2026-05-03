import torch
import numpy as np
from PIL import Image
from pathlib import Path
from tqdm import tqdm
import open_clip

# Paths
FRAMES_DIR = Path("data/frames_2fps/summe")
OUT_DIR = Path("data/features_clip/summe")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Load CLIP ViT-L/14
model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-L-14",
    pretrained="openai"
)
model = model.to(DEVICE)
model.eval()


def extract_features_for_video(frame_dir: Path):
    frame_paths = sorted(frame_dir.glob("*.jpg"))  # keep temporal order

    if not frame_paths:
        print(f"[WARNING] No frames found in: {frame_dir}")
        return None, None

    feats = []
    times = []

    for i, fp in enumerate(tqdm(frame_paths, desc=frame_dir.name)):
        try:
            img = Image.open(fp).convert("RGB")
            img = preprocess(img).unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                f = model.encode_image(img)
                f = f / f.norm(dim=-1, keepdim=True)

            feats.append(f.cpu().numpy()[0])

            # 2 fps => one frame every 0.5 sec
            times.append(i * 0.5)

        except Exception as e:
            print(f"[ERROR] Failed on frame {fp}: {e}")

    if len(feats) == 0:
        print(f"[WARNING] No valid features extracted for: {frame_dir.name}")
        return None, None

    feats = np.array(feats, dtype=np.float32)
    times = np.array(times, dtype=np.float32)

    return feats, times


def main():
    if not FRAMES_DIR.exists():
        raise FileNotFoundError(f"Frames directory not found: {FRAMES_DIR}")

    video_dirs = sorted([p for p in FRAMES_DIR.iterdir() if p.is_dir()])
    print("Videos found:", len(video_dirs))

    for vd in video_dirs:
        vid = vd.name  # SumMe uses actual video names, including spaces

        feats, times = extract_features_for_video(vd)

        if feats is None or times is None:
            print(f"[SKIP] {vid}")
            continue

        print(f"{vid}: features={feats.shape}, times={times.shape}")

        np.save(OUT_DIR / f"{vid}_features.npy", feats)
        np.save(OUT_DIR / f"{vid}_times.npy", times)

    print("Done.")


if __name__ == "__main__":
    main()