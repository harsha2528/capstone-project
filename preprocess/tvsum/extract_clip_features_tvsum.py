import torch
import numpy as np
from PIL import Image
from pathlib import Path
from tqdm import tqdm
import open_clip

# Paths
FRAMES_DIR = Path("data/frames_2fps/tvsum")
OUT_DIR = Path("data/features_clip/tvsum")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Load CLIP
model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-L-14", pretrained="openai"
)
model = model.to(DEVICE)
model.eval()


def extract_features_for_video(frame_dir):
    frame_paths = sorted(frame_dir.glob("*.jpg"))  # CRITICAL: sorted

    feats = []
    times = []

    for i, fp in enumerate(tqdm(frame_paths, desc=frame_dir.name)):
        img = Image.open(fp).convert("RGB")
        img = preprocess(img).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            f = model.encode_image(img)
            f = f / f.norm(dim=-1, keepdim=True)

        feats.append(f.cpu().numpy()[0])

        #  correct time 2 fps
        times.append(i * 0.5)

    feats = np.array(feats, dtype=np.float32)
    times = np.array(times, dtype=np.float32)

    return feats, times


def main():
    video_dirs = sorted([p for p in FRAMES_DIR.iterdir() if p.is_dir()])
    print("Videos found:", len(video_dirs))

    for vd in video_dirs:
        vid = vd.name

        feats, times = extract_features_for_video(vd)

        print(f"{vid}: shape={feats.shape}")

        np.save(OUT_DIR / f"{vid}_features.npy", feats)
        np.save(OUT_DIR / f"{vid}_times.npy", times)


if __name__ == "__main__":
    main()