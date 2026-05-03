import os
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm
import torch
import open_clip

VIDEO_DIR = r"D:\btech_project\dataset\tvsum50\video"
OUT_DIR = "data/features_clip/tvsum"

FPS_SAMPLE = 1


def extract_1fps_frames(video_path):
    cap = cv2.VideoCapture(video_path)

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frames = []
    secs = []

    sec = 0

    while True:
        frame_index = int(sec * fps)

        if frame_index >= frame_count:
            break

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(frame))
        secs.append(sec)

        sec += 1

    cap.release()

    return frames, np.array(secs)


def main():

    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-L-14", pretrained="openai"
    )

    model = model.to(device)
    model.eval()

    video_paths = list(Path(VIDEO_DIR).glob("*.mp4"))

    print("Videos found:", len(video_paths))

    for video_path in video_paths:

        video_id = video_path.stem

        out_feat = Path(OUT_DIR) / f"{video_id}_features.npy"
        out_secs = Path(OUT_DIR) / f"{video_id}_secs.npy"

        if out_feat.exists():
            print("Skipping existing:", video_id)
            continue

        print("\nProcessing:", video_id)

        frames, secs = extract_1fps_frames(str(video_path))

        feats = []

        with torch.no_grad():

            for img in tqdm(frames):

                img = preprocess(img).unsqueeze(0).to(device)

                f = model.encode_image(img)

                f = f / f.norm(dim=-1, keepdim=True)

                feats.append(f.cpu().numpy())

        feats = np.concatenate(feats)

        np.save(out_feat, feats.astype(np.float32))
        np.save(out_secs, secs)

        print("Saved:", out_feat, "shape:", feats.shape)


if __name__ == "__main__":
    main()