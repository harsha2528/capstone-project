import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import cv2
from pathlib import Path

VIDEO_DIR = Path(r"D:\Project\data\raw_videos\tvsum")
OUT_DIR = Path("data/frames_2fps/tvsum")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def extract_2fps(video_path, out_dir):
    cap = cv2.VideoCapture(str(video_path))

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    duration = frame_count / fps
    step = 0.5  # 2 FPS → every 0.5 sec

    t = 0.0
    frame_idx = 0

    saved = 0

    while t < duration:
        frame_id = int(t * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)

        ret, frame = cap.read()
        if not ret:
            break

        out_path = out_dir / f"{frame_idx:06d}.jpg"
        cv2.imwrite(str(out_path), frame)

        frame_idx += 1
        saved += 1
        t += step

    cap.release()
    return saved


def main():
    videos = sorted(VIDEO_DIR.glob("*.mp4"))
    print("Videos found:", len(videos))

    for vp in videos:
        vid_id = vp.stem
        out_dir = OUT_DIR / vid_id
        out_dir.mkdir(parents=True, exist_ok=True)

        saved = extract_2fps(vp, out_dir)
        print(f"{vid_id} → {saved} frames")


if __name__ == "__main__":
    main()