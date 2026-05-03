import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

VIDEO_DIR = Path(r"D:\btech_project\Project\data\raw_videos\tvsum")
OUT_DIR = Path("data/features_motion/tvsum")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_motion_per_second(video_path: str):
    cap = cv2.VideoCapture(video_path)

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0 or frame_count <= 1:
        cap.release()
        return np.zeros((0, 1), dtype=np.float32), np.zeros((0,), dtype=np.int32)

    duration_sec = int(np.ceil(frame_count / fps))

    motion_scores = []
    secs = []

    prev_gray = None

    for sec in range(duration_sec):
        start_idx = int(sec * fps)
        end_idx = int(min((sec + 1) * fps, frame_count))

        sec_flows = []

        prev_gray = None

        for frame_idx in range(start_idx, end_idx):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if prev_gray is not None:
                flow = cv2.calcOpticalFlowFarneback(
                    prev_gray, gray, None,
                    pyr_scale=0.5,
                    levels=3,
                    winsize=15,
                    iterations=3,
                    poly_n=5,
                    poly_sigma=1.2,
                    flags=0
                )
                mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
                sec_flows.append(float(np.mean(mag)))

            prev_gray = gray

        if len(sec_flows) == 0:
            motion_scores.append(0.0)
        else:
            motion_scores.append(float(np.mean(sec_flows)))

        secs.append(sec)

    cap.release()

    motion_scores = np.array(motion_scores, dtype=np.float32).reshape(-1, 1)
    secs = np.array(secs, dtype=np.int32)

    # normalize 0-1 per video
    mn, mx = motion_scores.min(), motion_scores.max()
    if mx - mn > 1e-8:
        motion_scores = (motion_scores - mn) / (mx - mn)
    else:
        motion_scores[:] = 0.0

    return motion_scores, secs


def main():
    video_paths = sorted(VIDEO_DIR.glob("*.mp4"))
    print("Videos found:", len(video_paths))

    for vp in tqdm(video_paths, desc="Extracting motion"):
        video_id = vp.stem
        out_feat = OUT_DIR / f"{video_id}_motion.npy"
        out_secs = OUT_DIR / f"{video_id}_secs.npy"

        if out_feat.exists() and out_secs.exists():
            continue

        motion, secs = extract_motion_per_second(str(vp))
        np.save(out_feat, motion)
        np.save(out_secs, secs)

    print("Saved motion features to:", OUT_DIR)


if __name__ == "__main__":
    main()