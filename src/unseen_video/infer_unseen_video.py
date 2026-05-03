import time
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt
import open_clip

from model_htan_new import HTAN


# =========================
# MANUAL CONFIG
# =========================
VIDEO_PATH = Path(r"data/raw_videos/unseen/oil.mp4")   # change this
CKPT_PATH = Path(r"checkpoints/tvsum/fold1/best_htan.pth")  # change this
OUT_DIR = Path("outputs/unseen_inference/budget")

SAMPLE_FPS = 2.0
BUDGET_RATIO = 0.15
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

OUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# MODEL LOADING
# =========================
def load_htan_model(ckpt_path: Path, device: str):
    ckpt = torch.load(ckpt_path, map_location=device)

    if isinstance(ckpt, dict) and "config" in ckpt:
        cfg = ckpt["config"]
        input_dim = cfg.get("input_dim", 768)
        d_model = cfg.get("d_model", 768)
        num_heads = cfg.get("num_heads", 2)
        window_size = cfg.get("window_size", 10)
        dropout = cfg.get("dropout", 0.1)
        use_local = cfg.get("use_local", True)
        use_global = cfg.get("use_global", True)
    else:
        input_dim = 768
        d_model = 768
        num_heads = 2
        window_size = 10
        dropout = 0.1
        use_local = True
        use_global = True

    model = HTAN(
        input_dim=input_dim,
        d_model=d_model,
        num_heads=num_heads,
        window_size=window_size,
        dropout=dropout,
        use_local=use_local,
        use_global=use_global,
    )

    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    print("Loaded checkpoint:", ckpt_path)
    print(
        f"HTAN config -> input_dim={input_dim}, d_model={d_model}, "
        f"num_heads={num_heads}, window_size={window_size}, "
        f"use_local={use_local}, use_global={use_global}"
    )
    return model


# =========================
# CLIP LOADING
# =========================
def load_clip(device: str):
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-L-14", pretrained="openai"
    )
    model = model.to(device)
    model.eval()
    return model, preprocess


# =========================
# VIDEO -> CLIP FEATURES
# =========================
def extract_clip_features_from_video(
    video_path: Path,
    clip_model,
    preprocess,
    sample_fps: float,
    device: str,
):
    """
    End-to-end feature extraction directly from unseen raw video.
    Returns:
        feats: (T,768)
        times: (T,)
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        cap.release()
        raise RuntimeError(f"Invalid FPS for video: {video_path}")

    duration = frame_count / fps
    step = 1.0 / sample_fps

    feats = []
    times = []

    t = 0.0
    while t < duration:
        frame_id = int(round(t * fps))
        frame_id = min(frame_id, max(frame_count - 1, 0))

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        x = preprocess(img).unsqueeze(0).to(device)

        with torch.no_grad():
            f = clip_model.encode_image(x)
            f = f / f.norm(dim=-1, keepdim=True)

        feats.append(f.cpu().numpy()[0].astype(np.float32))
        times.append(np.float32(t))
        t += step

    cap.release()

    if len(feats) == 0:
        raise RuntimeError("No frames/features extracted from unseen video.")

    feats = np.asarray(feats, dtype=np.float32)
    times = np.asarray(times, dtype=np.float32)
    return feats, times


# =========================
# HTAN FORWARD
# =========================
def predict_scores(model, features: np.ndarray, device: str) -> np.ndarray:
    x = torch.from_numpy(features.astype(np.float32)).unsqueeze(0).to(device)  # (1,T,768)
    valid_mask = torch.ones((1, x.shape[1]), dtype=torch.bool, device=device)

    with torch.no_grad():
        logits = model(x, mask=valid_mask)
        scores = torch.sigmoid(logits).cpu().numpy()[0]

    return scores.astype(np.float32)


# =========================
# KNAPSACK
# =========================
def estimate_frame_durations(times: np.ndarray) -> np.ndarray:
    times = np.asarray(times, dtype=np.float32)

    if len(times) == 0:
        return np.zeros((0,), dtype=np.float32)

    if len(times) == 1:
        return np.array([0.5], dtype=np.float32)

    durations = np.diff(times)
    step = float(np.median(durations)) if len(durations) > 0 else 0.5
    durations = np.concatenate([durations, [step]]).astype(np.float32)
    durations = np.clip(durations, 1e-6, None)
    return durations


def knapsack_selection(scores: np.ndarray, times: np.ndarray, budget_ratio: float = 0.15) -> list[int]:
    scores = np.asarray(scores, dtype=np.float32)
    times = np.asarray(times, dtype=np.float32)

    T = len(scores)
    if T == 0:
        return []

    durations = estimate_frame_durations(times)
    total_duration = float(durations.sum())
    budget = budget_ratio * total_duration

    weights = np.maximum(1, np.round(durations * 100).astype(np.int32))
    values = np.maximum(0, np.round(scores * 1000).astype(np.int32))
    capacity = max(1, int(round(budget * 100)))

    dp = np.zeros((T + 1, capacity + 1), dtype=np.int32)

    for i in range(1, T + 1):
        wi = weights[i - 1]
        vi = values[i - 1]
        prev = dp[i - 1]
        curr = dp[i]

        for w in range(capacity + 1):
            if wi <= w:
                take = prev[w - wi] + vi
                skip = prev[w]
                curr[w] = take if take > skip else skip
            else:
                curr[w] = prev[w]

    selected = []
    w = capacity
    for i in range(T, 0, -1):
        if dp[i, w] != dp[i - 1, w]:
            selected.append(i - 1)
            w -= weights[i - 1]
            if w <= 0:
                break

    selected.sort()
    return selected


# =========================
# SAVE KEYFRAMES FROM VIDEO
# =========================
def save_selected_keyframes(video_path: Path, selected_times: np.ndarray, out_dir: Path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not reopen video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    keyframe_dir = out_dir / "keyframes"
    keyframe_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = []

    for i, t in enumerate(selected_times):
        frame_id = int(round(float(t) * fps))
        frame_id = min(frame_id, max(frame_count - 1, 0))

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
        ret, frame = cap.read()
        if not ret:
            continue

        out_path = keyframe_dir / f"keyframe_{i:03d}_{float(t):.2f}s.jpg"
        cv2.imwrite(str(out_path), frame)
        saved_paths.append(out_path)

    cap.release()
    return saved_paths


# =========================
# VISUALIZATION / EXPORT
# =========================
def plot_scores(times: np.ndarray, scores: np.ndarray, selected_idx: list[int], out_png: Path):
    plt.figure(figsize=(12, 4))
    plt.plot(times, scores, label="Predicted importance score")
    if len(selected_idx) > 0:
        plt.scatter(times[selected_idx], scores[selected_idx], label="Selected keyframes")
    plt.xlabel("Time (sec)")
    plt.ylabel("Score")
    plt.title("Unseen Video - HTAN Importance Scores")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


def save_csv(times: np.ndarray, scores: np.ndarray, selected_idx: list[int], out_csv: Path):
    selected_set = set(selected_idx)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["frame_index", "timestamp_sec", "score", "selected"])
        for i, (t, s) in enumerate(zip(times, scores)):
            writer.writerow([i, float(t), float(s), int(i in selected_set)])


# =========================
# MAIN
# =========================
def main():
    if not VIDEO_PATH.exists():
        raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")
    if not CKPT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CKPT_PATH}")

    print("Video:", VIDEO_PATH)
    print("Checkpoint:", CKPT_PATH)
    print("Output:", OUT_DIR)
    print("Device:", DEVICE)

    total_t0 = time.perf_counter()

    # 1) load models
    htan_model = load_htan_model(CKPT_PATH, DEVICE)
    clip_model, preprocess = load_clip(DEVICE)

    # 2) CLIP feature extraction
    feat_t0 = time.perf_counter()
    features, times_arr = extract_clip_features_from_video(
        VIDEO_PATH, clip_model, preprocess, SAMPLE_FPS, DEVICE
    )
    feat_t1 = time.perf_counter()

    # 3) HTAN forward + 4) scores
    infer_t0 = time.perf_counter()
    scores = predict_scores(htan_model, features, DEVICE)

    # 5) knapsack 15%
    selected_idx = knapsack_selection(scores, times_arr, budget_ratio=BUDGET_RATIO)
    infer_t1 = time.perf_counter()

    # 6) save keyframe summary output
    selected_times = times_arr[selected_idx] if len(selected_idx) > 0 else np.array([], dtype=np.float32)
    keyframe_paths = save_selected_keyframes(VIDEO_PATH, selected_times, OUT_DIR)

    total_t1 = time.perf_counter()

    # exports
    np.save(OUT_DIR / "features.npy", features)
    np.save(OUT_DIR / "times.npy", times_arr)
    np.save(OUT_DIR / "scores.npy", scores)
    np.save(OUT_DIR / "selected_idx.npy", np.asarray(selected_idx, dtype=np.int32))
    np.save(OUT_DIR / "selected_times.npy", selected_times.astype(np.float32))

    save_csv(times_arr, scores, selected_idx, OUT_DIR / "frame_scores.csv")
    plot_scores(times_arr, scores, selected_idx, OUT_DIR / "importance_curve.png")

    durations = estimate_frame_durations(times_arr)
    selected_duration = float(durations[selected_idx].sum()) if len(selected_idx) > 0 else 0.0
    total_duration = float(durations.sum())
    budget_used = selected_duration / (total_duration + 1e-9)

    feature_time = feat_t1 - feat_t0
    model_time = infer_t1 - infer_t0
    total_time = total_t1 - total_t0

    summary_txt = OUT_DIR / "summary.txt"
    summary_txt.write_text(
        f"Unseen Video HTAN Inference Summary\n"
        f"video={VIDEO_PATH}\n"
        f"checkpoint={CKPT_PATH}\n"
        f"sample_fps={SAMPLE_FPS}\n"
        f"T_frames={len(times_arr)}\n"
        f"selected_frames={len(selected_idx)}\n"
        f"selected_duration_sec={selected_duration:.4f}\n"
        f"total_duration_sec={total_duration:.4f}\n"
        f"budget_ratio_used={budget_used:.4f}\n"
        f"clip_feature_extraction_time_sec={feature_time:.4f}\n"
        f"htan_forward_plus_knapsack_time_sec={model_time:.4f}\n"
        f"total_pipeline_time_sec={total_time:.4f}\n",
        encoding="utf-8",
    )

    print("\n========== UNSEEN VIDEO INFERENCE ==========")
    print(f"Sampled frames/features: {len(times_arr)}")
    print(f"Selected keyframes: {len(selected_idx)}")
    print(f"Budget used: {budget_used:.4f}")
    print(f"CLIP feature extraction time: {feature_time:.4f}s")
    print(f"HTAN forward + knapsack time: {model_time:.4f}s")
    print(f"Total pipeline time: {total_time:.4f}s")
    print(f"Saved keyframes: {len(keyframe_paths)}")
    print("Saved outputs in:", OUT_DIR)


if __name__ == "__main__":
    main()