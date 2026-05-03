import numpy as np
from pathlib import Path

VIS_DIR = Path("data/features_clip/tvsum")
MOT_DIR = Path("data/features_motion/tvsum")
OUT_DIR = Path("data/features_visual_motion/tvsum")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    feature_files = sorted(VIS_DIR.glob("*_features.npy"))

    for fp in feature_files:
        video_id = fp.name.replace("_features.npy", "")

        vis = np.load(VIS_DIR / f"{video_id}_features.npy").astype(np.float32)   # (T,768)
        vis_secs = np.load(VIS_DIR / f"{video_id}_secs.npy").astype(np.int32)

        mot = np.load(MOT_DIR / f"{video_id}_motion.npy").astype(np.float32)      # (Tm,1)
        mot_secs = np.load(MOT_DIR / f"{video_id}_secs.npy").astype(np.int32)

        T = len(vis_secs)

        # align motion to visual length if needed
        if len(mot) != T:
            x_old = np.linspace(0, T - 1, num=len(mot), dtype=np.float32)
            x_new = np.arange(T, dtype=np.float32)
            mot_resampled = np.interp(x_new, x_old, mot.squeeze()).astype(np.float32).reshape(-1, 1)
        else:
            mot_resampled = mot

        fused = np.concatenate([vis, mot_resampled], axis=1)  # (T,769)

        np.save(OUT_DIR / f"{video_id}_features.npy", fused)
        np.save(OUT_DIR / f"{video_id}_secs.npy", vis_secs)

    print("Saved fused visual+motion features to:", OUT_DIR)


if __name__ == "__main__":
    main()