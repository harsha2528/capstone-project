from pathlib import Path
import random

def main():
    features_dir = Path("data/features_clip/tvsum")
    out_dir = Path("data/splits/tvsum")
    out_dir.mkdir(parents=True, exist_ok=True)

    video_ids = sorted({
        p.name.replace("_features.npy", "")
        for p in features_dir.glob("*_features.npy")
    })

    assert len(video_ids) == 50, f"Expected 50 videos, got {len(video_ids)}"

    random.seed(42)
    random.shuffle(video_ids)

    fold_size = 10  # 50 / 5

    for fold in range(5):
        test_start = fold * fold_size
        test_end = test_start + fold_size

        test_ids = video_ids[test_start:test_end]

        remaining = video_ids[:test_start] + video_ids[test_end:]

        val_ids = remaining[:10]
        train_ids = remaining[10:]

        # sort for readability (optional)
        train_ids = sorted(train_ids)
        val_ids = sorted(val_ids)
        test_ids = sorted(test_ids)

        (out_dir / f"fold{fold+1}_train.txt").write_text("\n".join(train_ids) + "\n")
        (out_dir / f"fold{fold+1}_val.txt").write_text("\n".join(val_ids) + "\n")
        (out_dir / f"fold{fold+1}_test.txt").write_text("\n".join(test_ids) + "\n")

        print(f"Fold {fold+1}: train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}")

    print("Saved 5-fold splits to:", out_dir)


if __name__ == "__main__":
    main()