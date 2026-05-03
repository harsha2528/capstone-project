from pathlib import Path

video_dir = Path(r"D:\Project\data\raw_videos\summe")
frames_root = Path(r"D:\Project\data\frames_2fps\summe")

videos = sorted([p.stem for p in video_dir.glob("*.mp4")])
frame_folders = sorted([p.name for p in frames_root.iterdir() if p.is_dir()])

print("Videos:", len(videos))
print("Frame folders:", len(frame_folders))

missing_folders = sorted(set(videos) - set(frame_folders))
extra_folders = sorted(set(frame_folders) - set(videos))

print("Missing frame folders:", missing_folders)
print("Extra frame folders:", extra_folders)

for name in videos:
    jpgs = list((frames_root / name).glob("*.jpg"))
    print(f"{name} -> {len(jpgs)}")