from pathlib import Path

frames_root = Path(r"D:\Project\data\frames_2fps\summe")

folders = sorted([p for p in frames_root.iterdir() if p.is_dir()])

print("Total video folders:", len(folders))

for folder in folders:
    jpgs = sorted(folder.glob("*.jpg"))
    print(f"{folder.name} -> {len(jpgs)} jpgs")