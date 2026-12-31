import os
import shutil
from pathlib import Path
from PIL import Image
from sklearn.model_selection import train_test_split

RAW_DIR = Path("raw_downloads")
OUT_DIR = Path("dataset")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
SKIP_DIRS = {"train", "valid", "val", "test", "images", "labels", "dataset", "dataset_resized", "baackground_removed"}

MAPPING = {
    # three_class
    "plastic": "plastic",
    "non_plastic": "non_plastic",
    "medical_waste": "medical_waste",

    # plastic_nonplastic (TrashNet-style)
    "cardboard": "non_plastic",
    "glass": "non_plastic",
    "metal": "non_plastic",
    "paper": "non_plastic",
    "trash": "non_plastic",

    # bio_medical
    "ampoules_full": "medical_waste",
    "ampuoles_broken": "medical_waste",
    "blood_soaked_bandages": "medical_waste",
    "disinfectant_bottles": "medical_waste",
    "episiotomy_scissors": "medical_waste",
    "expired_tablets": "medical_waste",
    "forceps": "medical_waste",
    "hemostats": "medical_waste",
    "human_organs": "medical_waste",
    "general_organic_waste": "non_plastic",
}

def is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False

samples = []
matched_counts = {}
seen_folders = set()

for root, _, files in os.walk(RAW_DIR):
    root_path = Path(root)
    folder_name = root_path.name.lower().replace("-", "_").replace(" ", "_")
    if folder_name in SKIP_DIRS:
        continue

    image_files = [f for f in files if Path(f).suffix.lower() in IMAGE_EXTS]
    if image_files:
        seen_folders.add(str(root_path))

    if folder_name not in MAPPING:
        continue

    target_class = MAPPING[folder_name]
    valid_in_dir = 0
    for f in image_files:
        p = root_path / f
        if is_valid_image(p):
            samples.append((p, target_class))
            valid_in_dir += 1

    if valid_in_dir:
        matched_counts[f"{root_path} -> {target_class}"] = valid_in_dir

print("Matched folders:")
for k, v in sorted(matched_counts.items()):
    print(f"  {k}: {v}")

if not samples:
    print("Folders containing images found under raw_downloads:")
    for d in sorted(seen_folders):
        print(" ", d)
    raise RuntimeError("No images matched MAPPING. Check the printed folder names.")

paths = [s[0] for s in samples]
labels = [s[1] for s in samples]

train_p, val_p, train_y, val_y = train_test_split(
    paths, labels, test_size=0.2, random_state=42, stratify=labels
)

if OUT_DIR.exists():
    shutil.rmtree(OUT_DIR)

for split, ps, ys in [("train", train_p, train_y), ("val", val_p, val_y)]:
    for idx, (src, label) in enumerate(zip(ps, ys)):
        dst = OUT_DIR / split / label / f"{label}_{idx}{src.suffix.lower()}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

print(f"Prepared {len(train_p)} train and {len(val_p)} val images.")