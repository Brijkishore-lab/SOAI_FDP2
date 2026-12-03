from pathlib import Path
import random
import shutil
from sklearn.model_selection import train_test_split

RANDOM_SEED = 42
SOURCE_DIR = Path("dataset")
OUTPUT_DIR = Path("processed_data")
CLASSES = ["Apple", "Banana", "Orange"]
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = {"train": 0.70, "validation": 0.15, "test": 0.15}

def main():
    random.seed(RANDOM_SEED)
    if not SOURCE_DIR.exists():
        raise FileNotFoundError(
            "dataset/ not found. Create dataset/Apple, dataset/Banana and dataset/Orange."
        )

    # Rebuild generated split folders to prevent stale images from previous runs.
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)

    for split in SPLITS:
        for class_name in CLASSES:
            (OUTPUT_DIR / split / class_name).mkdir(parents=True, exist_ok=True)

    for class_name in CLASSES:
        class_dir = SOURCE_DIR / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")

        images = sorted(
            p for p in class_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
        )
        if len(images) < 4:
            raise ValueError(
                f"{class_name} has {len(images)} images. Add at least 4; "
                "more images are strongly recommended."
            )

        train_files, temp_files = train_test_split(
            images, test_size=0.30, random_state=RANDOM_SEED
        )
        val_files, test_files = train_test_split(
            temp_files, test_size=0.50, random_state=RANDOM_SEED
        )

        split_files = {
            "train": train_files,
            "validation": val_files,
            "test": test_files,
        }

        for split, paths in split_files.items():
            for index, source_path in enumerate(paths):
                # Prefix filenames to avoid collisions between nested source folders.
                destination = OUTPUT_DIR / split / class_name / f"{index:05d}_{source_path.name}"
                shutil.copy2(source_path, destination)

        print(
            f"{class_name}: train={len(train_files)}, "
            f"validation={len(val_files)}, test={len(test_files)}"
        )

    print(f"\nDataset split complete. Output: {OUTPUT_DIR.resolve()}")

if __name__ == "__main__":
    main()
