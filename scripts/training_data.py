"""Reproducible sampling of MRI training images into a labeled DataFrame."""

from pathlib import Path

import pandas as pd

DEFAULT_SAMPLES_PER_FOLDER = {
    "glioma_tumor": 100,
    "meningioma_tumor": 200,
    "no_tumor": 500,
    "pituitary_tumor": 200,
}


def sample_training_data(
    training_dir=Path("..") / "data" / "Training",
    samples_per_folder=None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Sample JPG images per class folder into ``image_path`` and ``label`` columns."""
    if samples_per_folder is None:
        samples_per_folder = DEFAULT_SAMPLES_PER_FOLDER.copy()

    root = Path(training_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Training directory not found: {root.resolve()}")

    sampled_parts = []
    print(sorted(p for p in root.iterdir() if p.is_dir()))

    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        image_files = [
            file
            for file in folder.rglob("*")
            if file.is_file() and file.suffix.lower() in {".jpg", ".jpeg"}
        ]

        if not image_files:
            print(f"Skipping {folder.name}: no JPG images found")
            continue

        folder_data = pd.DataFrame({"image_path": [str(file) for file in image_files]})
        n = min(samples_per_folder[folder.name], len(folder_data))
        sample = folder_data.sample(n=n, random_state=random_state).copy()
        sample["label"] = folder.name
        sampled_parts.append(sample)

    if not sampled_parts:
        raise ValueError(f"No JPG images found in subfolders of {root}")

    training_data = pd.concat(sampled_parts, ignore_index=True)
    print(f"Created training dataset with {len(training_data)} rows")
    print(training_data["label"].value_counts())
    return training_data