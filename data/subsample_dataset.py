"""
Creates a small, fast-to-train subset of data/dataset for quick runs.

Usage:
    python data/subsample_dataset.py --n_per_class 120

Copies up to N images per class from data/dataset/<class>/ into
data/dataset_quick/<class>/, so training on it is much faster.
"""
import argparse
import random
import shutil
from pathlib import Path

CLASSES = ["plastic", "organic", "recyclable", "hazardous"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="data/dataset")
    parser.add_argument("--dest", default="data/dataset_quick")
    parser.add_argument("--n_per_class", type=int, default=120)
    args = parser.parse_args()

    source_root = Path(args.source)
    dest_root = Path(args.dest)

    random.seed(42)
    for cls in CLASSES:
        src_dir = source_root / cls
        dest_dir = dest_root / cls
        dest_dir.mkdir(parents=True, exist_ok=True)

        files = [f for f in src_dir.iterdir() if f.is_file()]
        random.shuffle(files)
        chosen = files[: args.n_per_class]

        copied = 0
        for f in chosen:
            dest_file = dest_dir / f.name
            if not dest_file.exists():
                shutil.copy2(f, dest_file)
                copied += 1
        print(f"{cls}: {copied} images copied ({len(files)} available)")

    print(f"\nQuick dataset ready at {dest_root}")


if __name__ == "__main__":
    main()