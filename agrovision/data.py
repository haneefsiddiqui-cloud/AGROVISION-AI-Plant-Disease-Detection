"""EDA, cleaning, stratified subset and leakage-aware split.
Usage: python -m agrovision.data --per-class 500
"""
import argparse
import hashlib

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from .config import DATA_DIR, REPORTS, SPLITS, plant_of


def scan():
    rows, bad = [], []
    for path in DATA_DIR.glob("*/*"):
        try:
            with Image.open(path) as im:
                width, height = im.size
                small = im.convert("L").resize((17, 16))
            px = list(small.getdata())
            bits = "".join("1" if px[r * 17 + c] > px[r * 17 + c + 1] else "0"
                           for r in range(16) for c in range(16))
            rows.append(dict(path=str(path), label=path.parent.name,
                             plant=plant_of(path.parent.name), width=width, height=height,
                             md5=hashlib.md5(path.read_bytes()).hexdigest(), group=bits))
        except Exception:
            bad.append(str(path))
    if not rows:
        raise SystemExit(f"No images found in {DATA_DIR}")
    return pd.DataFrame(rows), bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=0, help="max groups per class, 0 = all")
    args = ap.parse_args()
    REPORTS.mkdir(exist_ok=True)
    df, bad = scan()
    total = len(df)
    df = df.drop_duplicates("md5")

    counts = df.label.value_counts()
    counts.to_csv(REPORTS / "class_counts.csv")
    counts.plot.barh(figsize=(10, 12), title="Images per class")
    plt.tight_layout()
    plt.savefig(REPORTS / "class_distribution.png")

    # Split by image group, so near-identical images never cross splits.
    groups = df.drop_duplicates("group")[["group", "label"]]
    if args.per_class:
        groups = groups.sample(frac=1, random_state=42).groupby("label").head(args.per_class)
    train, rest = train_test_split(groups, test_size=0.3, stratify=groups.label, random_state=42)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest.label, random_state=42)
    split_of = {g: name for name, part in (("train", train), ("val", val), ("test", test))
                for g in part.group}
    selected = df.assign(split=df.group.map(split_of)).dropna(subset=["split"])
    selected.to_csv(SPLITS, index=False)

    summary = (f"Scanned: {total}\nCorrupt: {len(bad)}\nExact duplicates removed: {total - len(df)}\n"
               f"Selected: {len(selected)} ({len(selected) / total:.1%})\n"
               f"Splits: {selected.split.value_counts().to_dict()}\n"
               f"Sizes: {df[['width', 'height']].value_counts().head().to_dict()}\n")
    (REPORTS / "dataset_report.txt").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
