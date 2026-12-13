"""Match images to labels by filename and copy the matched pairs into a clean folder.

An image and a label match when they have the same name without the extension
(images/day/file_000003.jpg <-> labels/day/file_000003.txt). Every condition folder
is searched, so a pair is found even if the image and label sit under different
conditions. Empty label files count as missing.

Outputs:
  matched_pairs.csv          one row per pair: stem, condition, image_path, label_path
  clean/images/<condition>/  copied images
  clean/labels/<condition>/  copied labels

Usage (run from this folder):
  python match_and_clean.py              # write the CSV and copy into clean/
  python match_and_clean.py --no-copy    # only write the CSV
  python match_and_clean.py --out other  # copy into other/ instead of clean/
"""
import argparse
import csv
import os
import shutil
import sys
from collections import Counter, defaultdict


def scan(root, sub):
    """Map each filename stem to the (condition, filename) entries found under root/sub."""
    found = defaultdict(list)
    base = os.path.join(root, sub)
    for cond in sorted(os.listdir(base)):
        cond_dir = os.path.join(base, cond)
        if not os.path.isdir(cond_dir):
            continue
        for name in os.listdir(cond_dir):
            found[os.path.splitext(name)[0]].append((cond, name))
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)),
                    help="folder holding images/ and labels/ (default: this script's folder)")
    ap.add_argument("--csv", default="matched_pairs.csv", help="CSV file to write, relative to root")
    ap.add_argument("--out", default="clean", help="folder to copy pairs into, relative to root")
    ap.add_argument("--no-copy", action="store_true", help="only write the CSV")
    args = ap.parse_args()
    root = args.root

    images, labels = scan(root, "images"), scan(root, "labels")

    rows, skipped = [], Counter()
    for stem, entries in images.items():
        for img_cond, img_name in entries:
            if stem not in labels:
                skipped[(img_cond, "no label")] += 1
                continue
            for lab_cond, lab_name in labels[stem]:
                img_path = f"images/{img_cond}/{img_name}"
                lab_path = f"labels/{lab_cond}/{lab_name}"
                if os.path.getsize(os.path.join(root, lab_path)) == 0:
                    skipped[(img_cond, "empty label")] += 1
                    continue
                if img_cond != lab_cond:
                    print(f"note: {stem} image is in {img_cond}, label is in {lab_cond}")
                rows.append((stem, img_cond, img_path, lab_path))
    rows.sort()

    csv_path = os.path.join(root, args.csv)
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["stem", "condition", "image_path", "label_path"])
        w.writerows(rows)

    print(f"{len(rows)} pairs written to {args.csv}")
    for cond, n in sorted(Counter(r[1] for r in rows).items()):
        print(f"  {cond:10s} {n}")
    for (cond, why), n in sorted(skipped.items()):
        print(f"skipped {n} {cond} images: {why}")

    if args.no_copy:
        return
    dst = os.path.join(root, args.out)
    if os.path.exists(dst):
        sys.exit(f"{args.out}/ already exists; delete it or pass --out with a new name")
    for _, _, img_path, lab_path in rows:
        for rel in (img_path, lab_path):
            target = os.path.join(dst, rel)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            shutil.copy2(os.path.join(root, rel), target)
    print(f"copied {len(rows)} pairs into {args.out}/")


if __name__ == "__main__":
    main()
