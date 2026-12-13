"""Randomly sample the same number of pairs from every condition.

Reads matched_pairs.csv (made by match_and_clean.py), takes N pairs per condition,
where N defaults to the size of the smallest condition, and copies them from clean/.

Outputs:
  balanced_pairs.csv            the sampled rows, same columns as matched_pairs.csv
  balanced/images/<condition>/  sampled images
  balanced/labels/<condition>/  sampled labels

The sample is random but repeatable: the same --seed always picks the same files.

Usage (run from this folder):
  python sample_balanced.py               # N = smallest condition, seed 42
  python sample_balanced.py --seed 7      # a different random sample
  python sample_balanced.py --n 300       # 300 per condition
  python sample_balanced.py --no-copy     # only write the CSV
"""
import argparse
import csv
import os
import random
import shutil
import sys
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)),
                    help="project folder (default: this script's folder)")
    ap.add_argument("--pairs", default="matched_pairs.csv", help="input CSV, relative to root")
    ap.add_argument("--src", default="clean", help="folder to copy from, relative to root")
    ap.add_argument("--csv", default="balanced_pairs.csv", help="output CSV, relative to root")
    ap.add_argument("--out", default="balanced", help="folder to copy into, relative to root")
    ap.add_argument("--n", type=int, help="pairs per condition (default: size of the smallest condition)")
    ap.add_argument("--seed", type=int, default=42, help="random seed (default: 42)")
    ap.add_argument("--no-copy", action="store_true", help="only write the CSV")
    args = ap.parse_args()
    root = args.root

    by_cond = defaultdict(list)
    with open(os.path.join(root, args.pairs), newline="") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames
        for row in reader:
            by_cond[row["condition"]].append(row)

    smallest = min(len(v) for v in by_cond.values())
    n = args.n if args.n is not None else smallest
    if n > smallest:
        sys.exit(f"--n {n} is larger than the smallest condition ({smallest})")

    rng = random.Random(args.seed)
    sample = []
    for cond in sorted(by_cond):
        rows = sorted(by_cond[cond], key=lambda r: r["stem"])  # fixed order so the seed is repeatable
        picked = sorted(rng.sample(rows, n), key=lambda r: r["stem"])
        sample.extend(picked)
        print(f"  {cond:10s} {len(rows):5d} -> {n}")

    with open(os.path.join(root, args.csv), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(sample)
    print(f"{len(sample)} pairs ({n} per condition, seed {args.seed}) written to {args.csv}")

    if args.no_copy:
        return
    dst = os.path.join(root, args.out)
    if os.path.exists(dst):
        sys.exit(f"{args.out}/ already exists; delete it or pass --out with a new name")
    for row in sample:
        for rel in (row["image_path"], row["label_path"]):
            target = os.path.join(dst, rel)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            shutil.copy2(os.path.join(root, args.src, rel), target)
    print(f"copied {len(sample)} pairs into {args.out}/")


if __name__ == "__main__":
    main()
