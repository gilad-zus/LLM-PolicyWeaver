#!/usr/bin/env python3
import argparse
import json
import os
import random

from utils import iter_jsonl, append_jsonl

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_rows", required=True, help="Input rows.jsonl")
    ap.add_argument("--out_dir", required=True, help="Output directory")
    ap.add_argument("--test_frac", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = []
    for _, row in iter_jsonl(args.in_rows):
        pid = row.get("policy_id")
        if isinstance(pid, str) and pid.strip():
            rows.append(row)

    rng = random.Random(args.seed)
    rng.shuffle(rows)

    n = len(rows)
    n_test = int(round(n * args.test_frac))
    test_rows = rows[:n_test]
    train_rows = rows[n_test:]

    os.makedirs(args.out_dir, exist_ok=True)
    train_path = os.path.join(args.out_dir, "rows_train.jsonl")
    test_path = os.path.join(args.out_dir, "rows_test.jsonl")

    # overwrite if exists
    for p in [train_path, test_path]:
        if os.path.exists(p):
            os.remove(p)

    for r in train_rows:
        append_jsonl(train_path, r)
    for r in test_rows:
        append_jsonl(test_path, r)

    print(f"Total rows: {n}")
    print(f"Train rows: {len(train_rows)} -> {train_path}")
    print(f"Test rows : {len(test_rows)} -> {test_path}")

if __name__ == "__main__":
    main()
