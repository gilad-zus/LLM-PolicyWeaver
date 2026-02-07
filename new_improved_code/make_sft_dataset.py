#!/usr/bin/env python3
# make_sft_dataset.py
#
# Builds SFT JSONL:
#   input  = build_policy_gen_prompt(6 allowed + 6 blocked)
#   target = {"policy": "<GT policy_text>"}
#
# Output format: one JSON object per line with:
#   - policy_id, variant, k_shot, seed
#   - messages: [{"role":"user","content":...}, {"role":"assistant","content":...}]
#
# No redundant prompt/completion fields. No dev generation here.

import argparse
import json
import os
import random

from utils import iter_jsonl, append_jsonl, sample_k_split
from prompts import build_policy_gen_prompt


def normalize_spaces(s: str) -> str:
    return " ".join((s or "").strip().split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_rows", required=True, help="rows_train.jsonl")
    ap.add_argument("--out_train", required=True, help="Output SFT train jsonl")
    ap.add_argument("--k_shot", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num_variants", type=int, default=2, help="Resampled prompts per policy row")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out_train) or ".", exist_ok=True)
    if args.overwrite and os.path.exists(args.out_train):
        os.remove(args.out_train)

    n_written = 0
    n_skipped = 0

    for _, row in iter_jsonl(args.train_rows):
        policy_id = row.get("policy_id")
        if not isinstance(policy_id, str) or not policy_id.strip():
            n_skipped += 1
            continue

        gt_policy_text = row.get("policy_text", "")
        if not isinstance(gt_policy_text, str) or not gt_policy_text.strip():
            n_skipped += 1
            continue

        allowed = row.get("allowed", [])
        blocked = row.get("blocked", [])
        if not isinstance(allowed, list) or not isinstance(blocked, list):
            n_skipped += 1
            continue
        if len(allowed) < args.k_shot or len(blocked) < args.k_shot:
            n_skipped += 1
            continue

        completion_obj = {"policy": normalize_spaces(gt_policy_text)}
        completion = json.dumps(completion_obj, ensure_ascii=False)

        for v in range(args.num_variants):
            rng = random.Random(f"{args.seed}:{policy_id}:{v}")
            allowed_shot, _ = sample_k_split(allowed, args.k_shot, rng)
            blocked_shot, _ = sample_k_split(blocked, args.k_shot, rng)

            prompt = build_policy_gen_prompt(allowed_shot, blocked_shot)

            ex = {
                "policy_id": policy_id,
                "variant": v,
                "k_shot": args.k_shot,
                "seed": args.seed,
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": completion},
                ],
            }
            append_jsonl(args.out_train, ex)
            n_written += 1

    print(f"[make_sft_dataset] Wrote {n_written} examples -> {args.out_train}")
    print(f"[make_sft_dataset] Skipped {n_skipped} rows (missing fields or insufficient examples)")


if __name__ == "__main__":
    main()
