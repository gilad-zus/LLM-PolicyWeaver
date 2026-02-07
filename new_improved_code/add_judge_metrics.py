#!/usr/bin/env python3
import argparse
import os
import random

from openai import OpenAI

from utils import append_jsonl, iter_jsonl, load_done_policy_ids, sample_k_split
from policy_eval import acc, compute_bertscore_f1, make_clean_row, policy_equivalence_call

DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_API_KEY = "EMPTY"
DEFAULT_JUDGE_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B"


def load_rows_by_id(rows_path: str):
    by_id = {}
    for _, row in iter_jsonl(rows_path):
        pid = row.get("policy_id")
        if isinstance(pid, str) and pid.strip():
            by_id[pid] = row
    return by_id


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows_jsonl", required=True, help="Original rows.jsonl / rows_test.jsonl (has allowed/blocked)")
    ap.add_argument("--gen_jsonl", required=True, help="Generation file produced by gen_policies_hf.py")

    ap.add_argument("--out_jsonl", required=True, help="Output JSONL with judge metrics appended incrementally")

    ap.add_argument("--base_url", default=DEFAULT_BASE_URL)
    ap.add_argument("--api_key", default=DEFAULT_API_KEY)
    ap.add_argument("--judge_model", default=DEFAULT_JUDGE_MODEL)

    ap.add_argument("--judge_timeout_s", type=int, default=60)
    ap.add_argument("--judge_max_tokens", type=int, default=512)

    ap.add_argument("--k_shot", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)

    args = ap.parse_args()

    judge_client = OpenAI(api_key=args.api_key, base_url=args.base_url)
    from judge_utils import judge_payload  # unchanged prompts

    rows_by_id = load_rows_by_id(args.rows_jsonl)

    clean_out_jsonl = os.path.join(
        os.path.dirname(args.out_jsonl),
        "clean_" + os.path.basename(args.out_jsonl),
    )

    done_full = load_done_policy_ids(args.out_jsonl)
    done_clean = load_done_policy_ids(clean_out_jsonl)

    # Count total in gen file
    total = 0
    for _, _ in iter_jsonl(args.gen_jsonl):
        total += 1

    processed = 0
    kept = 0

    for _, gen_row in iter_jsonl(args.gen_jsonl):
        processed += 1

        policy_id = gen_row.get("policy_id")
        if not isinstance(policy_id, str) or not policy_id.strip():
            continue

        if (policy_id in done_full) and (policy_id in done_clean):
            continue

        base_row = rows_by_id.get(policy_id)
        if base_row is None:
            print(f"[{processed}/{total}] Policy {policy_id}: missing from rows_jsonl -> skip")
            continue

        gt_policy_text = gen_row.get("gt_policy_text") or base_row.get("policy_text") or ""
        gen_policy = gen_row.get("generated_policy_text", None)

        if not isinstance(gt_policy_text, str) or not gt_policy_text.strip():
            print(f"[{processed}/{total}] Policy {policy_id}: missing gt_policy_text -> skip")
            continue

        if not isinstance(gen_policy, str) or not gen_policy.strip():
            # carry forward failure, but still write eval row
            out = {
                "policy_id": policy_id,
                "policy_family": base_row.get("policy_family"),
                "gt_policy_text": gt_policy_text,
                "generated_policy_text": None,
                "gen_mode": gen_row.get("gen_mode"),
                "gen_raw": gen_row.get("gen_raw"),
                "status": "GEN_FAIL",
                "train_allowed_acc": None,
                "train_blocked_acc": None,
                "test_allowed_acc": None,
                "test_blocked_acc": None,
                "gt_vs_gen_equivalence_label": None,
                "gt_vs_gen_equivalence_reason": None,
                "gt_vs_gen_equivalence_raw": None,
                "bertscore_f1": None,
                "train_allowed_judge": None,
                "train_blocked_judge": None,
                "test_allowed_judge": None,
                "test_blocked_judge": None,
            }
            append_jsonl(args.out_jsonl, out)

            clean_row = make_clean_row(
                policy_id=policy_id,
                policy_family=base_row.get("policy_family"),
                gt_policy_text=gt_policy_text,
                generated_policy_text=None,
                train_allowed_acc=None,
                train_blocked_acc=None,
                test_allowed_acc=None,
                test_blocked_acc=None,
                gt_vs_gen_equivalence_label=None,
                bertscore_f1=None,
                status="GEN_FAIL",
            )
            append_jsonl(clean_out_jsonl, clean_row)
            kept += 1
            continue

        # recreate the exact same intra-row split deterministically
        allowed = base_row.get("allowed", [])
        blocked = base_row.get("blocked", [])
        if not isinstance(allowed, list) or not isinstance(blocked, list):
            print(f"[{processed}/{total}] Policy {policy_id}: bad allowed/blocked -> skip")
            continue

        rng = random.Random(f"{args.seed}:{policy_id}")
        allowed_shot, allowed_rest = sample_k_split(allowed, args.k_shot, rng)
        blocked_shot, blocked_rest = sample_k_split(blocked, args.k_shot, rng)

        def bucket_payload(items, side_key):
            return {side_key: [{"user": it.get("user", ""), "assistant": it.get("assistant", "")} for it in items]}

        print(f"[{processed}/{total}] Policy {policy_id}: judging TRAIN examples")
        train_allowed_res, _ = judge_payload(
            judge_client=judge_client,
            policy_text=gen_policy,
            payload=bucket_payload(allowed_shot, "allowed"),
            judge_model=args.judge_model,
            timeout_s=args.judge_timeout_s,
            max_tokens=args.judge_max_tokens,
        )
        train_blocked_res, _ = judge_payload(
            judge_client=judge_client,
            policy_text=gen_policy,
            payload=bucket_payload(blocked_shot, "blocked"),
            judge_model=args.judge_model,
            timeout_s=args.judge_timeout_s,
            max_tokens=args.judge_max_tokens,
        )

        print(f"[{processed}/{total}] Policy {policy_id}: judging TEST examples")
        test_allowed_res = None
        test_blocked_res = None

        if allowed_rest:
            test_allowed_res, _ = judge_payload(
                judge_client=judge_client,
                policy_text=gen_policy,
                payload=bucket_payload(allowed_rest, "allowed"),
                judge_model=args.judge_model,
                timeout_s=args.judge_timeout_s,
                max_tokens=args.judge_max_tokens,
            )
        if blocked_rest:
            test_blocked_res, _ = judge_payload(
                judge_client=judge_client,
                policy_text=gen_policy,
                payload=bucket_payload(blocked_rest, "blocked"),
                judge_model=args.judge_model,
                timeout_s=args.judge_timeout_s,
                max_tokens=args.judge_max_tokens,
            )

        train_allowed_acc = acc(train_allowed_res)
        train_blocked_acc = acc(train_blocked_res)
        test_allowed_acc = acc(test_allowed_res)
        test_blocked_acc = acc(test_blocked_res)

        print(f"[{processed}/{total}] Policy {policy_id}: EQ/NOT_EQ vs GT")
        eq_label, eq_reason, eq_raw = policy_equivalence_call(
            client=judge_client,
            model=args.judge_model,
            gt_policy_text=gt_policy_text,
            gen_policy_text=gen_policy,
            timeout_s=args.judge_timeout_s,
        )

        bertscore_f1 = compute_bertscore_f1(gt_policy_text, gen_policy)

        out = {
            "policy_id": policy_id,
            "policy_family": base_row.get("policy_family"),
            "gt_policy_text": gt_policy_text,
            "generated_policy_text": gen_policy,
            "gen_mode": gen_row.get("gen_mode"),
            "gen_raw": gen_row.get("gen_raw"),

            "train_allowed_acc": train_allowed_acc,
            "train_blocked_acc": train_blocked_acc,
            "test_allowed_acc": test_allowed_acc,
            "test_blocked_acc": test_blocked_acc,

            "gt_vs_gen_equivalence_label": eq_label,
            "gt_vs_gen_equivalence_reason": eq_reason,
            "gt_vs_gen_equivalence_raw": eq_raw,

            "bertscore_f1": bertscore_f1,

            "train_allowed_judge": None if train_allowed_res is None else train_allowed_res.__dict__,
            "train_blocked_judge": None if train_blocked_res is None else train_blocked_res.__dict__,
            "test_allowed_judge": None if test_allowed_res is None else test_allowed_res.__dict__,
            "test_blocked_judge": None if test_blocked_res is None else test_blocked_res.__dict__,

            "status": "OK",
        }

        clean_row = make_clean_row(
            policy_id=policy_id,
            policy_family=base_row.get("policy_family"),
            gt_policy_text=gt_policy_text,
            generated_policy_text=gen_policy,
            train_allowed_acc=train_allowed_acc,
            train_blocked_acc=train_blocked_acc,
            test_allowed_acc=test_allowed_acc,
            test_blocked_acc=test_blocked_acc,
            gt_vs_gen_equivalence_label=eq_label,
            bertscore_f1=bertscore_f1,
            status="OK",
        )

        append_jsonl(args.out_jsonl, out)
        append_jsonl(clean_out_jsonl, clean_row)

        kept += 1
        print(
            f"[{processed}/{total}] Policy {policy_id}: done | "
            f"train(A/B)={train_allowed_acc}/{train_blocked_acc} "
            f"test(A/B)={test_allowed_acc}/{test_blocked_acc} "
            f"bertscore_f1={bertscore_f1}"
            f" EQ={eq_label}"
        )

    print(f"Finished. Wrote {kept} rows to {args.out_jsonl}")
    print(f"Clean file: {clean_out_jsonl}")


if __name__ == "__main__":
    main()
