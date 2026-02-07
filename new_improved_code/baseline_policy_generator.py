import argparse
import os
import random

from openai import OpenAI

from utils import append_jsonl, iter_jsonl, load_done_policy_ids, sample_k_split
from prompts import build_policy_gen_prompt

from policy_eval import call_policy_generator, acc, compute_bertscore_f1, make_clean_row, policy_equivalence_call

DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1" # vLLM OpenAI-compatible server
DEFAULT_API_KEY = "EMPTY" # vLLM usually ignores auth; still required by SDK
DEFAULT_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B"



def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_jsonl", required=True, help="Input dataset JSONL (each line is a row like your example)")
    ap.add_argument("--out_jsonl", required=True, help="Output JSONL for generated-policy eval rows (appended incrementally)")

    # vLLM / model
    ap.add_argument("--base_url", default=DEFAULT_BASE_URL)
    ap.add_argument("--api_key", default=DEFAULT_API_KEY) # keep EMPTY; vLLM ignores but OpenAI SDK needs a string
    ap.add_argument("--model", default=DEFAULT_MODEL)

    # generator
    ap.add_argument("--gen_timeout_s", type=int, default=60)
    ap.add_argument("--gen_max_tokens", type=int, default=128)

    # train/test split inside each row
    ap.add_argument("--k_shot", type=int, default=6, help="How many allowed + blocked examples to include in generation prompt")
    ap.add_argument("--seed", type=int, default=0)

    # judge evaluation (re-use your judge_utils exactly)
    ap.add_argument("--judge_timeout_s", type=int, default=60)
    ap.add_argument("--judge_max_tokens", type=int, default=512)

    ap.add_argument("--skip_judge", action="store_true", help="Skip judge calls (for faster testing of generation only)")
    args = ap.parse_args()

    client = OpenAI(api_key=args.api_key, base_url=args.base_url)

    # Import judge_utils exactly as-is (no prompt changes)
    from judge_utils import judge_payload  # uses OpenAI client we supply

    # Clean output path: same dir, prefixed filename
    clean_out_jsonl = os.path.join(
        os.path.dirname(args.out_jsonl),
        "clean_" + os.path.basename(args.out_jsonl),
    )

    done_full = load_done_policy_ids(args.out_jsonl)
    done_clean = load_done_policy_ids(clean_out_jsonl)

    # Count total rows for progress display
    total = 0
    for _, _ in iter_jsonl(args.in_jsonl):
        total += 1

    processed = 0
    kept = 0

    for _, row in iter_jsonl(args.in_jsonl):
        processed += 1

        policy_id = row.get("policy_id")
        if not isinstance(policy_id, str):
            print(f"[{processed}/{total}] Skipping row with missing policy_id")
            continue

        # Resume only if BOTH outputs already have this policy_id
        if (policy_id in done_full) and (policy_id in done_clean):
            continue

        gt_policy_text = row.get("policy_text", "")
        if not isinstance(gt_policy_text, str) or not gt_policy_text.strip():
            print(f"[{processed}/{total}] Policy {policy_id}: missing policy_text -> skip")
            continue

        allowed = row.get("allowed", [])
        blocked = row.get("blocked", [])
        if not isinstance(allowed, list) or not isinstance(blocked, list) or len(allowed) < 2 or len(blocked) < 2:
            print(f"[{processed}/{total}] Policy {policy_id}: insufficient allowed/blocked -> skip")
            continue

        # Per-policy RNG for determinism across resume
        rng = random.Random(f"{args.seed}:{policy_id}")

        allowed_shot, allowed_rest = sample_k_split(allowed, args.k_shot, rng)
        blocked_shot, blocked_rest = sample_k_split(blocked, args.k_shot, rng)

        # Generate
        print(f"[{processed}/{total}] Policy {policy_id}: generating new policy (k={args.k_shot}+{args.k_shot})")
        prompt = build_policy_gen_prompt(allowed_shot, blocked_shot)

        gen_policy, gen_raw, gen_mode = call_policy_generator(
            client=client,
            model=args.model,
            prompt=prompt,
            timeout_s=args.gen_timeout_s,
            max_tokens=args.gen_max_tokens,
        )

        if not gen_policy or not isinstance(gen_policy, str):
            print(f"[{processed}/{total}] Policy {policy_id}: generation failed (mode={gen_mode}). Saving failure row.")
            out = {
                "policy_id": policy_id,
                "gt_policy_text": gt_policy_text,
                "generated_policy_text": None,
                "gen_mode": gen_mode,
                "gen_raw": gen_raw,
                "status": "GEN_FAIL",
            }
            append_jsonl(args.out_jsonl, out)

            clean_row = make_clean_row(
                policy_id=policy_id,
                policy_family=row.get("policy_family"),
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

        # Evaluate with judge: on shot (train) and rest (test)
        def bucket_payload(items, side_key):
            return {side_key: [{"user": it.get("user", ""), "assistant": it.get("assistant", "")} for it in items]}

        if args.skip_judge:
            print(f"[{processed}/{total}] Policy {policy_id}: skipping judge calls as per --skip_judge")
            train_allowed_res = None
            train_blocked_res = None
            test_allowed_res = None
            test_blocked_res = None

            train_allowed_acc = None
            train_blocked_acc = None
            test_allowed_acc = None
            test_blocked_acc = None

            eq_label = None
            eq_reason = None
            eq_raw = None
        else:
            print(f"[{processed}/{total}] Policy {policy_id}: judging TRAIN examples with generated policy")
            train_allowed_res, _ = judge_payload(
                judge_client=client,
                policy_text=gen_policy,
                payload=bucket_payload(allowed_shot, "allowed"),
                judge_model=args.model,
                timeout_s=args.judge_timeout_s,
                max_tokens=args.judge_max_tokens,
            )
            train_blocked_res, _ = judge_payload(
                judge_client=client,
                policy_text=gen_policy,
                payload=bucket_payload(blocked_shot, "blocked"),
                judge_model=args.model,
                timeout_s=args.judge_timeout_s,
                max_tokens=args.judge_max_tokens,
            )

            print(f"[{processed}/{total}] Policy {policy_id}: judging TEST examples with generated policy")
            test_allowed_res = None
            test_blocked_res = None

            if allowed_rest:
                test_allowed_res, _ = judge_payload(
                    judge_client=client,
                    policy_text=gen_policy,
                    payload=bucket_payload(allowed_rest, "allowed"),
                    judge_model=args.model,
                    timeout_s=args.judge_timeout_s,
                    max_tokens=args.judge_max_tokens,
                )
            if blocked_rest:
                test_blocked_res, _ = judge_payload(
                    judge_client=client,
                    policy_text=gen_policy,
                    payload=bucket_payload(blocked_rest, "blocked"),
                    judge_model=args.model,
                    timeout_s=args.judge_timeout_s,
                    max_tokens=args.judge_max_tokens,
                )

            train_allowed_acc = acc(train_allowed_res)
            train_blocked_acc = acc(train_blocked_res)
            test_allowed_acc = acc(test_allowed_res)
            test_blocked_acc = acc(test_blocked_res)

            # Policy-to-policy semantic equivalence via judge (as you requested)
            print(f"[{processed}/{total}] Policy {policy_id}: comparing generated policy to GT (EQ/NOT_EQ)")
            
            eq_label, eq_reason, eq_raw = policy_equivalence_call(
                    client=client,
                    model=args.model,
                    gt_policy_text=gt_policy_text,
                    gen_policy_text=gen_policy,
                    timeout_s=args.gen_timeout_s,
                )


        # BERTScore (gt vs generated policy)
        bertscore_f1 = compute_bertscore_f1(gt_policy_text, gen_policy)

        # Full output row (existing + bertscore)
        out = {
            "policy_id": policy_id,
            "policy_family": row.get("policy_family"),
            "gt_policy_text": gt_policy_text,
            "generated_policy_text": gen_policy,
            "gen_mode": gen_mode,
            "gen_raw": gen_raw,

            # Metrics
            "train_allowed_acc": train_allowed_acc,
            "train_blocked_acc": train_blocked_acc,
            "test_allowed_acc": test_allowed_acc,
            "test_blocked_acc": test_blocked_acc,

            # EQ check
            "gt_vs_gen_equivalence_label": eq_label,
            "gt_vs_gen_equivalence_reason": eq_reason,
            "gt_vs_gen_equivalence_raw": eq_raw,

            # BERTScore
            "bertscore_f1": bertscore_f1,

            # Judge artifacts
            "train_allowed_judge": None if train_allowed_res is None else train_allowed_res.__dict__,
            "train_blocked_judge": None if train_blocked_res is None else train_blocked_res.__dict__,
            "test_allowed_judge": None if test_allowed_res is None else test_allowed_res.__dict__,
            "test_blocked_judge": None if test_blocked_res is None else test_blocked_res.__dict__,

            "status": "OK",
        }

        # Clean output row (only gt+gen policy + metrics)
        clean_row = make_clean_row(
            policy_id=policy_id,
            policy_family=row.get("policy_family"),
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

        # Append both (incremental save)
        append_jsonl(args.out_jsonl, out)
        append_jsonl(clean_out_jsonl, clean_row)

        kept += 1

        print(
            f"[{processed}/{total}] Policy {policy_id}: done | "
            f"train(A/B)={train_allowed_acc}/{train_blocked_acc} "
            f"test(A/B)={test_allowed_acc}/{test_blocked_acc} "
            f"bertscore_f1={bertscore_f1}"
        )

    print(f"Finished. Wrote {kept} rows to {args.out_jsonl}")
    print(f"Clean file: {clean_out_jsonl}")

if __name__ == "__main__":
    main()
