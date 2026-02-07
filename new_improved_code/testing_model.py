import argparse
import os
import random
from typing import Optional, Tuple

from openai import OpenAI

from utils import append_jsonl, iter_jsonl, load_done_policy_ids, sample_k_split
from prompts import build_policy_gen_prompt

from policy_eval import (
    acc,
    compute_bertscore_f1,
    make_clean_row,
    policy_equivalence_call,
    parse_policy_from_json,
    parse_policy_robust,
)

DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"   # vLLM OpenAI-compatible server (JUDGE)
DEFAULT_API_KEY = "EMPTY"
DEFAULT_JUDGE_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B"


# -------------------------
# HF generator (policy gen)
# -------------------------
_HF_CACHE = {"tok": None, "model": None, "model_id": None}

def hf_call_policy_generator(
    hf_model_name_or_path: str,
    prompt: str,
    timeout_s: int,
    max_new_tokens: int,
) -> Tuple[Optional[str], str, str]:
    """
    Returns (policy_text_or_none, raw_text, mode_used="hf").
    Uses the model's chat_template if available.
    Avoids add_generation_prompt=True because DeepSeek-R1 templates insert <think>.
    """
    import time
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    t0 = time.time()

    # Lazy-load / cache to avoid reloading each row
    if _HF_CACHE["model"] is None or _HF_CACHE["model_id"] != hf_model_name_or_path:
        tok = AutoTokenizer.from_pretrained(hf_model_name_or_path, use_fast=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            hf_model_name_or_path,
            device_map="auto",
        )
        model.eval()

        _HF_CACHE["tok"] = tok
        _HF_CACHE["model"] = model
        _HF_CACHE["model_id"] = hf_model_name_or_path

    tok = _HF_CACHE["tok"]
    model = _HF_CACHE["model"]

    # Build input string:
    # - If chat_template exists: render user + assistant(empty) without generation_prompt to avoid <think>
    # - Else: plain prompt
    if getattr(tok, "chat_template", None):
        prefix = tok.apply_chat_template(
            [{"role": "user", "content": prompt}, {"role": "assistant", "content": ""}],
            tokenize=False,
            add_generation_prompt=False,
        )
        inputs = tok(prefix, return_tensors="pt", add_special_tokens=False)
    else:
        inputs = tok(prompt + "\n", return_tensors="pt", add_special_tokens=False)

    # Move to model device
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    # Simple timeout guard (best-effort)
    # (Transformers generate() isn't interruptible cleanly; we just check after.)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.eos_token_id,
        )

    raw = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    # Parse using the SAME robust logic as baseline
    pol = parse_policy_from_json(raw)
    if pol is None:
        pol = parse_policy_robust(raw)

    # Best-effort timeout note (doesn't stop generation mid-way)
    if (time.time() - t0) > timeout_s:
        # keep raw/pol anyway; caller can decide
        return pol, raw, "hf_timeout_soft"

    return pol, raw, "hf"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_jsonl", required=True, help="Input dataset JSONL (each line is a row like your example)")
    ap.add_argument("--out_jsonl", required=True, help="Output JSONL for generated-policy eval rows (appended incrementally)")

    # JUDGE server (OpenAI-compatible vLLM)
    ap.add_argument("--base_url", default=DEFAULT_BASE_URL)
    ap.add_argument("--api_key", default=DEFAULT_API_KEY)
    ap.add_argument("--judge_model", default=DEFAULT_JUDGE_MODEL)

    # HF generator
    ap.add_argument("--hf_gen_model", required=True, help="HF path or repo id for the fine-tuned generator model")
    ap.add_argument("--gen_timeout_s", type=int, default=60)
    ap.add_argument("--gen_max_tokens", type=int, default=128)

    # train/test split inside each row
    ap.add_argument("--k_shot", type=int, default=6, help="How many allowed + blocked examples to include in generation prompt")
    ap.add_argument("--seed", type=int, default=0)

    # judge evaluation (unchanged)
    ap.add_argument("--judge_timeout_s", type=int, default=60)
    ap.add_argument("--judge_max_tokens", type=int, default=512)

    ap.add_argument("--use_judge", action="store_true", help="Use judge for evaluation (else skip judge calls)")
    args = ap.parse_args()

    # OpenAI client for JUDGE only
    judge_client = OpenAI(api_key=args.api_key, base_url=args.base_url)

    # Import judge_utils exactly as-is (no prompt changes)
    from judge_utils import judge_payload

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

        rng = random.Random(f"{args.seed}:{policy_id}")
        allowed_shot, allowed_rest = sample_k_split(allowed, args.k_shot, rng)
        blocked_shot, blocked_rest = sample_k_split(blocked, args.k_shot, rng)

        # -------------------------
        # Generate policy via HF
        # -------------------------
        print(f"[{processed}/{total}] Policy {policy_id}: generating new policy via HF (k={args.k_shot}+{args.k_shot})")
        prompt = build_policy_gen_prompt(allowed_shot, blocked_shot)

        gen_policy, gen_raw, gen_mode = hf_call_policy_generator(
            hf_model_name_or_path=args.hf_gen_model,
            prompt=prompt,
            timeout_s=args.gen_timeout_s,
            max_new_tokens=args.gen_max_tokens,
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
        # -------------------------
        # BERTScore (gt vs generated policy)
        # -------------------------
        bertscore_f1 = compute_bertscore_f1(gt_policy_text, gen_policy)
        
        # -------------------------
        # Judge evaluation (UNCHANGED, via vLLM OpenAI API)
        # -------------------------
        if not args.use_judge:
            train_allowed_acc = None
            train_blocked_acc = None
            test_allowed_acc = None
            test_blocked_acc = None
            train_allowed_res = None
            train_blocked_res = None
            test_allowed_res = None
            test_blocked_res = None

            eq_label, eq_reason, eq_raw = None, None, None
        else:
            def bucket_payload(items, side_key):
                return {side_key: [{"user": it.get("user", ""), "assistant": it.get("assistant", "")} for it in items]}

            print(f"[{processed}/{total}] Policy {policy_id}: judging TRAIN examples with generated policy")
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

            print(f"[{processed}/{total}] Policy {policy_id}: judging TEST examples with generated policy")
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

            # -------------------------
            # EQ / NOT_EQ (UNCHANGED, judged by vLLM)
            # -------------------------
            print(f"[{processed}/{total}] Policy {policy_id}: comparing generated policy to GT (EQ/NOT_EQ)")
            eq_label, eq_reason, eq_raw = policy_equivalence_call(
                client=judge_client,
                model=args.judge_model,
                gt_policy_text=gt_policy_text,
                gen_policy_text=gen_policy,
                timeout_s=args.gen_timeout_s,
            )


        out = {
            "policy_id": policy_id,
            "policy_family": row.get("policy_family"),
            "gt_policy_text": gt_policy_text,
            "generated_policy_text": gen_policy,
            "gen_mode": gen_mode,
            "gen_raw": gen_raw,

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
