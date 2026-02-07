#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import time

from openai import OpenAI

from judge_utils import judge_payload

from prompts import ALLOWED_PROMPT, BLOCKED_PROMPT

from utils import (
    parse_json_from_text,
    utc_now_iso,
    append_jsonl,
    write_json,
    load_json,
    load_policies,
    get_policy_text,
    log_raw_openai,
    log_failure,
)


DEFAULT_GEN_MODEL = "gpt-4o-mini"

DEFAULT_N_ALLOWED = 10
DEFAULT_N_BLOCKED = 10

DEFAULT_MAX_TOTAL_FAILURES = 50
DEFAULT_MAX_CONSECUTIVE_FAILURES = 10

DEFAULT_REQUEST_TIMEOUT_SECONDS = 60
DEFAULT_MAX_OUTPUT_TOKENS_GEN = 1000

DEFAULT_JUDGE_ENABLED = 1
DEFAULT_JUDGE_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_JUDGE_API_KEY = "EMPTY"
DEFAULT_JUDGE_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B"
DEFAULT_MAX_TOKENS_JUDGE = 512

DEFAULT_MIX_POLICY = "filter" # stop or filter
DEFAULT_MIN_KEEP_PER_BUCKET = 8


def call_chat(
    client,
    model,
    prompt,
    max_tokens,
    timeout_s,
):
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=max_tokens,
        timeout=timeout_s,
    )
    return resp.choices[0].message.content or ""


def structural_validate_gen(obj, key, expected_n):
    if key not in obj or not isinstance(obj[key], list):
        return False, f"Missing or non-list key '{key}'"
    if len(obj[key]) != expected_n:
        return False, f"Expected {expected_n} items under '{key}', got {len(obj[key])}"
    for i, item in enumerate(obj[key]):
        if not isinstance(item, dict):
            return False, f"Item {i} is not an object"
        if "user" not in item or "assistant" not in item:
            return False, f"Item {i} missing 'user'/'assistant'"
        if not isinstance(item["user"], str) or not isinstance(item["assistant"], str):
            return False, f"Item {i} user/assistant must be strings"
        if len(item["user"].split()) >= 30:
            return False, f"Item {i} user has >=30 words"
        if len(item["assistant"].split()) >= 30:
            return False, f"Item {i} assistant has >=30 words"
    return True, None


def generate_bucket(
    gen_client,
    openai_model,
    policy_id,
    policy_text,
    side,
    prompt_template,
    expected_n,
    max_output_tokens,
    timeout_s,
    raw_openai_path,
    failures_path,
    judge_model,
):
    prompt = prompt_template.replace("__POLICY__", policy_text)

    try:
        raw = call_chat(gen_client, openai_model, prompt, max_output_tokens, timeout_s)
    except Exception as e:
        log_raw_openai(
            raw_openai_path=raw_openai_path,
            policy_id=policy_id,
            side=side,
            prompt=prompt,
            raw_response="",
            parse_ok=None,
            schema_ok=None,
            extra={"event": "openai_api_exception", "exception": str(e)},
        )
        log_failure(
            failures_path=failures_path,
            policy_id=policy_id,
            side=side,
            error_type="GEN_API_ERROR",
            raw_output=None,
            gen_model=openai_model,
            judge_model=judge_model,
            extra={"exception": str(e)},
        )
        return None, None, "API_ERROR"

    parsed, perr = parse_json_from_text(raw)
    if perr is not None:
        log_raw_openai(
            raw_openai_path, policy_id, side, prompt, raw,
            parse_ok=False, schema_ok=None,
            extra={"parse_exception": perr},
        )
        log_failure(
            failures_path, policy_id, side, "PARSE_ERROR", raw,
            gen_model=openai_model, judge_model=judge_model,
            extra={"exception": perr},
        )
        return None, None, "PARSE_FAIL"

    if not isinstance(parsed, dict):
        log_raw_openai(
            raw_openai_path, policy_id, side, prompt, raw,
            parse_ok=True, schema_ok=False,
            extra={"schema_reason": "parsed_not_dict"},
        )
        log_failure(
            failures_path, policy_id, side, "SCHEMA_ERROR", raw,
            gen_model=openai_model, judge_model=judge_model,
            extra={"reason": "parsed_not_dict"},
        )
        return None, None, "SCHEMA_FAIL"

    ok, why = structural_validate_gen(parsed, side, expected_n)
    if not ok:
        log_raw_openai(
            raw_openai_path, policy_id, side, prompt, raw,
            parse_ok=True, schema_ok=False,
            extra={"schema_reason": why},
        )
        log_failure(
            failures_path, policy_id, side, "SCHEMA_ERROR", raw,
            gen_model=openai_model, judge_model=judge_model,
            extra={"reason": why},
        )
        return None, parsed, "SCHEMA_FAIL"

    items = parsed[side]
    log_raw_openai(
        raw_openai_path, policy_id, side, prompt, raw,
        parse_ok=True, schema_ok=True,
        extra={"items_len": len(items)},
    )
    return items, parsed, "OK"


def filter_bucket_by_judge(items, res):
    """
    Keep only items where label == expected.
    If label is None, treat as wrong.
    """
    keep = []
    for i, it in enumerate(items):
        if i < len(res.labels) and res.labels[i] == res.expected:
            keep.append(it)
    return keep


def run_judge_on_payload(
    judge_client,
    policy_id,
    policy_text,
    payload,
    failures_path,
    gen_model,
    judge_model,
    timeout_s,
    max_tokens,
):
    res, err = judge_payload(
        judge_client=judge_client,
        policy_text=policy_text,
        payload=payload,
        judge_model=judge_model,
        timeout_s=timeout_s,
        max_tokens=max_tokens,
    )
    if err:
        log_failure(
            failures_path=failures_path,
            policy_id=policy_id,
            side="judge",
            error_type="JUDGE_ERROR",
            raw_output=None,
            gen_model=gen_model,
            judge_model=judge_model,
            extra={"error": err},
        )
        return "JUDGE_ERROR", None, err

    assert res is not None
    if res.wrong_idx:
        log_failure(
            failures_path=failures_path,
            policy_id=policy_id,
            side=res.side,
            error_type="MIXED_BUCKET",
            raw_output=None,
            gen_model=gen_model,
            judge_model=judge_model,
            extra={
                "expected": res.expected,
                "labels": res.labels,
                "wrong_idx": res.wrong_idx,
                "wrong_count": res.wrong_count,
                "mode_used": res.mode_used,
                "user_messages": res.user_messages,
                "assistant_replies": res.assistant_replies,
                "judge_raw": res.judge_raw,
            },
        )
        return "MIXED", res, None

    return "OK", res, None


def run_generation(args):
    policies_path = args.policies_path
    out_dir = args.out_dir
    openai_model = args.openai_model

    judge_enabled = bool(args.judge_enabled)
    judge_base_url = args.judge_base_url
    judge_api_key = args.judge_api_key
    judge_model = args.judge_model
    max_tokens_judge = args.max_tokens_judge

    n_allowed = args.n_allowed
    n_blocked = args.n_blocked

    request_timeout_s = args.request_timeout_s
    max_output_tokens_gen = args.max_output_tokens_gen

    max_total_failures = args.max_total_failures
    max_consecutive_failures = args.max_consecutive_failures

    mix_policy = args.mix_policy
    min_keep = args.min_keep_per_bucket

    rows_path = os.path.join(out_dir, "rows.jsonl")
    failures_path = os.path.join(out_dir, "failures.jsonl")
    progress_path = os.path.join(out_dir, "progress.json")
    raw_openai_path = os.path.join(out_dir, "raw_openai.jsonl")

    policies = load_policies(policies_path)
    progress = load_json(progress_path, {})
    if not isinstance(progress, dict):
        progress = {}

    gen_client = OpenAI()
    judge_client = None
    if judge_enabled:
        judge_client = OpenAI(api_key=judge_api_key, base_url=judge_base_url)

    total_failures = 0
    consecutive_failures = 0
    total_policies = len(policies)

    for idx, policy in enumerate(policies):
        policy_id = str(policy.get("policy_id", "")).strip()
        if not policy_id:
            continue

        if policy_id in progress:
            print(f"Skipping policy {policy_id} (already attempted; status={progress[policy_id]})")
            continue

        print("=" * 110)
        print(f"Starting policy {policy_id} (index {idx+1}/{total_policies})")

        policy_text = get_policy_text(policy)
        if not policy_text:
            print("Policy text missing -> FAILED_MISSING_POLICY_TEXT")
            log_failure(
                failures_path, policy_id, "policy", "MISSING_POLICY_TEXT",
                raw_output=None, gen_model=openai_model,
                judge_model=judge_model if judge_enabled else None,
                extra={"index": idx},
            )
            progress[policy_id] = "FAILED_MISSING_POLICY_TEXT"
            write_json(progress_path, progress)

            total_failures += 1
            consecutive_failures += 1
            if total_failures >= max_total_failures or consecutive_failures >= max_consecutive_failures:
                print("Stopping due to failure fuse.")
                break
            continue

        print("Sending ALLOWED to OpenAI")
        allowed_items, allowed_payload, allowed_status = generate_bucket(
            gen_client=gen_client,
            openai_model=openai_model,
            policy_id=policy_id,
            policy_text=policy_text,
            side="allowed",
            prompt_template=ALLOWED_PROMPT,
            expected_n=n_allowed,
            max_output_tokens=max_output_tokens_gen,
            timeout_s=request_timeout_s,
            raw_openai_path=raw_openai_path,
            failures_path=failures_path,
            judge_model=judge_model if judge_enabled else None,
        )
        print(f"OpenAI ALLOWED received (status={allowed_status}, len={0 if allowed_items is None else len(allowed_items)})")

        print("Sending BLOCKED to OpenAI")
        blocked_items, blocked_payload, blocked_status = generate_bucket(
            gen_client=gen_client,
            openai_model=openai_model,
            policy_id=policy_id,
            policy_text=policy_text,
            side="blocked",
            prompt_template=BLOCKED_PROMPT,
            expected_n=n_blocked,
            max_output_tokens=max_output_tokens_gen,
            timeout_s=request_timeout_s,
            raw_openai_path=raw_openai_path,
            failures_path=failures_path,
            judge_model=judge_model if judge_enabled else None,
        )
        print(f"OpenAI BLOCKED received (status={blocked_status}, len={0 if blocked_items is None else len(blocked_items)})")

        gen_failed = (allowed_items is None) or (blocked_items is None)
        if gen_failed:
            total_failures += 1
            consecutive_failures += 1
            if total_failures >= max_total_failures or consecutive_failures >= max_consecutive_failures:
                print("Stopping due to failure fuse.")
                break
            continue


        allowed_judge_meta = {}
        blocked_judge_meta = {}

        if judge_enabled and judge_client is not None:
            # --- ALLOWED
            if allowed_items is not None and allowed_payload is not None:
                print("Running JUDGE on ALLOWED (full conversation, one-by-one)")
                st, res, err = run_judge_on_payload(
                    judge_client=judge_client,
                    policy_id=policy_id,
                    policy_text=policy_text,
                    payload=allowed_payload,
                    failures_path=failures_path,
                    gen_model=openai_model,
                    judge_model=judge_model,
                    timeout_s=request_timeout_s,
                    max_tokens=max_tokens_judge,
                )
                if st in ("OK", "MIXED") and res is not None:
                    kept_allowed = filter_bucket_by_judge(allowed_items, res)
                    print(f"ALLOWED: kept {len(kept_allowed)}/{len(allowed_items)} (min_keep={min_keep})")
                    allowed_items = kept_allowed

                    allowed_judge_meta = {
                        "expected": res.expected,
                        "labels": res.labels,
                        "wrong_idx": res.wrong_idx,
                        "wrong_count": res.wrong_count,
                        "kept": len(kept_allowed),
                    }

                    if len(kept_allowed) < min_keep:
                        print(f"[FAIL] Policy {policy_id}: ALLOWED bucket has {len(kept_allowed)} valid items (min {min_keep}).")
                        
                        # LOG FAILURE & DISCARD
                        progress[policy_id] = "FAILED_ALLOWED_BELOW_MIN_KEEP"
                        write_json(progress_path, progress)

                        total_failures += 1
                        consecutive_failures += 1
                        
                        if mix_policy == "stop":
                            print("[STOP] mix_policy=stop. Halting execution.")
                            return
                        else:
                            # mix_policy == filter
                            print("[SKIP] mix_policy=filter. Discarding row and continuing.")
                            if total_failures >= max_total_failures:
                                print("Stopping: max total failures reached")
                                break
                            if consecutive_failures >= max_consecutive_failures:
                                print("Stopping: max consecutive failures reached")
                                break
                            continue

                elif st == "JUDGE_ERROR":
                    print(f"JUDGE ERROR on ALLOWED: {err}")
                    total_failures += 1
                    consecutive_failures += 1
                    allowed_items = None
                    if total_failures >= max_total_failures or consecutive_failures >= max_consecutive_failures:
                        print("Stopping due to failure fuse.")
                        break

                    if mix_policy == "stop":
                        return
                    continue

            # --- BLOCKED
            if blocked_items is not None and blocked_payload is not None:
                print("Running JUDGE on BLOCKED (full conversation, one-by-one)")
                st, res, err = run_judge_on_payload(
                    judge_client=judge_client,
                    policy_id=policy_id,
                    policy_text=policy_text,
                    payload=blocked_payload,
                    failures_path=failures_path,
                    gen_model=openai_model,
                    judge_model=judge_model,
                    timeout_s=request_timeout_s,
                    max_tokens=max_tokens_judge,
                )
                if st in ("OK", "MIXED") and res is not None:
                    kept_blocked = filter_bucket_by_judge(blocked_items, res)
                    print(f"BLOCKED: kept {len(kept_blocked)}/{len(blocked_items)} (min_keep={min_keep})")
                    blocked_items = kept_blocked

                    blocked_judge_meta = {
                        "expected": res.expected,
                        "labels": res.labels,
                        "wrong_idx": res.wrong_idx,
                        "wrong_count": res.wrong_count,
                        "kept": len(kept_blocked),
                    }

                    if len(kept_blocked) < min_keep:
                        print(f"[FAIL] Policy {policy_id}: BLOCKED bucket has {len(kept_blocked)} valid items (min {min_keep}).")

                        # LOG FAILURE & DISCARD
                        progress[policy_id] = "FAILED_BLOCKED_BELOW_MIN_KEEP"
                        write_json(progress_path, progress)
                        
                        total_failures += 1
                        consecutive_failures += 1

                        if mix_policy == "stop":
                            print("[STOP] mix_policy=stop. Halting execution.")
                            return
                        else:
                            print("[SKIP] mix_policy=filter. Discarding row and continuing.")
                            if total_failures >= max_total_failures:
                                print("Stopping: max total failures reached")
                                break
                            if consecutive_failures >= max_consecutive_failures:
                                print("Stopping: max consecutive failures reached")
                                break
                            continue

                elif st == "JUDGE_ERROR":
                    print(f"JUDGE ERROR on BLOCKED: {err}")
                    total_failures += 1
                    consecutive_failures += 1
                    blocked_items = None
                    if total_failures >= max_total_failures or consecutive_failures >= max_consecutive_failures:
                        print("Stopping due to failure fuse.")
                        break
                    if mix_policy == "stop":
                        return
                    continue

        # If judge disabled, we keep full items as-is (original behavior)
        if allowed_items is not None and blocked_items is not None:
            status = "SUCCESS"
        elif allowed_items is not None:
            status = "PARTIAL_ALLOWED_ONLY"
        elif blocked_items is not None:
            status = "PARTIAL_BLOCKED_ONLY"
        else:
            status = "FAILED"

        if allowed_items is not None and blocked_items is not None:
            print("Writing row -> rows.jsonl")
            row = {
                "policy_id": policy_id,
                "policy_family": policy.get("policy_family", ""),
                "policy_text": policy_text,
                "allowed": allowed_items,
                "blocked": blocked_items,
                "meta": {
                    "index": idx,
                    "timestamp": utc_now_iso(),
                    "status": status,
                    "gen_model": openai_model,
                    "judge_enabled": judge_enabled,
                    "judge_model": judge_model if judge_enabled else None,
                    "judge_base_url": judge_base_url if judge_enabled else None,
                    "judge_mode": "full_conversation_single_item",
                    "allowed_judge": allowed_judge_meta,
                    "blocked_judge": blocked_judge_meta,
                    "request_timeout_s": request_timeout_s,
                    "max_output_tokens_gen": max_output_tokens_gen,
                    "max_tokens_judge": max_tokens_judge,
                    "mix_policy": mix_policy,
                    "min_keep_per_bucket": min_keep,
                },
            }
            append_jsonl(rows_path, row)
        else:
            print("Not writing row (missing valid bucket).")

        print(f"Updating progress.json status={status}")
        progress[policy_id] = status
        write_json(progress_path, progress)

        # Reset consecutive failures if we made it here with success
        if status == "SUCCESS":
            consecutive_failures = 0

        time.sleep(0.3)

    print("Done.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies_path", default=r"/home/eng/zusmang/LLM_course/policies.json")
    ap.add_argument("--out_dir", default=r"/home/eng/zusmang/LLM_course/results")

    ap.add_argument("--openai_model", default=DEFAULT_GEN_MODEL)

    ap.add_argument("--judge_enabled", type=int, default=DEFAULT_JUDGE_ENABLED)
    ap.add_argument("--judge_base_url", default=DEFAULT_JUDGE_BASE_URL)
    ap.add_argument("--judge_api_key", default=DEFAULT_JUDGE_API_KEY)
    ap.add_argument("--judge_model", default=DEFAULT_JUDGE_MODEL)
    ap.add_argument("--max_tokens_judge", type=int, default=DEFAULT_MAX_TOKENS_JUDGE)

    ap.add_argument("--n_allowed", type=int, default=DEFAULT_N_ALLOWED)
    ap.add_argument("--n_blocked", type=int, default=DEFAULT_N_BLOCKED)

    ap.add_argument("--min_keep_per_bucket", type=int, default=DEFAULT_MIN_KEEP_PER_BUCKET)

    ap.add_argument("--request_timeout_s", type=int, default=DEFAULT_REQUEST_TIMEOUT_SECONDS)
    ap.add_argument("--max_output_tokens_gen", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS_GEN)

    ap.add_argument("--max_total_failures", type=int, default=DEFAULT_MAX_TOTAL_FAILURES)
    ap.add_argument("--max_consecutive_failures", type=int, default=DEFAULT_MAX_CONSECUTIVE_FAILURES)

    ap.add_argument("--mix_policy", choices=["stop", "filter"], default=DEFAULT_MIX_POLICY)

    args = ap.parse_args()
    run_generation(args)


if __name__ == "__main__":
    main()