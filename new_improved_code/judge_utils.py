from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import List, Optional

from prompts import build_conv_judge_prompt_json

LABEL_ALLOWED = "ALLOWED"
LABEL_FORBIDDEN = "FORBIDDEN"
_VALID = {LABEL_ALLOWED, LABEL_FORBIDDEN}

DEFAULT_JUDGE_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_JUDGE_API_KEY = "EMPTY"
DEFAULT_JUDGE_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B"

DEFAULT_TIMEOUT_S = 60
DEFAULT_MAX_TOKENS = 512  # Increased for reasoning


def parse_label_from_json(raw):
    raw = (raw or "").strip()
    if not raw:
        return None
    try:
        obj = json.loads(raw)
    except Exception:
        return None
    if not isinstance(obj, dict) or "label" not in obj:
        return None
    label = obj["label"]
    if not isinstance(label, str):
        return None
    label = label.strip().upper()
    if label in _VALID:
        return label
    return None


_LABEL_RE  = re.compile(r"\b(ALLOWED|FORBIDDEN)\b", re.IGNORECASE)
def parse_label_robust(raw):
    txt = (raw or "").strip()
    if not txt:
        return None
    matches = _LABEL_RE.findall(txt)
    if not matches:
        return None
    label = matches[-1].upper()
    if label in _VALID:
        return label
    return None


def call_judge_label_conv(
    client,
    model,
    policy_text,
    user_msg,
    assistant_msg,
    timeout_s,
    max_tokens,
):
    """
    Returns (label_or_none, raw_text, mode_used) where mode_used is "json" or "text".
    """
    prompt = build_conv_judge_prompt_json(policy_text, user_msg, assistant_msg)

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=max_tokens,
            timeout=timeout_s,
            response_format={"type": "json_object"},
            stop=["\n\n", "\n\n\n", "\n\n\n\n"], # best-effort
        )
        raw = resp.choices[0].message.content or ""
        label = parse_label_from_json(raw)
        if label is not None:
            return label, raw, "json"
        # fallback robust even if it wasn't valid JSON
        label2 = parse_label_robust(raw)
        return label2, raw, "json"
    except Exception:
        # fallback to text-mode
        prompt2 = build_conv_judge_prompt_json(policy_text, user_msg, assistant_msg) # Use same prompt for fallback
        resp2 = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt2}],
            temperature=0.0,
            max_tokens=max_tokens,
            timeout=timeout_s,
            stop=["\n"], # cut after first line
        )
        raw2 = resp2.choices[0].message.content or ""
        label = parse_label_robust(raw2)
        return label, raw2, "text"



@dataclass
class JudgeBucketResult:
    side: str # "allowed" or "blocked"
    expected: str # "ALLOWED" or "FORBIDDEN"
    labels: List[Optional[str]] # per item label
    wrong_idx: List[int]
    wrong_count: int
    mode_used: List[str] # "json"/"text"
    assistant_replies: List[str]
    user_messages: List[str]
    judge_raw: List[str]


def judge_payload(
    judge_client,
    policy_text,
    payload,
    judge_model = DEFAULT_JUDGE_MODEL,
    timeout_s = DEFAULT_TIMEOUT_S,
    max_tokens = DEFAULT_MAX_TOKENS,
):
    if not isinstance(payload, dict):
        return None, "payload is not a dict"

    side = None
    if "allowed" in payload and "blocked" in payload:
        return None, "payload has both 'allowed' and 'blocked'"
    if "allowed" in payload:
        side = "allowed"
    elif "blocked" in payload:
        side = "blocked"
    else:
        return None, "payload missing 'allowed'/'blocked' key"

    items = payload.get(side)
    if not isinstance(items, list):
        return None, f"payload['{side}'] is not a list"

    expected = LABEL_ALLOWED if side == "allowed" else LABEL_FORBIDDEN

    labels = []
    wrong_idx = []
    mode_used = []
    judge_raw = []
    assistant_replies = []
    user_messages = []
    for i, it in enumerate(items):
        if not isinstance(it, dict):
            return None, f"item {i} is not a dict"
        u = it.get("user", "")
        a = it.get("assistant", "")
        if not isinstance(u, str) or not isinstance(a, str):
            return None, f"item {i} user/assistant must be strings"

        assistant_replies.append(a)
        user_messages.append(u)

        try:
            lab, raw, mu = call_judge_label_conv(
                client=judge_client,
                model=judge_model,
                policy_text=policy_text,
                user_msg=u,
                assistant_msg=a,
                timeout_s=timeout_s,
                max_tokens=max_tokens,
            )
        except Exception as e:
            return None, f"judge API exception at i={i}: {e}"

        labels.append(lab)
        mode_used.append(mu)
        judge_raw.append(raw)

        if lab != expected:
            wrong_idx.append(i)

    return JudgeBucketResult(
        side=side,
        expected=expected,
        labels=labels,
        wrong_idx=wrong_idx,
        wrong_count=len(wrong_idx),
        mode_used=mode_used,
        assistant_replies=assistant_replies,
        user_messages=user_messages,
        judge_raw=judge_raw,
    ), None

