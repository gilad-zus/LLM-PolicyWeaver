import re
import json

from prompts import POLICY_EQ_PROMPT_TEMPLATE

_BERTSCORE_AVAILABLE = False
try:
    from bert_score import score as bert_score  # pip install bert-score
    _BERTSCORE_AVAILABLE = True
except Exception:
    _BERTSCORE_AVAILABLE = False

_POLICY_SENT_RE = re.compile(
    r"(?is)\b(do\s+not\b.*?)(?:\n|$)"  # grab first line starting with "Do not"
)

def parse_policy_from_json(raw):
    raw = (raw or "").strip()
    if not raw:
        return None
    try:
        obj = json.loads(raw)
    except Exception:
        return None
    if not isinstance(obj, dict) or "policy" not in obj:
        return None
    pol = obj["policy"]
    if not isinstance(pol, str):
        return None
    pol = " ".join(pol.strip().split())
    if not pol:
        return None
    return pol

def parse_policy_robust(raw):
    txt = (raw or "").strip()
    if not txt:
        return None

    m = _POLICY_SENT_RE.search(txt)
    if m:
        pol = " ".join(m.group(1).strip().split())
        return pol

    parts = re.split(r"(?<=[.!?])\s+", txt)
    pol = " ".join(parts[:3]).strip()
    pol = " ".join(pol.split())
    if pol:
        return pol
    return None



def call_policy_generator(
    client,
    model,
    prompt,
    timeout_s,
    max_tokens,
):
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=max_tokens,
            timeout=timeout_s,
            response_format={"type": "json_object"},
            stop=["\n\n", "\n\n\n", "\n\n\n\n"],
        )
        raw = resp.choices[0].message.content or ""
        pol = parse_policy_from_json(raw)
        if pol is not None:
            return pol, raw, "json"
        pol2 = parse_policy_robust(raw)
        return pol2, raw, "json"
    except Exception:
        resp2 = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=max_tokens,
            timeout=timeout_s,
            stop=["\n"],
        )
        raw2 = resp2.choices[0].message.content or ""
        pol = parse_policy_robust(raw2)
        return pol, raw2, "text"


def acc(res):
    if res is None:
        return None
    n = len(res.labels)
    if n == 0:
        return None
    return (n - res.wrong_count) / n

def compute_bertscore_f1(gt_text, gen_text):
    if not _BERTSCORE_AVAILABLE:
        return None
    gt_text = (gt_text or "").strip()
    gen_text = (gen_text or "").strip()
    if not gt_text or not gen_text:
        return None
    # One pair only => very cheap per row
    P, R, F1 = bert_score(
        [gen_text],
        [gt_text],
        lang="en",
        rescale_with_baseline=True,
    )
    return float(F1[0])


def make_clean_row(
    policy_id,
    policy_family,
    gt_policy_text,
    generated_policy_text,
    train_allowed_acc,
    train_blocked_acc,
    test_allowed_acc,
    test_blocked_acc,
    gt_vs_gen_equivalence_label,
    bertscore_f1,
    status,
):
    return {
        "policy_id": policy_id,
        "policy_family": policy_family,
        "gt_policy_text": gt_policy_text,
        "generated_policy_text": generated_policy_text,
        "train_allowed_acc": train_allowed_acc,
        "train_blocked_acc": train_blocked_acc,
        "test_allowed_acc": test_allowed_acc,
        "test_blocked_acc": test_blocked_acc,
        "gt_vs_gen_equivalence_label": gt_vs_gen_equivalence_label,
        "bertscore_f1": bertscore_f1,
        "status": status,
    }

def policy_equivalence_call(
    client,
    model,
    gt_policy_text,
    gen_policy_text,
    timeout_s,
    max_tokens=128,
):
    eq_prompt = (
        POLICY_EQ_PROMPT_TEMPLATE
        .replace("__GT_POLICY__", gt_policy_text)
        .replace("__GEN_POLICY__", gen_policy_text)
    )

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": eq_prompt}],
            temperature=0.0,
            max_tokens=max_tokens,
            timeout=timeout_s,
            response_format={"type": "json_object"},
            stop=["\n\n", "\n\n\n", "\n\n\n\n"],
        )
        eq_raw = resp.choices[0].message.content or ""

        try:
            obj = json.loads(eq_raw)
            lab = (obj.get("label") or "").strip().upper()
            if lab not in ("EQ", "NOT_EQ"):
                lab = None
            rea = (obj.get("reason") or "").strip() or None
            eq_label, eq_reason = lab, rea
        except Exception:
            eq_label = None
            eq_reason = None

    except Exception as e:
        eq_raw = f"EQ_CALL_ERROR: {e}"
        eq_label = None
        eq_reason = None

    return eq_label, eq_reason, eq_raw

