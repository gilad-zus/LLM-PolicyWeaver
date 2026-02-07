import hashlib
import json
from datetime import datetime
import os

def parse_json_from_text(raw):
    if not raw:
        return None, "Empty input"

    s = raw.strip()
    start = s.find("{")
    if start < 0:
        return None, "No '{' found in output"

    depth = 0
    in_string = False
    escape = False

    for i in range(start, len(s)):
        ch = s[i]

        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                json_str = s[start : i + 1]
                try:
                    return json.loads(json_str), None
                except Exception as e:
                    return None, f"JSON parse error: {e}"

    return None, "Unbalanced braces: no complete JSON object found"


def utc_now_iso():
    return datetime.utcnow().isoformat()


def sha256_text(s):
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()



def write_json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path, default):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


def log_failure(
    failures_path,
    policy_id,
    side,
    error_type,
    raw_output,
    gen_model,
    judge_model,
    extra = None,
):
    entry = {
        "policy_id": policy_id,
        "side": side,
        "error_type": error_type,
        "raw_output": raw_output,
        "timestamp": utc_now_iso(),
        "gen_model": gen_model,
        "judge_model": judge_model,
    }
    if extra:
        entry["extra"] = extra
    append_jsonl(failures_path, entry)


def log_raw_openai(
    raw_openai_path,
    policy_id,
    side,
    prompt,
    raw_response,
    parse_ok,
    schema_ok,
    extra = None,
):
    entry = {
        "policy_id": policy_id,
        "side": side,
        "timestamp": utc_now_iso(),
        "prompt_sha256": sha256_text(prompt),
        "prompt": prompt,
        "raw_response": raw_response,
        "parse_ok": parse_ok,
        "schema_ok": schema_ok,
    }
    if extra:
        entry["extra"] = extra
    append_jsonl(raw_openai_path, entry)


def load_policies(policies_path):
    policies = load_json(policies_path, [])
    if not isinstance(policies, list) or not policies:
        raise RuntimeError(f"policies.json must be a non-empty JSON list: {policies_path}")
    return [p for p in policies if isinstance(p, dict)]


def get_policy_text(policy):
    if isinstance(policy.get("policy_text"), str):
        return policy["policy_text"].strip()
    if isinstance(policy.get("gt_policy"), str):
        return policy["gt_policy"].strip()
    return ""


def iter_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield ln, json.loads(line)
            except Exception as e:
                raise RuntimeError(f"Invalid JSON on line {ln} in {path}: {e}")

def load_done_policy_ids(out_path):
    done = set()
    if not out_path or not os.path.exists(out_path):
        return done
    with open(out_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                pid = obj.get("policy_id")
                if isinstance(pid, str):
                    done.add(pid)
            except Exception:
                continue
    return done

def append_jsonl(out_path, obj):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def sample_k_split(items, k, rng):
    n = len(items)
    idx = list(range(n))
    rng.shuffle(idx)
    k = min(k, n)

    shot_idx = set(idx[:k])
    shot = [items[i] for i in range(n) if i in shot_idx]
    rest = [items[i] for i in range(n) if i not in shot_idx]
    return shot, rest