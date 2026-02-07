#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

import pandas as pd
import matplotlib.pyplot as plt


def iter_jsonl(path: str) -> Iterator[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception as e:
                raise RuntimeError(f"Invalid JSON on line {ln} in {path}: {e}")


def ensure_out_dir(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)


def save_plot(fig, out_path: str) -> None:
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


ACC_COLS = ["train_allowed_acc", "train_blocked_acc", "test_allowed_acc", "test_blocked_acc"]


def build_results_df(results_jsonl: str) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for obj in iter_jsonl(results_jsonl):
        pid = obj.get("policy_id")
        if pid is None:
            continue
        rows.append(
            {
                "policy_id": str(pid),
                "status": obj.get("status"),
                "train_allowed_acc": obj.get("train_allowed_acc"),
                "train_blocked_acc": obj.get("train_blocked_acc"),
                "test_allowed_acc": obj.get("test_allowed_acc"),
                "test_blocked_acc": obj.get("test_blocked_acc"),
                "eq_label": obj.get("gt_vs_gen_equivalence_label"),
                "bertscore_f1": obj.get("bertscore_f1"),
                "generated_policy_text": obj.get("generated_policy_text"),
            }
        )

    df = pd.DataFrame(rows)

    if df.empty:
        # keep columns stable
        for c in ["policy_id", "status", "eq_label", "generated_policy_text"] + ACC_COLS + ["bertscore_f1"]:
            if c not in df.columns:
                df[c] = pd.Series(dtype="object")
        return df

    df["policy_id"] = df["policy_id"].astype(str)
    df["status"] = df["status"].fillna("UNKNOWN").astype(str)
    df["eq_label"] = df["eq_label"].fillna("UNKNOWN").astype(str)

    for c in ACC_COLS + ["bertscore_f1"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    return df


def ids_in_df(df: pd.DataFrame) -> Set[str]:
    if df.empty or "policy_id" not in df.columns:
        return set()
    return set(df["policy_id"].dropna().astype(str).tolist())


def filter_to_ids(df: pd.DataFrame, keep_ids: Set[str]) -> pd.DataFrame:
    if df.empty:
        return df
    out = df[df["policy_id"].isin(keep_ids)].copy()
    # keep deterministic ordering by policy_id (optional but nice)
    out = out.sort_values("policy_id").reset_index(drop=True)
    return out


def mark_failures(df: pd.DataFrame) -> pd.DataFrame:
    """
    Failure definition for this analysis:
      - status != OK
      OR
      - any acc metric missing
      OR
      - any acc < 1.0
    """
    def is_fail_row(r: pd.Series) -> bool:
        if r.get("status") != "OK":
            return True
        for c in ACC_COLS:
            v = r.get(c)
            if pd.isna(v):
                return True
            if float(v) < 1.0:
                return True
        return False

    out = df.copy()
    out["is_fail"] = out.apply(is_fail_row, axis=1)
    return out


def summarize_one(df: pd.DataFrame, name: str, out_dir: str) -> None:
    ensure_out_dir(out_dir)

    # 1) Mean BERTScore
    mean_bert = float(df["bertscore_f1"].dropna().mean()) if df["bertscore_f1"].notna().any() else None
    with open(os.path.join(out_dir, f"{name}_mean_bertscore.txt"), "w", encoding="utf-8") as f:
        f.write(f"n_rows={len(df)}\n")
        f.write(f"mean_bertscore_f1={mean_bert}\n")

    # 2) Plot distributions of acc metrics
    for col in ACC_COLS:
        fig = plt.figure()
        plt.hist(df[col].dropna(), bins=20)
        plt.title(f"{name}: distribution of {col}")
        plt.xlabel(col)
        plt.ylabel("count")
        save_plot(fig, os.path.join(out_dir, f"{name}_hist_{col}.png"))

    # 3) EQ vs NOT_EQ counts
    eq_counts = df["eq_label"].value_counts().reset_index()
    eq_counts.columns = ["eq_label", "count"]
    eq_counts.to_csv(os.path.join(out_dir, f"{name}_eq_counts.csv"), index=False)

    fig = plt.figure()
    plt.bar(eq_counts["eq_label"], eq_counts["count"])
    plt.title(f"{name}: EQ vs NOT_EQ counts")
    plt.xlabel("eq_label")
    plt.ylabel("count")
    save_plot(fig, os.path.join(out_dir, f"{name}_eq_counts.png"))

    # 4) BERTScore distribution
    if df["bertscore_f1"].notna().any():
        fig = plt.figure()
        plt.hist(df["bertscore_f1"].dropna(), bins=20)
        plt.title(f"{name}: BERTScore F1 distribution")
        plt.xlabel("bertscore_f1")
        plt.ylabel("count")
        save_plot(fig, os.path.join(out_dir, f"{name}_hist_bertscore_f1.png"))

    # 5) Fail rate by BERTScore + fail rate by EQ label
    df2 = mark_failures(df)

    # 5a) fail rate by EQ label
    fail_by_eq = df2.groupby("eq_label")["is_fail"].mean().reset_index()
    fail_by_eq.to_csv(os.path.join(out_dir, f"{name}_fail_rate_by_eq.csv"), index=False)

    fig = plt.figure()
    plt.bar(fail_by_eq["eq_label"], fail_by_eq["is_fail"])
    plt.title(f"{name}: fail rate by EQ label")
    plt.xlabel("eq_label")
    plt.ylabel("fail_rate")
    save_plot(fig, os.path.join(out_dir, f"{name}_fail_rate_by_eq.png"))

    # 5b) fail rate by bertscore bins
    if df2["bertscore_f1"].notna().any():
        bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        df3 = df2.copy()
        df3["bertscore_bin"] = pd.cut(df3["bertscore_f1"], bins=bins, include_lowest=True)

        bin_stats = df3.groupby("bertscore_bin").agg(
            n=("policy_id", "count"),
            fail_rate=("is_fail", "mean"),
        ).reset_index()
        bin_stats.to_csv(os.path.join(out_dir, f"{name}_fail_rate_by_bertscore_bin.csv"), index=False)

        fig = plt.figure()
        plt.bar(bin_stats["bertscore_bin"].astype(str), bin_stats["fail_rate"])
        plt.xticks(rotation=45, ha="right")
        plt.title(f"{name}: fail rate by BERTScore bin")
        plt.xlabel("bertscore_bin")
        plt.ylabel("fail_rate")
        save_plot(fig, os.path.join(out_dir, f"{name}_fail_rate_by_bertscore_bin.png"))

    # compact summary CSV
    summary = {
        "name": name,
        "n_rows": int(len(df)),
        "n_ok": int((df["status"] == "OK").sum()),
        "mean_bertscore_f1": mean_bert,
        "eq_rate": float((df["eq_label"] == "EQ").mean()) if len(df) else None,
        "not_eq_rate": float((df["eq_label"] == "NOT_EQ").mean()) if len(df) else None,
        "fail_rate": float(mark_failures(df)["is_fail"].mean()) if len(df) else None,
    }
    pd.DataFrame([summary]).to_csv(os.path.join(out_dir, f"{name}_summary.csv"), index=False)


def compare_eq(df_a: pd.DataFrame, df_b: pd.DataFrame, out_dir: str) -> None:
    """
    6) Disagree on EQ label (EQ vs NOT_EQ)
    7) Agree on EQ label
    Only over rows present in *both* (after filtering).
    """
    ensure_out_dir(out_dir)

    a = df_a[["policy_id", "eq_label", "status", "generated_policy_text", "bertscore_f1"]].copy()
    b = df_b[["policy_id", "eq_label", "status", "generated_policy_text", "bertscore_f1"]].copy()

    a = a.rename(columns={
        "eq_label": "eq_label_a",
        "status": "status_a",
        "generated_policy_text": "generated_policy_text_a",
        "bertscore_f1": "bertscore_f1_a",
    })
    b = b.rename(columns={
        "eq_label": "eq_label_b",
        "status": "status_b",
        "generated_policy_text": "generated_policy_text_b",
        "bertscore_f1": "bertscore_f1_b",
    })

    m = a.merge(b, on="policy_id", how="inner")

    # Only consider clean EQ/NOT_EQ comparisons; ignore UNKNOWN
    valid = m[(m["eq_label_a"].isin(["EQ", "NOT_EQ"])) & (m["eq_label_b"].isin(["EQ", "NOT_EQ"]))].copy()
    disagree = valid[valid["eq_label_a"] != valid["eq_label_b"]].copy()
    agree = valid[valid["eq_label_a"] == valid["eq_label_b"]].copy()

    disagree.to_csv(os.path.join(out_dir, "compare_eq_disagree.csv"), index=False)
    agree.to_csv(os.path.join(out_dir, "compare_eq_agree.csv"), index=False)

    with open(os.path.join(out_dir, "compare_eq_summary.txt"), "w", encoding="utf-8") as f:
        f.write(f"rows_in_merge={len(m)}\n")
        f.write(f"rows_with_valid_eq_both={len(valid)}\n")
        f.write(f"disagree_eq_rows={len(disagree)}\n")
        f.write(f"agree_eq_rows={len(agree)}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl_a", required=True, help="results JSONL A (e.g., baseline)")
    ap.add_argument("--jsonl_b", default=None, help="results JSONL B (e.g., SFT). Optional.")
    ap.add_argument("--out_dir", required=True, help="Output directory for CSV/PNG reports")
    ap.add_argument("--name_a", default="A", help="Label for file A")
    ap.add_argument("--name_b", default="B", help="Label for file B")

    ap.add_argument(
        "--id_mode",
        choices=["shared", "primary_a"],
        default="shared",
        help=(
            "How to select policy_ids for summaries/comparison:\n"
            "  shared    -> use intersection of ids from A and B (recommended when comparing)\n"
            "  primary_a -> use ids from A only; B is filtered to those ids"
        ),
    )
    args = ap.parse_args()

    ensure_out_dir(args.out_dir)

    df_a_full = build_results_df(args.jsonl_a)

    if not args.jsonl_b:
        # Single file: just summarize A as-is
        summarize_one(df_a_full, args.name_a, args.out_dir)
        print(f"Done. Outputs written to: {args.out_dir}")
        return

    df_b_full = build_results_df(args.jsonl_b)

    ids_a = ids_in_df(df_a_full)
    ids_b = ids_in_df(df_b_full)

    if args.id_mode == "primary_a":
        keep_ids = ids_a
        mode_note = f"primary_a: using {len(keep_ids)} ids from A (B filtered to those ids)."
    else:
        keep_ids = ids_a.intersection(ids_b)
        mode_note = f"shared: using intersection ids (|A|={len(ids_a)}, |B|={len(ids_b)}, |A∩B|={len(keep_ids)})."

    # Filter both to the chosen id set
    df_a = filter_to_ids(df_a_full, keep_ids)
    df_b = filter_to_ids(df_b_full, keep_ids)

    # Save the id list we actually used
    with open(os.path.join(args.out_dir, "id_selection_summary.txt"), "w", encoding="utf-8") as f:
        f.write(mode_note + "\n")
        f.write(f"kept_ids_count={len(keep_ids)}\n")

    pd.DataFrame({"policy_id": sorted(list(keep_ids))}).to_csv(
        os.path.join(args.out_dir, "policy_ids_used.csv"), index=False
    )

    # Summaries restricted to chosen ids
    summarize_one(df_a, args.name_a, args.out_dir)
    summarize_one(df_b, args.name_b, args.out_dir)

    # Compare EQ restricted to chosen ids (and only inner-merge anyway)
    compare_eq(df_a, df_b, args.out_dir)

    # Combined summary table
    sum_a = pd.read_csv(os.path.join(args.out_dir, f"{args.name_a}_summary.csv"))
    sum_b = pd.read_csv(os.path.join(args.out_dir, f"{args.name_b}_summary.csv"))
    pd.concat([sum_a, sum_b], axis=0).to_csv(os.path.join(args.out_dir, "summary_both.csv"), index=False)

    print(f"Done. Outputs written to: {args.out_dir}")


if __name__ == "__main__":
    main()
