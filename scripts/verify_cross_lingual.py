#!/usr/bin/env python3
"""Independent Outside Judge for Cross-Lingual Plato's Key.

Audits:
  1. Zero subject leakage across train / val / test in all 4 languages.
  2. Experiment 0 quality gate: median retention >= 60% of self-swap AND
     all negative controls (Haar-random, permuted) <= 2.5%.
  3. `non_cognate_strict` test coverage per language (>= 150 target; explicit report).
  4. Exact Wilson 95% score confidence intervals and exact two-sided McNemar
     paired p-values with Holm-Bonferroni correction across primary comparisons.

Exits 0 on pass and non-zero (1) on any failed hard audit gate.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple, Union

import numpy as np
from scipy.stats import binomtest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.extract import atomic_write_json, extract_fact_fields, load_facts_jsonl, normalize_answer_text
from src.intervene import load_splits

Z_95 = 1.959963984540054


def wilson_ci(k: int, n: int, z: float = Z_95) -> Tuple[float, float]:
    """Exact Wilson 95% score confidence interval for binomial proportion k / n."""
    if n <= 0:
        return (0.0, 0.0)
    if k < 0 or k > n:
        raise ValueError(f"Invalid binomial counts: k={k}, n={n}")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    lo = 0.0 if k == 0 else max(0.0, center - half)
    hi = 1.0 if k == n else min(1.0, center + half)
    return (lo, hi)


def mcnemar_exact(
    outcomes_a: Union[Mapping[str, int], Sequence[int]],
    outcomes_b: Union[Mapping[str, int], Sequence[int]],
) -> Dict[str, Any]:
    """Exact two-sided paired McNemar test via exact binomial test on discordant pairs.

    Accepts either aligned sequences of 0/1 outcomes or dicts keyed by fact_id.
    """
    if isinstance(outcomes_a, Mapping) and isinstance(outcomes_b, Mapping):
        common = sorted(set(outcomes_a.keys()) & set(outcomes_b.keys()))
        a_arr = [int(bool(outcomes_a[fid])) for fid in common]
        b_arr = [int(bool(outcomes_b[fid])) for fid in common]
    else:
        a_arr = [int(bool(x)) for x in outcomes_a]  # type: ignore[arg-type]
        b_arr = [int(bool(x)) for x in outcomes_b]  # type: ignore[arg-type]
        if len(a_arr) != len(b_arr):
            raise ValueError(f"Length mismatch: {len(a_arr)} vs {len(b_arr)}")

    n = len(a_arr)
    n11 = sum(1 for a, b in zip(a_arr, b_arr) if a == 1 and b == 1)
    n10 = sum(1 for a, b in zip(a_arr, b_arr) if a == 1 and b == 0)
    n01 = sum(1 for a, b in zip(a_arr, b_arr) if a == 0 and b == 1)
    n00 = sum(1 for a, b in zip(a_arr, b_arr) if a == 0 and b == 0)

    discordant = n10 + n01
    if discordant == 0:
        p_val = 1.0
    else:
        p_val = float(binomtest(min(n10, n01), discordant, 0.5, alternative="two-sided").pvalue)

    return {
        "n_paired": n,
        "both_correct": n11,
        "a_only_correct": n10,
        "b_only_correct": n01,
        "both_wrong": n00,
        "discordant": discordant,
        "p_value": p_val,
    }


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Step-down Holm-Bonferroni adjusted p-values in original index order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def audit_zero_subject_leakage(
    facts_path: Path,
    splits_path: Path,
    languages: Sequence[str] = ("en", "es", "ru", "zh"),
) -> Dict[str, Any]:
    """Verify zero subject overlap across train, val, and test in all 4 languages."""
    facts = load_facts_jsonl(facts_path)
    splits = load_splits(splits_path)
    facts_by_id = {extract_fact_fields(f, "en")["fact_id"]: f for f in facts}

    leaks: List[Dict[str, Any]] = []
    split_names = ("train", "val", "test")

    # 1. Check fact_id overlap
    id_sets = {s: set(splits[s]) for s in split_names}
    for i, s1 in enumerate(split_names):
        for s2 in split_names[i + 1 :]:
            inter = id_sets[s1] & id_sets[s2]
            if inter:
                leaks.append({"type": "fact_id", "splits": [s1, s2], "count": len(inter)})

    # 2. Check canonical subject_id overlap
    subj_id_sets: Dict[str, set[str]] = {s: set() for s in split_names}
    for s in split_names:
        for fid in splits[s]:
            if fid in facts_by_id:
                sid = normalize_answer_text(extract_fact_fields(facts_by_id[fid], "en")["subject_id"])
                if sid:
                    subj_id_sets[s].add(sid)
    for i, s1 in enumerate(split_names):
        for s2 in split_names[i + 1 :]:
            inter = subj_id_sets[s1] & subj_id_sets[s2]
            if inter:
                leaks.append(
                    {
                        "type": "subject_id",
                        "splits": [s1, s2],
                        "count": len(inter),
                        "examples": sorted(inter)[:5],
                    }
                )

    # 3. Check normalized surface subject strings per language
    for lang in languages:
        lang_sets: Dict[str, set[str]] = {s: set() for s in split_names}
        for s in split_names:
            for fid in splits[s]:
                if fid in facts_by_id:
                    subj = normalize_answer_text(extract_fact_fields(facts_by_id[fid], lang)["subject"])
                    if subj:
                        lang_sets[s].add(subj)
        for i, s1 in enumerate(split_names):
            for s2 in split_names[i + 1 :]:
                inter = lang_sets[s1] & lang_sets[s2]
                if inter:
                    leaks.append(
                        {
                            "type": f"surface_subject_{lang}",
                            "splits": [s1, s2],
                            "count": len(inter),
                            "examples": sorted(inter)[:5],
                        }
                    )

    return {
        "passed": len(leaks) == 0,
        "split_sizes": {s: len(splits[s]) for s in split_names},
        "leaks": leaks,
    }


def audit_metrics(
    metrics: Dict[str, Any],
    *,
    min_retention: float = 0.60,
    max_control_acc: float = 0.025,
    min_non_cognate_n: int = 150,
) -> Dict[str, Any]:
    """Audit Exp 0 gates, non_cognate_strict counts, Wilson 95% CIs, and McNemar+Holm tests."""
    pairs = metrics.get("pairs", {})
    exp0_retentions: List[float] = []
    exp0_control_violations: List[Dict[str, Any]] = []
    exp0_summary: Dict[str, Any] = {}

    non_cognate_counts: Dict[str, List[int]] = {"es": [], "ru": [], "zh": []}
    mcnemar_tests: List[Dict[str, Any]] = []

    for pair_id, pdata in pairs.items():
        exp0 = pdata.get("exp0", {})
        if exp0:
            cross = exp0.get("cross_model", {})
            self_sw = exp0.get("self_swap", {})
            haar = exp0.get("haar_random", {})
            perm = exp0.get("permuted", {})

            ret = float(exp0.get("retention_of_self_swap", 0.0))
            exp0_retentions.append(ret)

            for cname, cdict in (("haar_random", haar), ("permuted", perm)):
                acc = float(cdict.get("accuracy", 0.0))
                if acc > max_control_acc:
                    exp0_control_violations.append(
                        {"pair": pair_id, "control": cname, "accuracy": acc}
                    )

            cross_ci = wilson_ci(int(cross.get("correct", 0)), int(cross.get("n", 0)))
            self_ci = wilson_ci(int(self_sw.get("correct", 0)), int(self_sw.get("n", 0)))
            exp0_summary[pair_id] = {
                "cross_acc": float(cross.get("accuracy", 0.0)),
                "cross_wilson_95": list(cross_ci),
                "self_swap_acc": float(self_sw.get("accuracy", 0.0)),
                "self_swap_wilson_95": list(self_ci),
                "retention": ret,
                "haar_acc": float(haar.get("accuracy", 0.0)),
                "permuted_acc": float(perm.get("accuracy", 0.0)),
            }

            if cross.get("outcomes_by_fact") and haar.get("outcomes_by_fact"):
                mc = mcnemar_exact(cross["outcomes_by_fact"], haar["outcomes_by_fact"])
                mcnemar_tests.append(
                    {"id": f"exp0:{pair_id}:cross_vs_haar", **mc}
                )

        # Exp 1 & Exp 2 audits
        exp2 = pdata.get("exp2", {})
        for lang, ldata in exp2.items():
            variants = ldata.get("variants", {})
            v2_nc = variants.get("V2", {}).get("non_cognate_strict", {})
            if lang in non_cognate_counts and v2_nc:
                non_cognate_counts[lang].append(int(v2_nc.get("n", 0)))

            # Paired McNemar: V2 vs V1 (centroid shift gain), V2 vs haar_random, V4 vs V2
            for lhs, rhs, tag in (
                ("V2", "V1", "centroid_gain_V2_vs_V1"),
                ("V2", "haar_random", "transfer_V2_vs_haar"),
                ("V4", "V2", "rotation_gap_V4_vs_V2"),
            ):
                for group in ("all", "non_cognate_strict"):
                    a_out = variants.get(lhs, {}).get(group, {}).get("outcomes_by_fact")
                    b_out = variants.get(rhs, {}).get(group, {}).get("outcomes_by_fact")
                    if a_out and b_out:
                        mc = mcnemar_exact(a_out, b_out)
                        mcnemar_tests.append(
                            {"id": f"exp2:{pair_id}:{lang}:{group}:{tag}", **mc}
                        )

        # Exp 3 audits: V2 rescue vs haar_random on dark_memories
        exp3 = pdata.get("exp3", {})
        for lang, ldata in exp3.items():
            dm = ldata.get("buckets", {}).get("dark_memories", {})
            v2_out = dm.get("V2", {}).get("outcomes_by_fact")
            haar_out = dm.get("haar_random", {}).get("outcomes_by_fact")
            if v2_out and haar_out:
                mc = mcnemar_exact(v2_out, haar_out)
                mcnemar_tests.append(
                    {"id": f"exp3:{pair_id}:{lang}:dark_memories_V2_vs_haar", **mc}
                )

    # Apply Holm-Bonferroni correction across all collected McNemar tests
    raw_ps = [t["p_value"] for t in mcnemar_tests]
    adj_ps = holm_bonferroni(raw_ps)
    for t, ap in zip(mcnemar_tests, adj_ps):
        t["p_holm"] = ap

    median_retention = float(np.median(exp0_retentions)) if exp0_retentions else 0.0
    exp0_gate_passed = (
        len(exp0_retentions) > 0
        and median_retention >= min_retention
        and len(exp0_control_violations) == 0
    )

    nc_warnings: List[str] = []
    nc_summary: Dict[str, Any] = {}
    for lang, counts in non_cognate_counts.items():
        min_c = min(counts) if counts else 0
        nc_summary[lang] = {"min_n": min_c, "per_pair_n": counts}
        if counts and min_c < min_non_cognate_n:
            nc_warnings.append(
                f"Language '{lang}' has min non_cognate_strict test N={min_c} (< {min_non_cognate_n})."
            )

    return {
        "exp0_gate": {
            "passed": exp0_gate_passed,
            "median_retention": median_retention,
            "min_retention_threshold": min_retention,
            "max_control_threshold": max_control_acc,
            "control_violations": exp0_control_violations,
            "per_pair": exp0_summary,
        },
        "non_cognate_strict_coverage": nc_summary,
        "warnings": nc_warnings,
        "mcnemar_holm_tests": mcnemar_tests,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Outside Judge verifier for Plato's Key cross-lingual.")
    parser.add_argument("--facts", type=Path, default=REPO_ROOT / "data" / "facts_4lang.jsonl")
    parser.add_argument("--splits", type=Path, default=REPO_ROOT / "data" / "splits.json")
    parser.add_argument("--metrics", type=Path, default=REPO_ROOT / "results" / "metrics.json")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "verification_report.json")
    parser.add_argument("--min-retention", type=float, default=0.60)
    parser.add_argument("--max-control", type=float, default=0.025)
    parser.add_argument("--min-non-cognate", type=int, default=150)
    args = parser.parse_args(argv)

    leakage_audit = audit_zero_subject_leakage(args.facts, args.splits)
    if not args.metrics.exists():
        print(f"[FAIL] Metrics file not found: {args.metrics}", file=sys.stderr)
        return 1

    with open(args.metrics, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    metrics_audit = audit_metrics(
        metrics,
        min_retention=args.min_retention,
        max_control_acc=args.max_control,
        min_non_cognate_n=args.min_non_cognate,
    )

    overall_passed = bool(leakage_audit["passed"] and metrics_audit["exp0_gate"]["passed"])
    report = {
        "passed": overall_passed,
        "zero_subject_leakage": leakage_audit,
        **metrics_audit,
    }
    atomic_write_json(args.out, report)

    print("=== Cross-Lingual Plato's Key: Outside Judge Verification ===")
    print(f"1. Zero subject leakage : {'PASS' if leakage_audit['passed'] else 'FAIL'} "
          f"(splits={leakage_audit['split_sizes']}, leaks={len(leakage_audit['leaks'])})")
    e0 = metrics_audit["exp0_gate"]
    print(f"2. Exp 0 quality gate   : {'PASS' if e0['passed'] else 'FAIL'} "
          f"(median retention={e0['median_retention']:.1%}, "
          f"control violations={len(e0['control_violations'])})")
    print(f"3. non_cognate_strict N : { {k: v['min_n'] for k, v in metrics_audit['non_cognate_strict_coverage'].items()} }")
    for w in metrics_audit["warnings"]:
        print(f"   [WARN] {w}")
    print(f"4. McNemar+Holm tests   : {len(metrics_audit['mcnemar_holm_tests'])} paired comparisons computed")
    print(f"Report saved to: {args.out}")

    return 0 if overall_passed else 1


if __name__ == "__main__":
    sys.exit(main())
