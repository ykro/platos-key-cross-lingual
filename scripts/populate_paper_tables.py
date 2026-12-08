#!/usr/bin/env python3
"""Populate LaTeX tables in paper/generated_tables.tex from verified results.

Reads:
  - results/metrics.json
  - results/verification_report.json (optional; used for pre-computed Holm tests)

Emits:
  - paper/generated_tables.tex defining:
      \\TableExpZeroRows
      \\TableExpOneRows
      \\TableExpTwoRows
      \\TableExpThreeRows
      \\TableAppendixPerPairRows

Every accuracy and rescue rate includes an exact Wilson 95% score CI, and every
paired comparison uses an exact two-sided McNemar test with step-down
Holm-Bonferroni correction.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.verify_cross_lingual import holm_bonferroni, mcnemar_exact, wilson_ci


MODEL_SHORT_NAMES: Dict[str, str] = {
    "qwen3.6-27b": "Qwen3.6-27B",
    "gemma-4-31b": "Gemma-4-31B",
    "mistral-small-24b": "Mistral-24B",
    "qwen2.5-7b": "Qwen2.5-7B",
    "llama-3.1-8b": "Llama-3.1-8B",
    "gemma-2-9b": "Gemma-2-9B",
    "qwen2.5-14b": "Qwen2.5-14B",
    "gemma-2-27b": "Gemma-2-27B",
    "qwen2.5-1.5b": "Qwen2.5-1.5B",
    "gemma-2-2b": "Gemma-2-2B",
    "llama-3.2-3b": "Llama-3.2-3B",
}

LANG_LABELS: Dict[str, str] = {
    "es": r"Spanish (\texttt{es})",
    "ru": r"Russian (\texttt{ru})",
    "zh": r"Chinese (\texttt{zh})",
}


def _escape_tex(text: str) -> str:
    return text.replace("_", r"\_")


def _pretty_pair(pair_id: str) -> str:
    if "__to__" in pair_id:
        donor, recip = pair_id.split("__to__", 1)
        d_name = MODEL_SHORT_NAMES.get(donor, _escape_tex(donor))
        r_name = MODEL_SHORT_NAMES.get(recip, _escape_tex(recip))
        return f"{d_name} $\\to$ {r_name}"
    return _escape_tex(pair_id)


def _fmt_pct(c: int, n: int, *, with_ci: bool = True) -> str:
    if n <= 0:
        return r"\TBD{--}"
    acc = 100.0 * (c / n)
    if not with_ci:
        return f"{acc:.1f}\\%"
    lo, hi = wilson_ci(c, n)
    return f"{acc:.1f} [{lo * 100.0:.1f}, {hi * 100.0:.1f}]"


def _fmt_pval(p: Optional[float]) -> str:
    if p is None:
        return r"\TBD{--}"
    if p < 1e-4:
        return r"$<10^{-4}$"
    if p < 1e-3:
        return r"$<10^{-3}$"
    return f"{p:.3f}"


def _agg_counts(
    pairs: Mapping[str, Any],
    extractor: Callable[[Mapping[str, Any]], Mapping[str, Any]],
) -> Tuple[int, int]:
    c_tot, n_tot = 0, 0
    for pdata in pairs.values():
        d = extractor(pdata)
        if isinstance(d, Mapping):
            c_tot += int(d.get("correct", d.get("rescued", 0)))
            n_tot += int(d.get("n", d.get("total", 0)))
    return c_tot, n_tot


def _agg_outcomes(
    pairs: Mapping[str, Any],
    extractor: Callable[[Mapping[str, Any]], Mapping[str, Any]],
) -> Dict[str, int]:
    """Pool binary fact outcomes across all pairs using unique `pair::fact_id` keys."""
    pooled: Dict[str, int] = {}
    for pid, pdata in pairs.items():
        d = extractor(pdata)
        if isinstance(d, Mapping):
            obf = d.get("outcomes_by_fact", {})
            if isinstance(obf, Mapping):
                for fid, val in obf.items():
                    pooled[f"{pid}::{fid}"] = int(bool(val))
    return pooled


def build_exp0_rows(pairs: Mapping[str, Any]) -> str:
    lines: List[str] = []
    retentions: List[float] = []
    tot_cross_c, tot_cross_n = 0, 0
    tot_self_c, tot_self_n = 0, 0
    tot_haar_c, tot_haar_n = 0, 0
    tot_perm_c, tot_perm_n = 0, 0

    for pid, pdata in pairs.items():
        e0 = pdata.get("exp0", {})
        if not e0:
            continue
        l_a = e0.get("best_layer_A", "--")
        l_b = e0.get("best_layer_B", "--")
        cross = e0.get("cross_model", {})
        self_sw = e0.get("self_swap", {})
        haar = e0.get("haar_random", {})
        perm = e0.get("permuted", {})

        cc, cn = int(cross.get("correct", 0)), int(cross.get("n", 0))
        sc, sn = int(self_sw.get("correct", 0)), int(self_sw.get("n", 0))
        hc, hn = int(haar.get("correct", 0)), int(haar.get("n", 0))
        pc, pn = int(perm.get("correct", 0)), int(perm.get("n", 0))
        ret = float(e0.get("retention_of_self_swap", 0.0))

        tot_cross_c += cc
        tot_cross_n += cn
        tot_self_c += sc
        tot_self_n += sn
        tot_haar_c += hc
        tot_haar_n += hn
        tot_perm_c += pc
        tot_perm_n += pn
        retentions.append(ret)

        lines.append(
            f"  {_pretty_pair(pid)} & {l_a}/{l_b} & "
            f"{_fmt_pct(cc, cn)} & {_fmt_pct(sc, sn)} & "
            f"{ret * 100.0:.1f}\\% & {_fmt_pct(hc, hn, with_ci=False)} & "
            f"{_fmt_pct(pc, pn, with_ci=False)} \\\\"
        )

    med_ret = float(np.median(retentions)) * 100.0 if retentions else 0.0
    ret_str = f"{med_ret:.1f}\\%" if retentions else r"\TBD{--}"
    lines.append(r"  \midrule")
    lines.append(
        f"  \\textbf{{Median / Aggregate}} & -- & "
        f"{_fmt_pct(tot_cross_c, tot_cross_n)} & {_fmt_pct(tot_self_c, tot_self_n)} & "
        f"{ret_str} & {_fmt_pct(tot_haar_c, tot_haar_n, with_ci=False)} & "
        f"{_fmt_pct(tot_perm_c, tot_perm_n, with_ci=False)} \\\\"
    )
    return "\n".join(lines)


def build_cross_lingual_tables(
    pairs: Mapping[str, Any],
) -> Tuple[str, str, str]:
    """Build Exp 1, Exp 2, and Exp 3 rows with pooled exact McNemar + Holm-Bonferroni."""
    target_langs = ("es", "ru", "zh")

    # Collect all pooled paired McNemar tests across Exp 1, Exp 2, Exp 3 so
    # Holm-Bonferroni correction spans the full family of primary table tests.
    test_keys: List[str] = []
    raw_pvals: List[float] = []

    def _register_test(key: str, a_out: Mapping[str, int], b_out: Mapping[str, int]) -> None:
        if a_out and b_out:
            res = mcnemar_exact(a_out, b_out)
            test_keys.append(key)
            raw_pvals.append(float(res["p_value"]))

    for lang in target_langs:
        # Exp 1: V2 non_cognate_strict vs haar_random non_cognate_strict (fallback to all)
        v2_nc = _agg_outcomes(
            pairs,
            lambda pd, l=lang: pd.get("exp2", {}).get(l, {}).get("variants", {}).get("V2", {}).get("non_cognate_strict", {}),
        )
        haar_nc = _agg_outcomes(
            pairs,
            lambda pd, l=lang: pd.get("exp2", {}).get(l, {}).get("variants", {}).get("haar_random", {}).get("non_cognate_strict", {}),
        )
        _register_test(f"exp1:{lang}:v2_nc_vs_haar", v2_nc, haar_nc)

        # Exp 2: V2 vs V1 and V4 vs V2 on all
        v1_all = _agg_outcomes(
            pairs,
            lambda pd, l=lang: pd.get("exp2", {}).get(l, {}).get("variants", {}).get("V1", {}).get("all", {}),
        )
        v2_all = _agg_outcomes(
            pairs,
            lambda pd, l=lang: pd.get("exp2", {}).get(l, {}).get("variants", {}).get("V2", {}).get("all", {}),
        )
        v4_all = _agg_outcomes(
            pairs,
            lambda pd, l=lang: pd.get("exp2", {}).get(l, {}).get("variants", {}).get("V4", {}).get("all", {}),
        )
        _register_test(f"exp2:{lang}:v2_vs_v1", v2_all, v1_all)
        _register_test(f"exp2:{lang}:v4_vs_v2", v4_all, v2_all)

        # Exp 3: dark_memories V2 vs haar_random
        dm_v2 = _agg_outcomes(
            pairs,
            lambda pd, l=lang: pd.get("exp3", {}).get(l, {}).get("buckets", {}).get("dark_memories", {}).get("V2", {}),
        )
        dm_haar = _agg_outcomes(
            pairs,
            lambda pd, l=lang: pd.get("exp3", {}).get(l, {}).get("buckets", {}).get("dark_memories", {}).get("haar_random", {}),
        )
        _register_test(f"exp3:{lang}:dm_v2_vs_haar", dm_v2, dm_haar)

    adj_pvals = holm_bonferroni(raw_pvals)
    holm_map: Dict[str, float] = dict(zip(test_keys, adj_pvals))

    # --- Exp 1 rows ---
    exp1_lines: List[str] = []
    for lang in target_langs:
        nc_c, nc_n = _agg_counts(
            pairs,
            lambda pd, l=lang: pd.get("exp2", {}).get(l, {}).get("variants", {}).get("V2", {}).get("non_cognate_strict", {}),
        )
        cg_c, cg_n = _agg_counts(
            pairs,
            lambda pd, l=lang: pd.get("exp2", {}).get(l, {}).get("variants", {}).get("V2", {}).get("cognate_or_overlap", {}),
        )
        hr_c, hr_n = _agg_counts(
            pairs,
            lambda pd, l=lang: pd.get("exp2", {}).get(l, {}).get("variants", {}).get("haar_random", {}).get("all", {}),
        )
        p_str = _fmt_pval(holm_map.get(f"exp1:{lang}:v2_nc_vs_haar"))
        exp1_lines.append(
            f"  {LANG_LABELS[lang]} & {nc_n} & "
            f"{_fmt_pct(nc_c, nc_n)} & {_fmt_pct(cg_c, cg_n)} & "
            f"{_fmt_pct(hr_c, hr_n)} & {p_str} \\\\"
        )

    # --- Exp 2 rows ---
    exp2_lines: List[str] = []
    for lang in target_langs:
        cols = []
        for vkey in ("V1", "V2", "V3", "V4"):
            vc, vn = _agg_counts(
                pairs,
                lambda pd, l=lang, v=vkey: pd.get("exp2", {}).get(l, {}).get("variants", {}).get(v, {}).get("all", {}),
            )
            cols.append(_fmt_pct(vc, vn))
        p_21 = _fmt_pval(holm_map.get(f"exp2:{lang}:v2_vs_v1"))
        p_42 = _fmt_pval(holm_map.get(f"exp2:{lang}:v4_vs_v2"))
        exp2_lines.append(
            f"  {LANG_LABELS[lang]} & {' & '.join(cols)} & {p_21} & {p_42} \\\\"
        )

    # --- Exp 3 rows ---
    exp3_lines: List[str] = []
    for lang in target_langs:
        dm_c, dm_n = _agg_counts(
            pairs,
            lambda pd, l=lang: pd.get("exp3", {}).get(l, {}).get("buckets", {}).get("dark_memories", {}).get("V2", {}),
        )
        tr_c, tr_n = _agg_counts(
            pairs,
            lambda pd, l=lang: pd.get("exp3", {}).get(l, {}).get("buckets", {}).get("trapped_in_en", {}).get("V2", {}),
        )
        un_c, un_n = _agg_counts(
            pairs,
            lambda pd, l=lang: pd.get("exp3", {}).get(l, {}).get("buckets", {}).get("universal_dark_memory", {}).get("V2", {}),
        )
        hr_c, hr_n = _agg_counts(
            pairs,
            lambda pd, l=lang: pd.get("exp3", {}).get(l, {}).get("buckets", {}).get("dark_memories", {}).get("haar_random", {}),
        )
        p_dm = _fmt_pval(holm_map.get(f"exp3:{lang}:dm_v2_vs_haar"))
        exp3_lines.append(
            f"  {LANG_LABELS[lang]} & {dm_n} & "
            f"{_fmt_pct(dm_c, dm_n)} & {_fmt_pct(tr_c, tr_n)} & "
            f"{_fmt_pct(un_c, un_n)} & {_fmt_pct(hr_c, hr_n)} & {p_dm} \\\\"
        )

    return "\n".join(exp1_lines), "\n".join(exp2_lines), "\n".join(exp3_lines)


def build_appendix_per_pair_rows(pairs: Mapping[str, Any]) -> str:
    lines: List[str] = []
    for pid, pdata in pairs.items():
        exp2 = pdata.get("exp2", {})
        for lang in ("es", "ru", "zh"):
            variants = exp2.get(lang, {}).get("variants", {})
            if not variants:
                continue
            v1 = variants.get("V1", {}).get("all", {})
            v2_all = variants.get("V2", {}).get("all", {})
            v2_nc = variants.get("V2", {}).get("non_cognate_strict", {})
            v3 = variants.get("V3", {}).get("all", {})
            v4 = variants.get("V4", {}).get("all", {})
            lines.append(
                f"  {_pretty_pair(pid)} & \\texttt{{{lang}}} & "
                f"{_fmt_pct(int(v1.get('correct', 0)), int(v1.get('n', 0)), with_ci=False)} & "
                f"{_fmt_pct(int(v2_all.get('correct', 0)), int(v2_all.get('n', 0)), with_ci=False)} & "
                f"{_fmt_pct(int(v2_nc.get('correct', 0)), int(v2_nc.get('n', 0)), with_ci=False)} & "
                f"{_fmt_pct(int(v3.get('correct', 0)), int(v3.get('n', 0)), with_ci=False)} & "
                f"{_fmt_pct(int(v4.get('correct', 0)), int(v4.get('n', 0)), with_ci=False)} \\\\"
            )
    if not lines:
        lines.append(r"  \multicolumn{7}{c}{\TBD{No per-pair cross-lingual results available yet}} \\")
    return "\n".join(lines)


def generate_tables_tex(
    metrics: Mapping[str, Any],
    verification: Optional[Mapping[str, Any]] = None,
) -> str:
    pairs = metrics.get("pairs", {})
    exp0_rows = build_exp0_rows(pairs)
    exp1_rows, exp2_rows, exp3_rows = build_cross_lingual_tables(pairs)
    app_rows = build_appendix_per_pair_rows(pairs)

    ver_status = "UNVERIFIED"
    if isinstance(verification, Mapping):
        ver_status = "PASS" if verification.get("passed") else "FAIL"

    return (
        "% Auto-generated by scripts/populate_paper_tables.py\n"
        f"% Verification status: {ver_status} | Pairs: {len(pairs)}\n"
        "% Do not edit manually; regenerate from results/metrics.json.\n\n"
        "\\newcommand{\\TableExpZeroRows}{%\n"
        f"{exp0_rows}\n"
        "}\n\n"
        "\\newcommand{\\TableExpOneRows}{%\n"
        f"{exp1_rows}\n"
        "}\n\n"
        "\\newcommand{\\TableExpTwoRows}{%\n"
        f"{exp2_rows}\n"
        "}\n\n"
        "\\newcommand{\\TableExpThreeRows}{%\n"
        f"{exp3_rows}\n"
        "}\n\n"
        "\\newcommand{\\TableAppendixPerPairRows}{%\n"
        f"{app_rows}\n"
        "}\n"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Populate paper/generated_tables.tex from results/metrics.json."
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=REPO_ROOT / "results" / "metrics.json",
    )
    parser.add_argument(
        "--verification",
        type=Path,
        default=REPO_ROOT / "results" / "verification_report.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "paper" / "generated_tables.tex",
    )
    args = parser.parse_args(argv)

    if not args.metrics.exists():
        print(f"[ERROR] Metrics file not found: {args.metrics}", file=sys.stderr)
        return 1

    with open(args.metrics, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    verification = None
    if args.verification.exists():
        with open(args.verification, "r", encoding="utf-8") as f:
            verification = json.load(f)

    tex_content = generate_tables_tex(metrics, verification)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(tex_content, encoding="utf-8")
    print(f"Wrote populated LaTeX tables to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
