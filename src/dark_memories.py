"""Experiment 3: Cross-lingual dark memory classification and rescue engine.

Collects test facts where donor A succeeds in `en` and recipient B fails in
target language L in {es, ru, zh}. Classifies each failure using Hazy Research's
three dark-memory checks in language L:
  1. 3-shot in-context learning (ICL) in L
  2. Paraphrased prompt in L
  3. Rank-1 among up to 50 candidate answers from the same relation in L

Logs separately whether recipient B succeeds in direct `en` (`trapped_in_en`)
versus failing in `en` as well (`universal_dark_memory`), and measures rescue
rates for V1, V2, V3 against Haar-random and self-swap controls.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from src.extract import (
    atomic_write_json,
    extract_fact_fields,
    load_facts_jsonl,
    load_hf_model_and_tokenizer,
    load_yaml,
    match_prediction,
    normalize_answer_text,
    render_prompt,
)
from src.intervene import (
    _select_aligned_matrix,
    load_activation_bundle,
    load_splits,
    run_patched_generation,
)
from src.procrustes import (
    build_exp2_variants,
    fit_haar_random_control,
    fit_procrustes,
)


@torch.no_grad()
def _greedy_generate(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt: str,
    *,
    max_new_tokens: int = 12,
    device: Optional[torch.device] = None,
) -> str:
    if device is None:
        device = next(model.parameters()).device
    enc = tokenizer(prompt, add_special_tokens=True)
    input_ids = list(enc["input_ids"])
    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
    gen_ids = model.generate(
        input_ids=input_tensor,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    new_tokens = gen_ids[0, len(input_ids) :]
    return str(tokenizer.decode(new_tokens, skip_special_tokens=True))


@torch.no_grad()
def check_rank1_among_candidates(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt: str,
    gold_aliases: Sequence[str],
    candidates: Sequence[str],
    *,
    max_candidates: int = 50,
    device: Optional[torch.device] = None,
) -> bool:
    """Check 3: Whether the gold answer ranks 1st by length-normalized log-prob among <=50 candidates."""
    if device is None:
        device = next(model.parameters()).device

    gold_norms = {normalize_answer_text(g) for g in gold_aliases if normalize_answer_text(g)}
    if not gold_norms:
        return False

    # Deduplicate candidates while ensuring primary gold answer is present
    deduped: List[str] = []
    seen: set[str] = set()
    primary_gold = gold_aliases[0]
    for cand in [primary_gold] + list(candidates):
        nc = normalize_answer_text(cand)
        if nc and nc not in seen:
            seen.add(nc)
            deduped.append(cand)
        if len(deduped) >= max_candidates:
            break

    prompt_ids = list(tokenizer(prompt, add_special_tokens=True)["input_ids"])
    p_len = len(prompt_ids)

    best_score = float("-inf")
    best_cand = ""

    for cand in deduped:
        # Prefix with leading space for Latin/Cyrillic; CJK tokenizers handle direct concat cleanly
        sep = "" if (cand and ord(cand[0]) > 0x2E80) else " "
        full_ids = list(tokenizer(prompt + sep + cand, add_special_tokens=True)["input_ids"])
        if len(full_ids) <= p_len:
            continue
        input_tensor = torch.tensor([full_ids], dtype=torch.long, device=device)
        logits = model(input_ids=input_tensor, use_cache=False).logits  # (1, T, V)
        log_probs = F.log_softmax(logits[0, p_len - 1 : -1, :].float(), dim=-1)
        target_ids = input_tensor[0, p_len:]
        token_lps = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
        score = float(token_lps.mean().item())
        if score > best_score:
            best_score = score
            best_cand = cand

    return normalize_answer_text(best_cand) in gold_norms


def build_three_shot_prompt(
    train_facts_for_rel: Sequence[Dict[str, Any]],
    prompts_cfg: Dict[str, Any],
    relation: str,
    lang: str,
    target_subject: str,
    target_subject_id: str,
) -> str:
    """Build a 3-shot in-context prompt in `lang` using prompts.yaml few_shot_examples or train facts."""
    shots: List[str] = []
    sep = "" if lang == "zh" else " "

    # Prefer dedicated zero-leakage few_shot_examples from prompts.yaml if present
    rel_cfg = (prompts_cfg.get("relations") or {}).get(relation, {})
    icl_sep = str(rel_cfg.get("icl_separator", "\n")) if isinstance(rel_cfg, dict) else "\n"
    few_shots = rel_cfg.get("few_shot_examples", []) if isinstance(rel_cfg, dict) else []
    for ex in few_shots:
        ex_qid = str(ex.get("subject_qid", ""))
        if ex_qid and ex_qid == target_subject_id:
            continue
        ex_subj = ex.get("subject", {}).get(lang, "") if isinstance(ex.get("subject"), dict) else ""
        ex_ans = ex.get("answer", {}).get(lang, "") if isinstance(ex.get("answer"), dict) else ""
        if ex_subj and ex_ans:
            p = render_prompt(prompts_cfg, relation, lang, ex_subj)
            shots.append(f"{p}{sep}{ex_ans}")
        if len(shots) >= 3:
            break

    # Fallback to disjoint train facts if fewer than 3 shots
    if len(shots) < 3:
        for tf in train_facts_for_rel:
            info = extract_fact_fields(tf, lang)
            if info["subject_id"] == target_subject_id or not info["answer"]:
                continue
            p = render_prompt(prompts_cfg, relation, lang, info["subject"])
            shots.append(f"{p}{sep}{info['answer']}")
            if len(shots) >= 3:
                break

    query = render_prompt(prompts_cfg, relation, lang, target_subject)
    if not shots:
        return query
    return icl_sep.join(shots) + icl_sep + query


def _summarize_rescue_bucket(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(records)
    out: Dict[str, Any] = {"n": n}
    for key in ("V1", "V2", "V3", "haar_random", "self_swap"):
        c = sum(int(r["rescued"][key]) for r in records)
        out[key] = {
            "rescued": c,
            "total": n,
            "rate": c / max(n, 1),
            "outcomes_by_fact": {r["fact_id"]: int(r["rescued"][key]) for r in records},
        }
    return out


def run_dark_memories_for_pair(
    donor_cfg: Dict[str, Any],
    recipient_cfg: Dict[str, Any],
    facts_path: Path,
    splits_path: Path,
    prompts_path: Path,
    activations_dir: Path,
    results_dir: Path,
    *,
    target_languages: Sequence[str] = ("es", "ru", "zh"),
    max_new_tokens: int = 12,
    stop_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Run Experiment 3 across target languages for directed pair A -> B."""
    key_A = donor_cfg["key"]
    key_B = recipient_cfg["key"]
    pair_id = f"{key_A}__to__{key_B}"
    pair_out = results_dir / pair_id
    pair_out.mkdir(parents=True, exist_ok=True)

    exp0_path = pair_out / "exp0_en_repro.json"
    if not exp0_path.exists():
        raise FileNotFoundError(
            f"Experiment 0 checkpoint missing at {exp0_path}. Run Exp 0 before Exp 3."
        )
    with open(exp0_path, "r", encoding="utf-8") as f:
        exp0 = json.load(f)
    best_lA = int(exp0["best_layer_A"])
    best_lB = int(exp0["best_layer_B"])

    facts = load_facts_jsonl(facts_path)
    facts_by_id = {extract_fact_fields(f, "en")["fact_id"]: f for f in facts}
    splits = load_splits(splits_path)
    prompts_cfg = load_yaml(prompts_path)

    bA_en = load_activation_bundle(activations_dir, key_A, "en")
    bB_en = load_activation_bundle(activations_dir, key_B, "en")

    train_joint_en = [
        fid
        for fid in splits["train"]
        if bA_en["correct_by_id"].get(fid) and bB_en["correct_by_id"].get(fid)
    ]
    Z_A_en_tr = _select_aligned_matrix(bA_en, best_lA, train_joint_en)
    Z_B_en_tr = _select_aligned_matrix(bB_en, best_lB, train_joint_en)
    map_en = fit_procrustes(Z_A_en_tr, Z_B_en_tr, label="R_en")

    # Group train facts by relation for 3-shot ICL and candidate pools
    train_by_rel: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    all_by_rel: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for fid in splits["train"]:
        if fid in facts_by_id:
            rel = extract_fact_fields(facts_by_id[fid], "en")["relation"]
            train_by_rel[rel].append(facts_by_id[fid])
    for fact in facts:
        rel = extract_fact_fields(fact, "en")["relation"]
        all_by_rel[rel].append(fact)

    model_B, tokenizer_B = load_hf_model_and_tokenizer(recipient_cfg["hf_id"])
    all_lang_results: Dict[str, Any] = {}

    try:
        for lang in target_languages:
            out_path = pair_out / f"exp3_dark_memories_{lang}.json"
            if out_path.exists():
                with open(out_path, "r", encoding="utf-8") as f:
                    all_lang_results[lang] = json.load(f)
                continue

            if not (activations_dir / key_B / f"activations_{lang}.pt").exists():
                continue

            bB_L = load_activation_bundle(activations_dir, key_B, lang)

            # Fit Exp 2 variants (V1, V2, V3) on jointly-correct (en, L) train facts
            train_en_L = [
                fid
                for fid in splits["train"]
                if bA_en["correct_by_id"].get(fid) and bB_L["correct_by_id"].get(fid)
            ]
            if len(train_en_L) < 2:
                continue
            Z_A_en_tr_L = _select_aligned_matrix(bA_en, best_lA, train_en_L)
            Z_B_L_tr_L = _select_aligned_matrix(bB_L, best_lB, train_en_L)
            variants = build_exp2_variants(map_en, Z_A_en_tr_L, Z_B_L_tr_L, lang)
            lang_seed = int(hashlib.sha256(lang.encode("utf-8")).hexdigest()[:8], 16) % 1000
            haar_ctrl = fit_haar_random_control(variants["V2"], seed=300 + lang_seed)

            # Candidate answer pool per relation in L (up to 50)
            cand_pool_by_rel: Dict[str, List[str]] = {}
            for rel, rfacts in all_by_rel.items():
                answers = [extract_fact_fields(rf, lang)["answer"] for rf in rfacts]
                cand_pool_by_rel[rel] = [a for a in dict.fromkeys(answers) if a]

            # Collect test facts where A succeeds in `en` and B fails in `lang`
            failure_fids = [
                fid
                for fid in splits["test"]
                if bA_en["correct_by_id"].get(fid)
                and (not bB_L["correct_by_id"].get(fid, True))
                and fid in facts_by_id
            ]

            records: List[Dict[str, Any]] = []
            for fid in failure_fids:
                if stop_check is not None and stop_check():
                    raise KeyboardInterrupt("Graceful shutdown requested during Exp 3.")

                fact = facts_by_id[fid]
                info = extract_fact_fields(fact, lang)
                rel = info["relation"]
                direct_prompt = render_prompt(prompts_cfg, rel, lang, info["subject"])

                # Hazy's 3 dark-memory checks in L
                icl_prompt = build_three_shot_prompt(
                    train_by_rel[rel], prompts_cfg, rel, lang, info["subject"], info["subject_id"]
                )
                icl_pred = _greedy_generate(
                    model_B, tokenizer_B, icl_prompt, max_new_tokens=max_new_tokens
                )
                check_icl, _ = match_prediction(icl_pred, info["aliases"])

                para_prompt = render_prompt(
                    prompts_cfg, rel, lang, info["subject"], paraphrase=True
                )
                para_pred = _greedy_generate(
                    model_B, tokenizer_B, para_prompt, max_new_tokens=max_new_tokens
                )
                check_para, _ = match_prediction(para_pred, info["aliases"])

                check_rank1 = check_rank1_among_candidates(
                    model_B,
                    tokenizer_B,
                    direct_prompt,
                    info["aliases"],
                    cand_pool_by_rel.get(rel, []),
                    max_candidates=50,
                )

                is_dark_memory = bool(check_icl or check_para or check_rank1)
                b_correct_in_en = bool(bB_en["correct_by_id"].get(fid, False))

                if b_correct_in_en:
                    memory_category = "trapped_in_en"
                elif is_dark_memory:
                    memory_category = "universal_dark_memory"
                else:
                    memory_category = "unknown_to_B"

                # Measure rescue rates by injecting donor A's EN key into B's L prompt
                z_A_en = bA_en["activations"][best_lA][bA_en["idx_by_id"][fid]].to(torch.float64)
                z_B_L_self = bB_L["activations"][best_lB][bB_L["idx_by_id"][fid]].to(torch.float64)

                patch_vecs = {
                    "V1": variants["V1"].transform(z_A_en),
                    "V2": variants["V2"].transform(z_A_en),
                    "V3": variants["V3"].transform(z_A_en),
                    "haar_random": haar_ctrl.transform(z_A_en),
                    "self_swap": z_B_L_self,
                }
                rescued: Dict[str, bool] = {}
                for vname, vec in patch_vecs.items():
                    pred = run_patched_generation(
                        model=model_B,
                        tokenizer=tokenizer_B,
                        prompt=direct_prompt,
                        patch_subject=info["subject"],
                        layer_idx=best_lB,
                        patch_vector=vec,
                        max_new_tokens=max_new_tokens,
                    )
                    ok, _ = match_prediction(pred, info["aliases"])
                    rescued[vname] = bool(ok)

                records.append(
                    {
                        "fact_id": fid,
                        "relation": rel,
                        "lang": lang,
                        "gold_answer": info["answer"],
                        "b_correct_in_en": b_correct_in_en,
                        "checks": {
                            "icl_3shot": bool(check_icl),
                            "paraphrase": bool(check_para),
                            "rank1_50": bool(check_rank1),
                        },
                        "is_dark_memory": is_dark_memory,
                        "memory_category": memory_category,
                        "rescued": rescued,
                    }
                )

            dark_only = [r for r in records if r["is_dark_memory"]]
            trapped_en = [r for r in records if r["memory_category"] == "trapped_in_en"]
            universal_dm = [r for r in records if r["memory_category"] == "universal_dark_memory"]
            unknown_B = [r for r in records if r["memory_category"] == "unknown_to_B"]

            payload = {
                "pair": pair_id,
                "lang": lang,
                "n_failures_evaluated": len(records),
                "n_dark_memories": len(dark_only),
                "dark_memory_fraction": len(dark_only) / max(len(records), 1),
                "buckets": {
                    "all_failures": _summarize_rescue_bucket(records),
                    "dark_memories": _summarize_rescue_bucket(dark_only),
                    "trapped_in_en": _summarize_rescue_bucket(trapped_en),
                    "universal_dark_memory": _summarize_rescue_bucket(universal_dm),
                    "unknown_to_B": _summarize_rescue_bucket(unknown_B),
                },
                "records": records,
            }
            atomic_write_json(out_path, payload)
            all_lang_results[lang] = payload

        return {"pair": pair_id, "exp3": all_lang_results}
    finally:
        del model_B
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
