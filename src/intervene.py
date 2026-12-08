"""Causal activation patching engine for Experiments 0, 1, and 2.

Loads ONLY the recipient model B in BF16. Donor activations Z_A are loaded
from pre-extracted `.pt` checkpoints on disk/GCS so A and B never share GPU VRAM.

Patching protocol (Plato's Key):
  To ensure the recipient model B cannot copy the answer from the surface subject
  tokens in its prompt, we construct a counterfactual prompt from the SAME relation
  using a different entity s' != s, and patch layer `l_B` at the LAST TOKEN OF s'
  during the prefill pass with z_B_hat(s). We then greedily decode and score
  against the gold answer/aliases of the donor entity s.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from src.extract import (
    atomic_write_json,
    extract_fact_fields,
    find_subject_last_token_index,
    get_transformer_layers,
    load_facts_jsonl,
    load_hf_model_and_tokenizer,
    load_yaml,
    match_prediction,
    render_prompt,
)
from src.procrustes import (
    ProcrustesMap,
    build_exp2_variants,
    centroid_shift_diagnostics,
    fit_haar_random_control,
    fit_permuted_control,
    fit_procrustes,
    principal_angles_subspaces,
)


def select_counterfactual_map(
    facts: Sequence[Dict[str, Any]],
    lang: str,
) -> Dict[str, str]:
    """Map each fact_id to a different subject from the SAME relation in `lang`."""
    by_rel: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for fact in facts:
        info = extract_fact_fields(fact, lang)
        by_rel[info["relation"]].append(info)

    cf_subject_by_fact: Dict[str, str] = {}
    for _rel, items in by_rel.items():
        n = len(items)
        for i, item in enumerate(items):
            chosen = item["subject"]
            for offset in range(1, n):
                cand = items[(i + offset) % n]
                if cand["subject_id"] != item["subject_id"] and cand["answer"] != item["answer"]:
                    chosen = cand["subject"]
                    break
            cf_subject_by_fact[item["fact_id"]] = chosen
    return cf_subject_by_fact


@torch.no_grad()
def run_patched_generation(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt: str,
    patch_subject: str,
    layer_idx: int,
    patch_vector: torch.Tensor,
    *,
    max_new_tokens: int = 12,
    device: Optional[torch.device] = None,
) -> str:
    """Inject `patch_vector` into `layer_idx` at the last token of `patch_subject` and decode.

    The hook fires ONLY on the initial prefill pass (tracked via `did_patch`),
    so subsequent autoregressive decoding steps with KV-cache are untouched.
    """
    if device is None:
        device = next(model.parameters()).device

    input_ids, subj_idx = find_subject_last_token_index(tokenizer, prompt, patch_subject)
    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)

    decoder_layers = get_transformer_layers(model)
    state = {"did_patch": False}

    def _patch_hook(_module: torch.nn.Module, _inputs: Any, output: Any) -> Any:
        if state["did_patch"]:
            return output
        state["did_patch"] = True
        if isinstance(output, tuple):
            hidden = output[0].clone()
            vec = patch_vector.to(dtype=hidden.dtype, device=hidden.device)
            hidden[0, subj_idx, :] = vec
            return (hidden,) + output[1:]
        hidden = output.clone()
        vec = patch_vector.to(dtype=hidden.dtype, device=hidden.device)
        hidden[0, subj_idx, :] = vec
        return hidden

    handle = decoder_layers[layer_idx].register_forward_hook(_patch_hook)
    try:
        gen_ids = model.generate(
            input_ids=input_tensor,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    finally:
        handle.remove()

    new_tokens = gen_ids[0, len(input_ids) :]
    return str(tokenizer.decode(new_tokens, skip_special_tokens=True))


def evaluate_patch_set(
    model_B: torch.nn.Module,
    tokenizer_B: Any,
    facts: Sequence[Dict[str, Any]],
    prompts_cfg: Dict[str, Any],
    target_lang: str,
    layer_B: int,
    patch_vectors_by_fact: Dict[str, torch.Tensor],
    cf_subjects: Dict[str, str],
    *,
    max_new_tokens: int = 12,
    stop_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Evaluate patched greedy generation across a list of facts.

    Returns accuracy, counts, and per-fact binary results (`outcomes_by_fact`)
    suitable for exact paired McNemar testing and cognate stratification.
    """
    correct = 0
    total = 0
    outcomes_by_fact: Dict[str, int] = {}
    records: List[Dict[str, Any]] = []

    for fact in facts:
        if stop_check is not None and stop_check():
            raise KeyboardInterrupt("Graceful shutdown requested during intervention.")

        info = extract_fact_fields(fact, target_lang)
        fid = info["fact_id"]
        if fid not in patch_vectors_by_fact:
            continue

        cf_subj = cf_subjects.get(fid, info["subject"])
        prompt = render_prompt(prompts_cfg, info["relation"], target_lang, cf_subj)
        pred_text = run_patched_generation(
            model=model_B,
            tokenizer=tokenizer_B,
            prompt=prompt,
            patch_subject=cf_subj,
            layer_idx=layer_B,
            patch_vector=patch_vectors_by_fact[fid],
            max_new_tokens=max_new_tokens,
        )
        ok, norm_pred = match_prediction(pred_text, info["aliases"])
        correct += int(ok)
        total += 1
        outcomes_by_fact[fid] = int(ok)
        records.append(
            {
                "fact_id": fid,
                "relation": info["relation"],
                "gold_answer": info["answer"],
                "prediction": norm_pred,
                "correct": bool(ok),
            }
        )

    return {
        "n": total,
        "correct": correct,
        "accuracy": correct / max(total, 1),
        "outcomes_by_fact": outcomes_by_fact,
        "records": records,
    }


def load_activation_bundle(activations_dir: Path, model_key: str, lang: str) -> Dict[str, Any]:
    act_path = activations_dir / model_key / f"activations_{lang}.pt"
    pred_path = activations_dir / model_key / f"predictions_{lang}.json"
    act_data = torch.load(act_path, map_location="cpu", weights_only=False)
    with open(pred_path, "r", encoding="utf-8") as f:
        pred_data = json.load(f)
    correct_by_id = {p["fact_id"]: bool(p["correct"]) for p in pred_data["predictions"]}
    idx_by_id = {fid: i for i, fid in enumerate(act_data["fact_ids"])}
    return {
        "activations": act_data["activations"],
        "layers": act_data["layers"],
        "fact_ids": act_data["fact_ids"],
        "idx_by_id": idx_by_id,
        "correct_by_id": correct_by_id,
        "predictions": pred_data["predictions"],
    }


def _select_aligned_matrix(
    bundle: Dict[str, Any],
    layer: int,
    fact_ids: Sequence[str],
) -> torch.Tensor:
    indices = [bundle["idx_by_id"][fid] for fid in fact_ids]
    return bundle["activations"][layer][indices].to(torch.float64)


def _get_cognate_group(
    fact: Dict[str, Any],
    lang: str,
    model_B_key: str,
    tokenizer_B: Any,
) -> str:
    """Return 'non_cognate_strict' or 'cognate_or_overlap' for (en, lang)."""
    if lang == "en":
        return "all"
    # Check precomputed labels in fact record
    cog = fact.get("cognate_labels") or fact.get("cognates") or {}
    if isinstance(cog, dict):
        entry = cog.get(lang)
        if isinstance(entry, dict):
            if model_B_key in entry:
                return str(entry[model_B_key])
            if "label" in entry:
                return str(entry["label"])
        elif isinstance(entry, str):
            return entry

    # Try importing src.cognates if the parallel dataset module provides it
    try:
        from src import cognates as cog_mod  # type: ignore

        en_info = extract_fact_fields(fact, "en")
        l_info = extract_fact_fields(fact, lang)
        if hasattr(cog_mod, "classify_pair"):
            res = cog_mod.classify_pair(
                en_info["subject"],
                en_info["answer"],
                l_info["subject"],
                l_info["answer"],
                tokenizer=tokenizer_B,
            )
            if hasattr(res, "label"):
                return str(res.label)
        if hasattr(cog_mod, "classify_fact_pair"):
            res = cog_mod.classify_fact_pair(
                en_info["subject"],
                en_info["answer"],
                l_info["subject"],
                l_info["answer"],
                tokenizer=tokenizer_B,
            )
            if isinstance(res, dict) and "group" in res:
                return str(res["group"])
            if isinstance(res, str):
                return res
    except Exception:
        pass

    # Deterministic fallback: 0% subtoken ID overlap AND normalized Levenshtein < 0.40
    from rapidfuzz.distance import Levenshtein
    from unidecode import unidecode

    en_info = extract_fact_fields(fact, "en")
    l_info = extract_fact_fields(fact, lang)

    def _tok_set(text: str) -> set[int]:
        try:
            ids = tokenizer_B.encode(text, add_special_tokens=False)
            return set(int(x) for x in ids)
        except Exception:
            return set()

    subj_overlap = bool(_tok_set(en_info["subject"]) & _tok_set(l_info["subject"]))
    ans_overlap = bool(_tok_set(en_info["answer"]) & _tok_set(l_info["answer"]))
    subj_sim = Levenshtein.normalized_similarity(
        unidecode(en_info["subject"]).lower().strip(),
        unidecode(l_info["subject"]).lower().strip(),
    )
    ans_sim = Levenshtein.normalized_similarity(
        unidecode(en_info["answer"]).lower().strip(),
        unidecode(l_info["answer"]).lower().strip(),
    )
    if (not subj_overlap) and (not ans_overlap) and subj_sim < 0.40 and ans_sim < 0.40:
        return "non_cognate_strict"
    return "cognate_or_overlap"


def stratify_outcomes(
    eval_result: Dict[str, Any],
    facts_by_id: Dict[str, Dict[str, Any]],
    lang: str,
    model_B_key: str,
    tokenizer_B: Any,
) -> Dict[str, Dict[str, Any]]:
    """Break down evaluation outcomes into all, non_cognate_strict, cognate_or_overlap."""
    groups: Dict[str, Dict[str, int]] = {
        "all": {},
        "non_cognate_strict": {},
        "cognate_or_overlap": {},
    }
    for fid, ok in eval_result["outcomes_by_fact"].items():
        groups["all"][fid] = ok
        if lang != "en" and fid in facts_by_id:
            g = _get_cognate_group(facts_by_id[fid], lang, model_B_key, tokenizer_B)
            if g not in groups:
                g = "cognate_or_overlap"
            groups[g][fid] = ok

    out: Dict[str, Dict[str, Any]] = {}
    for gname, outcomes in groups.items():
        n = len(outcomes)
        c = sum(outcomes.values())
        out[gname] = {
            "n": n,
            "correct": c,
            "accuracy": c / max(n, 1),
            "outcomes_by_fact": outcomes,
        }
    return out


def load_splits(splits_path: Path) -> Dict[str, List[str]]:
    with open(splits_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    # Support {"train": [...], "val": [...], "test": [...]}, {"splits": {...}}, or {"fact_ids": {...}}
    if "train" in raw and "val" in raw and "test" in raw:
        return {k: [str(x) for x in raw[k]] for k in ("train", "val", "test")}
    for nested_key in ("fact_ids", "splits"):
        if nested_key in raw and isinstance(raw[nested_key], dict):
            s = raw[nested_key]
            if "train" in s and "val" in s and "test" in s:
                return {k: [str(x) for x in s[k]] for k in ("train", "val", "test")}
    raise ValueError(f"Unrecognized splits.json schema in {splits_path}")


def run_pair_experiments(
    donor_cfg: Dict[str, Any],
    recipient_cfg: Dict[str, Any],
    facts_path: Path,
    splits_path: Path,
    prompts_path: Path,
    activations_dir: Path,
    results_dir: Path,
    *,
    languages: Sequence[str] = ("en", "es", "ru", "zh"),
    exp0_only: bool = False,
    max_new_tokens: int = 12,
    stop_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Run Exp 0 (and Exp 1 + Exp 2 unless `exp0_only=True`) for one directed pair A -> B."""
    key_A = donor_cfg["key"]
    key_B = recipient_cfg["key"]
    pair_id = f"{key_A}__to__{key_B}"
    pair_out = results_dir / pair_id
    pair_out.mkdir(parents=True, exist_ok=True)

    facts = load_facts_jsonl(facts_path)
    facts_by_id = {extract_fact_fields(f, "en")["fact_id"]: f for f in facts}
    splits = load_splits(splits_path)
    prompts_cfg = load_yaml(prompts_path)

    # Load pre-extracted activation bundles on CPU
    bundles_A = {
        lang: load_activation_bundle(activations_dir, key_A, lang)
        for lang in languages
        if (activations_dir / key_A / f"activations_{lang}.pt").exists()
    }
    bundles_B = {
        lang: load_activation_bundle(activations_dir, key_B, lang)
        for lang in languages
        if (activations_dir / key_B / f"activations_{lang}.pt").exists()
    }

    # Load ONLY recipient model B in BF16
    model_B, tokenizer_B = load_hf_model_and_tokenizer(recipient_cfg["hf_id"])

    try:
        # ------------------------------------------------------------------
        # Experiment 0: en -> en layer sweep on val + test evaluation
        # ------------------------------------------------------------------
        exp0_path = pair_out / "exp0_en_repro.json"
        if exp0_path.exists():
            with open(exp0_path, "r", encoding="utf-8") as f:
                exp0_result = json.load(f)
            best_lA = int(exp0_result["best_layer_A"])
            best_lB = int(exp0_result["best_layer_B"])
        else:
            bA_en = bundles_A["en"]
            bB_en = bundles_B["en"]
            cf_en = select_counterfactual_map(facts, "en")

            train_joint_en = [
                fid
                for fid in splits["train"]
                if bA_en["correct_by_id"].get(fid) and bB_en["correct_by_id"].get(fid)
            ]
            val_joint_en = [
                fid
                for fid in splits["val"]
                if bA_en["correct_by_id"].get(fid) and bB_en["correct_by_id"].get(fid)
            ]
            test_joint_en = [
                fid
                for fid in splits["test"]
                if bA_en["correct_by_id"].get(fid) and bB_en["correct_by_id"].get(fid)
            ]

            val_facts_en = [facts_by_id[fid] for fid in val_joint_en if fid in facts_by_id]
            test_facts_en = [facts_by_id[fid] for fid in test_joint_en if fid in facts_by_id]

            # Speed optimization for 24B-31B models:
            # 1) Subsample up to 64 deterministic stratified val facts for (lA, lB) selection
            #    (100% of test_facts_en is always used for final Exp 0-3 evaluation).
            # 2) Restrict val sweep to up to 4 layers per model centered on [20%, 42%] depth.
            # 3) Checkpoint sweep progress atomically after every (lA, lB) grid point.
            if len(val_facts_en) > 64:
                step = len(val_facts_en) / 64.0
                val_sweep_facts = [val_facts_en[int(i * step)] for i in range(64)]
            else:
                val_sweep_facts = list(val_facts_en)
            val_sweep_ids = [str(f["id"]) for f in val_sweep_facts]

            def _select_core_layers(layers_list: Sequence[int], max_n: int = 4) -> List[int]:
                ls = [int(x) for x in layers_list]
                if len(ls) <= max_n:
                    return ls
                # Center around middle of the [15%, 50%] band (~22%-40% depth)
                start = max(0, (len(ls) - max_n) // 2)
                return ls[start : start + max_n]

            sweep_layers_A = _select_core_layers(bA_en["layers"], max_n=4)
            sweep_layers_B = _select_core_layers(bB_en["layers"], max_n=4)

            sweep_ckpt_path = pair_out / "exp0_sweep_progress.json"
            sweep_cache: Dict[str, float] = {}
            if sweep_ckpt_path.exists():
                with open(sweep_ckpt_path, "r", encoding="utf-8") as f:
                    for item in json.load(f):
                        sweep_cache[f"{item['layer_A']}_{item['layer_B']}"] = float(item["val_accuracy"])

            sweep_grid: List[Dict[str, Any]] = []
            best_acc = -1.0
            best_lA = int(sweep_layers_A[0])
            best_lB = int(sweep_layers_B[0])

            for lA in sweep_layers_A:
                Z_A_tr = _select_aligned_matrix(bA_en, lA, train_joint_en)
                Z_A_val = _select_aligned_matrix(bA_en, lA, val_sweep_ids)
                for lB in sweep_layers_B:
                    key_ab = f"{lA}_{lB}"
                    if key_ab in sweep_cache:
                        acc_val = sweep_cache[key_ab]
                    else:
                        Z_B_tr = _select_aligned_matrix(bB_en, lB, train_joint_en)
                        pmap = fit_procrustes(Z_A_tr, Z_B_tr, label=f"en_L{lA}_to_L{lB}")
                        mapped_val = pmap.transform(Z_A_val)
                        patch_map = {fid: mapped_val[i] for i, fid in enumerate(val_sweep_ids)}
                        val_res = evaluate_patch_set(
                            model_B,
                            tokenizer_B,
                            val_sweep_facts,
                            prompts_cfg,
                            "en",
                            lB,
                            patch_map,
                            cf_en,
                            max_new_tokens=min(6, max_new_tokens),
                            stop_check=stop_check,
                        )
                        acc_val = float(val_res["accuracy"])
                        sweep_cache[key_ab] = acc_val
                        print(
                            f"[Exp0 sweep] {key_A}->{key_B} L{lA}->L{lB}: val_acc={acc_val:.3f} (n={len(val_sweep_facts)})",
                            flush=True,
                        )
                    sweep_grid.append(
                        {"layer_A": int(lA), "layer_B": int(lB), "val_accuracy": acc_val}
                    )
                    atomic_write_json(sweep_ckpt_path, sweep_grid)
                    if acc_val > best_acc:
                        best_acc = acc_val
                        best_lA = int(lA)
                        best_lB = int(lB)

            # Evaluate optimal (best_lA, best_lB) on test set
            Z_A_tr = _select_aligned_matrix(bA_en, best_lA, train_joint_en)
            Z_B_tr = _select_aligned_matrix(bB_en, best_lB, train_joint_en)
            Z_A_te = _select_aligned_matrix(bA_en, best_lA, test_joint_en)
            Z_B_te = _select_aligned_matrix(bB_en, best_lB, test_joint_en)

            map_en = fit_procrustes(Z_A_tr, Z_B_tr, label="R_en")
            map_haar = fit_haar_random_control(map_en, seed=42)
            map_perm = fit_permuted_control(Z_A_tr, Z_B_tr, seed=43)

            cross_vecs = map_en.transform(Z_A_te)
            haar_vecs = map_haar.transform(Z_A_te)
            perm_vecs = map_perm.transform(Z_A_te)

            res_cross = evaluate_patch_set(
                model_B, tokenizer_B, test_facts_en, prompts_cfg, "en", best_lB,
                {fid: cross_vecs[i] for i, fid in enumerate(test_joint_en)}, cf_en,
                max_new_tokens=max_new_tokens, stop_check=stop_check,
            )
            res_self = evaluate_patch_set(
                model_B, tokenizer_B, test_facts_en, prompts_cfg, "en", best_lB,
                {fid: Z_B_te[i] for i, fid in enumerate(test_joint_en)}, cf_en,
                max_new_tokens=max_new_tokens, stop_check=stop_check,
            )
            res_haar = evaluate_patch_set(
                model_B, tokenizer_B, test_facts_en, prompts_cfg, "en", best_lB,
                {fid: haar_vecs[i] for i, fid in enumerate(test_joint_en)}, cf_en,
                max_new_tokens=max_new_tokens, stop_check=stop_check,
            )
            res_perm = evaluate_patch_set(
                model_B, tokenizer_B, test_facts_en, prompts_cfg, "en", best_lB,
                {fid: perm_vecs[i] for i, fid in enumerate(test_joint_en)}, cf_en,
                max_new_tokens=max_new_tokens, stop_check=stop_check,
            )

            retention = res_cross["accuracy"] / max(res_self["accuracy"], 1e-12)
            exp0_result = {
                "pair": pair_id,
                "donor": key_A,
                "recipient": key_B,
                "best_layer_A": best_lA,
                "best_layer_B": best_lB,
                "best_val_accuracy": best_acc,
                "n_train_joint_en": len(train_joint_en),
                "n_test_joint_en": len(test_joint_en),
                "cross_model": res_cross,
                "self_swap": res_self,
                "haar_random": res_haar,
                "permuted": res_perm,
                "retention_of_self_swap": retention,
                "sweep_grid": sweep_grid,
            }
            atomic_write_json(exp0_path, exp0_result)

        if exp0_only:
            return {"pair": pair_id, "exp0": exp0_result}

        # Re-fit R_en on train_joint_en (fast, <1s)
        bA_en = bundles_A["en"]
        bB_en = bundles_B["en"]
        train_joint_en = [
            fid
            for fid in splits["train"]
            if bA_en["correct_by_id"].get(fid) and bB_en["correct_by_id"].get(fid)
        ]
        Z_A_en_tr = _select_aligned_matrix(bA_en, best_lA, train_joint_en)
        Z_B_en_tr = _select_aligned_matrix(bB_en, best_lB, train_joint_en)
        map_en = fit_procrustes(Z_A_en_tr, Z_B_en_tr, label="R_en")

        # ------------------------------------------------------------------
        # Experiment 1 & Experiment 2 per target language L in {es, ru, zh}
        # ------------------------------------------------------------------
        exp1_results: Dict[str, Any] = {}
        exp2_results: Dict[str, Any] = {}

        for lang in [l for l in languages if l != "en" and l in bundles_A and l in bundles_B]:
            exp12_path = pair_out / f"exp1_exp2_{lang}.json"
            if exp12_path.exists():
                with open(exp12_path, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                exp1_results[lang] = cached["exp1"]
                exp2_results[lang] = cached["exp2"]
                continue

            bA_L = bundles_A[lang]
            bB_L = bundles_B[lang]
            cf_L = select_counterfactual_map(facts, lang)

            # L -> L jointly-correct train & test sets
            train_joint_L = [
                fid for fid in splits["train"]
                if bA_L["correct_by_id"].get(fid) and bB_L["correct_by_id"].get(fid)
            ]
            test_joint_L = [
                fid for fid in splits["test"]
                if bA_L["correct_by_id"].get(fid) and bB_L["correct_by_id"].get(fid)
            ]
            test_facts_L = [facts_by_id[fid] for fid in test_joint_L if fid in facts_by_id]

            # en -> L jointly-correct train & test sets (donor A correct in en, recipient B correct in L)
            train_en_to_L = [
                fid for fid in splits["train"]
                if bA_en["correct_by_id"].get(fid) and bB_L["correct_by_id"].get(fid)
            ]
            test_en_to_L = [
                fid for fid in splits["test"]
                if bA_en["correct_by_id"].get(fid) and bB_L["correct_by_id"].get(fid)
            ]
            test_facts_en_L = [facts_by_id[fid] for fid in test_en_to_L if fid in facts_by_id]

            # --- Exp 1A: L -> L with R_en vs native R_L vs self_swap ---
            exp1_L_to_L: Dict[str, Any] = {}
            if len(train_joint_L) >= 2 and len(test_joint_L) >= 1:
                Z_A_L_tr = _select_aligned_matrix(bA_L, best_lA, train_joint_L)
                Z_B_L_tr = _select_aligned_matrix(bB_L, best_lB, train_joint_L)
                Z_A_L_te = _select_aligned_matrix(bA_L, best_lA, test_joint_L)
                Z_B_L_te = _select_aligned_matrix(bB_L, best_lB, test_joint_L)

                map_native_L = fit_procrustes(Z_A_L_tr, Z_B_L_tr, label=f"R_{lang}")
                # Apply R_en using L centroids and s_en
                map_R_en_on_L = ProcrustesMap(
                    R=map_en.R.clone(),
                    s=map_en.s,
                    mu_A=Z_A_L_tr.mean(dim=0),
                    mu_B=Z_B_L_tr.mean(dim=0),
                    n_train=len(train_joint_L),
                    frobenius_A=map_en.frobenius_A,
                    frobenius_B=map_en.frobenius_B,
                    label=f"R_en_applied_{lang}_to_{lang}",
                )
                lang_seed = int(hashlib.sha256(lang.encode("utf-8")).hexdigest()[:8], 16) % 1000
                map_haar_L = fit_haar_random_control(map_R_en_on_L, seed=100 + lang_seed)

                for name, vecs in [
                    ("R_en", map_R_en_on_L.transform(Z_A_L_te)),
                    ("R_native_L", map_native_L.transform(Z_A_L_te)),
                    ("self_swap", Z_B_L_te),
                    ("haar_random", map_haar_L.transform(Z_A_L_te)),
                ]:
                    ev = evaluate_patch_set(
                        model_B, tokenizer_B, test_facts_L, prompts_cfg, lang, best_lB,
                        {fid: vecs[i] for i, fid in enumerate(test_joint_L)}, cf_L,
                        max_new_tokens=max_new_tokens, stop_check=stop_check,
                    )
                    exp1_L_to_L[name] = stratify_outcomes(ev, facts_by_id, lang, key_B, tokenizer_B)

            # --- Exp 1B & Exp 2: en -> L with V1, V2, V3, V4 + haar_random + self_swap ---
            exp2_variants_eval: Dict[str, Any] = {}
            geom_diag: Dict[str, Any] = {}
            if len(train_en_to_L) >= 2 and len(test_en_to_L) >= 1:
                Z_A_en_tr_L = _select_aligned_matrix(bA_en, best_lA, train_en_to_L)
                Z_B_L_tr_L = _select_aligned_matrix(bB_L, best_lB, train_en_to_L)
                Z_A_en_te_L = _select_aligned_matrix(bA_en, best_lA, test_en_to_L)
                Z_B_L_te_L = _select_aligned_matrix(bB_L, best_lB, test_en_to_L)

                variants = build_exp2_variants(map_en, Z_A_en_tr_L, Z_B_L_tr_L, lang)
                lang_seed = int(hashlib.sha256(lang.encode("utf-8")).hexdigest()[:8], 16) % 1000
                haar_en_L = fit_haar_random_control(variants["V2"], seed=200 + lang_seed)

                eval_items = [
                    ("V1", variants["V1"].transform(Z_A_en_te_L)),
                    ("V2", variants["V2"].transform(Z_A_en_te_L)),
                    ("V3", variants["V3"].transform(Z_A_en_te_L)),
                    ("V4", variants["V4"].transform(Z_A_en_te_L)),
                    ("self_swap", Z_B_L_te_L),
                    ("haar_random", haar_en_L.transform(Z_A_en_te_L)),
                ]
                for name, vecs in eval_items:
                    ev = evaluate_patch_set(
                        model_B, tokenizer_B, test_facts_en_L, prompts_cfg, lang, best_lB,
                        {fid: vecs[i] for i, fid in enumerate(test_en_to_L)}, cf_L,
                        max_new_tokens=max_new_tokens, stop_check=stop_check,
                    )
                    exp2_variants_eval[name] = stratify_outcomes(
                        ev, facts_by_id, lang, key_B, tokenizer_B
                    )

                # Geometric diagnostics in recipient B space (using all train+val+test facts where B exists)
                common_B_fids = [
                    fid for fid in splits["train"]
                    if fid in bB_en["idx_by_id"] and fid in bB_L["idx_by_id"]
                ]
                Z_B_en_all = _select_aligned_matrix(bB_en, best_lB, common_B_fids)
                Z_B_L_all = _select_aligned_matrix(bB_L, best_lB, common_B_fids)
                geom_diag = {
                    "centroid_shift": centroid_shift_diagnostics(Z_B_en_all, Z_B_L_all),
                    "principal_angles_top256": principal_angles_subspaces(
                        Z_B_en_all, Z_B_L_all, k=256
                    ),
                }

            lang_payload = {
                "lang": lang,
                "exp1": {
                    "L_to_L": exp1_L_to_L,
                    "en_to_L_V1": exp2_variants_eval.get("V1", {}),
                    "en_to_L_V2": exp2_variants_eval.get("V2", {}),
                    "en_to_L_haar_random": exp2_variants_eval.get("haar_random", {}),
                },
                "exp2": {
                    "variants": exp2_variants_eval,
                    "geometry": geom_diag,
                },
            }
            atomic_write_json(exp12_path, lang_payload)
            exp1_results[lang] = lang_payload["exp1"]
            exp2_results[lang] = lang_payload["exp2"]

        return {
            "pair": pair_id,
            "exp0": exp0_result,
            "exp1": exp1_results,
            "exp2": exp2_results,
        }
    finally:
        del model_B
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
