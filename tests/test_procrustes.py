"""Comprehensive pytest suite for Plato's Key cross-lingual engine.

Covers:
  1. Exact Procrustes recovery (orthogonal rotation + global Frobenius scale < 1e-5)
  2. Exp 2 mapping variants (V1, V2, V3, V4)
  3. Principal angles & centroid shift diagnostics
  4. Haar-random orthogonal & permuted controls
  5. Wilson 95% score CI, exact McNemar p-values, Holm-Bonferroni, and leakage audit
  6. Mock end-to-end extraction + causal intervention hook mechanics + figure generation
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
import torch
import torch.nn as nn

from scripts.make_figures import generate_all_figures
from scripts.verify_cross_lingual import (
    audit_metrics,
    audit_zero_subject_leakage,
    holm_bonferroni,
    mcnemar_exact,
    wilson_ci,
)
from src.extract import (
    compute_layer_sweep,
    extract_language_activations,
    find_subject_last_token_index,
    match_prediction,
)
from src.intervene import run_patched_generation
from src.procrustes import (
    build_exp2_variants,
    centroid_shift_diagnostics,
    fit_haar_random_control,
    fit_permuted_control,
    fit_procrustes,
    principal_angles_subspaces,
    sample_haar_orthogonal,
)


# ---------------------------------------------------------------------------
# 1. Procrustes exactness & Frobenius scaling
# ---------------------------------------------------------------------------


def test_procrustes_recovers_square_rotation_and_frobenius_scale() -> None:
    rng = np.random.default_rng(123)
    n, d = 120, 32
    R_true = sample_haar_orthogonal(d, d, seed=7)
    s_true = 2.75
    mu_A_true = torch.from_numpy(rng.normal(0.5, 1.0, size=(d,)))
    mu_B_true = torch.from_numpy(rng.normal(-1.2, 0.8, size=(d,)))

    Z_A = mu_A_true.unsqueeze(0) + torch.from_numpy(rng.standard_normal((n, d)))
    Z_B = mu_B_true.unsqueeze(0) + s_true * ((Z_A - mu_A_true.unsqueeze(0)) @ R_true.T)

    pmap = fit_procrustes(Z_A, Z_B)

    assert abs(pmap.s - s_true) < 1e-6
    assert torch.max(torch.abs(pmap.R - R_true)).item() < 1e-5
    recon = pmap.transform(Z_A)
    assert torch.max(torch.abs(recon - Z_B)).item() < 1e-5

    # Verify orthogonality R.T @ R = I
    eye = torch.eye(d, dtype=torch.float64)
    assert torch.max(torch.abs(pmap.R.T @ pmap.R - eye)).item() < 1e-12


def test_procrustes_rectangular_and_frobenius_vs_least_squares() -> None:
    """Ensure rectangular embedding dims work and Frobenius scale != least-squares under noise."""
    rng = np.random.default_rng(99)
    n, d_A, d_B = 150, 24, 40
    R_true = sample_haar_orthogonal(d_B, d_A, seed=11)  # (40, 24), R.T @ R = I_24
    s_true = 1.6

    Z_A = torch.from_numpy(rng.standard_normal((n, d_A)))
    noise = torch.from_numpy(rng.normal(0.0, 0.3, size=(n, d_B)))
    Z_B = s_true * (Z_A @ R_true.T) + noise

    pmap = fit_procrustes(Z_A, Z_B)
    # Semi-orthogonality
    eye_A = torch.eye(d_A, dtype=torch.float64)
    assert torch.max(torch.abs(pmap.R.T @ pmap.R - eye_A)).item() < 1e-12

    # Exact global Frobenius scale check
    frob_A = torch.linalg.norm(Z_A - Z_A.mean(dim=0, keepdim=True), ord="fro").item()
    frob_B = torch.linalg.norm(Z_B - Z_B.mean(dim=0, keepdim=True), ord="fro").item()
    assert abs(pmap.s - (frob_B / frob_A)) < 1e-12

    # Confirm Frobenius scale differs from least-squares trace(Sigma)/||Z_A||_F^2 under noise
    X_A_c = Z_A - Z_A.mean(dim=0, keepdim=True)
    X_B_c = Z_B - Z_B.mean(dim=0, keepdim=True)
    sigmas = torch.linalg.svdvals(X_B_c.T @ X_A_c)
    s_ls = float(sigmas.sum().item() / (frob_A ** 2))
    assert pmap.s > s_ls + 0.01


def test_exp2_variants_isolate_centroid_and_scale() -> None:
    rng = np.random.default_rng(55)
    n, d = 100, 16
    R_en = sample_haar_orthogonal(d, d, seed=21)
    s_en, s_L = 1.2, 2.1
    mu_A = torch.zeros(d, dtype=torch.float64)
    mu_B_en = torch.zeros(d, dtype=torch.float64)
    mu_B_L = torch.full((d,), 5.0, dtype=torch.float64)

    Z_A = torch.from_numpy(rng.standard_normal((n, d)))
    Z_B_en = mu_B_en + s_en * ((Z_A - mu_A) @ R_en.T)
    Z_B_L = mu_B_L + s_L * ((Z_A - mu_A) @ R_en.T)

    map_en = fit_procrustes(Z_A, Z_B_en, label="en")
    variants = build_exp2_variants(map_en, Z_A, Z_B_L, lang="zh")

    err_v1 = torch.linalg.norm(variants["V1"].transform(Z_A) - Z_B_L).item()
    err_v2 = torch.linalg.norm(variants["V2"].transform(Z_A) - Z_B_L).item()
    err_v3 = torch.linalg.norm(variants["V3"].transform(Z_A) - Z_B_L).item()
    err_v4 = torch.linalg.norm(variants["V4"].transform(Z_A) - Z_B_L).item()

    # V1 has both centroid + scale error; V2 fixes centroid; V3 fixes both; V4 matches V3
    assert err_v1 > err_v2 > 1.0
    assert err_v3 < 1e-5
    assert err_v4 < 1e-5


# ---------------------------------------------------------------------------
# 2. Geometric diagnostics & negative controls
# ---------------------------------------------------------------------------


def test_principal_angles_and_centroid_diagnostics() -> None:
    rng = np.random.default_rng(7)
    n, d = 80, 32

    # Build two identical 8-dim subspaces (with different coordinates)
    basis = sample_haar_orthogonal(d, 16, seed=3)
    Q1 = basis[:, :8]
    Q2_orth = basis[:, 8:16]

    Z1 = torch.from_numpy(rng.standard_normal((n, 8))) @ Q1.T
    Z1_shifted = Z1 + torch.full((1, d), 3.0, dtype=torch.float64)
    Z2 = torch.from_numpy(rng.standard_normal((n, 8))) @ Q2_orth.T

    pa_same = principal_angles_subspaces(Z1, Z1_shifted, k=8)
    assert pa_same["effective_k"] == 8
    assert pa_same["mean_cosine"] > 0.999999
    assert pa_same["mean_angle_deg"] < 1e-3
    assert pa_same["grassmann_overlap"] > 0.999999

    pa_orth = principal_angles_subspaces(Z1, Z2, k=8)
    assert pa_orth["mean_cosine"] < 1e-6
    assert abs(pa_orth["mean_angle_deg"] - 90.0) < 1e-3

    # Exact centroid shift check
    c_diag = centroid_shift_diagnostics(Z1, Z1_shifted)
    expected_l2 = math.sqrt(d) * 3.0
    assert abs(c_diag["l2_norm"] - expected_l2) < 1e-6


def test_haar_random_and_permuted_controls() -> None:
    for d_out, d_in in [(32, 32), (48, 24), (24, 48)]:
        R = sample_haar_orthogonal(d_out, d_in, seed=42)
        if d_out >= d_in:
            prod = R.T @ R
            eye = torch.eye(d_in, dtype=torch.float64)
        else:
            prod = R @ R.T
            eye = torch.eye(d_out, dtype=torch.float64)
        assert torch.max(torch.abs(prod - eye)).item() < 1e-12

    rng = np.random.default_rng(10)
    Z_A = torch.from_numpy(rng.standard_normal((100, 16)))
    R_true = sample_haar_orthogonal(16, 16, seed=5)
    Z_B = Z_A @ R_true.T

    pmap = fit_procrustes(Z_A, Z_B)
    haar = fit_haar_random_control(pmap, seed=99)
    perm = fit_permuted_control(Z_A, Z_B, seed=99)

    assert torch.linalg.norm(pmap.transform(Z_A) - Z_B).item() < 1e-5
    assert torch.linalg.norm(haar.transform(Z_A) - Z_B).item() > 10.0
    assert torch.linalg.norm(perm.transform(Z_A) - Z_B).item() > 10.0


# ---------------------------------------------------------------------------
# 3. Statistical auditor: Wilson CI, McNemar exact, Holm-Bonferroni, leakage
# ---------------------------------------------------------------------------


def test_wilson_ci_mcnemar_and_holm_bonferroni() -> None:
    # Known Wilson 95% CI for k=50, n=100: [0.4038, 0.5962]
    lo, hi = wilson_ci(50, 100)
    assert abs(lo - 0.4038315) < 1e-4
    assert abs(hi - 0.5961685) < 1e-4

    # Edge cases k=0 and k=n
    lo0, hi0 = wilson_ci(0, 100)
    assert lo0 == 0.0 and 0.03 < hi0 < 0.04
    lo1, hi1 = wilson_ci(100, 100)
    assert hi1 == 1.0 and 0.96 < lo1 < 0.97

    # Exact McNemar: 20 discordant (18 vs 2) -> two-sided binomial p = 2 * sum_{i=0}^2 C(20,i)/2^20
    a = [1] * 18 + [0] * 2 + [1] * 10 + [0] * 10
    b = [0] * 18 + [1] * 2 + [1] * 10 + [0] * 10
    res = mcnemar_exact(a, b)
    expected_p = 2.0 * (1 + 20 + 190) / (2 ** 20)
    assert res["a_only_correct"] == 18
    assert res["b_only_correct"] == 2
    assert abs(res["p_value"] - expected_p) < 1e-12

    # Identical outcomes -> p = 1.0
    assert mcnemar_exact([1, 0, 1], [1, 0, 1])["p_value"] == 1.0

    # Holm-Bonferroni step-down
    adj = holm_bonferroni([0.04, 0.01, 0.03, 0.20])
    # Sorted: 0.01 (*4=0.04), 0.03 (*3=0.09), 0.04 (*2=0.08 -> max 0.09), 0.20 (*1=0.20)
    assert abs(adj[1] - 0.04) < 1e-12
    assert abs(adj[2] - 0.09) < 1e-12
    assert abs(adj[0] - 0.09) < 1e-12
    assert abs(adj[3] - 0.20) < 1e-12


def test_leakage_and_exp0_gate_auditor(tmp_path: Path) -> None:
    facts = [
        {
            "fact_id": f"f{i}",
            "relation": "country_capital",
            "subject_id": f"Q{i}",
            "en": {"subject": f"Country{i}", "answer": f"Cap{i}"},
            "es": {"subject": f"Pais{i}", "answer": f"CapEs{i}"},
            "ru": {"subject": f"Strana{i}", "answer": f"CapRu{i}"},
            "zh": {"subject": f"Guojia{i}", "answer": f"CapZh{i}"},
        }
        for i in range(6)
    ]
    facts_path = tmp_path / "facts.jsonl"
    with open(facts_path, "w", encoding="utf-8") as f:
        for row in facts:
            f.write(json.dumps(row) + "\n")

    clean_splits = tmp_path / "clean_splits.json"
    clean_splits.write_text(
        json.dumps({"train": ["f0", "f1", "f2"], "val": ["f3"], "test": ["f4", "f5"]}),
        encoding="utf-8",
    )
    assert audit_zero_subject_leakage(facts_path, clean_splits)["passed"] is True

    # Introduce subject leakage between train and test
    facts[5]["subject_id"] = "Q0"
    facts_path.write_text("\n".join(json.dumps(r) for r in facts) + "\n", encoding="utf-8")
    leak_res = audit_zero_subject_leakage(facts_path, clean_splits)
    assert leak_res["passed"] is False
    assert any(lk["type"] == "subject_id" for lk in leak_res["leaks"])

    # Exp 0 gate pass vs fail
    good_metrics = {
        "pairs": {
            "A__to__B": {
                "exp0": {
                    "cross_model": {"n": 100, "correct": 42, "accuracy": 0.42, "outcomes_by_fact": {f"f{i}": int(i < 42) for i in range(100)}},
                    "self_swap": {"n": 100, "correct": 55, "accuracy": 0.55},
                    "haar_random": {"n": 100, "correct": 1, "accuracy": 0.01, "outcomes_by_fact": {f"f{i}": int(i == 0) for i in range(100)}},
                    "permuted": {"n": 100, "correct": 2, "accuracy": 0.02},
                    "retention_of_self_swap": 42 / 55,
                }
            }
        }
    }
    audit_ok = audit_metrics(good_metrics)
    assert audit_ok["exp0_gate"]["passed"] is True
    assert audit_ok["mcnemar_holm_tests"][0]["p_holm"] < 1e-8

    # Failing control (> 2.5%)
    bad_metrics = json.loads(json.dumps(good_metrics))
    bad_metrics["pairs"]["A__to__B"]["exp0"]["haar_random"]["accuracy"] = 0.05
    assert audit_metrics(bad_metrics)["exp0_gate"]["passed"] is False


# ---------------------------------------------------------------------------
# 4. Mock end-to-end extraction + causal intervention hook mechanics
# ---------------------------------------------------------------------------


class _MockTokenizer:
    """Word-level tokenizer supporting offset_mapping for deterministic hook tests."""

    def __init__(self) -> None:
        self.vocab: Dict[str, int] = {"<pad>": 0, "<eos>": 1}
        self.inv_vocab: Dict[int, str] = {0: "<pad>", 1: "<eos>"}
        self.pad_token_id = 0
        self.eos_token_id = 1

    def _get_id(self, tok: str) -> int:
        if tok not in self.vocab:
            idx = len(self.vocab)
            self.vocab[tok] = idx
            self.inv_vocab[idx] = tok
        return self.vocab[tok]

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = True,
        return_offsets_mapping: bool = False,
    ) -> Dict[str, Any]:
        ids: List[int] = []
        offsets: List[tuple[int, int]] = []
        pos = 0
        for part in text.split(" "):
            start = text.find(part, pos)
            end = start + len(part)
            pos = end
            ids.append(self._get_id(part))
            offsets.append((start, end))
        out: Dict[str, Any] = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out

    def decode(self, token_ids: Any, skip_special_tokens: bool = True) -> str:
        toks = []
        for tid in token_ids:
            t = self.inv_vocab.get(int(tid), "")
            if skip_special_tokens and t in ("<pad>", "<eos>"):
                continue
            toks.append(t)
        return " ".join(toks)


class _IdentityLayer(nn.Module):
    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor]:
        return (hidden,)


class _MockCausalLM(nn.Module):
    """Tiny causal LM whose output token is deterministically decoded from hidden state at subj_idx."""

    def __init__(self, tokenizer: _MockTokenizer, hidden_dim: int = 8, num_layers: int = 4) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.hidden_dim = hidden_dim
        self.embed = nn.Embedding(64, hidden_dim)
        nn.init.eye_(self.embed.weight[:hidden_dim, :])
        self.layers = nn.ModuleList([_IdentityLayer() for _ in range(num_layers)])
        self.last_hidden: torch.Tensor | None = None
        # Map subject token -> answer token via orthogonal key table
        self.answer_by_vec: Dict[int, int] = {}

    def register_fact_behavior(self, subject_tok: str, answer_tok: str, vec_slot: int) -> None:
        s_id = self.tokenizer._get_id(subject_tok)
        a_id = self.tokenizer._get_id(answer_tok)
        with torch.no_grad():
            self.embed.weight[s_id].zero_()
            self.embed.weight[s_id, vec_slot] = 10.0
        self.answer_by_vec[vec_slot] = a_id

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> Any:
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)[0]
        self.last_hidden = h
        return type("Out", (), {"logits": torch.zeros(1, input_ids.shape[1], 64)})()

    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 4,
        do_sample: bool = False,
        pad_token_id: int = 0,
    ) -> torch.Tensor:
        # Prefill pass (triggers registered forward hooks!)
        self.forward(input_ids)
        assert self.last_hidden is not None
        # Read the dominant channel across the sequence (the patched subject vector has norm 10)
        norms = self.last_hidden[0].norm(dim=-1)
        subj_pos = int(torch.argmax(norms).item())
        vec = self.last_hidden[0, subj_pos, :]
        slot = int(torch.argmax(vec).item())
        ans_id = self.answer_by_vec.get(slot, self.tokenizer.eos_token_id)

        # Simulate a second decode step to verify hook does NOT fire twice
        step_tok = torch.tensor([[ans_id]], dtype=torch.long, device=input_ids.device)
        self.forward(step_tok)

        return torch.cat([input_ids, step_tok], dim=1)


def test_mock_extraction_and_causal_intervention_hook() -> None:
    tok = _MockTokenizer()
    model = _MockCausalLM(tok, hidden_dim=8, num_layers=4)
    model.register_fact_behavior("France", "Paris", vec_slot=2)
    model.register_fact_behavior("Japan", "Tokyo", vec_slot=5)

    prompts_cfg = {"relations": {"country_capital": {"en": "The capital of {subject} is"}}}
    facts = [
        {"fact_id": "f1", "relation": "country_capital", "en": {"subject": "France", "answer": "Paris"}},
        {"fact_id": "f2", "relation": "country_capital", "en": {"subject": "Japan", "answer": "Tokyo"}},
    ]

    # Verify exact subject last token index
    ids, idx = find_subject_last_token_index(tok, "The capital of France is", "France")
    assert tok.inv_vocab[ids[idx]] == "France"
    assert idx == 3

    # Extract activations at layer 1
    acts, preds, subj_indices = extract_language_activations(
        model, tok, facts, prompts_cfg, lang="en", layers=[1], max_new_tokens=2
    )
    assert preds[0]["correct"] is True and preds[1]["correct"] is True
    assert subj_indices == [3, 3]
    france_vec = acts[1][0].to(torch.float32)  # slot 2 == 10.0

    # Causal intervention: prompt asks about Japan, but we patch France's key into layer 1!
    patched_pred = run_patched_generation(
        model=model,
        tokenizer=tok,
        prompt="The capital of Japan is",
        patch_subject="Japan",
        layer_idx=1,
        patch_vector=france_vec,
        max_new_tokens=2,
    )
    ok, _ = match_prediction(patched_pred, ["Paris"])
    assert ok is True, f"Expected patched model to output 'Paris', got {patched_pred!r}"


def test_layer_sweep_and_figure_generation(tmp_path: Path) -> None:
    # 28-layer model: 15% = 4, 50% = 14, stride 2 -> [4, 6, 8, 10, 12, 14]
    assert compute_layer_sweep(28, 0.15, 0.50, stride=2) == [4, 6, 8, 10, 12, 14]

    # Smoke-test figure generation on synthetic metrics.json
    synthetic_metrics = {
        "tier": "smoke",
        "pairs": {
            "qwen__to__gemma": {
                "exp0": {"cross_model": {"n": 100, "correct": 44, "accuracy": 0.44}},
                "exp2": {
                    lang: {
                        "variants": {
                            "V1": {"all": {"n": 100, "correct": 18, "accuracy": 0.18}, "non_cognate_strict": {"n": 60, "correct": 10, "accuracy": 10/60}, "cognate_or_overlap": {"n": 40, "correct": 8, "accuracy": 0.20}},
                            "V2": {"all": {"n": 100, "correct": 34, "accuracy": 0.34}, "non_cognate_strict": {"n": 60, "correct": 19, "accuracy": 19/60}, "cognate_or_overlap": {"n": 40, "correct": 15, "accuracy": 0.375}},
                            "V3": {"all": {"n": 100, "correct": 36, "accuracy": 0.36}, "non_cognate_strict": {"n": 60, "correct": 21, "accuracy": 0.35}, "cognate_or_overlap": {"n": 40, "correct": 15, "accuracy": 0.375}},
                            "V4": {"all": {"n": 100, "correct": 40, "accuracy": 0.40}, "non_cognate_strict": {"n": 60, "correct": 23, "accuracy": 23/60}, "cognate_or_overlap": {"n": 40, "correct": 17, "accuracy": 0.425}},
                            "haar_random": {"all": {"n": 100, "correct": 1, "accuracy": 0.01}},
                        },
                        "geometry": {
                            "centroid_shift": {"relative_l2": 0.25, "cosine_distance": 0.08},
                            "principal_angles_top256": {"cosines": np.linspace(0.98, 0.35, 32).tolist()},
                        },
                    }
                    for lang in ("es", "ru", "zh")
                },
                "exp3": {
                    lang: {
                        "buckets": {
                            "dark_memories": {
                                "V1": {"rescued": 6, "total": 50},
                                "V2": {"rescued": 11, "total": 50},
                                "V3": {"rescued": 12, "total": 50},
                                "haar_random": {"rescued": 0, "total": 50},
                            },
                            "trapped_in_en": {"V2": {"rescued": 9, "total": 30}},
                            "universal_dark_memory": {"V2": {"rescued": 2, "total": 20}},
                        }
                    }
                    for lang in ("es", "ru", "zh")
                },
            }
        },
    }
    mpath = tmp_path / "metrics.json"
    mpath.write_text(json.dumps(synthetic_metrics), encoding="utf-8")
    out_dir = tmp_path / "figures"
    generated = generate_all_figures(mpath, out_dir)
    assert len(generated) == 8  # 4 figures x (png + svg)
    for p in generated:
        assert p.exists() and p.stat().st_size > 1000
