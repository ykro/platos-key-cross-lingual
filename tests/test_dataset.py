"""Pytest verification suite for the Plato's Key 4-language factual dataset,
deterministic cognate classifier, zero-leakage splits, and prompt templates.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))

from src.cognates import (  # noqa: E402
    DEFAULT_LEVENSHTEIN_THRESHOLD,
    FallbackRegexTokenizer,
    belongs_to_group,
    classify_fact,
    classify_pair,
    levenshtein_distance,
    normalized_levenshtein_similarity,
    subtoken_overlap,
    summarize_cognates,
)

PROMPTS_PATH = CODE_DIR / "configs" / "prompts.yaml"
FACTS_PATH = CODE_DIR / "data" / "facts_4lang.jsonl"
SPLITS_PATH = CODE_DIR / "data" / "splits.json"
LANGUAGES = ("en", "es", "ru", "zh")


@pytest.fixture(scope="module")
def prompts_cfg() -> dict[str, Any]:
    assert PROMPTS_PATH.exists(), f"Missing {PROMPTS_PATH}"
    return yaml.safe_load(PROMPTS_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def facts() -> list[dict[str, Any]]:
    assert FACTS_PATH.exists(), f"Missing {FACTS_PATH}"
    rows = [
        json.loads(line)
        for line in FACTS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return rows


@pytest.fixture(scope="module")
def splits() -> dict[str, Any]:
    assert SPLITS_PATH.exists(), f"Missing {SPLITS_PATH}"
    return json.loads(SPLITS_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# (a) Zero subject leakage between train / val / test
# ---------------------------------------------------------------------------
def test_zero_subject_leakage(
    facts: list[dict[str, Any]],
    splits: dict[str, Any],
    prompts_cfg: dict[str, Any],
) -> None:
    train_s = set(splits["subject_qids"]["train"])
    val_s = set(splits["subject_qids"]["val"])
    test_s = set(splits["subject_qids"]["test"])

    assert train_s and val_s and test_s
    assert train_s.isdisjoint(val_s), f"train/val subject leakage: {train_s & val_s}"
    assert train_s.isdisjoint(test_s), f"train/test subject leakage: {train_s & test_s}"
    assert val_s.isdisjoint(test_s), f"val/test subject leakage: {val_s & test_s}"

    # Verify every fact maps consistently to splits.json
    fact_id_to_split: dict[str, str] = {}
    for sp in ("train", "val", "test"):
        for fid in splits["fact_ids"][sp]:
            assert fid not in fact_id_to_split, f"Duplicate fact_id across splits: {fid}"
            fact_id_to_split[fid] = sp

    assert len(fact_id_to_split) == len(facts)
    for fact in facts:
        sp = fact["split"]
        assert fact_id_to_split[fact["id"]] == sp
        assert fact["subject_qid"] in set(splits["subject_qids"][sp])

    # Verify zero overlap with few-shot ICL subject QIDs
    few_shot_qids = {
        ex["subject_qid"]
        for rel in prompts_cfg["relations"].values()
        for ex in rel["few_shot_examples"]
    }
    dataset_qids = {f["subject_qid"] for f in facts}
    assert dataset_qids.isdisjoint(few_shot_qids), (
        f"Few-shot QIDs leaked into dataset: {dataset_qids & few_shot_qids}"
    )

    # Check approximate 60 / 15 / 25 proportions
    total_subj = len(train_s) + len(val_s) + len(test_s)
    assert 0.55 <= len(train_s) / total_subj <= 0.65
    assert 0.10 <= len(val_s) / total_subj <= 0.20
    assert 0.20 <= len(test_s) / total_subj <= 0.30


# ---------------------------------------------------------------------------
# (b) All 4 languages present, non-empty, and well-formed for every fact
# ---------------------------------------------------------------------------
def test_all_four_languages_present_and_clean(facts: list[dict[str, Any]]) -> None:
    assert len(facts) >= 1200, f"Expected >= 1200 facts, found {len(facts)}"
    qid_re = re.compile(r"^Q\d+$")
    cyrillic_re = re.compile(r"[\u0400-\u04FF]")
    cjk_re = re.compile(r"[\u4e00-\u9fff]")

    seen_ids: set[str] = set()
    for fact in facts:
        fid = fact["id"]
        assert fid not in seen_ids, f"Duplicate fact id: {fid}"
        seen_ids.add(fid)

        assert qid_re.match(fact["subject_qid"]), f"Invalid subject_qid: {fact['subject_qid']}"
        assert qid_re.match(fact["object_qid"]) or fact["object_qid"].startswith("LIT:")

        for field in ("subject", "answer"):
            assert set(fact[field].keys()) == set(LANGUAGES)
            for lang in LANGUAGES:
                val = fact[field][lang]
                assert isinstance(val, str) and val.strip() != "", (
                    f"Empty {field}[{lang}] in {fid}"
                )
                assert val == val.strip(), f"Untrimmed whitespace in {fid} {field}[{lang}]"

        assert cyrillic_re.search(fact["subject"]["ru"]), f"Missing Cyrillic in {fid}"
        assert cjk_re.search(fact["subject"]["zh"]), f"Missing CJK in {fid}"
        if fact["relation"] != "element_symbol":
            assert cyrillic_re.search(fact["answer"]["ru"]), f"Missing Cyrillic answer in {fid}"
            assert cjk_re.search(fact["answer"]["zh"]), f"Missing CJK answer in {fid}"


# ---------------------------------------------------------------------------
# (c) Cognate classifier unit tests & dataset non_cognate_strict counts
# ---------------------------------------------------------------------------
class _MockHFTokenizer:
    """Minimal HF-like tokenizer mapping whitespace-split lowercase words to fixed IDs."""

    def __init__(self, vocab: dict[str, int]) -> None:
        self._vocab = vocab

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [self._vocab.get(w, abs(hash(w)) % 100000 + 1000) for w in text.lower().split()]


def test_cognate_classifier_unit_logic() -> None:
    assert levenshtein_distance("kitten", "sitting") == 3
    assert normalized_levenshtein_similarity("Berlin", "Berlín") == pytest.approx(1.0)
    assert normalized_levenshtein_similarity("Germany", "Alemania") == pytest.approx(0.375)

    tok = FallbackRegexTokenizer()
    # Strict non-cognate: both subject and answer have 0 overlap & sim < 0.40
    # Sweden/Suecia (sim=0.333) and Swedish/sueco (sim=0.286)
    res_strict = classify_pair(
        en_subject="Sweden",
        en_answer="Swedish",
        tgt_subject="Suecia",
        tgt_answer="sueco",
        tokenizer=tok,
    )
    assert res_strict.label == "non_cognate_strict"
    assert res_strict.subject_shared_tokens == 0
    assert res_strict.answer_shared_tokens == 0
    assert res_strict.subject_levenshtein_sim < DEFAULT_LEVENSHTEIN_THRESHOLD
    assert res_strict.answer_levenshtein_sim < DEFAULT_LEVENSHTEIN_THRESHOLD
    assert belongs_to_group(res_strict, "non_cognate_strict")
    assert belongs_to_group(res_strict, "all")
    assert not belongs_to_group(res_strict, "cognate_or_overlap")

    # Determinism check
    assert res_strict == classify_pair("Sweden", "Swedish", "Suecia", "sueco", tokenizer=tok)

    # Boundary check: Germany/Alemania (0.375 < 0.40) but German/alemán (0.50 >= 0.40) -> cognate_or_overlap
    res_boundary = classify_pair("Germany", "German", "Alemania", "alemán", tokenizer=tok)
    assert res_boundary.label == "cognate_or_overlap"
    assert res_boundary.answer_levenshtein_sim == pytest.approx(0.5)

    # Cognate answer fails non_cognate_strict even if subject is non-cognate
    res_cog_ans = classify_pair(
        en_subject="Germany",
        en_answer="Berlin",
        tgt_subject="Alemania",
        tgt_answer="Berlín",
        tokenizer=tok,
    )
    assert res_cog_ans.label == "cognate_or_overlap"
    assert res_cog_ans.answer_levenshtein_sim == pytest.approx(1.0)

    # HF-like tokenizer subtoken ID overlap check (shared token ID forces cognate_or_overlap)
    hf_tok = _MockHFTokenizer({"white": 1, "house": 2, "casa": 3, "blanca": 4, "shared": 99})
    shared_cnt, ratio = subtoken_overlap("white shared", "casa shared", tokenizer=hf_tok)
    assert shared_cnt == 1 and ratio == pytest.approx(0.5)
    res_hf_overlap = classify_pair(
        en_subject="white shared",
        en_answer="United States",
        tgt_subject="casa shared",
        tgt_answer="Estados Unidos",
        tokenizer=hf_tok,
    )
    assert res_hf_overlap.label == "cognate_or_overlap"
    assert res_hf_overlap.subject_shared_tokens == 1


def test_dataset_non_cognate_strict_counts(facts: list[dict[str, Any]]) -> None:
    tok = FallbackRegexTokenizer()
    summary = summarize_cognates(facts, target_langs=("es", "ru", "zh"), tokenizer=tok)

    assert summary["es"]["non_cognate_strict"] >= 200, (
        f"Expected >= 200 en<->es non_cognate_strict pairs, got {summary['es']['non_cognate_strict']}"
    )
    assert summary["ru"]["non_cognate_strict"] >= 100
    assert summary["zh"]["non_cognate_strict"] >= 500

    # Verify stored fallback audit matches fresh recomputation
    for fact in facts[:100]:
        for lang in ("es", "ru", "zh"):
            recomputed = classify_fact(fact, lang, tokenizer=tok).to_dict()
            assert fact["cognate_audit_fallback"][lang] == recomputed


# ---------------------------------------------------------------------------
# (d) Prompt formatting positions subject cleanly and deterministically
# ---------------------------------------------------------------------------
def test_prompt_formatting_positions_subject_cleanly(
    prompts_cfg: dict[str, Any],
    facts: list[dict[str, Any]],
) -> None:
    relations_cfg = prompts_cfg["relations"]
    dataset_relations = {f["relation"] for f in facts}
    assert dataset_relations.issubset(set(relations_cfg.keys())), (
        f"Missing prompt configs for: {dataset_relations - set(relations_cfg.keys())}"
    )

    for rel_name, rel_cfg in relations_cfg.items():
        assert len(rel_cfg["few_shot_examples"]) == 3, f"{rel_name} must have 3 ICL examples"
        for lang in LANGUAGES:
            for key in ("templates", "paraphrase_templates"):
                tmpl = rel_cfg[key][lang]
                assert tmpl.count("{subject}") == 1, (
                    f"{rel_name}.{key}.{lang} must contain '{{subject}}' exactly once"
                )
                prefix, suffix = tmpl.split("{subject}")
                # Subject must not be the very last characters of the prompt;
                # a relation cue must follow so the model predicts the answer next.
                assert suffix.strip() != "", (
                    f"{rel_name}.{key}.{lang} has no relation cue after '{{subject}}'"
                )

                # Deterministic character-span check with a realistic example
                ex_subj = rel_cfg["few_shot_examples"][0]["subject"][lang]
                rendered = tmpl.format(subject=ex_subj)
                start = len(prefix)
                end = start + len(ex_subj)
                assert rendered[start:end] == ex_subj
                assert end < len(rendered)

    # Also spot-check actual dataset facts for clean deterministic subject spans
    for fact in facts[::20]:
        rel_cfg = relations_cfg[fact["relation"]]
        for lang in LANGUAGES:
            tmpl = rel_cfg["templates"][lang]
            prefix, _ = tmpl.split("{subject}")
            subj = fact["subject"][lang]
            rendered = tmpl.format(subject=subj)
            start = len(prefix)
            end = start + len(subj)
            assert rendered[start:end] == subj
