"""Deterministic cognate and subtoken-overlap classifier for cross-lingual evaluation.

Implements the three evaluation strata defined in the experimental design:
- ``non_cognate_strict``: 0% subtoken ID overlap in the recipient tokenizer for
  BOTH subject and answer, AND normalized Levenshtein similarity < 0.40 after
  ``unidecode`` + lowercase for BOTH subject and answer.
- ``cognate_or_overlap``: shares at least one subtoken ID (in subject or answer)
  OR normalized Levenshtein similarity >= 0.40 (in subject or answer).
- ``all``: all facts.

Supports both HuggingFace tokenizers (any object exposing
``encode(text, add_special_tokens=False) -> list[int]``) and a deterministic
``FallbackRegexTokenizer`` for offline unit testing and model-agnostic audits.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Literal, Protocol, Sequence

from unidecode import unidecode

CognateLabel = Literal["non_cognate_strict", "cognate_or_overlap"]
CognateGroup = Literal["all", "non_cognate_strict", "cognate_or_overlap"]

DEFAULT_LEVENSHTEIN_THRESHOLD: float = 0.40

_WS_RE = re.compile(r"\s+")
# Match individual CJK ideographs or contiguous alphanumeric Unicode word tokens.
_FALLBACK_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[^\W_]+", re.UNICODE)


class TokenizerLike(Protocol):
    """Minimal protocol satisfied by HuggingFace tokenizers and FallbackRegexTokenizer."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...


class FallbackRegexTokenizer:
    """Deterministic lightweight regex tokenizer for offline unit tests and audits.

    Maps each lowercased Unicode word token (or single CJK character) to a
    deterministic 31-bit integer ID via BLAKE2b so subtoken ID intersection is
    reproducible across runs and platforms.
    """

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens  # Unused; kept for HuggingFace API parity.
        tokens = _FALLBACK_TOKEN_RE.findall(text.lower())
        ids: list[int] = []
        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest()
            ids.append(int.from_bytes(digest, "big") & 0x7FFFFFFF)
        return ids


def normalize_text(text: str) -> str:
    """Apply unidecode, lowercase, and whitespace collapse."""
    ascii_text = unidecode(text or "").lower().strip()
    return _WS_RE.sub(" ", ascii_text)


def levenshtein_distance(a: str, b: str) -> int:
    """Compute exact Levenshtein edit distance between two strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a

    prev = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, start=1):
        curr = [i]
        for j, ch_b in enumerate(b, start=1):
            cost = 0 if ch_a == ch_b else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def normalized_levenshtein_similarity(a: str, b: str) -> float:
    """Return normalized Levenshtein similarity in [0.0, 1.0] after unidecode + lowercase."""
    na = normalize_text(a)
    nb = normalize_text(b)
    if not na and not nb:
        return 1.0
    max_len = max(len(na), len(nb))
    if max_len == 0:
        return 1.0
    dist = levenshtein_distance(na, nb)
    return 1.0 - (dist / max_len)


def _encode_ids(tokenizer: TokenizerLike, text: str) -> set[int]:
    """Encode text without special tokens and return the set of subtoken IDs."""
    cleaned = (text or "").strip()
    if not cleaned:
        return set()
    try:
        ids = tokenizer.encode(cleaned, add_special_tokens=False)
    except TypeError:
        ids = tokenizer.encode(cleaned)
    return set(int(i) for i in ids)


def subtoken_overlap(
    a: str,
    b: str,
    tokenizer: TokenizerLike | None = None,
) -> tuple[int, float]:
    """Compute (shared_subtoken_count, overlap_ratio) between strings a and b.

    Overlap ratio is ``|A ∩ B| / min(|A|, |B|)`` (0.0 if either set is empty).
    """
    tok = tokenizer if tokenizer is not None else FallbackRegexTokenizer()
    ids_a = _encode_ids(tok, a)
    ids_b = _encode_ids(tok, b)
    if not ids_a or not ids_b:
        return 0, 0.0
    shared = len(ids_a & ids_b)
    denom = min(len(ids_a), len(ids_b))
    return shared, shared / denom


@dataclass(frozen=True)
class CognateAuditResult:
    """Structured output of a deterministic cognate classification."""

    label: CognateLabel
    subject_shared_tokens: int
    answer_shared_tokens: int
    subject_token_overlap_ratio: float
    answer_token_overlap_ratio: float
    subject_levenshtein_sim: float
    answer_levenshtein_sim: float
    threshold: float = DEFAULT_LEVENSHTEIN_THRESHOLD

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_pair(
    en_subject: str,
    en_answer: str,
    tgt_subject: str,
    tgt_answer: str,
    tokenizer: TokenizerLike | None = None,
    threshold: float = DEFAULT_LEVENSHTEIN_THRESHOLD,
) -> CognateAuditResult:
    """Classify a single (en, L) fact pair into non_cognate_strict or cognate_or_overlap."""
    subj_shared, subj_overlap = subtoken_overlap(en_subject, tgt_subject, tokenizer)
    ans_shared, ans_overlap = subtoken_overlap(en_answer, tgt_answer, tokenizer)
    subj_sim = normalized_levenshtein_similarity(en_subject, tgt_subject)
    ans_sim = normalized_levenshtein_similarity(en_answer, tgt_answer)

    is_strict_non_cognate = (
        subj_shared == 0
        and ans_shared == 0
        and subj_sim < threshold
        and ans_sim < threshold
    )
    label: CognateLabel = (
        "non_cognate_strict" if is_strict_non_cognate else "cognate_or_overlap"
    )
    return CognateAuditResult(
        label=label,
        subject_shared_tokens=subj_shared,
        answer_shared_tokens=ans_shared,
        subject_token_overlap_ratio=round(subj_overlap, 6),
        answer_token_overlap_ratio=round(ans_overlap, 6),
        subject_levenshtein_sim=round(subj_sim, 6),
        answer_levenshtein_sim=round(ans_sim, 6),
        threshold=threshold,
    )


def belongs_to_group(result: CognateAuditResult, group: CognateGroup) -> bool:
    """Check whether a CognateAuditResult belongs to one of the three evaluation strata."""
    if group == "all":
        return True
    if group in ("non_cognate_strict", "cognate_or_overlap"):
        return result.label == group
    raise ValueError(f"Unknown cognate group: {group!r}")


def classify_fact(
    fact: dict[str, Any],
    target_lang: str,
    source_lang: str = "en",
    tokenizer: TokenizerLike | None = None,
    threshold: float = DEFAULT_LEVENSHTEIN_THRESHOLD,
) -> CognateAuditResult:
    """Classify a dataset fact record for a given (source_lang, target_lang) pair."""
    return classify_pair(
        en_subject=fact["subject"][source_lang],
        en_answer=fact["answer"][source_lang],
        tgt_subject=fact["subject"][target_lang],
        tgt_answer=fact["answer"][target_lang],
        tokenizer=tokenizer,
        threshold=threshold,
    )


def summarize_cognates(
    facts: Iterable[dict[str, Any]],
    target_langs: Sequence[str] = ("es", "ru", "zh"),
    source_lang: str = "en",
    tokenizer: TokenizerLike | None = None,
    threshold: float = DEFAULT_LEVENSHTEIN_THRESHOLD,
) -> dict[str, dict[str, int]]:
    """Count non_cognate_strict, cognate_or_overlap, and total facts per target language."""
    tok = tokenizer if tokenizer is not None else FallbackRegexTokenizer()
    summary: dict[str, dict[str, int]] = {
        lang: {"non_cognate_strict": 0, "cognate_or_overlap": 0, "all": 0}
        for lang in target_langs
    }
    for fact in facts:
        for lang in target_langs:
            res = classify_fact(
                fact,
                target_lang=lang,
                source_lang=source_lang,
                tokenizer=tok,
                threshold=threshold,
            )
            summary[lang][res.label] += 1
            summary[lang]["all"] += 1
    return summary
