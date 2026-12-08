#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "pyyaml>=6.0",
#   "requests>=2.31",
#   "unidecode>=1.3",
# ]
# ///
"""Build the verified 4-language factual dataset (`data/facts_4lang.jsonl`) and
strict zero-leakage subject-grouped splits (`data/splits.json`) from Wikidata.

Architecture:
1. Fast label-free Wikidata SPARQL queries fetch verified (subject_qid, object_qid,
   sitelinks) triples for 10 clean 1-hop relations.
2. Wikidata Action API (`wbgetentities`, 50 QIDs/batch) fetches authoritative
   labels in en, es, ru, zh-hans/zh without Blazegraph label-join timeouts.
3. Deterministic cognate audit (`src/cognates.py`) and strict subject-grouped
   60/15/25 stratified splitting guarantee zero subject leakage.
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import requests
import yaml

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))

from src.cognates import FallbackRegexTokenizer, classify_fact, summarize_cognates  # noqa: E402

SPARQL_ENDPOINT = "https://query.wikidata.org/sparql"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
USER_AGENT = "PlatosKeyCrossLingualDatasetBuilder/1.0 (Academic Research; mailto:research@example.org)"

PROMPTS_PATH = CODE_DIR / "configs" / "prompts.yaml"
DATA_DIR = CODE_DIR / "data"
FACTS_OUT = DATA_DIR / "facts_4lang.jsonl"
SPLITS_OUT = DATA_DIR / "splits.json"

LANGUAGES = ("en", "es", "ru", "zh")
QID_RE = re.compile(r"^Q\d+$")
BAD_LABEL_RE = re.compile(r"[\(\)\[\]\{\}\|]|^Q\d+$")

# Countries whose English and Spanish names are strict non-cognates (<0.40 Levenshtein, 0 token overlap).
ES_NON_COGNATE_COUNTRY_QIDS = [
    "wd:Q30",    # United States / Estados Unidos
    "wd:Q145",   # United Kingdom / Reino Unido
    "wd:Q183",   # Germany / Alemania
    "wd:Q55",    # Netherlands / Países Bajos
    "wd:Q39",    # Switzerland / Suiza
    "wd:Q34",    # Sweden / Suecia
    "wd:Q884",   # South Korea / Corea del Sur
    "wd:Q213",   # Czech Republic / República Checa
    "wd:Q851",   # Saudi Arabia / Arabia Saudita
    "wd:Q878",   # United Arab Emirates / Emiratos Árabes Unidos
    "wd:Q1008",  # Ivory Coast / Costa de Marfil
    "wd:Q786",   # Dominican Republic / República Dominicana
    "wd:Q423",   # North Korea / Corea del Norte
]

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": USER_AGENT})


def _extract_qid(uri: str) -> str:
    return uri.rsplit("/", 1)[-1]


def _clean_label(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def _is_valid_label(text: str, lang: str) -> bool:
    if not text or len(text) > 80:
        return False
    if BAD_LABEL_RE.search(text):
        return False
    if lang == "ru" and not re.search(r"[\u0400-\u04FF]", text):
        return False
    if lang == "zh" and not re.search(r"[\u4e00-\u9fff]", text):
        return False
    return True


def run_sparql(query: str, max_retries: int = 3, timeout: int = 45) -> list[dict[str, Any]]:
    headers = {"Accept": "application/sparql-results+json"}
    for attempt in range(1, max_retries + 1):
        try:
            resp = SESSION.get(
                SPARQL_ENDPOINT,
                params={"query": query, "format": "json"},
                headers=headers,
                timeout=timeout,
            )
            if resp.status_code == 429 or resp.status_code >= 500:
                wait = 3.0 * attempt
                print(f"  [retry {attempt}/{max_retries}] HTTP {resp.status_code}, sleeping {wait:.1f}s...", flush=True)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()["results"]["bindings"]
        except requests.RequestException as exc:
            if attempt == max_retries:
                raise
            wait = 3.0 * attempt
            print(f"  [retry {attempt}/{max_retries}] {exc}, sleeping {wait:.1f}s...", flush=True)
            time.sleep(wait)
    return []


def fetch_labels_batch(qids: set[str], label_cache: dict[str, dict[str, str]]) -> None:
    """Resolve en/es/ru/zh-hans/zh labels in batches of 50 via Wikidata wbgetentities."""
    missing = sorted(q for q in qids if q not in label_cache and QID_RE.match(q))
    if not missing:
        return
    batch_size = 50
    for start in range(0, len(missing), batch_size):
        chunk = missing[start : start + batch_size]
        for attempt in range(1, 4):
            try:
                resp = SESSION.get(
                    WIKIDATA_API,
                    params={
                        "action": "wbgetentities",
                        "ids": "|".join(chunk),
                        "props": "labels",
                        "languages": "en|es|ru|zh-hans|zh",
                        "format": "json",
                    },
                    timeout=30,
                )
                if resp.status_code == 429 or resp.status_code >= 500:
                    time.sleep(2.0 * attempt)
                    continue
                resp.raise_for_status()
                entities = resp.json().get("entities", {})
                for qid in chunk:
                    lbls = entities.get(qid, {}).get("labels", {})
                    label_cache[qid] = {
                        "en": _clean_label(lbls.get("en", {}).get("value", "")),
                        "es": _clean_label(lbls.get("es", {}).get("value", "")),
                        "ru": _clean_label(lbls.get("ru", {}).get("value", "")),
                        "zh": _clean_label(
                            lbls.get("zh-hans", {}).get("value", "")
                            or lbls.get("zh", {}).get("value", "")
                        ),
                    }
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(2.0 * attempt)
        time.sleep(0.1)


def materialize_triples(
    raw_triples: list[tuple[str, str, int]],
    relation: str,
    excluded_subject_qids: set[str],
    label_cache: dict[str, dict[str, str]],
    is_literal_object: bool = False,
) -> list[dict[str, Any]]:
    """Resolve labels, filter invalid entries, and deduplicate by subject_qid."""
    needed_qids: set[str] = set()
    for s_qid, o_val, _ in raw_triples:
        if QID_RE.match(s_qid) and s_qid not in excluded_subject_qids:
            needed_qids.add(s_qid)
            if not is_literal_object and QID_RE.match(o_val):
                needed_qids.add(o_val)
    fetch_labels_batch(needed_qids, label_cache)

    best_by_subj: dict[str, tuple[int, dict[str, Any]]] = {}
    for s_qid, o_val, sl in raw_triples:
        if not QID_RE.match(s_qid) or s_qid in excluded_subject_qids:
            continue
        s_labels = label_cache.get(s_qid)
        if not s_labels or not all(_is_valid_label(s_labels[l], l) for l in LANGUAGES):
            continue

        if is_literal_object:
            sym = _clean_label(o_val)
            if not sym or len(sym) > 4:
                continue
            o_qid = f"LIT:{sym}"
            o_labels = {l: sym for l in LANGUAGES}
        else:
            if not QID_RE.match(o_val):
                continue
            o_qid = o_val
            o_labels = label_cache.get(o_qid)
            if not o_labels or not all(_is_valid_label(o_labels[l], l) for l in LANGUAGES):
                continue

        if s_labels["en"].lower() == o_labels["en"].lower():
            continue

        record = {
            "relation": relation,
            "subject_qid": s_qid,
            "object_qid": o_qid,
            "sitelinks": sl,
            "subject": dict(s_labels),
            "answer": dict(o_labels),
        }
        prev = best_by_subj.get(s_qid)
        if prev is None or sl > prev[0]:
            best_by_subj[s_qid] = (sl, record)

    return sorted(
        (rec for _, rec in best_by_subj.values()),
        key=lambda r: (-r["sitelinks"], r["subject_qid"]),
    )


def _rows_to_triples(rows: list[dict[str, Any]], literal_key: str | None = None) -> list[tuple[str, str, int]]:
    out: list[tuple[str, str, int]] = []
    for row in rows:
        s_qid = _extract_qid(row["s"]["value"])
        o_val = row[literal_key]["value"] if literal_key else _extract_qid(row["o"]["value"])
        sl = int(row.get("sl", {}).get("value", "0"))
        out.append((s_qid, o_val, sl))
    return out


def fetch_country_property(
    prop: str, relation: str, excluded: set[str], label_cache: dict[str, dict[str, str]], limit: int = 160
) -> list[dict[str, Any]]:
    query = f"""
SELECT ?s ?o ?sl WHERE {{
  ?s wdt:P31 wd:Q3624078 .
  ?s p:{prop} ?stmt .
  ?stmt a wikibase:BestRank ;
        ps:{prop} ?o .
  FILTER NOT EXISTS {{ ?stmt pq:P582 ?end . }}
  ?s wikibase:sitelinks ?sl .
  FILTER(?sl >= 40)
}}
ORDER BY DESC(?sl)
LIMIT 500
"""
    triples = _rows_to_triples(run_sparql(query))
    return materialize_triples(triples, relation, excluded, label_cache)[:limit]


def fetch_country_continent(
    excluded: set[str], label_cache: dict[str, dict[str, str]], limit: int = 160
) -> list[dict[str, Any]]:
    query = """
SELECT ?s ?o ?sl WHERE {
  ?s wdt:P31 wd:Q3624078 .
  ?s wdt:P30 ?o .
  VALUES ?o { wd:Q15 wd:Q18 wd:Q46 wd:Q48 wd:Q49 wd:Q51 wd:Q538 }
  ?s wikibase:sitelinks ?sl .
  FILTER(?sl >= 40)
}
ORDER BY DESC(?sl)
LIMIT 400
"""
    triples = _rows_to_triples(run_sparql(query))
    return materialize_triples(triples, "country_continent", excluded, label_cache)[:limit]


def fetch_city_country(
    excluded: set[str],
    sovereign_qids: set[str],
    label_cache: dict[str, dict[str, str]],
    limit: int = 220,
) -> list[dict[str, Any]]:
    query = """
SELECT ?s ?o ?sl WHERE {
  VALUES ?type { wd:Q1549591 wd:Q5119 }
  ?s wdt:P31 ?type .
  ?s wdt:P17 ?o .
  ?s wikibase:sitelinks ?sl .
  FILTER(?sl >= 65)
}
ORDER BY DESC(?sl)
LIMIT 700
"""
    triples = [
        t for t in _rows_to_triples(run_sparql(query))
        if t[1] in sovereign_qids
    ]
    return materialize_triples(triples, "city_country", excluded, label_cache)[:limit]


def fetch_work_author(
    excluded: set[str], label_cache: dict[str, dict[str, str]], limit: int = 200
) -> list[dict[str, Any]]:
    # Query famous literary works (Q7725634) by Nobel laureates in Literature (Q37922)
    # and high-sitelink classic literary works (Q7725634 with sitelinks >= 55).
    query_classic = """
SELECT ?s ?o ?sl WHERE {
  ?s wdt:P31 wd:Q7725634 .
  ?s wdt:P50 ?o .
  ?s wikibase:sitelinks ?sl .
  FILTER(?sl >= 55)
}
ORDER BY DESC(?sl)
LIMIT 500
"""
    query_nobel = """
SELECT ?s ?o ?sl WHERE {
  ?o wdt:P166 wd:Q37922 .
  ?s wdt:P50 ?o .
  ?s wdt:P31 wd:Q7725634 .
  ?s wikibase:sitelinks ?sl .
  FILTER(?sl >= 25)
}
ORDER BY DESC(?sl)
LIMIT 300
"""
    t1 = _rows_to_triples(run_sparql(query_classic))
    time.sleep(0.5)
    t2 = _rows_to_triples(run_sparql(query_nobel))
    return materialize_triples(t1 + t2, "work_author", excluded, label_cache)[:limit]


def fetch_film_director(
    excluded: set[str], label_cache: dict[str, dict[str, str]], limit: int = 200
) -> list[dict[str, Any]]:
    query = """
SELECT ?s ?o ?sl WHERE {
  VALUES ?award {
    wd:Q102427 wd:Q179808 wd:Q209459 wd:Q103360 wd:Q103916
    wd:Q103618 wd:Q139184 wd:Q1011547 wd:Q154590
  }
  ?s wdt:P1411 ?award .
  ?s wdt:P31 wd:Q11424 .
  ?s wdt:P57 ?o .
  ?s wikibase:sitelinks ?sl .
  FILTER(?sl >= 35)
}
ORDER BY DESC(?sl)
LIMIT 700
"""
    triples = _rows_to_triples(run_sparql(query))
    return materialize_triples(triples, "film_director", excluded, label_cache)[:limit]


def fetch_element_symbol(
    excluded: set[str], label_cache: dict[str, dict[str, str]], limit: int = 115
) -> list[dict[str, Any]]:
    query = """
SELECT ?s ?symbol ?sl WHERE {
  ?s wdt:P31 wd:Q11344 .
  ?s wdt:P246 ?symbol .
  ?s wikibase:sitelinks ?sl .
}
ORDER BY DESC(?sl)
LIMIT 150
"""
    triples = _rows_to_triples(run_sparql(query), literal_key="symbol")
    return materialize_triples(triples, "element_symbol", excluded, label_cache, is_literal_object=True)[:limit]


def fetch_landmark_country(
    excluded: set[str],
    sovereign_qids: set[str],
    label_cache: dict[str, dict[str, str]],
    tokenizer: FallbackRegexTokenizer,
    limit: int = 420,
) -> list[dict[str, Any]]:
    """Fetch famous landmarks, museums, national parks, palaces, monuments,
    bridges, universities, castles, cathedrals, libraries, rivers, mountains,
    lakes, and government agencies -> country.
    """
    es_non_cog_qids = {q.replace("wd:", "") for q in ES_NON_COGNATE_COUNTRY_QIDS}
    country_filter = ", ".join(ES_NON_COGNATE_COUNTRY_QIDS)

    queries_targeted = [
        f"""
SELECT ?s ?o ?sl WHERE {{
  VALUES ?type {{ wd:Q46169 wd:Q16560 wd:Q4989906 wd:Q327333 wd:Q2659904 }}
  ?s wdt:P31 ?type .
  ?s wdt:P17 ?o .
  FILTER(?o IN ({country_filter}))
  ?s wikibase:sitelinks ?sl .
  FILTER(?sl >= 10)
}}
ORDER BY DESC(?sl)
LIMIT 1500
""",
        f"""
SELECT ?s ?o ?sl WHERE {{
  VALUES ?type {{ wd:Q33506 wd:Q3918 wd:Q12280 wd:Q23413 }}
  ?s wdt:P31 ?type .
  ?s wdt:P17 ?o .
  FILTER(?o IN ({country_filter}))
  ?s wikibase:sitelinks ?sl .
  FILTER(?sl >= 12)
}}
ORDER BY DESC(?sl)
LIMIT 1500
""",
        f"""
SELECT ?s ?o ?sl WHERE {{
  VALUES ?type {{ wd:Q2977 wd:Q7075 wd:Q22698 wd:Q570116 wd:Q1248784 wd:Q483110 }}
  ?s wdt:P31 ?type .
  ?s wdt:P17 ?o .
  FILTER(?o IN ({country_filter}))
  ?s wikibase:sitelinks ?sl .
  FILTER(?sl >= 12)
}}
ORDER BY DESC(?sl)
LIMIT 1500
""",
        f"""
SELECT ?s ?o ?sl WHERE {{
  VALUES ?type {{ wd:Q11303 wd:Q24354 wd:Q153562 wd:Q174782 wd:Q43501 wd:Q167346 wd:Q194195 wd:Q1785071 wd:Q41487 }}
  ?s wdt:P31 ?type .
  ?s wdt:P17 ?o .
  FILTER(?o IN ({country_filter}))
  ?s wikibase:sitelinks ?sl .
  FILTER(?sl >= 10)
}}
ORDER BY DESC(?sl)
LIMIT 1500
""",
    ]
    query_global = """
SELECT ?s ?o ?sl WHERE {
  VALUES ?type { wd:Q46169 wd:Q16560 wd:Q4989906 }
  ?s wdt:P31 ?type .
  ?s wdt:P17 ?o .
  ?s wikibase:sitelinks ?sl .
  FILTER(?sl >= 55)
}
ORDER BY DESC(?sl)
LIMIT 400
"""
    targeted_triples: list[tuple[str, str, int]] = []
    for q in queries_targeted:
        targeted_triples.extend(_rows_to_triples(run_sparql(q)))
        time.sleep(0.5)

    tg = [
        t for t in _rows_to_triples(run_sparql(query_global))
        if t[1] in sovereign_qids
    ]

    parsed_targeted = materialize_triples(
        [t for t in targeted_triples if t[1] in es_non_cog_qids],
        "landmark_country",
        excluded,
        label_cache,
    )
    parsed_global = materialize_triples(tg, "landmark_country", excluded, label_cache)

    strict_es = [
        r for r in parsed_targeted
        if classify_fact(r, "es", tokenizer=tokenizer).label == "non_cognate_strict"
    ]
    seen = {r["subject_qid"] for r in strict_es}
    others = [r for r in parsed_global if r["subject_qid"] not in seen]

    selected = strict_es[:340] + others[: max(0, limit - len(strict_es[:340]))]
    return selected[:limit]


def fetch_film_country(
    excluded: set[str],
    label_cache: dict[str, dict[str, str]],
    tokenizer: FallbackRegexTokenizer,
    limit: int = 240,
) -> list[dict[str, Any]]:
    """Fetch famous National Film Registry and award-recognized films -> country
    of origin (disjoint from film_director subjects), prioritizing en <-> es
    strict non-cognates.
    """
    country_filter = ", ".join(ES_NON_COGNATE_COUNTRY_QIDS)
    query_nfr = f"""
SELECT ?s ?o ?sl WHERE {{
  ?s wdt:P166 wd:Q823422 .
  ?s wdt:P31 wd:Q11424 .
  ?s wdt:P495 ?o .
  FILTER(?o IN ({country_filter}))
  ?s wikibase:sitelinks ?sl .
  FILTER(?sl >= 20)
}}
ORDER BY DESC(?sl)
LIMIT 900
"""
    query_awards = f"""
SELECT ?s ?o ?sl WHERE {{
  VALUES ?award {{
    wd:Q102427 wd:Q179808 wd:Q209459 wd:Q103360 wd:Q103916
    wd:Q103618 wd:Q103940 wd:Q106291 wd:Q41417 wd:Q107258
    wd:Q488645 wd:Q1011547 wd:Q139184 wd:Q154590 wd:Q131520
    wd:Q281939 wd:Q393686 wd:Q488651 wd:Q1011564
  }}
  ?s wdt:P166 ?award .
  ?s wdt:P31 wd:Q11424 .
  ?s wdt:P495 ?o .
  FILTER(?o IN ({country_filter}))
  ?s wikibase:sitelinks ?sl .
  FILTER(?sl >= 15)
}}
ORDER BY DESC(?sl)
LIMIT 1200
"""
    t1 = _rows_to_triples(run_sparql(query_nfr))
    time.sleep(0.5)
    t2 = _rows_to_triples(run_sparql(query_awards))
    parsed = materialize_triples(t1 + t2, "film_country", excluded, label_cache)

    strict_es = [
        r for r in parsed
        if classify_fact(r, "es", tokenizer=tokenizer).label == "non_cognate_strict"
    ]
    seen = {r["subject_qid"] for r in strict_es}
    others = [r for r in parsed if r["subject_qid"] not in seen]
    selected = strict_es[:200] + others[: max(0, limit - len(strict_es[:200]))]
    return selected[:limit]


def load_excluded_few_shot_qids(prompts_path: Path) -> set[str]:
    cfg = yaml.safe_load(prompts_path.read_text(encoding="utf-8"))
    excluded: set[str] = set()
    for rel_cfg in cfg["relations"].values():
        for ex in rel_cfg.get("few_shot_examples", []):
            qid = ex.get("subject_qid")
            if qid:
                excluded.add(str(qid))
    return excluded


def build_zero_leakage_splits(
    facts: list[dict[str, Any]],
    tokenizer: FallbackRegexTokenizer,
    seed: int = 42,
    train_ratio: float = 0.60,
    val_ratio: float = 0.15,
) -> dict[str, Any]:
    """Split facts 60/15/25 grouped strictly by unique subject_qid, stratified by
    (primary_relation, has_es_non_cognate_strict).
    """
    by_subject: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for fact in facts:
        by_subject[fact["subject_qid"]].append(fact)

    strata: dict[tuple[str, bool], list[str]] = defaultdict(list)
    for s_qid, s_facts in sorted(by_subject.items()):
        primary_rel = sorted(f["relation"] for f in s_facts)[0]
        has_strict_es = any(
            classify_fact(f, "es", tokenizer=tokenizer).label == "non_cognate_strict"
            for f in s_facts
        )
        strata[(primary_rel, has_strict_es)].append(s_qid)

    rng = random.Random(seed)
    subject_split: dict[str, str] = {}
    for stratum_key in sorted(strata.keys()):
        qids = list(strata[stratum_key])
        rng.shuffle(qids)
        n = len(qids)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        if n >= 4 and (n - n_train - n_val) == 0:
            n_train -= 1
        for i, qid in enumerate(qids):
            if i < n_train:
                subject_split[qid] = "train"
            elif i < n_train + n_val:
                subject_split[qid] = "val"
            else:
                subject_split[qid] = "test"

    fact_ids_by_split: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    subj_qids_by_split: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    facts_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for qid, sp in sorted(subject_split.items()):
        subj_qids_by_split[sp].append(qid)

    for fact in facts:
        sp = subject_split[fact["subject_qid"]]
        fact["split"] = sp
        fact_ids_by_split[sp].append(fact["id"])
        facts_by_split[sp].append(fact)

    split_summary: dict[str, Any] = {}
    for sp in ("train", "val", "test"):
        sp_facts = facts_by_split[sp]
        split_summary[sp] = {
            "num_facts": len(sp_facts),
            "num_unique_subjects": len(subj_qids_by_split[sp]),
            "per_relation": dict(sorted(Counter(f["relation"] for f in sp_facts).items())),
            "cognates": summarize_cognates(sp_facts, tokenizer=tokenizer),
        }

    return {
        "seed": seed,
        "ratios": {"train": train_ratio, "val": val_ratio, "test": round(1.0 - train_ratio - val_ratio, 4)},
        "grouping": "strict_unique_subject_qid",
        "fact_ids": fact_ids_by_split,
        "subject_qids": subj_qids_by_split,
        "summary": split_summary,
    }


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    excluded = load_excluded_few_shot_qids(PROMPTS_PATH)
    print(f"Loaded {len(excluded)} excluded few-shot subject QIDs from {PROMPTS_PATH.name}", flush=True)

    tokenizer = FallbackRegexTokenizer()
    label_cache: dict[str, dict[str, str]] = {}
    all_records: list[dict[str, Any]] = []

    sovereign_qids: set[str] = {"Q142", "Q17", "Q155"}

    country_plan = [
        ("country_capital", lambda: fetch_country_property("P36", "country_capital", excluded, label_cache, limit=160)),
        ("country_currency", lambda: fetch_country_property("P38", "country_currency", excluded, label_cache, limit=150)),
        ("country_official_language", lambda: fetch_country_property("P37", "country_official_language", excluded, label_cache, limit=150)),
        ("country_continent", lambda: fetch_country_continent(excluded, label_cache, limit=160)),
    ]

    for rel_name, fn in country_plan:
        print(f"Querying Wikidata for {rel_name}...", flush=True)
        recs = fn()
        sovereign_qids.update(r["subject_qid"] for r in recs)
        es_strict = sum(
            1 for r in recs
            if classify_fact(r, "es", tokenizer=tokenizer).label == "non_cognate_strict"
        )
        print(f"  -> {len(recs)} verified 4-lang facts ({es_strict} en<->es non_cognate_strict)", flush=True)
        all_records.extend(recs)
        time.sleep(0.5)

    fetch_plan = [
        ("city_country", lambda: fetch_city_country(excluded, sovereign_qids, label_cache, limit=220)),
        ("work_author", lambda: fetch_work_author(excluded, label_cache, limit=200)),
        ("film_director", lambda: fetch_film_director(excluded, label_cache, limit=200)),
        ("element_symbol", lambda: fetch_element_symbol(excluded, label_cache, limit=115)),
        ("landmark_country", lambda: fetch_landmark_country(excluded, sovereign_qids, label_cache, tokenizer, limit=380)),
    ]

    film_director_qids: set[str] = set()
    for rel_name, fn in fetch_plan:
        print(f"Querying Wikidata for {rel_name}...", flush=True)
        recs = fn()
        if rel_name == "film_director":
            film_director_qids = {r["subject_qid"] for r in recs}
        es_strict = sum(
            1 for r in recs
            if classify_fact(r, "es", tokenizer=tokenizer).label == "non_cognate_strict"
        )
        print(f"  -> {len(recs)} verified 4-lang facts ({es_strict} en<->es non_cognate_strict)", flush=True)
        all_records.extend(recs)
        time.sleep(0.5)

    print("Querying Wikidata for film_country (disjoint from film_director subjects)...", flush=True)
    film_country_recs = fetch_film_country(excluded | film_director_qids, label_cache, tokenizer, limit=240)
    es_strict_fc = sum(
        1 for r in film_country_recs
        if classify_fact(r, "es", tokenizer=tokenizer).label == "non_cognate_strict"
    )
    print(f"  -> {len(film_country_recs)} verified 4-lang facts ({es_strict_fc} en<->es non_cognate_strict)", flush=True)
    all_records.extend(film_country_recs)

    for rec in all_records:
        rec["id"] = f"{rec['relation']}__{rec['subject_qid']}"
        rec["cognate_audit_fallback"] = {
            lang: classify_fact(rec, lang, tokenizer=tokenizer).to_dict()
            for lang in ("es", "ru", "zh")
        }

    ids = [r["id"] for r in all_records]
    assert len(ids) == len(set(ids)), "Duplicate fact IDs detected!"

    splits = build_zero_leakage_splits(all_records, tokenizer=tokenizer, seed=42)

    with FACTS_OUT.open("w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    SPLITS_OUT.write_text(json.dumps(splits, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    overall_cog = summarize_cognates(all_records, tokenizer=tokenizer)
    print("\n=== DATASET BUILD COMPLETE ===", flush=True)
    print(f"Total verified 4-lang facts: {len(all_records)}")
    print(f"Unique subject QIDs:         {len({r['subject_qid'] for r in all_records})}")
    print("Per-relation counts:")
    for rel, cnt in sorted(Counter(r["relation"] for r in all_records).items()):
        print(f"  {rel:28s} {cnt}")
    print("Cognate breakdown (FallbackRegexTokenizer, vs en):")
    for lang, stats in overall_cog.items():
        print(f"  en <-> {lang}: non_cognate_strict={stats['non_cognate_strict']}, cognate_or_overlap={stats['cognate_or_overlap']}, all={stats['all']}")
    print("Split summary:")
    for sp in ("train", "val", "test"):
        s = splits["summary"][sp]
        print(
            f"  {sp:5s}: facts={s['num_facts']:4d}, unique_subjects={s['num_unique_subjects']:4d}, "
            f"es_non_cognate_strict={s['cognates']['es']['non_cognate_strict']}"
        )


if __name__ == "__main__":
    main()
