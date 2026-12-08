"""BF16 hidden-state extractor and direct factual recall evaluator.

Extracts residual-stream hidden states at the exact LAST TOKEN OF THE SUBJECT
using PyTorch `register_forward_hook`, evaluates greedy factual recall accuracy
against gold aliases, and writes atomic per-language checkpoints (.pt float16
+ baseline predictions .json) to `<GCS_ROOT>/activations/<model_key>/`.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import yaml


def load_yaml(path: UnionPath) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


UnionPath = str | Path


def compute_layer_sweep(
    num_layers: int,
    depth_min_frac: float = 0.15,
    depth_max_frac: float = 0.50,
    stride: int = 2,
) -> List[int]:
    """Return 0-indexed transformer layer indices covering [15%, 50%] depth with stride."""
    start = max(0, int(round(num_layers * depth_min_frac)))
    end = min(num_layers - 1, int(round(num_layers * depth_max_frac)))
    layers = list(range(start, end + 1, max(1, stride)))
    if not layers:
        layers = [max(0, num_layers // 4)]
    return layers


def get_transformer_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    """Locate the text decoder layer ModuleList across Qwen2/3/3.5/3.6, Gemma2/4, Llama, Mistral, GPT, or mock models."""
    candidate_paths = (
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("model", "layers"),
        ("transformer", "h"),
        ("layers",),
    )
    for path in candidate_paths:
        cur: Any = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, torch.nn.ModuleList):
            return cur
    raise AttributeError(
        f"Cannot locate decoder layers on model of type {type(model).__name__}"
    )


def atomic_write_json(path: UnionPath, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_torch(path: UnionPath, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def normalize_answer_text(text: str) -> str:
    """Normalize prediction or gold answer for cross-lingual exact/prefix matching."""
    text = unicodedata.normalize("NFKC", text or "").strip()
    # Keep only the first line/clause before sentence terminators
    text = re.split(r"[\n\r.。!?！？;；,，]", text, maxsplit=1)[0].strip()
    # Strip surrounding quotes/brackets
    text = text.strip(" \"'«»“”‘’()[]「」『』")
    text = text.casefold()
    # Collapse internal whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def match_prediction(prediction: str, gold_answers: Sequence[str]) -> Tuple[bool, str]:
    """Check greedy generation against gold answer + aliases via normalized exact/prefix match."""
    norm_pred = normalize_answer_text(prediction)
    if not norm_pred:
        return False, norm_pred

    # Strip common leading articles in EN/ES for cleaner factual matching
    pred_no_art = re.sub(r"^(the|a|an|el|la|los|las|un|una)\s+", "", norm_pred)

    for gold in gold_answers:
        norm_gold = normalize_answer_text(gold)
        if not norm_gold:
            continue
        gold_no_art = re.sub(r"^(the|a|an|el|la|los|las|un|una)\s+", "", norm_gold)
        for p in (norm_pred, pred_no_art):
            for g in (norm_gold, gold_no_art):
                if not g:
                    continue
                if p == g:
                    return True, norm_pred
                # Prefix match with word/CJK boundary
                if p.startswith(g):
                    rest = p[len(g) :]
                    if not rest or rest[0] in (" ", "-", ":", "(", "/") or ord(g[-1]) > 0x2E80:
                        return True, norm_pred
    return False, norm_pred


def extract_fact_fields(fact: Dict[str, Any], lang: str) -> Dict[str, Any]:
    """Normalize a fact record from facts_4lang.jsonl into a uniform dict for `lang`.

    Supports both:
      - Field-first layout: fact["subject"][lang], fact["answer"][lang], fact["aliases"][lang]
      - Lang-first layout:  fact[lang]["subject"], fact[lang]["answer"], fact[lang]["aliases"]
    """
    fact_id = str(fact.get("fact_id") or fact.get("id") or "")
    relation = str(fact.get("relation") or fact.get("rel") or "")

    # Field-first dicts (e.g. {"subject": {"en": "...", "es": "..."}, "answer": {...}})
    subj_field = fact.get("subject")
    ans_field = fact.get("answer")
    alias_field = fact.get("aliases")

    # Lang-first nested block (e.g. {"en": {"subject": "...", "answer": "..."}})
    lang_block: Dict[str, Any] = {}
    if isinstance(fact.get(lang), dict):
        lang_block = fact[lang]
    elif isinstance(fact.get("languages"), dict) and isinstance(fact["languages"].get(lang), dict):
        lang_block = fact["languages"][lang]

    if isinstance(subj_field, dict) and lang in subj_field:
        subject = str(subj_field[lang])
    else:
        subject = str(
            lang_block.get("subject")
            or fact.get(f"subject_{lang}")
            or (subj_field if isinstance(subj_field, str) else "")
            or ""
        )

    if isinstance(ans_field, dict) and lang in ans_field:
        answer = str(ans_field[lang])
    else:
        answer = str(
            lang_block.get("answer")
            or lang_block.get("object")
            or fact.get(f"answer_{lang}")
            or (ans_field if isinstance(ans_field, str) else "")
            or ""
        )

    if isinstance(alias_field, dict) and lang in alias_field:
        aliases_raw = alias_field[lang]
    else:
        aliases_raw = (
            lang_block.get("aliases")
            or lang_block.get("answers")
            or fact.get(f"aliases_{lang}")
            or []
        )

    aliases: List[str] = []
    if answer:
        aliases.append(answer)
    if isinstance(aliases_raw, list):
        for a in aliases_raw:
            s = str(a).strip()
            if s and s not in aliases:
                aliases.append(s)

    en_subj_fallback = (
        subj_field.get("en", subject)
        if isinstance(subj_field, dict)
        else fact.get("en", {}).get("subject", subject)
        if isinstance(fact.get("en"), dict)
        else subject
    )
    subject_id = str(
        fact.get("subject_qid")
        or fact.get("subject_id")
        or fact.get("entity_id")
        or en_subj_fallback
    )
    return {
        "fact_id": fact_id,
        "relation": relation,
        "subject_id": subject_id,
        "subject": subject,
        "answer": answer,
        "aliases": aliases,
    }


def render_prompt(
    prompts_cfg: Dict[str, Any],
    relation: str,
    lang: str,
    subject: str,
    *,
    paraphrase: bool = False,
) -> str:
    """Render a factual prompt for `(relation, lang, subject)` from prompts.yaml."""
    rel_map = (
        prompts_cfg.get("relations")
        or prompts_cfg.get("templates")
        or prompts_cfg
    )
    rel_entry = rel_map.get(relation, {})
    tmpl = None

    if isinstance(rel_entry, dict):
        # Schema 1: relations[relation]["templates"][lang] & ["paraphrase_templates"][lang]
        if paraphrase and isinstance(rel_entry.get("paraphrase_templates"), dict):
            tmpl = rel_entry["paraphrase_templates"].get(lang)
        if tmpl is None and isinstance(rel_entry.get("templates"), dict):
            tmpl = rel_entry["templates"].get(lang)

        # Schema 2: relations[relation][lang] -> str or dict
        if tmpl is None and lang in rel_entry:
            entry = rel_entry[lang]
            if isinstance(entry, dict):
                if paraphrase:
                    tmpl = (
                        entry.get("paraphrase")
                        or entry.get("paraphrases", [None])[0]
                        or entry.get("template")
                        or entry.get("prompt")
                    )
                else:
                    tmpl = entry.get("template") or entry.get("prompt") or entry.get("default")
            elif isinstance(entry, str):
                tmpl = entry

    if not tmpl:
        if lang == "es":
            tmpl = f"La respuesta de {relation} para {{subject}} es"
        elif lang == "ru":
            tmpl = f"Ответ ({relation}) для {{subject}} —"
        elif lang == "zh":
            tmpl = f"{{subject}}的{relation}是"
        else:
            tmpl = f"The {relation.replace('_', ' ')} of {{subject}} is"
    return str(tmpl).format(subject=subject)


def find_subject_last_token_index(
    tokenizer: Any,
    prompt: str,
    subject: str,
) -> Tuple[List[int], int]:
    """Tokenize `prompt` and return `(input_ids, last_subject_token_index)`.

    Uses character offset mapping when available (fast HF tokenizers), with a
    deterministic prefix-token-length fallback for slow or custom tokenizers.
    """
    subj_start = prompt.find(subject)
    if subj_start < 0:
        raise ValueError(f"Subject {subject!r} not found in prompt {prompt!r}")
    subj_end = subj_start + len(subject)

    # Attempt fast tokenizer offset mapping first
    try:
        enc = tokenizer(
            prompt,
            add_special_tokens=True,
            return_offsets_mapping=True,
        )
        input_ids = list(enc["input_ids"])
        offsets = enc.get("offset_mapping")
        if offsets is not None and len(offsets) == len(input_ids):
            last_idx = -1
            for idx, (tok_start, tok_end) in enumerate(offsets):
                # Skip special tokens with (0, 0) span
                if tok_start == tok_end:
                    continue
                if tok_start < subj_end and tok_end > subj_start:
                    last_idx = idx
            if last_idx >= 0:
                return input_ids, last_idx
    except (TypeError, NotImplementedError, ValueError):
        pass

    # Prefix-length alignment fallback
    enc_full = tokenizer(prompt, add_special_tokens=True)
    input_ids = list(enc_full["input_ids"])
    prefix_prompt = prompt[:subj_end]
    enc_prefix = tokenizer(prefix_prompt, add_special_tokens=True)
    prefix_ids = list(enc_prefix["input_ids"])
    last_idx = max(0, min(len(prefix_ids) - 1, len(input_ids) - 1))
    return input_ids, last_idx


def load_facts_jsonl(path: UnionPath) -> List[Dict[str, Any]]:
    facts: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                facts.append(json.loads(line))
    return facts


def load_hf_model_and_tokenizer(
    hf_id: str,
    *,
    device: Optional[str] = None,
    dtype: torch.dtype = torch.bfloat16,
    hf_token: Optional[str] = None,
) -> Tuple[Any, Any]:
    """Load a frozen causal or multimodal-text LM and tokenizer in BF16 (or float32 on CPU)."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    token = hf_token or os.environ.get("HF_TOKEN")
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    load_dtype = dtype if device != "cpu" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(hf_id, token=token, trust_remote_code=False)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    cfg = AutoConfig.from_pretrained(hf_id, token=token, trust_remote_code=False)
    archs = [str(a) for a in (getattr(cfg, "architectures", None) or [])]
    is_multimodal_cg = any(a.endswith("ForConditionalGeneration") for a in archs)

    load_kwargs: Dict[str, Any] = {
        "torch_dtype": load_dtype,
        "device_map": "auto" if device == "cuda" else None,
        "token": token,
        "trust_remote_code": False,
    }

    if is_multimodal_cg:
        try:
            from transformers import AutoModelForImageTextToText

            model = AutoModelForImageTextToText.from_pretrained(hf_id, **load_kwargs)
        except Exception:
            model = AutoModelForCausalLM.from_pretrained(hf_id, **load_kwargs)
    else:
        try:
            model = AutoModelForCausalLM.from_pretrained(hf_id, **load_kwargs)
        except ValueError:
            from transformers import AutoModelForImageTextToText

            model = AutoModelForImageTextToText.from_pretrained(hf_id, **load_kwargs)

    if device != "cuda":
        model = model.to(device)
    model.eval()
    return model, tokenizer


@torch.no_grad()
def extract_language_activations(
    model: torch.nn.Module,
    tokenizer: Any,
    facts: Sequence[Dict[str, Any]],
    prompts_cfg: Dict[str, Any],
    lang: str,
    layers: Sequence[int],
    *,
    max_new_tokens: int = 12,
    device: Optional[torch.device] = None,
    stop_check: Optional[Callable[[], bool]] = None,
) -> Tuple[Dict[int, torch.Tensor], List[Dict[str, Any]], List[int]]:
    """Run forward pass + greedy decode for one language, capturing subject-last-token states.

    Returns:
        (layer_activations_fp16, predictions_records, subject_token_indices)
        where layer_activations_fp16[layer_idx] has shape (N, hidden_size) in float16 on CPU.
    """
    if device is None:
        device = next(model.parameters()).device

    decoder_layers = get_transformer_layers(model)
    captured: Dict[int, torch.Tensor] = {}
    hook_state: Dict[str, Any] = {"idx": 0, "active": False}

    def _make_hook(layer_idx: int):
        def _hook(_module: torch.nn.Module, _inputs: Any, output: Any) -> None:
            if not hook_state["active"]:
                return
            hidden = output[0] if isinstance(output, tuple) else output
            pos = hook_state["idx"]
            vec = hidden[0, pos, :].detach().to(dtype=torch.float16, device="cpu")
            captured[layer_idx] = vec

        return _hook

    handles = [decoder_layers[l].register_forward_hook(_make_hook(l)) for l in layers]
    buffers: Dict[int, List[torch.Tensor]] = {l: [] for l in layers}
    predictions: List[Dict[str, Any]] = []
    subj_indices: List[int] = []

    try:
        for fact in facts:
            if stop_check is not None and stop_check():
                raise KeyboardInterrupt("Graceful shutdown requested during extraction.")

            info = extract_fact_fields(fact, lang)
            prompt = render_prompt(prompts_cfg, info["relation"], lang, info["subject"])
            input_ids, subj_idx = find_subject_last_token_index(tokenizer, prompt, info["subject"])
            hook_state["idx"] = subj_idx
            captured.clear()

            input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
            hook_state["active"] = True
            _ = model(input_ids=input_tensor, use_cache=False)
            hook_state["active"] = False

            for l in layers:
                buffers[l].append(captured[l])
            subj_indices.append(subj_idx)

            # Greedy factual recall generation (hooks disabled via hook_state["active"]=False)
            gen_ids = model.generate(
                input_ids=input_tensor,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
            new_tokens = gen_ids[0, len(input_ids) :]
            pred_text = tokenizer.decode(new_tokens, skip_special_tokens=True)
            is_correct, norm_pred = match_prediction(pred_text, info["aliases"])

            predictions.append(
                {
                    "fact_id": info["fact_id"],
                    "relation": info["relation"],
                    "subject_id": info["subject_id"],
                    "lang": lang,
                    "prompt": prompt,
                    "subject": info["subject"],
                    "gold_answer": info["answer"],
                    "gold_aliases": info["aliases"],
                    "raw_prediction": pred_text,
                    "normalized_prediction": norm_pred,
                    "correct": bool(is_correct),
                    "subject_last_token_idx": int(subj_idx),
                }
            )
    finally:
        for h in handles:
            h.remove()

    stacked = {l: torch.stack(buffers[l], dim=0) for l in layers}
    return stacked, predictions, subj_indices


def run_extraction_for_model(
    model_cfg: Dict[str, Any],
    facts_path: UnionPath,
    prompts_path: UnionPath,
    output_dir: UnionPath,
    *,
    languages: Sequence[str] = ("en", "es", "ru", "zh"),
    depth_min_frac: float = 0.15,
    depth_max_frac: float = 0.50,
    stride: int = 2,
    max_new_tokens: int = 12,
    stop_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Extract activations and baseline predictions for all languages with atomic resume."""
    model_key = model_cfg["key"]
    hf_id = model_cfg["hf_id"]
    out_dir = Path(output_dir) / model_key
    out_dir.mkdir(parents=True, exist_ok=True)

    facts = load_facts_jsonl(facts_path)
    prompts_cfg = load_yaml(prompts_path)

    # Check which languages are already checkpointed
    pending_langs = [
        lang
        for lang in languages
        if not (
            (out_dir / f"activations_{lang}.pt").exists()
            and (out_dir / f"predictions_{lang}.json").exists()
        )
    ]

    summary: Dict[str, Any] = {
        "model_key": model_key,
        "hf_id": hf_id,
        "languages": {},
    }

    if pending_langs:
        model, tokenizer = load_hf_model_and_tokenizer(hf_id)
        num_layers = len(get_transformer_layers(model))
        layers = compute_layer_sweep(num_layers, depth_min_frac, depth_max_frac, stride)

        for lang in pending_langs:
            if stop_check is not None and stop_check():
                raise KeyboardInterrupt("Graceful shutdown requested before language.")

            stacked, preds, subj_indices = extract_language_activations(
                model=model,
                tokenizer=tokenizer,
                facts=facts,
                prompts_cfg=prompts_cfg,
                lang=lang,
                layers=layers,
                max_new_tokens=max_new_tokens,
                stop_check=stop_check,
            )
            fact_ids = [p["fact_id"] for p in preds]

            atomic_write_torch(
                out_dir / f"activations_{lang}.pt",
                {
                    "model_key": model_key,
                    "hf_id": hf_id,
                    "lang": lang,
                    "layers": layers,
                    "fact_ids": fact_ids,
                    "subject_token_indices": subj_indices,
                    "activations": stacked,
                },
            )
            atomic_write_json(
                out_dir / f"predictions_{lang}.json",
                {
                    "model_key": model_key,
                    "hf_id": hf_id,
                    "lang": lang,
                    "layers": layers,
                    "n_facts": len(preds),
                    "accuracy": sum(1 for p in preds if p["correct"]) / max(len(preds), 1),
                    "predictions": preds,
                },
            )

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    for lang in languages:
        pred_file = out_dir / f"predictions_{lang}.json"
        if pred_file.exists():
            with open(pred_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            summary["languages"][lang] = {
                "n_facts": data["n_facts"],
                "accuracy": data["accuracy"],
            }

    atomic_write_json(out_dir / "extraction_summary.json", summary)
    return summary
