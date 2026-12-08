#!/usr/bin/env python3
"""Google Cloud Run Jobs entrypoint for Cross-Lingual Plato's Key.

Reads environment variables:
  - STAGE: 'extract' | 'exp0_only' | 'eval' (default: 'extract')
  - CLOUD_RUN_TASK_INDEX: 0-indexed task ID (default: 0)
  - CLOUD_RUN_TASK_COUNT: total parallel tasks (default: 1)
  - MODEL_TIER: 'core' | 'smoke' | 'stretch' (default: 'core')
  - GCS_ROOT: mounted GCS bucket root or local directory (default: '/mnt/gcs' if present else '.')

Handles SIGTERM cleanly by finishing the active atomic checkpoint and exiting with code 143.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dark_memories import run_dark_memories_for_pair
from src.extract import atomic_write_json, load_yaml, run_extraction_for_model
from src.intervene import run_pair_experiments

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("platos_key.entrypoint")


class GracefulShutdown:
    """Tracks SIGTERM / SIGINT signals so Cloud Run preemptions exit cleanly with 143."""

    def __init__(self) -> None:
        self.requested = False
        signal.signal(signal.SIGTERM, self._handle)
        signal.signal(signal.SIGINT, self._handle)

    def _handle(self, signum: int, _frame: Any) -> None:
        logger.warning("Received signal %d; requesting graceful shutdown (exit 143).", signum)
        self.requested = True

    def __call__(self) -> bool:
        return self.requested


def aggregate_metrics(results_dir: Path, tier: str) -> Dict[str, Any]:
    """Merge all available per-pair JSON checkpoints into results_dir/metrics.json."""
    pairs_payload: Dict[str, Any] = {}
    if results_dir.exists():
        for pair_dir in sorted(p for p in results_dir.iterdir() if p.is_dir()):
            exp0_file = pair_dir / "exp0_en_repro.json"
            if not exp0_file.exists():
                continue
            pair_entry: Dict[str, Any] = {}
            with open(exp0_file, "r", encoding="utf-8") as f:
                pair_entry["exp0"] = json.load(f)

            exp1: Dict[str, Any] = {}
            exp2: Dict[str, Any] = {}
            exp3: Dict[str, Any] = {}
            for lang in ("es", "ru", "zh"):
                f12 = pair_dir / f"exp1_exp2_{lang}.json"
                if f12.exists():
                    with open(f12, "r", encoding="utf-8") as f:
                        d12 = json.load(f)
                    exp1[lang] = d12.get("exp1", {})
                    exp2[lang] = d12.get("exp2", {})
                f3 = pair_dir / f"exp3_dark_memories_{lang}.json"
                if f3.exists():
                    with open(f3, "r", encoding="utf-8") as f:
                        exp3[lang] = json.load(f)

            if exp1:
                pair_entry["exp1"] = exp1
            if exp2:
                pair_entry["exp2"] = exp2
            if exp3:
                pair_entry["exp3"] = exp3
            pairs_payload[pair_dir.name] = pair_entry

    merged = {"tier": tier, "pairs": pairs_payload}
    atomic_write_json(results_dir / "metrics.json", merged)
    return merged


def main() -> int:
    shutdown = GracefulShutdown()

    stage = os.environ.get("STAGE", "extract").strip().lower()
    task_index = int(os.environ.get("CLOUD_RUN_TASK_INDEX", "0"))
    task_count = max(1, int(os.environ.get("CLOUD_RUN_TASK_COUNT", "1")))
    model_tier = os.environ.get("MODEL_TIER", "core").strip().lower()

    default_gcs = "/mnt/gcs" if Path("/mnt/gcs").exists() else str(REPO_ROOT)
    gcs_root = Path(os.environ.get("GCS_ROOT", default_gcs))
    config_dir = Path(os.environ.get("CONFIG_DIR", str(REPO_ROOT / "configs")))

    data_dir = gcs_root / "data"
    if not (data_dir / "facts_4lang.jsonl").exists():
        data_dir = REPO_ROOT / "data"

    activations_dir = gcs_root / "activations"
    results_dir = gcs_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    models_cfg = load_yaml(config_dir / "models.yaml")
    if model_tier not in models_cfg.get("tiers", {}):
        logger.error("Unknown MODEL_TIER=%r. Available: %s", model_tier, list(models_cfg["tiers"]))
        return 2

    tier_cfg = models_cfg["tiers"][model_tier]
    sweep_cfg = tier_cfg.get("layer_sweep") or models_cfg.get("layer_sweep", {})
    languages: List[str] = list(models_cfg.get("languages", ["en", "es", "ru", "zh"]))

    facts_path = data_dir / "facts_4lang.jsonl"
    splits_path = data_dir / "splits.json"
    prompts_path = config_dir / "prompts.yaml"

    logger.info(
        "Starting stage=%s tier=%s task=%d/%d gcs_root=%s",
        stage, model_tier, task_index, task_count, gcs_root,
    )

    try:
        if stage == "extract":
            models = tier_cfg["models"]
            assigned = models[task_index::task_count]
            if not assigned:
                logger.info("No models assigned to task %d/%d; exiting 0.", task_index, task_count)
                return 0
            for mcfg in assigned:
                logger.info("Extracting activations for %s (%s)", mcfg["key"], mcfg["hf_id"])
                run_extraction_for_model(
                    model_cfg=mcfg,
                    facts_path=facts_path,
                    prompts_path=prompts_path,
                    output_dir=activations_dir,
                    languages=languages,
                    depth_min_frac=float(sweep_cfg.get("depth_min_frac", 0.15)),
                    depth_max_frac=float(sweep_cfg.get("depth_max_frac", 0.50)),
                    stride=int(sweep_cfg.get("stride", 2)),
                    stop_check=shutdown,
                )

        elif stage in ("exp0_only", "eval"):
            # Build model lookup across all tiers (supports stretch -> core pairs)
            model_by_key: Dict[str, Dict[str, Any]] = {}
            for _tname, tdata in models_cfg["tiers"].items():
                for m in tdata["models"]:
                    model_by_key[m["key"]] = m

            pairs = tier_cfg["directed_pairs"]
            assigned_pairs = pairs[task_index::task_count]
            if not assigned_pairs:
                logger.info("No pairs assigned to task %d/%d; exiting 0.", task_index, task_count)
                return 0

            exp0_only = stage == "exp0_only"
            for donor_key, recip_key in assigned_pairs:
                logger.info("Running %s for pair %s -> %s", stage, donor_key, recip_key)
                run_pair_experiments(
                    donor_cfg=model_by_key[donor_key],
                    recipient_cfg=model_by_key[recip_key],
                    facts_path=facts_path,
                    splits_path=splits_path,
                    prompts_path=prompts_path,
                    activations_dir=activations_dir,
                    results_dir=results_dir,
                    languages=languages,
                    exp0_only=exp0_only,
                    stop_check=shutdown,
                )
                if not exp0_only:
                    run_dark_memories_for_pair(
                        donor_cfg=model_by_key[donor_key],
                        recipient_cfg=model_by_key[recip_key],
                        facts_path=facts_path,
                        splits_path=splits_path,
                        prompts_path=prompts_path,
                        activations_dir=activations_dir,
                        results_dir=results_dir,
                        target_languages=[l for l in languages if l != "en"],
                        stop_check=shutdown,
                    )

            aggregate_metrics(results_dir, model_tier)

        else:
            logger.error("Unknown STAGE=%r (expected 'extract', 'exp0_only', or 'eval').", stage)
            return 2

    except KeyboardInterrupt:
        logger.warning("Interrupted gracefully; exiting with code 143.")
        return 143

    if shutdown.requested:
        logger.warning("SIGTERM received during run; exiting with code 143.")
        return 143

    logger.info("Completed stage=%s task=%d/%d cleanly.", stage, task_index, task_count)
    return 0


if __name__ == "__main__":
    sys.exit(main())
