# One Key, Many Scripts: Cross-Lingual Invariance and Dark-Memory Rescue in Plato's Key

Code, multilingual datasets, and experimental results for **One Key, Many Scripts: Cross-Lingual Invariance and Dark-Memory Rescue in Plato's Key**.

## Repository Layout

- `src/` — Procrustes rotation fitting, hidden-state extraction, causal key intervention, cognate filtering, and dark-memory evaluation.
- `scripts/` — Dataset builder (`build_dataset.py`), experiment runner (`cloudrun_entrypoint.py`), verification (`verify_cross_lingual.py`), table population (`populate_paper_tables.py`), and figure generation (`make_figures.py`).
- `configs/` — Model pair and experiment configurations.
- `data/` — Multilingual factual datasets (`en`, `es`, `ru`, `zh`) and cognate annotations.
- `results/` — Complete experiment metrics (`metrics.json`), verification outputs, and figures.
- `tests/` — Unit tests.

## Quick Start

```bash
pip install -r requirements.txt
pytest tests/
python3 scripts/verify_cross_lingual.py
```

## License

- Code: MIT License (`LICENSE`)
- Data and results: CC BY 4.0 (`DATA_LICENSE`)
