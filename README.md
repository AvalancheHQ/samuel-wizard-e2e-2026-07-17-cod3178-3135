# samuel-python-cosine-sim

[![CodSpeed](https://img.shields.io/endpoint?url=https://codspeed.io/badge.json)](https://app.codspeed.io/AvalancheHQ/samuel-wizard-e2e-2026-07-17-cod3178-3135?utm_source=badge)

A pure-Python cosine similarity search.

```bash
uv sync
uv run pytest
```

Run the performance benchmarks locally with CodSpeed:

```bash
codspeed run --mode simulation -- uv run pytest bench/test_benchmarks.py --codspeed
```

## Layout

- `src/samuel_python_cosine_sim/search.py` — `dot`, `norm`, `cosine_similarity`, `top_k_similar`
- `tests/test_search.py` — correctness tests, with numpy as an oracle
