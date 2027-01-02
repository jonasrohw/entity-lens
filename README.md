[![Python Versions](https://img.shields.io/badge/Python-3.12-blue.svg?style=flat&logo=python&logoColor=white)](https://www.python.org/)

Predicting Linear Relational Decodability Without the Relation
------

This repository contains the code, prompts, datasets and saved measurements of the paper.

## Quick start

The project uses [uv](https://github.com/astral-sh/uv) 0.9.27 and Python 3.12.12 on Linux.

```bash
./reproduce.sh analysis   # rebuild every number, table and figure from the saved measurements (CPU)
./reproduce.sh all        # download data and models and run every missing measurement (GPU)
./reproduce.sh check      # static analysis and tests
```

Saved measurements are reused. To repeat them, use a [new artifacts directory](docs/reproduction.md#docker).

The same commands run in Docker:

```bash
docker build --tag entity-lens .
docker run --rm entity-lens analysis
```

- [Reproduction](docs/reproduction.md): which code produces which result, comparison with the paper, and limits
- [Compute](docs/compute.md): GPU configurations, run times and API cost
- [Gemini prompts](configs/swap.toml) and [calls](artifacts/datasets/swap/gemini_calls.json.gz) of the swap dataset
- [Third-party notices](THIRD_PARTY_NOTICES.md)

## Disclaimer

> This repository contains experimental software and is published for the sole purpose of giving additional background details on the respective publication.
