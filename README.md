[![Arxiv](https://img.shields.io/badge/Arxiv-2610.27241-red?style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2610.27241)
[![Python Versions](https://img.shields.io/badge/Python-3.12-blue.svg?style=flat&logo=python&logoColor=white)](https://www.python.org/)

Predicting Linear Relational Decodability Without the Relation
------

> **Abstract:** Linear relational embeddings (LREs) approximate a language model's subject-to-object mapping with an affine function. Their faithfulness varies enormously across relations, from near zero for `person_father` to the ceiling for `country_capital_city`. We investigate the factors that contribute to this variation and demonstrate that it can be significantly predicted from a readout that is not aware of the underlying relation. To do so, we propose a novel form of the Jacobian lens, the *entity lens*. Whereas the Jacobian lens is estimated across all tokens and concepts, the entity lens ELₜ is trained to predict what the model will output for an entity of type t under the neutral prompt "{} is known for"; e.g., we train ELs for countries and persons. After estimating an entity lens, we measure how highly it ranks the model's answer for a relation without using any relation-specific information in estimation and prediction. Across 28 relations of the LRE dataset on Olmo-3-7B this relation-agnostic score correlates with LRE faithfulness at ρ = 0.7355 (p < .01). This suggests that linear decodability is largely a property of what a subject's representation already carries, rather than of the relation being decoded. Moving the unit of analysis from the relation to the individual fact, we conclude that new relation datasets and analysis methods are needed to address several problems in existing datasets, most prominently semantically weak first tokens (e.g., most predicted universities' first token is "University") and reference competition (e.g., the LLM confuses obscure actor names with competing non-actor entities that have the same last name).

This repository contains the code, prompts, datasets and saved measurements of the paper. The abstract is that of arXiv version 1; the code follows the current manuscript, which evaluates facts that the model answers correctly and adds BEAR, Qwen3 model scale and the swap experiment. The numbers of arXiv version 1 are reproducible at commit `851a5b8`.

[CIS, LMU Munich](https://www.cis.lmu.de/) | [UKP Lab, TU Darmstadt](https://www.ukp.tu-darmstadt.de/) | [MCML](https://mcml.ai/)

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

## Cite

If you found our data or code helpful, please cite our paper:

```bibtex
@article{rohweder2026predicting,
  title={Predicting Linear Relational Decodability Without the Relation},
  author={Rohweder, Jonas and Mülthaler, Adrian and Mehri, Farid and Gerstner, Sebastian and Schütze, Hinrich},
  journal={arXiv preprint arXiv:2610.27241},
  year={2026},
  url={https://arxiv.org/abs/2610.27241}
}
```

## Disclaimer

> This repository contains experimental software and is published for the sole purpose of giving additional background details on the respective publication.
