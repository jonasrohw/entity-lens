# Reproduction

Every number, table and figure of the paper is computed from the saved measurements in `artifacts/`.
The measurements can be repeated with the pinned models, datasets, prompts and seeds in `configs/`.

## Setup

Use Linux, Python 3.12.12 and [uv](https://docs.astral.sh/uv/) 0.9.27. `uv.lock` pins every dependency.
`reproduce.sh` installs uv if it is missing and rejects other versions.

| Command | Purpose |
|---|---|
| `./reproduce.sh check` | Ruff, strict mypy, Vulture, ShellCheck, and tests with branch coverage |
| `./reproduce.sh analysis` | Verify the saved artifacts, rebuild every paper number on CPU, and verify that nothing changed |
| `./reproduce.sh measure` | Download data and models and run every measurement |
| `./reproduce.sh all` | `measure`, then build the report and a new checksum manifest |

Copy `.env.example` to `.env` to change storage locations. The file takes literal `KEY=VALUE` lines; exported variables take precedence.
Gemma 2 is gated: accept its licence and export `HF_TOKEN`.

### Docker

```sh
docker build --tag entity-lens .
docker run --rm entity-lens check
docker run --rm entity-lens analysis
```

CI runs these three commands. Measurements need the NVIDIA container toolkit and a place for the results:

```sh
mkdir -p fresh/datasets && cp -r artifacts/datasets/swap fresh/datasets/
docker run --rm --gpus all --env HF_TOKEN --env ENTITY_LENS_ARTIFACTS_DIR=fresh \
  --volume "$PWD/fresh:/entity-lens/fresh" --volume "$PWD/data:/entity-lens/data" \
  --volume "$HOME/.cache/huggingface:/root/.cache/huggingface" entity-lens all
```

Stages skip outputs that exist, so a fresh run needs a new artifacts directory. Copy `artifacts/datasets/swap` too: the swap dataset is rebuilt from its saved Gemini calls.
`entity-lens swap-dataset --generate` sends missing calls to Gemini, which costs money. It uses the caller's `gcloud` credentials and the project in `GOOGLE_CLOUD_PROJECT`, outside Docker.

## From the paper to the code

| Paper | Stage | Code | Saved data |
|---|---|---|---|
| LRE and lens scores on the LRE dataset, seven models and Qwen3 scale | `evaluate` | `measure.py` | `measurements/` |
| The same on BEAR | `bear-dataset`, `evaluate --bear` | `data.py`, `measure.py` | `datasets/bear/`, `bear/` |
| Gold-correct filter | `answers` | `answers.py` | `answers/` |
| Lens-layer sweep, neutral prompts | `layer-variants`, `prompt-variants` | `lens_variants.py` | `lens_variants/` |
| Reference sets | `reference-sets` | `reference_sets.py` | `reference_sets/` |
| Object prominence | `prominence` | `prominence.py` | `prominence/` |
| Year relations without the space token | `numeric-objects` | `pipeline.py` | `numeric_objects/` |
| Swap dataset | `swap-dataset` | `swap_dataset.py` | `datasets/swap/` |
| Swap experiment | `swap` | `swap.py`, `swap_report.py` | `swap/` |
| Attribute rate | `wikipedia`, `attribute-rates` | `wikipedia.py` | `wikipedia/`, `attribute_rates/` |
| Corpus frequencies | `corpus-download`, `corpus-scan` | `corpus.py` | `corpus/` |
| Generic answers | `report` | `generic_answers.py` | |
| Correlations, controls, residuals, selection, chance correction, intervals | `report` | `report.py`, `summary.py`, `statistics.py` | `paper/` |

`uv run --locked entity-lens --help` lists the stages. Settings are in `configs/`: `protocol.toml` (splits, prompts, tolerances),
`models.toml` (checkpoints, layers, GPUs), `experiments.toml`, `swap.toml` (swap experiment and all Gemini prompts),
`corpus.toml` and `wikipedia.toml`. [compute.md](compute.md) has the GPU configurations, run times and API cost.

## Comparison with the paper

`configs/paper_values.toml` lists 624 numbers that the paper prints, and `artifacts/paper/comparison.md` compares each with its recomputed value.
622 match at the printed precision. The other two are:

- The upper end of the equal-domain interval of foreign minus own is −21.0 here and −20.9 in the paper.
  The paper drew all bootstrap samples from one random stream; this code seeds each comparison, so that its result does not depend on the others.
- On the LRE dataset, the chance-corrected NEL correlations range from 0.56 to 0.77. The paper gives 0.56–0.78 for both lenses, which is the range of CEL.

The numbers of arXiv version 1 come from an evaluation of all rows. They are reproducible at commit `851a5b8`.

The tables in `artifacts/paper/tex` and the figure have the numbers of the paper's tables and figure, but not their exact layout.

## Limits

- **Scope of a fresh run.** `check` and `analysis` were run from start to end in the Docker image. The complete GPU pipeline was not run from start to end for this release.
  OLMo 3 7B, Qwen3 8B Base and Qwen3 0.6B Base were measured again on four H100 GPUs, with all experiments, in place of the saved files. 606 of the 624 values then match.
  The LRE faithfulness, all greedy answers and all swap outcomes are identical; lens ranks move by a few positions at most. Apart from the two values above and the largest swap check error (0.13, 0.206 in the paper), only prominence changes.
- **Prominence.** More than half of the generated texts differed in that run, so the values in the prominence table depend on the run. The correlation was 0.673 (p = 0.008), against 0.724 (p = 0.003) in the paper.
  These texts are long and generated in `bfloat16`; the cause was not isolated.
- **Gender.** For `name_gender`, a lens gets the best rank among the predicted token and the other words of its gender group (`configs/protocol.toml`); the LRE has to decode the exact token. `literal_ranks` in the measurements have the ranks without this rule.
- **Gemini.** Generation is not deterministic and Wikipedia changes. `swap-dataset` therefore replays the saved calls and checks each prompt against its hash.
  The authors were audited twice, without and with Wikidata, and only the second audit counts; the 100 planted controls are those of all saved audits.
  New calls need `--generate` and give a different dataset. Source-audit prompts quote Wikipedia, so the log has the hashes of the prompt, its template and the pages, but not the text.
- **Provenance.** The saved measurements come from several revisions of this code and from two GPU types. Four records in `artifacts/workers/` have the derivative check of an earlier revision, with an absolute instead of a relative error. Files measured with earlier scripts were converted to the current format; generation times of the answers are unknown.
- **Wikipedia and corpus.** Extraction expands date macros with the current date, so new paragraphs can differ slightly. These two stages were not repeated for this release.
- **Filtering.** The LRE layer and β are selected on all rows, before the gold-correct filter. A relation is excluded when one of its years starts with an ignored token.
- **Hardware.** Ranks far from the top can differ slightly between GPU types.
