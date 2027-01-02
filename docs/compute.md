# Hardware, run time and API cost

All measurements use PyTorch 2.14.0 (CUDA 13.0), Transformers 5.17.0, `float32`, and eager attention. TF32 is off for matrix multiplication, which is PyTorch's default.
Only the free text for object prominence is generated in `bfloat16` with SDPA attention.
Hours are wall-clock sums of the `seconds` fields in the saved measurements, without model loading.
`artifacts/workers/` holds the device, library versions, batch sizes and numerical checks of each run.

## GPU configurations of the saved measurements

| Measurement | GPU | GPUs per model | Directions per backward pass | Hours |
|---|---|---:|---:|---:|
| LRE dataset, seven main models | A100-SXM4 80 GB | 1 (Qwen3.8 27B: 2) | 32 | 16.7 |
| LRE dataset, Qwen3 0.6B, 1.7B, 4B, 14B | H100 | 1 | 32 | 2.0 |
| LRE dataset, Qwen3 32B | H100 | 2 | 8 | 3.1 |
| BEAR, all models except the next row | H100 | 1 | 16 (Pythia 6.9B: 8) | 5.4 |
| BEAR, Qwen3.8 27B and Qwen3 32B | H100 | 2 | 8 | 5.3 |
| Swap experiment, OLMo 3 7B | A100-SXM4 80 GB | 1 | 32 | 0.3 |
| Lens layers, OLMo 3 7B | H100 | 1 | 32 | 0.2 |

H100 nodes had four GPUs; each worker used the number of GPUs in the table.
With two GPUs counted twice, the table amounts to 48 GPU hours: 24 on A100 and 24 on H100.
The greedy answers (64 new tokens, batches of 64) took about 16 GPU hours more; this is an estimate from job logs, because their saved files have no timing.
Reference sets, prompt variants and prominence have no saved timing either. Failed and exploratory runs are not included.

Hours per model:

| Model | LRE dataset | BEAR |
|---|---:|---:|
| OLMo 3 7B | 1.16 | 0.45 |
| GPT-J 6B | 1.09 | 0.47 |
| Pythia 6.9B | 2.45 | 0.84 |
| Mistral 7B | 2.23 | 0.52 |
| Gemma 2 9B | 1.78 | 0.66 |
| Qwen3 8B Base | 1.28 | 0.55 |
| Qwen3.8 27B (2 GPUs) | 6.71 | 2.80 |
| Qwen3 0.6B | 0.23 | 0.26 |
| Qwen3 1.7B | 0.25 | 0.28 |
| Qwen3 4B | 0.41 | 0.41 |
| Qwen3 14B | 1.07 | 0.96 |
| Qwen3 32B (2 GPUs) | 3.07 | 2.51 |

New runs use 32 directions per backward pass, except for Qwen3 32B, where 16 or more fail the derivative check. Set `jvp_batch_size` of a model in `configs/models.toml` if memory is short.
`evaluate-all` needs at least two idle GPUs, because two models are split over two.
The corpus scan and the Wikipedia retrieval run on CPU. The corpus files are 3.5 TB compressed.

## Gemini

The swap dataset was generated and audited with `gemini-3.7-flash` on Vertex AI (high thinking level, JSON schema output).
`configs/swap.toml` has the prompt templates, domain instructions, batch sizes and prices;
`artifacts/datasets/swap/gemini_calls.json.gz` has every call with its answer rows, token usage, model version and time.

| | Tokens | Price per million |
|---|---:|---:|
| Prompt, uncached | 1,470,936 | $0.75 |
| Prompt, cached | 24,462 | $0.075 |
| Output | 135,601 | $3.75 |
| Thinking | 541,286 | $3.75 |

The 112 calls cost **$3.64** at the list price of 2026-09-22.
`entity-lens report` recomputes this number as `swap.api_cost_usd`.
