# Third-party notices and data use

The saved measurements include public benchmark names and unverified model outputs. Do not use these outputs to profile individuals.

## Corpus counts

The counts in `artifacts/corpus/` derive from the following Dolma 3 datasets, which the Allen Institute for AI makes available under the [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/).

- [Dolma 3 pretraining mix](https://huggingface.co/datasets/allenai/dolma3_mix-6T-1025-7B/tree/2ca900fbe14e86c5c83d064d9f0882f1c0b8c05b)
- [Dolma 3 Dolmino mix](https://huggingface.co/datasets/allenai/dolma3_dolmino_mix-100B-1025/tree/f23942ae8a8114af6e992efe8188ce8c531acd16)
- [Dolma 3 Longmino mix](https://huggingface.co/datasets/allenai/dolma3_longmino_mix-50B-1025/tree/8c0b3b265f95514c0f1b643c95da518e261a32a7)

## Wikipedia and checkpoints

Wikipedia retrieval records include paragraph identifiers, scores and selection flags for each subject. The [English Wikipedia dump](https://archive.org/details/enwiki-20211020), training documents and model weights are obtained separately. [Gemma 2](https://ai.google.dev/gemma/terms) has its own terms. The other eleven checkpoints use [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0).

## BEAR

The relations in `artifacts/datasets/bear/` and the measurements in `artifacts/bear/` and `artifacts/answers/` contain facts from [BEAR-big](https://github.com/lm-pub-quiz/BEAR) ([Wiland et al., 2024](https://arxiv.org/abs/2404.04113)), with the row order and templates of the data released with [Mehri and Schütze (2026)](https://arxiv.org/abs/2610.22300). BEAR is available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); these files are shared under the same licence. Changes: 49 relations with entity subjects, 150 rows each, converted to the format of the LRE dataset.

## Swap dataset

The subjects and answers in `artifacts/datasets/swap/` were generated with Gemini and audited against English Wikipedia and [Wikidata](https://www.wikidata.org/wiki/Wikidata:Licensing) (CC0). The files contain page addresses and hashes, not Wikipedia text.

## LRE benchmark

The saved measurements include subject and object labels from [Hernandez et al. (2024)](https://openreview.net/forum?id=w7LU2s14kE), [repository revision 1b9ec3c](https://github.com/evandez/relations/tree/1b9ec3cf2b8368e42bde7e80fcef384312a6ec07). The following notice applies to the LRE material.

MIT License

Copyright (c) 2022 Evan Hernandez

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
