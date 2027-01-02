from __future__ import annotations

import time
import unicodedata
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from entity_lens import data, modeling, storage
from entity_lens.config import Project
from entity_lens.records import Record, RelationMeasurement, read, write
from entity_lens.tokens import context, query

Units = dict[str, list[str]]


class Answer(Record):
    first_id: int
    line: str
    ended: bool

    def matches(self, obj: str) -> bool:
        return self.ended and normalize(self.line) == normalize(obj)


class ModelAnswers(Record):
    model: str
    seconds: float | None
    units: dict[str, tuple[Answer, ...]]


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split()).rstrip(" .!?;")


def answers_path(project: Project, key: str) -> Path:
    return project.artifacts / "answers" / f"{key}.json.gz"


def load(project: Project, key: str) -> ModelAnswers:
    return read(answers_path(project, key), ModelAnswers)


def gold_correct(answers: Sequence[Answer], objects: Sequence[str]) -> list[bool]:
    return [answer.matches(obj) for answer, obj in zip(answers, objects, strict=True)]


def restrict(
    measurements: dict[str, RelationMeasurement], answers: ModelAnswers, dataset: str
) -> dict[str, RelationMeasurement]:
    """Keep the rows on which the model's greedy answer is the complete gold object."""
    return {
        name: measurement.restricted(
            gold_correct(answers.units[f"{dataset}/{name}/lre"], [row.object for row in measurement.lre.rows]),
            gold_correct(answers.units[f"{dataset}/{name}/lens"], [row.object for row in measurement.lens.rows]),
        )
        for name, measurement in measurements.items()
    }


def prompt_units(project: Project, key: str) -> Units:
    protocol = project.protocol
    relations = {r.key: r for r in data.entity_relations(project.data / "relations", protocol.dataset)}
    sets = [
        ("lre", relations, storage.load_measurements(project, key)),
        (
            "bear",
            {r.key: r for r in data.bear_relations(storage.bear_directory(project))},
            storage.load_bear(project, key),
        ),
    ]
    if key == project.experiments.numeric_objects.model:
        sets.append(("numeric", relations, storage.load_numeric_objects(project, key)))
    units = {}
    for dataset, templates, measurements in sets:
        for name, measurement in measurements.items():
            template = templates[name].template
            for side, split in (("lre", measurement.lre.split), ("lens", measurement.lens.split)):
                prefix = context(template, split.demonstrations, protocol.prompts)
                units[f"{dataset}/{name}/{side}"] = [
                    query(prefix, template, row.subject, trailing=measurement.lre.trailing_space)
                    for row in split.evaluation
                ]
    if key == project.swap.model:
        from entity_lens import swap

        units |= swap.answer_prompts(project)
    return units


def generate(project: Project, key: str) -> None:
    path = answers_path(project, key)
    if path.exists():
        return
    settings = project.experiments.answer_filter
    units = prompt_units(project, key)
    start = time.monotonic()
    lm = modeling.load(project.models.get(key), project.protocol.runtime)
    answers = complete(lm, units, settings.max_new_tokens, settings.batch_size)
    write(path, ModelAnswers(model=key, seconds=time.monotonic() - start, units=answers))


def complete(
    lm: modeling.LanguageModel, units: Units, max_new_tokens: int, batch_size: int
) -> dict[str, tuple[Answer, ...]]:
    """Greedy first lines. Each batch holds prompts of one token length, so nothing is padded."""
    generator: Any = lm.model
    eos = generator.generation_config.eos_token_id
    ends = set(eos if isinstance(eos, list) else [eos])
    vocabulary = generator.get_output_embeddings().weight.shape[0]
    stop = torch.tensor([i in ends or "\n" in modeling.decode(lm.tokenizer, [i]) for i in range(vocabulary)])

    def stopped(ids: torch.Tensor, scores: object, **kwargs: object) -> torch.Tensor:
        return stop[ids[:, -1].cpu()].to(ids.device)

    groups: dict[int, list[tuple[str, int, list[int]]]] = defaultdict(list)
    for unit, prompts in units.items():
        for index, prompt in enumerate(prompts):
            ids = lm.encode(prompt)[0].tolist()
            groups[len(ids)].append((unit, index, ids))
    answers: dict[tuple[str, int], Answer] = {}
    for length, items in sorted(groups.items()):
        for begin in range(0, len(items), batch_size):
            batch = items[begin : begin + batch_size]
            inputs = torch.tensor([ids for *_, ids in batch], device=lm.input_device)
            with torch.inference_mode():
                output = generator.generate(
                    input_ids=inputs,
                    attention_mask=torch.ones_like(inputs),
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=min(ends),
                    stopping_criteria=[stopped],
                )
            for (unit, index, _), row in zip(batch, output[:, length:].tolist(), strict=True):
                answers[unit, index] = first_line(lm, row, stop)
    return {unit: tuple(answers[unit, i] for i in range(len(prompts))) for unit, prompts in units.items()}


def first_line(lm: modeling.LanguageModel, ids: Sequence[int], stop: torch.Tensor) -> Answer:
    end = next((i for i, token in enumerate(ids) if stop[token]), None)
    text = modeling.decode(lm.tokenizer, list(ids if end is None else ids[: end + 1]), skip_special_tokens=True)
    return Answer(first_id=ids[0], line=text.split("\n", 1)[0].strip(), ended=end is not None)
