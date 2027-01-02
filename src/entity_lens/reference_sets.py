from __future__ import annotations

import random
from collections.abc import Sequence

import torch
from torch import Tensor

from entity_lens import pipeline, storage
from entity_lens.config import Project, ReferenceSetConfig
from entity_lens.measure import ranks_of
from entity_lens.modeling import HiddenStateIntervention, LanguageModel, PromptCache
from entity_lens.records import LreRow, Record, write


class ArmResult(Record):
    references: tuple[str, ...]
    subtracted_top: tuple[str, ...]
    target_ranks: dict[str, dict[str, int]]
    answer_ranks: dict[str, dict[str, int]]
    top_tokens: dict[str, dict[str, tuple[str, ...]]]


class ReferenceSetResult(Record):
    """Ranks per test subject. Both groups are keyed by subject; the report applies the gold-correct filter."""

    n_rows: int
    n_answer_gold: int
    n_answer_target: int
    groups: dict[str, tuple[str, ...]]
    arms: dict[str, ArmResult]


def design(
    rows: Sequence[LreRow], cross: Sequence[Sequence[LreRow]], settings: ReferenceSetConfig
) -> dict[str, list[str]]:
    generator = random.Random(settings.seed)
    answer = [row.subject for row in rows if row.object == settings.answer]
    other = [row.subject for row in rows if row.object != settings.answer]
    answer_refs = sorted(generator.sample(answer, settings.n_references))
    other_refs = sorted(generator.sample(other, settings.n_references))
    half = settings.n_references // 2
    cross_refs = [subject for group in cross for subject in generator.sample([r.subject for r in group], half)]
    return {
        "other": other_refs,
        "cross": cross_refs,
        "mixed": answer_refs[:half] + other_refs[:half],
        "answer": answer_refs,
    }


def run(project: Project) -> None:
    settings = project.experiments.reference_sets
    spec = project.models.get(settings.model)
    measurements = storage.load_measurements(project, spec.key)
    start = project.protocol.split.n_demonstrations + project.protocol.split.n_references

    def subset(name: str) -> tuple[LreRow, ...]:
        return measurements[name].lre.rows[start : start + settings.subset_size]

    rows = subset(settings.relation)
    arms = design(rows, [subset(name) for name in settings.cross_relations], settings)
    excluded = set(arms["answer"]) | set(arms["other"])
    groups = {
        "answer": [row for row in rows if row.object == settings.answer and row.subject not in excluded],
        "other": [row for row in rows if row.object != settings.answer and row.subject not in excluded],
    }
    lm = pipeline.load_checked(project, spec, "reference_sets")
    answer_token = lm.tokenizer.encode(" " + settings.answer, add_special_tokens=False)[0]
    layer = lm.spec.lens_layer
    prompt = project.protocol.prompts.lens_prompt(lm.spec)
    names = list(
        dict.fromkeys(
            [*[r.subject for group in groups.values() for r in group], *[s for a in arms.values() for s in a]]
        )
    )
    cache = {name: lm.cache_prompt(prompt.format(name), name, [layer]) for name in names}
    intervention = lm.intervention()
    results = {}
    with lm.hooked(layer, intervention):
        for arm, references in arms.items():
            results[arm] = evaluate_arm(lm, cache, layer, intervention, references, groups, answer_token, settings)
    write(
        project.artifacts / "reference_sets" / f"{spec.key}.json",
        ReferenceSetResult(
            n_rows=len(rows),
            n_answer_gold=sum(row.object == settings.answer for row in rows),
            n_answer_target=sum(row.object == settings.answer and row.target == settings.answer for row in rows),
            groups={name: tuple(row.subject for row in group) for name, group in groups.items()},
            arms=results,
        ),
    )


def evaluate_arm(
    lm: LanguageModel,
    cache: dict[str, PromptCache],
    layer: int,
    intervention: HiddenStateIntervention,
    references: Sequence[str],
    groups: dict[str, list[LreRow]],
    answer_token: int,
    settings: ReferenceSetConfig,
) -> ArmResult:
    tests = [row for group in groups.values() for row in group]
    raw = torch.zeros((len(tests), cache[tests[0].subject].final.numel()), device=lm.output_device)
    subtracted = torch.zeros(raw.shape[1], device=lm.output_device)
    for reference in references:
        directions = torch.stack([cache[row.subject].states[layer] for row in tests] + [cache[reference].states[layer]])
        products = lm.jvps(intervention, cache[reference], layer, directions).to(lm.output_device)
        raw += products[:-1]
        subtracted += products[-1]
    raw /= len(references)
    subtracted /= len(references)
    hidden: dict[str, Tensor] = {"cel": raw - subtracted[None], "nel": raw}
    targets = torch.tensor([row.target_id for row in tests], device=lm.output_device)
    answers = torch.full_like(targets, answer_token)
    target_ranks, answer_ranks, top_tokens = {}, {}, {}
    with torch.no_grad():
        for lens, values in hidden.items():
            logits = lm.decode(values)
            target_ranks[lens] = ranks_of(logits, targets).tolist()
            answer_ranks[lens] = ranks_of(logits, answers).tolist()
            top_tokens[lens] = logits.topk(settings.top_k).indices.tolist()
        subtracted_top = lm.decode(subtracted[None]).topk(settings.top_k).indices[0].tolist()
    subjects = [row.subject for row in tests]
    return ArmResult(
        references=tuple(references),
        subtracted_top=tuple(lm.token(t) for t in subtracted_top),
        target_ranks={lens: dict(zip(subjects, ranks, strict=True)) for lens, ranks in target_ranks.items()},
        answer_ranks={lens: dict(zip(subjects, ranks, strict=True)) for lens, ranks in answer_ranks.items()},
        top_tokens={
            lens: {subject: tuple(lm.token(t) for t in tokens) for subject, tokens in zip(subjects, top, strict=True)}
            for lens, top in top_tokens.items()
        },
    )
