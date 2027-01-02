"""Recombine a relation's anchor with the subject term of its paired relation or of the neutral prompt."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor

from entity_lens import pipeline
from entity_lens.config import Project, SwapCheckConfig, SwapDomainConfig
from entity_lens.data import Sample
from entity_lens.modeling import HiddenStateIntervention, LanguageModel, PromptCache
from entity_lens.records import Record, read, write
from entity_lens.swap_dataset import SwapDataset, SwapSubject, dataset_path
from entity_lens.tokens import context, first_object_token

CONDITIONS = (
    "own",
    "foreign",
    "neutral",
    "anchor",
    "wrong_foreign",
    "wrong_neutral",
    "cyclic_foreign",
    "cyclic_neutral",
    "neutral_alone",
)


class SwapCheck(Record):
    finite_difference_relative_error: float
    zero_jvp_max: float
    identity_max: float


class DirectionMeasurement(Record):
    """Token ids per scored subject. `predictions` maps beta to condition to the decoded top-1 token."""

    relation: str
    targets: tuple[int, ...]
    gold: tuple[int, ...]
    predictions: dict[float, dict[str, tuple[int, ...]]]


class SwapMeasurement(Record):
    domain: str
    subjects: tuple[str, ...]
    splits: tuple[str, ...]
    wrong_donors: tuple[int, ...]
    cyclic_donors: tuple[int, ...]
    directions: tuple[DirectionMeasurement, DirectionMeasurement]
    checks: dict[str, SwapCheck]
    device: str
    seconds: float


class Term(NamedTuple):
    anchor: Tensor
    subject: Tensor
    targets: list[int]
    check: SwapCheck


def load_dataset(project: Project) -> SwapDataset:
    return read(dataset_path(project), SwapDataset)


def measurement_path(project: Project, domain: str) -> Path:
    return project.artifacts / "swap" / f"{domain}.json.gz"


def split(rows: Sequence[SwapSubject], *names: str) -> list[SwapSubject]:
    return [row for row in rows if row.split in names]


def scored(rows: Sequence[SwapSubject]) -> list[SwapSubject]:
    return split(rows, "validation", "test")


def prefix(project: Project, domain: SwapDomainConfig, rows: Sequence[SwapSubject], side: int) -> str:
    demonstrations = [Sample(subject=r.subject, object=r.objects[side]) for r in split(rows, "demonstrations")]
    return context(domain.templates[side], demonstrations, project.protocol.prompts)


def answer_prompts(project: Project) -> dict[str, list[str]]:
    dataset = load_dataset(project)
    return {
        f"swap/{name}/{domain.relations[side]}": [
            prefix(project, domain, dataset.domains[name], side) + domain.templates[side].format(row.subject)
            for row in scored(dataset.domains[name])
        ]
        for name, domain in project.swap.domains.items()
        for side in (0, 1)
    }


def verify(
    lm: LanguageModel,
    intervention: HiddenStateIntervention,
    reference: PromptCache,
    direction: Tensor,
    settings: SwapCheckConfig,
) -> SwapCheck:
    """Compare one product with a central difference, and check the zero direction and the identity patch."""
    layer = lm.spec.lens_layer
    hidden = reference.states[layer]
    product, zero = lm.jvps(intervention, reference, layer, torch.stack([direction, torch.zeros_like(direction)]))
    with torch.no_grad():
        plus, minus, same = (
            intervention.forward(hidden + step * direction, reference.ids, reference.position)
            for step in (settings.step, -settings.step, 0.0)
        )
    difference = (plus - minus) / (2 * settings.step)
    check = SwapCheck(
        finite_difference_relative_error=float((difference - product).norm() / product.norm()),
        zero_jvp_max=float(zero.abs().max()),
        identity_max=float((same - reference.final).abs().max()),
    )
    if (
        check.zero_jvp_max != 0
        or check.identity_max >= settings.identity_tolerance
        or check.finite_difference_relative_error >= settings.finite_difference_tolerance
    ):
        message = f"Swap check failed: {check}"
        raise AssertionError(message)
    return check


def measure_term(
    lm: LanguageModel, prompts: dict[str, str], references: Sequence[str], rows: Sequence[str], checks: SwapCheckConfig
) -> Term:
    layer = lm.spec.lens_layer
    cache = {name: lm.cache_prompt(prompts[name], name, [layer]) for name in [*references, *rows]}
    states = torch.stack([cache[name].states[layer] for name in rows])
    anchor = torch.stack([cache[name].final for name in references]).mean(0)
    subject = torch.zeros((len(rows), anchor.numel()), device=lm.output_device)
    intervention = HiddenStateIntervention(lm)
    with lm.hooked(layer, intervention):
        for name in references:
            directions = states - cache[name].states[layer]
            subject += lm.jvps(intervention, cache[name], layer, directions).to(lm.output_device) / len(references)
        first = cache[references[0]]
        check = verify(lm, intervention, first, states[0] - first.states[layer], checks)
    return Term(anchor.to(lm.output_device), subject, [cache[name].target for name in rows], check)


def wrong_donors(rows: Sequence[SwapSubject], targets: Sequence[Sequence[int]]) -> tuple[int, ...]:
    """Pick another subject of the same split by hash, with different answers in both relations if one exists."""
    donors = []
    for i, row in enumerate(rows):
        pool = [j for j, other in enumerate(rows) if other.split == row.split and j != i]
        different = [j for j in pool if all(side[j] != side[i] for side in targets)]
        hashes = {j: hashlib.sha256(f"{row.subject}|{rows[j].subject}".encode()).hexdigest() for j in different or pool}
        donors.append(min(hashes, key=hashes.__getitem__))
    return tuple(donors)


def cyclic_donors(rows: Sequence[SwapSubject]) -> tuple[int, ...]:
    donors = []
    for i, row in enumerate(rows):
        group = [j for j, other in enumerate(rows) if other.split == row.split]
        donors.append(group[(group.index(i) + 1) % len(group)])
    return tuple(donors)


def measure_domain(project: Project, lm: LanguageModel, name: str, rows: Sequence[SwapSubject]) -> SwapMeasurement:
    start = time.monotonic()
    config, domain = project.swap, project.swap.domains[name]
    references = [row.subject for row in split(rows, "references")]
    evaluated = scored(rows)
    subjects = [row.subject for row in evaluated]
    neutral_prompt = project.protocol.prompts.lens_prompt(lm.spec)
    templates = {
        **{domain.relations[side]: (prefix(project, domain, rows, side), domain.templates[side]) for side in (0, 1)},
        "neutral": ("", neutral_prompt),
    }
    terms = {
        mode: measure_term(
            lm,
            {s: before + template.format(s) for s in [*references, *subjects]},
            references,
            subjects,
            config.checks,
        )
        for mode, (before, template) in templates.items()
    }
    wrong = wrong_donors(evaluated, [terms[relation].targets for relation in domain.relations])
    cyclic = cyclic_donors(evaluated)
    neutral = terms["neutral"].subject
    directions = []
    for side, relation in enumerate(domain.relations):
        anchor, own = terms[relation].anchor, terms[relation].subject
        foreign = terms[domain.relations[1 - side]].subject
        predictions = {}
        for beta in config.betas:
            hidden = {
                "own": anchor + beta * own,
                "foreign": anchor + beta * foreign,
                "neutral": anchor + beta * neutral,
                "anchor": anchor.expand_as(own),
                "wrong_foreign": anchor + beta * foreign[list(wrong)],
                "wrong_neutral": anchor + beta * neutral[list(wrong)],
                "cyclic_foreign": anchor + beta * foreign[list(cyclic)],
                "cyclic_neutral": anchor + beta * neutral[list(cyclic)],
                "neutral_alone": beta * neutral,
            }
            with torch.no_grad():
                predictions[beta] = {key: tuple(lm.decode(v).argmax(-1).tolist()) for key, v in hidden.items()}
        directions.append(
            DirectionMeasurement(
                relation=relation,
                targets=tuple(terms[relation].targets),
                gold=tuple(
                    first_object_token(lm.tokenizer, row.objects[side], trailing_space=False) for row in evaluated
                ),
                predictions=predictions,
            )
        )
    return SwapMeasurement(
        domain=name,
        subjects=tuple(subjects),
        splits=tuple(row.split for row in evaluated),
        wrong_donors=wrong,
        cyclic_donors=cyclic,
        directions=(directions[0], directions[1]),
        checks={mode: term.check for mode, term in terms.items()},
        device=pipeline.device_name(lm),
        seconds=time.monotonic() - start,
    )


def run(project: Project) -> None:
    dataset = load_dataset(project)
    pending = [name for name in dataset.domains if not measurement_path(project, name).exists()]
    if not pending:
        return
    lm = pipeline.load_checked(project, project.models.get(project.swap.model), "swap")
    for name in pending:
        write(measurement_path(project, name), measure_domain(project, lm, name, dataset.domains[name]))


def load(project: Project) -> dict[str, SwapMeasurement]:
    return {name: read(measurement_path(project, name), SwapMeasurement) for name in load_dataset(project).domains}
