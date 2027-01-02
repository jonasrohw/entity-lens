from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.stats import binomtest

from entity_lens import swap, swap_dataset
from entity_lens.answers import ModelAnswers
from entity_lens.config import Project
from entity_lens.records import Record
from entity_lens.statistics import Interval, holm
from entity_lens.swap import CONDITIONS, SwapMeasurement
from entity_lens.swap_dataset import SwapSubject

Bits = NDArray[np.bool_]
CONTRASTS = {
    "foreign_minus_own": ("foreign", "own"),
    "foreign_minus_wrong": ("foreign", "wrong_foreign"),
    "neutral_minus_anchor": ("neutral", "anchor"),
}
LEVELS = (0.025, 0.975)


class Comparison(Record):
    subjects: int
    rates: dict[str, float]
    contrasts: dict[str, Interval]


class Direction(Record):
    rates: dict[str, float]
    foreign_gives_source_answer: float
    foreign_minus_own_p: float


class DomainResult(Record):
    validation_faithfulness: dict[str, float]
    selected_beta: dict[str, float]
    comparison: Comparison
    directions: dict[str, Direction]


class SwapResult(Record):
    generated: int
    screened_out: int
    audited_out: int
    rejected_controls: int
    retained: int
    max_finite_difference_error: float
    api_calls: int
    api_tokens: dict[str, int]
    api_cost_usd: float
    domains: dict[str, DomainResult]
    averages: dict[str, Comparison]
    pooled_rates: dict[str, float]
    strong_domains: tuple[str, ...]
    directions_with_significant_loss: int
    directions_foreign_above_anchor: int
    directions_neutral_above_anchor: int


class Scored(NamedTuple):
    """Hits as subjects by directions for each condition, and the rows a comparison uses."""

    hits: dict[str, Bits]
    rows: Bits


def score(measurement: SwapMeasurement, betas: Sequence[float], *, gold: bool = False) -> dict[str, Bits]:
    return {
        condition: np.stack(
            [
                np.array(d.predictions[beta][condition]) == np.array(d.gold if gold else d.targets)
                for d, beta in zip(measurement.directions, betas, strict=True)
            ],
            axis=1,
        )
        for condition in CONDITIONS
    }


def compare(domains: Sequence[Scored], *, seed: int, resamples: int) -> Comparison:
    """Average both directions per subject, bootstrap subjects within domains and weight domains equally."""
    generator = np.random.default_rng(seed)
    means, draws = [], []
    for found, rows in domains:
        values = np.stack([found[c][rows].mean(1) for c in CONDITIONS])
        size = values.shape[1]
        means.append(values.mean(1))
        draws.append(values[:, generator.integers(size, size=(resamples, size))].mean(2))
    rates = dict(zip(CONDITIONS, np.mean(means, axis=0).tolist(), strict=True))
    sampled = dict(zip(CONDITIONS, np.mean(draws, axis=0), strict=True))
    contrasts = {}
    for name, (first, second) in CONTRASTS.items():
        low, high = np.quantile(sampled[first] - sampled[second], LEVELS)
        contrasts[name] = Interval(estimate=rates[first] - rates[second], low=float(low), high=float(high))
    return Comparison(subjects=sum(int(rows.sum()) for _, rows in domains), rates=rates, contrasts=contrasts)


def mcnemar(first: Bits, second: Bits) -> float:
    wins, losses = int((first & ~second).sum()), int((~first & second).sum())
    return float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0


def answered(measurement: SwapMeasurement, subjects: Sequence[SwapSubject], answers: ModelAnswers) -> Bits:
    """Subjects for which the model's greedy answers are the complete gold objects in both relations."""
    scored = swap.scored(subjects)
    sides = [
        [a.matches(s.objects[side]) for a, s in zip(answers.units[unit], scored, strict=True)]
        for side, unit in enumerate(f"swap/{measurement.domain}/{d.relation}" for d in measurement.directions)
    ]
    return np.array(sides).all(0)


def directions(measurement: SwapMeasurement, primary: Scored, distinct: Bits, beta: float) -> dict[str, Direction]:
    found, test = primary
    results = {}
    for side, direction in enumerate(measurement.directions):
        foreign = np.array(direction.predictions[beta]["foreign"])
        source = np.array(measurement.directions[1 - side].targets)
        results[direction.relation] = Direction(
            rates={c: float(found[c][test, side].mean()) for c in CONDITIONS},
            foreign_gives_source_answer=float((foreign == source)[test & distinct].mean()),
            foreign_minus_own_p=mcnemar(found["foreign"][test, side], found["own"][test, side]),
        )
    return results


def evaluate(project: Project, answers: ModelAnswers) -> SwapResult:
    config = project.swap
    dataset = swap.load_dataset(project)
    measurements = swap.load(project)
    bootstrap = {"seed": config.seed, "resamples": config.statistics.resamples}
    settings: dict[str, list[Scored]] = {
        name: [] for name in ("primary", "distinct_answers", "gold_correct", "validation_beta", "gold_accuracy")
    }
    domains, strong = {}, []
    for name, measurement in measurements.items():
        test = np.array([label == "test" for label in measurement.splits])
        first, second = measurement.directions
        distinct = np.array(first.targets) != np.array(second.targets)

        def validation(side: int, beta: float, rows: Bits = ~test, m: SwapMeasurement = measurement) -> float:
            return float(score(m, [beta, beta])["own"][rows, side].mean())

        selected = [-max((validation(side, beta), -beta) for beta in config.betas)[1] for side in (0, 1)]
        primary = score(measurement, [config.beta] * 2)
        correct = answered(measurement, dataset.domains[name], answers)
        settings["primary"].append(Scored(primary, test))
        settings["distinct_answers"].append(Scored(primary, test & distinct))
        settings["gold_correct"].append(Scored(primary, test & distinct & correct))
        settings["validation_beta"].append(Scored(score(measurement, selected), test))
        settings["gold_accuracy"].append(Scored(score(measurement, [config.beta] * 2, gold=True), test))
        relations = (first.relation, second.relation)
        faithfulness = {relation: validation(side, config.beta) for side, relation in enumerate(relations)}
        if min(faithfulness.values()) >= config.statistics.strong_operator:
            strong.append(name)
        domains[name] = DomainResult(
            validation_faithfulness=faithfulness,
            selected_beta=dict(zip(relations, selected, strict=True)),
            comparison=compare(settings["primary"][-1:], **bootstrap),
            directions=directions(measurement, settings["primary"][-1], distinct, config.beta),
        )
    averages = {name: compare(scored, **bootstrap) for name, scored in settings.items()}
    averages["strong_operators"] = compare(
        [scored for name, scored in zip(measurements, settings["primary"], strict=True) if name in strong], **bootstrap
    )
    every = [direction for domain in domains.values() for direction in domain.directions.values()]
    adjusted = holm([direction.foreign_minus_own_p for direction in every])
    calls, tokens, cost = swap_dataset.api_cost(project)
    return SwapResult(
        generated=dataset.generated,
        screened_out=dataset.screened_out,
        audited_out=dataset.audited_out,
        rejected_controls=dataset.rejected_controls,
        retained=sum(map(len, dataset.domains.values())),
        max_finite_difference_error=max(
            check.finite_difference_relative_error for m in measurements.values() for check in m.checks.values()
        ),
        api_calls=calls,
        api_tokens=tokens,
        api_cost_usd=cost,
        domains=domains,
        averages=averages,
        pooled_rates={
            c: float(np.concatenate([s.hits[c][s.rows] for s in settings["primary"]]).mean()) for c in CONDITIONS
        },
        strong_domains=tuple(strong),
        directions_with_significant_loss=sum(
            p < 0.05 and d.rates["foreign"] < d.rates["own"] for p, d in zip(adjusted, every, strict=True)
        ),
        directions_foreign_above_anchor=sum(d.rates["foreign"] > d.rates["anchor"] for d in every),
        directions_neutral_above_anchor=sum(d.rates["neutral"] > d.rates["anchor"] for d in every),
    )
