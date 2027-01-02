"""When the logit lens ranks an answer above an entity lens, as a function of how generic the answer is."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

import numpy as np
from scipy.stats import rankdata

from entity_lens.config import ExperimentsConfig
from entity_lens.records import Readout, Record, RelationMeasurement
from entity_lens.statistics import Interval, mean_interval, spearman

Measurements = Mapping[str, RelationMeasurement]


class ModelGenericAnswers(Record):
    correlation: Interval
    wins_generic: float
    wins_rare: float
    weak_token_wins: int
    weak_token_facts: int


class GenericAnswers(Record):
    models: dict[str, ModelGenericAnswers]
    correlation: Interval
    wins_generic: float
    wins_rare: float
    resolved_models: int
    weak_token_wins: int
    weak_token_facts: int


class RelationEffect(Record):
    correlation: float
    wins_generic: float
    wins_rare: float


def token_priors(measurements: Measurements) -> dict[int, float]:
    return {
        row.target_id: row.answer_prior
        for measurement in measurements.values()
        for row in measurement.lens.rows
        if row.answer_prior is not None
    }


def advantages(measurement: RelationMeasurement, lens: Readout) -> dict[int, list[float]]:
    """Log-rank advantage of the logit lens over `lens`, grouped by the model's answer token."""
    values = defaultdict(list)
    for row in measurement.lens.rows:
        values[row.target_id].append(float(np.log10(row.ranks[lens] + 1) - np.log10(row.ranks[Readout.LOGIT_LENS] + 1)))
    return values


def relation_effect(
    measurement: RelationMeasurement, priors: Mapping[int, float], lens: Readout, min_answers: int
) -> RelationEffect | None:
    """Count each distinct answer once. Thirds are taken by prior within the relation."""
    medians = {token: float(np.median(v)) for token, v in advantages(measurement, lens).items() if token in priors}
    if len(medians) < min_answers:
        return None
    prior, advantage = np.array([priors[token] for token in medians]), np.array(list(medians.values()))
    correlation = spearman(list(prior), list(advantage)).rho
    if correlation is None:
        return None
    place = rankdata(prior) / len(prior)
    return RelationEffect(
        correlation=correlation,
        wins_generic=float((advantage[place > 2 / 3] > 0).mean()),
        wins_rare=float((advantage[place <= 1 / 3] > 0).mean()),
    )


def evaluate(
    models: Mapping[str, Measurements],
    priors: Mapping[str, Mapping[int, float]],
    settings: ExperimentsConfig,
    lens: Readout,
) -> GenericAnswers:
    """Average over the models that share a relation, then over relations; intervals resample relations."""
    bootstrap = settings.bootstrap.model_dump()
    weak_relation, weak_token = settings.collapse.weak_token_relation, settings.collapse.weak_token
    by_relation: dict[str, list[RelationEffect]] = defaultdict(list)
    results = {}
    for key, measurements in models.items():
        effects = {}
        for name in sorted(measurements):
            effect = relation_effect(measurements[name], priors[key], lens, settings.generic_answers.min_answers)
            if effect is not None:
                effects[name] = effect
                by_relation[name].append(effect)
        weak = [
            row.ranks[Readout.LOGIT_LENS] < row.ranks[lens]
            for row in measurements[weak_relation].lens.rows
            if row.target == weak_token
        ]
        results[key] = ModelGenericAnswers(
            correlation=mean_interval([e.correlation for e in effects.values()], **bootstrap),
            wins_generic=mean([e.wins_generic for e in effects.values()]),
            wins_rare=mean([e.wins_rare for e in effects.values()]),
            weak_token_wins=sum(weak),
            weak_token_facts=len(weak),
        )
    relations = [by_relation[name] for name in sorted(by_relation)]
    return GenericAnswers(
        models=results,
        correlation=mean_interval([mean([e.correlation for e in group]) for group in relations], **bootstrap),
        wins_generic=mean([mean([e.wins_generic for e in group]) for group in relations]),
        wins_rare=mean([mean([e.wins_rare for e in group]) for group in relations]),
        resolved_models=sum(r.correlation.low > 0 for r in results.values()),
        weak_token_wins=sum(r.weak_token_wins for r in results.values()),
        weak_token_facts=sum(r.weak_token_facts for r in results.values()),
    )


def mean(values: Sequence[float]) -> float:
    return float(np.mean(values))
