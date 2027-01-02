from __future__ import annotations

from collections import Counter, defaultdict, deque

import numpy as np

from entity_lens.data import Relation
from entity_lens.records import Readout, Record, RelationMeasurement
from entity_lens.statistics import Correlation, answer_mean_log_rank, cohen_kappa, median_log_rank, spearman


class LreCell(Record):
    layer: int
    beta: float
    faithfulness: float


class RelationSummary(Record):
    domain: str
    lre_rows: int
    lens_rows: int
    cardinality: float
    faithfulness: float
    kappa: float | None
    selected: LreCell
    reselected: LreCell
    fixed_faithfulness: float
    excluded: bool
    first_token_accuracy: float
    shared_first_tokens: float
    scores: dict[Readout, float]
    answer_mean_scores: dict[Readout, float]
    literal_cel_score: float | None
    anchored_scores: dict[float, float]
    answer_prior: float | None


def score(ranks: list[int]) -> float:
    return -median_log_rank(ranks)


def summarize(
    everything: RelationMeasurement, correct: RelationMeasurement, relation: Relation, fixed_beta: float
) -> RelationSummary:
    """Score the gold-correct rows. Accuracy and answer-token sharing describe all rows."""
    rows, lens = correct.lre.rows, correct.lens.rows
    targets = [row.target_id for row in rows]
    lens_targets = [row.target_id for row in lens]
    objects_per_token = Counter(token for _, token in {(row.object, row.gold_id) for row in everything.lre.rows})
    cells = [LreCell(layer=c.layer, beta=c.beta, faithfulness=c.faithfulness) for c in correct.lre.grid]
    by_cell = {(c.layer, c.beta): c for c in cells}
    priors = [row.answer_prior for row in lens if row.answer_prior is not None]
    literal = [row.literal_ranks[Readout.CEL] for row in lens if row.literal_ranks]
    return RelationSummary(
        domain=relation.domain,
        lre_rows=len(rows),
        lens_rows=len(lens),
        cardinality=len(rows) / len({row.object for row in rows}),
        faithfulness=correct.lre.faithfulness,
        kappa=cohen_kappa([row.prediction_id for row in rows], targets),
        selected=by_cell[correct.lre.best_layer, correct.lre.best_beta],
        reselected=max(cells, key=lambda c: c.faithfulness),
        fixed_faithfulness=by_cell[correct.lens.layer, fixed_beta].faithfulness,
        excluded=correct.excluded,
        first_token_accuracy=float(np.mean([row.target_id == row.gold_id for row in everything.lre.rows])),
        shared_first_tokens=float(np.mean([objects_per_token[token] > 1 for token in targets])),
        scores={readout: score([row.ranks[readout] for row in lens]) for readout in Readout},
        answer_mean_scores={
            readout: -answer_mean_log_rank([row.ranks[readout] for row in lens], lens_targets) for readout in Readout
        },
        literal_cel_score=score(literal) if literal else None,
        anchored_scores={beta: score([row.anchored_ranks[beta] for row in lens]) for beta in lens[0].anchored_ranks},
        answer_prior=float(np.mean(priors)) if priors else None,
    )


def fact_correlation(correct: RelationMeasurement) -> Correlation:
    """Correlate the two ranks of each fact that is gold-correct in both contexts."""
    lre_ranks: dict[tuple[str, str], deque[int]] = defaultdict(deque)
    for row in correct.lre.rows:
        lre_ranks[row.subject, row.object].append(row.rank)
    pairs = [
        (row.ranks[Readout.CEL], lre_ranks[row.subject, row.object].popleft())
        for row in correct.lens.rows
        if lre_ranks[row.subject, row.object]
    ]
    return spearman([a for a, _ in pairs], [b for _, b in pairs])
