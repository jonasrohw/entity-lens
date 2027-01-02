"""Every number of the paper, computed from the saved artifacts on the gold-correct rows."""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from entity_lens import (
    answers,
    data,
    generic_answers,
    lens_variants,
    modeling,
    prominence,
    storage,
    swap_report,
    wikipedia,
)
from entity_lens.config import ExperimentsConfig, Project
from entity_lens.data import Relation
from entity_lens.generic_answers import GenericAnswers
from entity_lens.prominence import RelationProminence
from entity_lens.records import LensRow, Readout, Record, RelationMeasurement, read
from entity_lens.reference_sets import ReferenceSetResult
from entity_lens.statistics import (
    Correlation,
    Interval,
    difference_interval,
    held_out_selection_rate,
    leave_one_group_out,
    median_log_rank,
    ols_residuals,
    partial_spearman,
    spearman,
    summarize_range,
)
from entity_lens.summary import RelationSummary, fact_correlation, score, summarize
from entity_lens.swap_report import SwapResult
from entity_lens.tokens import first_object_token, trailing_space

Summaries = dict[str, RelationSummary]
Measurements = dict[str, RelationMeasurement]
Counts = NDArray[np.float64]
LENSES = (Readout.CEL, Readout.NEL)


class Loaded(NamedTuple):
    """One model on one dataset: all rows, the gold-correct rows and their summaries for eligible relations."""

    everything: Measurements
    correct: Measurements
    summaries: Summaries


class Benchmark(Record):
    """Chance-corrected comparison: kappa against lens scores averaged per answer token."""

    relations: int
    kappa_relations: int
    first_token_accuracy: float
    shared_first_tokens: float
    raw: dict[Readout, Correlation]
    corrected: dict[Readout, Correlation]


class ModelResult(Record):
    label: str
    newline: bool
    lens_layer: int
    relations: int
    lens_rows: int
    correlations: dict[Readout, Correlation]
    attribute_rate: Correlation
    nel_minus_cel: Interval
    nel_minus_logit: Interval
    differential_minus_logit: float
    fixed_lre: dict[Readout, Correlation]


class LensComparison(Record):
    """Averages over models on the relations that every model shares."""

    relations: int
    nel: float
    logit_lens: float
    nel_minus_logit: Interval
    nel_above_cel: int
    intervals_with_zero: int


class Controls(Record):
    cardinality_faithfulness: Correlation
    cardinality_lens: Correlation
    partial_cardinality: Correlation
    prior_faithfulness: Correlation
    prior_lens: Correlation
    partial_prior: Correlation
    partial_both: Correlation
    domain_counts: dict[str, int]
    held_out_domain_range: tuple[float, float, float]
    residuals: dict[str, float]
    residual_cardinality: Correlation


class Selection(Record):
    """LRE cells chosen on all rows, and what changes when they are chosen on gold-correct rows."""

    layers: dict[int, int]
    reselected_layers: dict[int, int]
    reselected: dict[Readout, Correlation]


class ReferenceArm(Record):
    """Medians over the gold-correct subjects of a group. `answer_rank` is zero-based."""

    log_rank: dict[str, float]
    answer_rank: dict[str, float]


class ReferenceSets(Record):
    rows: int
    answer_gold: int
    answer_target: int
    tested: dict[str, int]
    arms: dict[str, dict[str, ReferenceArm]]
    monotone: int
    subtracted_top: tuple[str, ...]


class Collapse(Record):
    above_threshold: int
    rates: dict[str, float]
    weak_token_objects: int
    weak_token_relation_objects: int


class WeakToken(Record):
    """Gold-correct facts of the weak-token relation, and how often the LRE decodes the weak token."""

    facts: int
    decoded: int
    faithfulness: float
    kappa: float | None


class NumericObjects(Record):
    tokens: tuple[str, ...]
    faithfulness: dict[str, float]
    correlation: Correlation


class Anchored(Record):
    in_sample: dict[float, Correlation]
    held_out_win_rate: float | None


class FactLevel(Record):
    correlations: dict[str, Correlation]
    defined_range: tuple[float, float, float]


class RankExample(Record):
    target: str
    nel: int
    logit_lens: int


class Examples(Record):
    top_tokens: dict[str, tuple[str, ...]]
    ranks: dict[str, RankExample]


class PaperResults(Record):
    dataset_relations: int
    entity_relations: int
    rows_per_relation: tuple[int, int]
    models: dict[str, ModelResult]
    benchmarks: dict[str, dict[str, Benchmark]]
    lens_comparison: LensComparison
    generic_answers: dict[str, GenericAnswers]
    relations: Summaries
    controls: Controls
    selection: Selection
    layer_sweep: dict[int, dict[Readout, Correlation]]
    prompt_variants: dict[str, Correlation]
    corpus: dict[str, Correlation]
    prominence: dict[str, RelationProminence]
    prominence_correlation: Correlation
    reference_sets: ReferenceSets
    facts: FactLevel
    collapse: Collapse
    weak_tokens: dict[str, WeakToken]
    numeric_objects: NumericObjects
    anchored: Anchored
    examples: Examples
    swap: SwapResult


def load(
    project: Project, relations: Mapping[str, Relation], everything: Measurements, correct: Measurements
) -> Loaded:
    settings = project.experiments
    summaries = {}
    for name in sorted(everything):
        sides = correct[name]
        if sides.excluded or min(len(sides.lre.rows), len(sides.lens.rows)) < settings.answer_filter.min_rows:
            continue
        summaries[name] = summarize(everything[name], sides, relations[name], settings.fixed_lre.beta)
    return Loaded(everything, correct, summaries)


def faithfulness(summaries: Summaries) -> list[float]:
    return [s.faithfulness for s in summaries.values()]


def scores(summaries: Summaries, readout: Readout) -> list[float]:
    return [s.scores[readout] for s in summaries.values()]


def benchmark(loaded: Loaded, years: frozenset[str]) -> Benchmark:
    summaries = {name: s for name, s in loaded.summaries.items() if name not in years}
    defined = {name: s for name, s in loaded.summaries.items() if s.kappa is not None}
    return Benchmark(
        relations=len(loaded.summaries),
        kappa_relations=len(defined),
        first_token_accuracy=float(np.mean([s.first_token_accuracy for s in summaries.values()])),
        shared_first_tokens=float(np.median([s.shared_first_tokens for s in loaded.summaries.values()])),
        raw={r: spearman(scores(loaded.summaries, r), faithfulness(loaded.summaries)) for r in Readout},
        corrected={
            r: spearman([s.answer_mean_scores[r] for s in defined.values()], [s.kappa or 0 for s in defined.values()])
            for r in Readout
        },
    )


def attribute_rate(project: Project, key: str, loaded: Loaded) -> Correlation:
    """Mean attribute rate of the gold-correct rows. Undefined rates count as zero."""
    rates = read(
        wikipedia.attribute_rates_path(project, wikipedia.load_config(project), key), wikipedia.AttributeRates
    ).relations
    means = []
    for name in loaded.summaries:
        kept = Counter((row.subject, row.object) for row in loaded.correct[name].lens.rows)
        means.append(float(np.mean([r.rate or 0 for r in rates[name].rows if (r.subject, r.object) in kept])))
    return spearman(means, faithfulness(loaded.summaries))


def model_result(project: Project, key: str, loaded: Loaded) -> ModelResult:
    spec, summaries = project.models.get(key), loaded.summaries
    faithful, fixed = faithfulness(summaries), [s.fixed_faithfulness for s in summaries.values()]
    correlations = {readout: spearman(scores(summaries, readout), faithful) for readout in Readout}

    def nel_minus(other: Readout) -> Interval:
        pair = (scores(summaries, Readout.NEL), scores(summaries, other), faithful)
        return difference_interval([pair], **project.experiments.bootstrap.model_dump())

    return ModelResult(
        label=spec.label,
        newline=spec.newline_prefix,
        lens_layer=spec.lens_layer,
        relations=len(summaries),
        lens_rows=sum(s.lens_rows for s in summaries.values()),
        correlations=correlations,
        attribute_rate=attribute_rate(project, key, loaded),
        nel_minus_cel=nel_minus(Readout.CEL),
        nel_minus_logit=nel_minus(Readout.LOGIT_LENS),
        differential_minus_logit=(correlations[Readout.DIFFERENTIAL_LOGIT_LENS].rho or 0)
        - (correlations[Readout.LOGIT_LENS].rho or 0),
        fixed_lre={readout: spearman(scores(summaries, readout), fixed) for readout in LENSES},
    )


def lens_comparison(
    models: Mapping[str, Loaded], results: Mapping[str, ModelResult], settings: ExperimentsConfig
) -> LensComparison:
    common = sorted(set.intersection(*(set(loaded.summaries) for loaded in models.values())))
    shared = [{name: loaded.summaries[name] for name in common} for loaded in models.values()]

    def average(readout: Readout) -> float:
        return float(np.mean([spearman(scores(s, readout), faithfulness(s)).rho for s in shared]))

    return LensComparison(
        relations=len(common),
        nel=average(Readout.NEL),
        logit_lens=average(Readout.LOGIT_LENS),
        nel_minus_logit=difference_interval(
            [(scores(s, Readout.NEL), scores(s, Readout.LOGIT_LENS), faithfulness(s)) for s in shared],
            **settings.bootstrap.model_dump(),
        ),
        nel_above_cel=sum(r.nel_minus_cel.estimate > 0 for r in results.values()),
        intervals_with_zero=sum(r.nel_minus_cel.low <= 0 <= r.nel_minus_cel.high for r in results.values()),
    )


def controls(summaries: Summaries, settings: ExperimentsConfig, years: frozenset[str]) -> Controls:
    lens, faithful = scores(summaries, Readout.CEL), faithfulness(summaries)
    cardinality = [s.cardinality for s in summaries.values()]
    prior = [s.answer_prior or 0 for s in summaries.values()]
    domains = [s.domain for s in summaries.values()]
    config = settings.residuals
    kept = {n: s for n, s in summaries.items() if not (config.exclude_year_relations and n in years)}
    residuals = ols_residuals(
        [
            s.literal_cel_score if n in config.literal_scoring and s.literal_cel_score else s.scores[Readout.CEL]
            for n, s in kept.items()
        ],
        faithfulness(kept),
    )
    return Controls(
        cardinality_faithfulness=spearman(cardinality, faithful),
        cardinality_lens=spearman(cardinality, lens),
        partial_cardinality=partial_spearman(lens, faithful, [cardinality]),
        prior_faithfulness=spearman(prior, faithful),
        prior_lens=spearman(prior, lens),
        partial_prior=partial_spearman(lens, faithful, [prior]),
        partial_both=partial_spearman(lens, faithful, [cardinality, prior]),
        domain_counts=dict(Counter(domains)),
        held_out_domain_range=summarize_range(leave_one_group_out(lens, faithful, domains)),
        residuals=dict(sorted(zip(kept, residuals.tolist(), strict=True), key=lambda item: item[1])),
        residual_cardinality=spearman([s.cardinality for s in kept.values()], residuals.tolist()),
    )


def selection(summaries: Summaries) -> Selection:
    best = [s.reselected for s in summaries.values()]
    return Selection(
        layers=dict(sorted(Counter(s.selected.layer for s in summaries.values()).items())),
        reselected_layers=dict(sorted(Counter(cell.layer for cell in best).items())),
        reselected={r: spearman(scores(summaries, r), [cell.faithfulness for cell in best]) for r in LENSES},
    )


def variant_correlations(
    project: Project, model: str, variant: lens_variants.Variant, loaded: Loaded, readouts: Sequence[Readout]
) -> dict[Readout, Correlation]:
    """Score a lens variant on the rows that are gold-correct in the main evaluation."""
    measured = lens_variants.load(project, model, variant)
    values: dict[Readout, list[float]] = {readout: [] for readout in readouts}
    for name in loaded.summaries:
        kept = {(row.subject, row.object) for row in loaded.correct[name].lens.rows}
        flags = [(row.subject, row.object) in kept for row in loaded.everything[name].lens.rows]
        for readout in readouts:
            ranks = measured[name].ranks[readout]
            values[readout].append(score([rank for rank, keep in zip(ranks, flags, strict=True) if keep]))
    return {readout: spearman(v, faithfulness(loaded.summaries)) for readout, v in values.items()}


def corpus_features(subject: Counts, obj: Counts, joint: Counts) -> dict[str, float]:
    values = {
        "subject": subject.mean(),
        "object": obj.mean(),
        "joint": joint.mean(),
        "mean_log_joint": np.log1p(joint).mean(),
        "log_mean_joint": np.log1p(joint.mean()),
        "forward": (joint / subject).mean(),
        "reverse": (joint / obj).mean(),
        "direction": (joint / subject - joint / obj).mean(),
        "micro_forward": joint.sum() / subject.sum(),
        "micro_reverse": joint.sum() / obj.sum(),
    }
    return {name: float(value) for name, value in values.items()}


def corpus_correlations(project: Project, loaded: Loaded) -> dict[str, Correlation]:
    """Frequencies of the gold-correct lens rows whose subject and object both occur in the corpus."""
    with (project.artifacts / "corpus" / "facts.csv").open(newline="") as handle:
        facts = {
            (r["relation"], r["subject"], r["object"]): [
                float(r[key]) for key in ("subject_count", "object_count", "cooccurrence")
            ]
            for r in csv.DictReader(handle)
        }
    features = []
    for name in loaded.summaries:
        rows = np.array([facts[name, r.subject, r.object] for r in loaded.correct[name].lens.rows])
        features.append(corpus_features(*rows[(rows[:, 0] > 0) & (rows[:, 1] > 0)].T))
    return {key: spearman([f[key] for f in features], faithfulness(loaded.summaries)) for key in features[0]}


def reference_sets(project: Project, loaded: Loaded) -> ReferenceSets:
    settings = project.experiments.reference_sets
    result = read(project.artifacts / "reference_sets" / f"{settings.model}.json", ReferenceSetResult)
    known = {row.subject for row in loaded.correct[settings.relation].lre.rows}
    groups = {name: [s for s in subjects if s in known] for name, subjects in result.groups.items()}
    arms = {
        arm: {
            group: ReferenceArm(
                log_rank={
                    lens: median_log_rank([ranks[s] for s in subjects]) for lens, ranks in r.target_ranks.items()
                },
                answer_rank={
                    lens: float(np.median([ranks[s] for s in subjects])) for lens, ranks in r.answer_ranks.items()
                },
            )
            for group, subjects in groups.items()
        }
        for arm, r in result.arms.items()
    }
    none, half, full = (result.arms[arm].answer_ranks["cel"] for arm in ("other", "mixed", "answer"))
    return ReferenceSets(
        rows=result.n_rows,
        answer_gold=result.n_answer_gold,
        answer_target=result.n_answer_target,
        tested={name: len(subjects) for name, subjects in groups.items()},
        arms=arms,
        monotone=sum(none[s] < half[s] < full[s] for s in groups["answer"]),
        subtracted_top=result.arms["answer"].subtracted_top,
    )


def collapse(project: Project, relations: Sequence[Relation]) -> Collapse:
    """Share of a relation's distinct objects that are lost when objects are cut to their first token."""
    settings = project.experiments.collapse
    spec = project.models.get(project.experiments.primary.model)
    tokenizer = modeling.load_tokenizer(spec, local_files_only=False)
    rates, objects = {}, {}
    for relation in relations:
        trailing = trailing_space(tokenizer, relation, spec, project.protocol.years)
        objects[relation.key] = {sample.object for sample in relation.samples}
        tokens = {first_object_token(tokenizer, obj, trailing_space=trailing) for obj in objects[relation.key]}
        rates[relation.key] = 1 - len(tokens) / len(objects[relation.key])
    weak = objects[settings.weak_token_relation]
    return Collapse(
        above_threshold=sum(rate > settings.threshold for rate in rates.values()),
        rates=rates,
        weak_token_objects=sum(obj.split()[0] == settings.weak_token for obj in weak),
        weak_token_relation_objects=len(weak),
    )


def weak_token(loaded: Loaded, settings: ExperimentsConfig) -> WeakToken:
    name = settings.collapse.weak_token_relation
    rows, summary = loaded.correct[name].lre.rows, loaded.summaries[name]
    ids = {row.target_id for row in rows if row.target == settings.collapse.weak_token}
    return WeakToken(
        facts=len(rows),
        decoded=sum(row.prediction_id in ids for row in rows),
        faithfulness=summary.faithfulness,
        kappa=summary.kappa,
    )


def numeric_objects(project: Project, loaded: Loaded, saved: answers.ModelAnswers) -> NumericObjects:
    """Replace the year relations by their scores without the space that separates digits from the prompt."""
    settings = project.experiments.numeric_objects
    tokenizer = modeling.load_tokenizer(project.models.get(settings.model), local_files_only=False)
    ids = tokenizer.encode(" " + settings.example_object, add_special_tokens=False)
    uncorrected = answers.restrict(storage.load_numeric_objects(project, settings.model), saved, "numeric")
    lens = {name: s.scores[Readout.CEL] for name, s in loaded.summaries.items()}
    faithful = {name: s.faithfulness for name, s in loaded.summaries.items()}
    for name, measurement in uncorrected.items():
        lens[name] = score([row.ranks[Readout.CEL] for row in measurement.lens.rows])
        faithful[name] = measurement.lre.faithfulness
    return NumericObjects(
        tokens=tuple(tokenizer.convert_ids_to_tokens(ids)),
        faithfulness={name: faithful[name] for name in uncorrected},
        correlation=spearman(list(lens.values()), list(faithful.values())),
    )


def anchored(summaries: Summaries, settings: ExperimentsConfig) -> Anchored:
    faithful = faithfulness(summaries)
    betas = next(iter(summaries.values())).anchored_scores
    candidates = {beta: [s.anchored_scores[beta] for s in summaries.values()] for beta in betas}
    config = settings.anchored
    return Anchored(
        in_sample={beta: spearman(values, faithful) for beta, values in candidates.items()},
        held_out_win_rate=held_out_selection_rate(
            candidates,
            scores(summaries, Readout.CEL),
            faithful,
            train_size=config.train_relations,
            splits=config.splits,
            seed=config.seed,
            min_distinct=config.min_distinct,
        ),
    )


def fact_level(loaded: Loaded) -> FactLevel:
    correlations = {name: fact_correlation(loaded.correct[name]) for name in loaded.summaries}
    return FactLevel(correlations=correlations, defined_range=summarize_range(correlations))


def examples(measurements: Measurements, settings: ExperimentsConfig) -> Examples:
    def row_of(relation: str, subject: str) -> LensRow:
        return next(row for row in measurements[relation].lens.rows if row.subject == subject)

    ranks = {}
    for relation, subject in settings.examples.ranks:
        row = row_of(relation, subject)
        ranks[subject] = RankExample(
            target=row.target, nel=row.ranks[Readout.NEL] + 1, logit_lens=row.ranks[Readout.LOGIT_LENS] + 1
        )
    return Examples(
        top_tokens={subject: row_of(r, subject).top_tokens[Readout.CEL] for r, subject in settings.examples.top_tokens},
        ranks=ranks,
    )


def generic(
    project: Project, models: Mapping[str, Loaded], priors: Mapping[str, Mapping[int, float]], lens: Readout
) -> GenericAnswers:
    eligible = {key: {name: loaded.correct[name] for name in loaded.summaries} for key, loaded in models.items()}
    return generic_answers.evaluate(eligible, priors, project.experiments, lens)


def build(project: Project) -> PaperResults:
    settings, years = project.experiments, project.protocol.years.relations
    directory, dataset = project.data / "relations", project.protocol.dataset
    everything = [data.load_relation(directory, name, dataset) for name in data.all_relation_names(dataset)]
    relations = {r.key: r for r in data.entity_relations(directory, dataset)}
    bear_relations = {r.key: r for r in data.bear_relations(storage.bear_directory(project))}
    saved = {spec.key: answers.load(project, spec.key) for spec in project.models.every}
    lre, bear = {}, {}
    for key, model_answers in saved.items():
        rows = storage.load_measurements(project, key)
        lre[key] = load(project, relations, rows, answers.restrict(rows, model_answers, "lre"))
        rows = storage.load_bear(project, key)
        bear[key] = load(project, bear_relations, rows, answers.restrict(rows, model_answers, "bear"))
    main = {spec.key: lre[spec.key] for spec in project.models.models}
    held_out = {spec.key: lre[spec.key] for spec in project.models.scale}
    priors = {key: generic_answers.token_priors(loaded.correct) for key, loaded in main.items()}
    shared_prior = dict.fromkeys(held_out, priors[settings.generic_answers.prior_model])
    results = {key: model_result(project, key, loaded) for key, loaded in main.items()}
    primary = lre[settings.primary.model]
    layer_model, layers = lens_variants.layer_variants(project)
    prompt_model, prompts = lens_variants.prompt_variants(project)
    prominent = prominence.evaluate(project, primary.correct)
    lens_layer = project.models.get(layer_model).lens_layer
    sweep = {v.layer: variant_correlations(project, layer_model, v, lre[layer_model], LENSES) for v in layers}
    sweep[lens_layer] = {readout: results[layer_model].correlations[readout] for readout in LENSES}
    counts = [n for loaded in main.values() for s in loaded.summaries.values() for n in (s.lre_rows, s.lens_rows)]
    return PaperResults(
        dataset_relations=len(everything),
        entity_relations=len(relations),
        rows_per_relation=(min(counts), max(counts)),
        models=results,
        benchmarks={key: {"lre": benchmark(lre[key], years), "bear": benchmark(bear[key], years)} for key in saved},
        lens_comparison=lens_comparison(main, results, settings),
        generic_answers={
            "main_nel": generic(project, main, priors, Readout.NEL),
            "main_cel": generic(project, main, priors, Readout.CEL),
            "held_out_nel": generic(project, held_out, shared_prior, Readout.NEL),
        },
        relations=primary.summaries,
        controls=controls(primary.summaries, settings, years),
        selection=selection(primary.summaries),
        layer_sweep=dict(sorted(sweep.items())),
        prompt_variants={
            v.name: variant_correlations(project, prompt_model, v, lre[prompt_model], [Readout.CEL])[Readout.CEL]
            for v in prompts
        },
        corpus=corpus_correlations(project, primary),
        prominence=prominent,
        prominence_correlation=spearman(
            [r.prominence for r in prominent.values()], [r.lens_hit_rate for r in prominent.values()]
        ),
        reference_sets=reference_sets(project, primary),
        facts=fact_level(primary),
        collapse=collapse(project, everything),
        weak_tokens={key: weak_token(loaded, settings) for key, loaded in lre.items()},
        numeric_objects=numeric_objects(project, primary, saved[settings.primary.model]),
        anchored=anchored(primary.summaries, settings),
        examples=examples(primary.everything, settings),
        swap=swap_report.evaluate(project, saved[project.swap.model]),
    )
