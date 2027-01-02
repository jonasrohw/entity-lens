"""Checks of the released artifacts and of the claims that the paper derives from them."""

from __future__ import annotations

import pytest

from entity_lens import answers, data, paper_values, storage
from entity_lens.config import Project
from entity_lens.records import Readout, read
from entity_lens.report import LENSES, PaperResults

# The paper's last digit differs here; docs/reproduction.md explains both.
KNOWN_DIFFERENCES = {
    "swap.averages.primary.contrasts.foreign_minus_own.high": "-21.0",
    "benchmarks.pythia6_9b.lre.corrected.nel.rho": "0.77",
}


@pytest.fixture(scope="module")
def released() -> PaperResults:
    return read(Project().artifacts / "paper" / "results.json", PaperResults)


def test_printed_values(released: PaperResults) -> None:
    rows = paper_values.comparisons(Project(), released)
    different = [row for row in rows if row.status != "match"]
    assert {row.entry.result: f"{row.reproduced:.{row.entry.digits}f}" for row in different} == KNOWN_DIFFERENCES


def test_lens_claims(released: PaperResults) -> None:
    for model in released.models.values():
        best = max((model.correlations[lens] for lens in LENSES), key=lambda c: c.rho)
        assert best.p < 0.01
        assert all(model.correlations[lens].rho > 0.53 for lens in LENSES)
    assert all(layer[lens].p < 0.002 for layer in released.layer_sweep.values() for lens in LENSES)
    for key in ("gptj", "qwen3_8b_base"):
        assert released.models[key].nel_minus_logit.low < 0 < released.models[key].nel_minus_logit.high
    significant = {k for k, m in released.models.items() if all(m.fixed_lre[lens].p < 0.05 for lens in LENSES)}
    assert significant == {"olmo3_7b", "gptj", "pythia6_9b", "mistral7b"}


def test_bear_and_scale_claims(released: PaperResults) -> None:
    for key in released.models:
        bear = released.benchmarks[key]["bear"]
        assert bear.kappa_relations in {48, 49}
        assert all(bear.corrected[lens].p < 0.001 for lens in LENSES)
    for key in Project().experiments.scale.models:
        for benchmark in released.benchmarks[key].values():
            assert all(benchmark.corrected[lens].p < 0.0155 for lens in LENSES)
        assert released.benchmarks[key]["lre"].kappa_relations == 26
        assert released.benchmarks[key]["bear"].kappa_relations in {48, 49}


def test_bear_relations_are_complete() -> None:
    relations = data.bear_relations(storage.bear_directory(Project()))
    assert len(relations) == 49
    assert {len(relation.samples) for relation in relations} == {150}


def test_answers_belong_to_the_measurements() -> None:
    """The answers were generated in a separate run; their first token has to be the measured target."""
    project = Project()
    saved = answers.load(project, "qwen3_0_6b_base")
    equal = total = 0
    for name, measurement in storage.load_bear(project, "qwen3_0_6b_base").items():
        rows = measurement.lens.rows
        equal += sum(a.first_id == r.target_id for a, r in zip(saved.units[f"bear/{name}/lens"], rows, strict=True))
        total += len(rows)
        assert set(rows[0].ranks) == set(Readout)
    assert equal / total > 0.995
