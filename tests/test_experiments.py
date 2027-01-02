from __future__ import annotations

import pytest

from conftest import SWAP_PAIRS, swap_subjects
from entity_lens import answers, lens_variants, prominence, storage, swap
from entity_lens.answers import Answer
from entity_lens.config import Project
from entity_lens.modeling import LanguageModel
from entity_lens.records import Readout, read
from entity_lens.reference_sets import ReferenceSetResult


def test_variants_with_the_main_setting_repeat_the_main_ranks(complete: Project) -> None:
    model, variants = lens_variants.prompt_variants(complete)
    main = storage.load_measurements(complete, model)
    for name, record in lens_variants.load(complete, model, variants[0]).items():
        for lens in (Readout.CEL, Readout.NEL):
            assert record.ranks[lens] == tuple(row.ranks[lens] for row in main[name].lens.rows)


def test_layer_variants_change_only_the_layer(complete: Project) -> None:
    model, variants = lens_variants.layer_variants(complete)
    assert [v.layer for v in variants] == [1, 3]
    assert {v.prompt for v in variants} == {"{} is known for"}
    records = lens_variants.load(complete, model, variants[0]).values()
    assert {record.layer for record in records} == {1}


def test_reference_sets(complete: Project) -> None:
    result = read(complete.artifacts / "reference_sets" / "olmo3_7b.json", ReferenceSetResult)
    assert set(result.arms) == {"other", "cross", "mixed", "answer"}
    assert result.n_answer_gold == len(result.groups["answer"]) + 2
    assert result.n_rows == sum(map(len, result.groups.values())) + 4
    subjects = {subject for group in result.groups.values() for subject in group}
    for arm in result.arms.values():
        assert len(arm.references) == 2
        assert len(arm.subtracted_top) == 10
        assert set(arm.target_ranks["cel"]) == set(arm.answer_ranks["nel"]) == subjects
    assert not subjects & {*result.arms["answer"].references, *result.arms["other"].references}


def test_distinctive_words_and_matching() -> None:
    settings = Project().experiments.prominence
    words = prominence.distinctive_words("Johann Georg Kant", "Immanuel Kant", settings)
    assert words == {"johann", "georg"}
    assert prominence.distinctive_words("The Joker", "Batman", settings) == {"joker"}
    assert prominence.mentions(" he fought the joker", {"joker"})
    assert prominence.lens_hit(("Jok", "x"), {"joker"}, settings)
    assert not prominence.lens_hit(("jo", "x"), {"joker"}, settings)


def test_prominence_uses_the_rows_it_is_given(complete: Project) -> None:
    measurements = storage.load_measurements(complete, "olmo3_7b")
    result = prominence.evaluate(complete, measurements)
    assert set(result) == set(complete.experiments.prominence.relations)
    assert result["country_capital_city"].rows == 8
    assert all(0 <= r.prominence <= 1 for r in result.values())


@pytest.mark.parametrize(
    ("line", "ended", "expected"),
    [("Paris", True, True), ("  PARIS. ", True, True), ("Paris", False, False), ("Paris, France", True, False)],
)
def test_answer_matching(line: str, *, ended: bool, expected: bool) -> None:
    assert Answer(first_id=0, line=line, ended=ended).matches("Paris") is expected


def test_answers_start_with_the_measured_targets(complete: Project, loaded: LanguageModel) -> None:
    """Greedy generation has to use the same prompts as the measurements: its first token is the target."""
    units = answers.prompt_units(complete, "olmo3_7b")
    assert len(units) == 2 * (9 + 4 + 1) + 2
    completed = answers.complete(loaded, units, max_new_tokens=2, batch_size=4)
    assert {unit: len(rows) for unit, rows in completed.items()} == {unit: len(rows) for unit, rows in units.items()}
    measurements = storage.load_measurements(complete, "olmo3_7b")
    for name, measurement in measurements.items():
        for side, rows in (("lre", measurement.lre.rows), ("lens", measurement.lens.rows)):
            assert [a.first_id for a in completed[f"lre/{name}/{side}"]] == [row.target_id for row in rows]


def test_swap_measurement(complete: Project) -> None:
    measurement = swap.load(complete)["countries"]
    assert measurement.subjects == tuple(list(SWAP_PAIRS)[3:])
    assert measurement.cyclic_donors == (1, 0, 3, 4, 2)
    assert all(measurement.splits[i] == measurement.splits[j] for i, j in enumerate(measurement.wrong_donors))
    assert set(measurement.checks) == {"capital", "currency", "neutral"}
    for direction in measurement.directions:
        assert set(direction.predictions) == set(complete.swap.betas)
        for conditions in direction.predictions.values():
            assert set(conditions) == set(swap.CONDITIONS)


def test_wrong_donors_prefer_different_answers() -> None:
    rows = swap.scored(swap_subjects())
    targets = [[1, 1, 1, 1, 2], [3, 3, 3, 3, 4]]
    donors = swap.wrong_donors(rows, targets)
    assert donors[2] == donors[3] == 4
    assert donors[0] == 1
