from __future__ import annotations

import json
from pathlib import Path

import pytest
from transformers import PreTrainedTokenizerFast

from entity_lens import figures, latex, modeling, paper_values, report
from entity_lens.config import Project
from entity_lens.records import Readout
from entity_lens.report import PaperResults
from entity_lens.statistics import Correlation


@pytest.fixture(scope="module")
def results(complete: Project, tokenizer: PreTrainedTokenizerFast) -> PaperResults:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(modeling, "load_tokenizer", lambda *args, **kwargs: tokenizer)
        return report.build(complete)


def test_report_covers_every_analysis(results: PaperResults) -> None:
    assert list(results.models) == ["olmo3_7b", "qwen3_8b_base"]
    assert set(results.benchmarks) == {"olmo3_7b", "qwen3_8b_base", "qwen3_0_6b_base"}
    assert results.dataset_relations == 10
    assert results.entity_relations == 9
    assert sum(results.controls.domain_counts.values()) == len(results.relations)
    assert set(results.layer_sweep) == {1, 2, 3}
    assert results.layer_sweep[2][Readout.NEL] == results.models["olmo3_7b"].correlations[Readout.NEL]
    assert results.swap.domains["countries"].comparison.subjects == 3
    assert results.swap.api_cost_usd == pytest.approx((8 * 0.75 + 2 * 0.075 + 7 * 3.75) / 1e6)


def test_report_keeps_only_gold_correct_rows(results: PaperResults, complete: Project) -> None:
    """The fixture marks every seventh answer as wrong."""
    assert results.relations["name_gender"].lens_rows == 18
    assert results.relations["country_capital_city"].lens_rows == 7


def test_tables_and_figure(results: PaperResults, complete: Project, tmp_path: Path) -> None:
    latex.write_all(complete, results, tmp_path)
    assert {path.stem for path in tmp_path.glob("*.tex")} == set(latex.TABLES) == set(complete.load("tables"))
    relations = (tmp_path / "relations.tex").read_text()
    assert r"\label{tab:relations}" in relations
    assert r"country\_largest\_city$^{\dagger}$" in relations
    figures.agreement(complete, results, tmp_path / "figure.pdf")
    assert (tmp_path / "figure.pdf").read_bytes().startswith(b"%PDF")


def test_comparison_reports_missing_values(results: PaperResults, complete: Project, tmp_path: Path) -> None:
    comparison = paper_values.write(complete, results, tmp_path).read_text()
    assert "printed values match" in comparison
    assert "| missing |" in comparison
    values = json.loads((tmp_path / "values.json").read_text())
    assert values["models.olmo3_7b.correlations.cel.rho"] == results.models["olmo3_7b"].correlations[Readout.CEL].rho


@pytest.mark.parametrize(
    ("value", "printed", "digits", "percent", "status"),
    [
        (0.73546, 0.7355, 4, False, "match"),
        (0.7346, 0.7355, 4, False, "differs"),
        (0.8639, 86.4, 1, True, "match"),
        (0.45, 45, 0, True, "match"),
        (3, 3, None, False, "match"),
        ("a", "a", None, False, "match"),
        ("a", "b", None, False, "differs"),
        (None, 1, None, False, "missing"),
    ],
)
def test_compare_rules(
    value: paper_values.Value | None, printed: paper_values.Value, digits: int | None, *, percent: bool, status: str
) -> None:
    entry = paper_values.PrintedValue(result="x", printed=printed, digits=digits, percent=percent, location="y")
    assert paper_values.compare(value, entry).status == status


def test_latex_formatting() -> None:
    assert latex.number(0.5, 2, phantom=True) == r"$\phantom{-}0.50$"
    assert latex.number(-0.5, 2, bold=True) == r"$\mathbf{-0.50}$"
    assert latex.number(None, 2) == "--"
    assert latex.p_value(0.0123) == "$0.012$"
    assert latex.p_value(8.24e-6) == r"$8.24\times10^{-6}$"
    first, second = Correlation(rho=0.1, p=0.5, n=3), Correlation(rho=0.2, p=0.5, n=3)
    assert latex.best([first, second], 1) == r"$0.1$ & $\mathbf{0.2}$"
    assert figures.scientific(8.24e-6) == r"8.2 \times 10^{-6}"
