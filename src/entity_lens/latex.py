"""LaTeX sources of the paper's tables. Captions and headers come from `configs/tables.toml`."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import Field

from entity_lens import lens_variants
from entity_lens.config import Frozen, Project
from entity_lens.records import Readout
from entity_lens.report import LENSES, PaperResults
from entity_lens.statistics import Correlation, Interval

MIDRULE = r"\midrule"
SIGNIFICANCE = 0.05
CONDITIONS = ("own", "foreign", "neutral", "anchor")


class TableSpec(Frozen):
    label: str
    caption: str
    columns: str
    header: str
    labels: dict[str, str] = Field(default_factory=dict)


def escape(text: str) -> str:
    return text.replace("_", r"\_")


def number(value: float | None, digits: int, *, bold: bool = False, phantom: bool = False) -> str:
    if value is None:
        return "--"
    text = f"{value:.{digits}f}"
    sign = r"\phantom{-}" if phantom and value >= 0 else ""
    return f"${sign}" + (rf"\mathbf{{{text}}}" if bold else text) + "$"


def p_value(value: float | None) -> str:
    if value is None or value >= 0.001:
        return number(value, 3)
    mantissa, exponent = f"{value:.2e}".split("e")
    return rf"${mantissa}\times10^{{{int(exponent)}}}$"


def best(correlations: Sequence[Correlation], digits: int, *, phantom: bool = False) -> str:
    """Cells of one comparison with its highest correlation in bold."""
    values = [c.rho for c in correlations]
    highest = max((v for v in values if v is not None), default=None)
    return " & ".join(number(v, digits, bold=v == highest, phantom=phantom) for v in values)


def interval(value: Interval, digits: int, scale: float = 1) -> str:
    return rf"$[{scale * value.low:.{digits}f}, {scale * value.high:.{digits}f}]$"


def table(spec: TableSpec, rows: Sequence[str]) -> str:
    return "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering",
            r"\small",
            r"\begin{tabular}{" + spec.columns + "}",
            r"\toprule",
            spec.header + r" \\",
            MIDRULE,
            *[row if row == MIDRULE else row + r" \\" for row in rows],
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{" + spec.caption + "}",
            r"\label{" + spec.label + "}",
            r"\end{table}",
            "",
        ]
    )


def relations(project: Project, results: PaperResults, _: TableSpec) -> list[str]:
    ordered = sorted(results.relations.items(), key=lambda item: -item[1].faithfulness)
    years = project.protocol.years.relations
    return [
        f"{escape(name)}{r'$^{\dagger}$' if name in years else ''} & {s.cardinality:.1f} & {s.faithfulness:.2f} & "
        + number(s.scores[Readout.CEL], 2)
        for name, s in ordered
    ]


def prominence(_: Project, results: PaperResults, __: TableSpec) -> list[str]:
    ordered = sorted(results.prominence.items(), key=lambda item: -item[1].prominence)
    return [f"{escape(name)} & {r.prominence:.2f} & {r.lens_hit_rate:.2f} & {r.rows}" for name, r in ordered]


def reference_sets(_: Project, results: PaperResults, spec: TableSpec) -> list[str]:
    rows = []
    for arm, label in spec.labels.items():
        group = results.reference_sets.arms[arm]["answer"]
        cells = [f"{group.log_rank[lens]:.2f}" for lens in LENSES] + [f"{group.answer_rank[lens]:g}" for lens in LENSES]
        rows.append(" & ".join([label, *cells]))
    return rows


def swap(_: Project, results: PaperResults, spec: TableSpec) -> list[str]:
    comparisons = {name: domain.comparison for name, domain in results.swap.domains.items()}
    rows = []
    for name, comparison in {**comparisons, "average": results.swap.averages["primary"]}.items():
        change = comparison.contrasts["foreign_minus_own"]
        cells = [f"{100 * comparison.rates[condition]:.1f}" for condition in CONDITIONS]
        cells.append(f"{number(100 * change.estimate, 1)} {interval(change, 1, 100)}")
        rows.append(" & ".join([spec.labels[name], str(comparison.subjects), *cells]))
    return [*rows[:-1], MIDRULE, rows[-1]]


def readouts(_: Project, results: PaperResults, __: TableSpec) -> list[str]:
    return [
        f"{m.label} & {best([m.correlations[r] for r in Readout], 4, phantom=True)} & "
        + number(m.attribute_rate.rho, 4, phantom=True)
        for m in results.models.values()
    ]


def bear(_: Project, results: PaperResults, __: TableSpec) -> list[str]:
    return [
        f"{model.label} & {best([results.benchmarks[key]['bear'].corrected[r] for r in Readout], 3)}"
        for key, model in results.models.items()
    ]


def scale(project: Project, results: PaperResults, _: TableSpec) -> list[str]:
    rows = []
    for key in project.experiments.scale.models:
        benchmarks = results.benchmarks[key]
        cells = [best([benchmarks[dataset].corrected[lens] for lens in LENSES], 3) for dataset in ("lre", "bear")]
        accuracy = number(100 * benchmarks["lre"].first_token_accuracy, 1)
        rows.append(" & ".join([project.models.get(key).label, accuracy, *cells]))
    return rows


def lens_layers(_: Project, results: PaperResults, spec: TableSpec) -> list[str]:
    return [
        f"{spec.labels[lens]} & {best([layer[lens] for layer in results.layer_sweep.values()], 3)}" for lens in LENSES
    ]


def fixed_lre(_: Project, results: PaperResults, __: TableSpec) -> list[str]:
    def cell(correlation: Correlation) -> str:
        significant = correlation.p is not None and correlation.p < SIGNIFICANCE
        return number(correlation.rho, 3) + ("" if significant else r"$^{\text{n.s.}}$")

    return [" & ".join([m.label, *(cell(m.fixed_lre[lens]) for lens in LENSES)]) for m in results.models.values()]


def generic_answers(project: Project, results: PaperResults, _: TableSpec) -> list[str]:
    main, held_out = (
        [
            f"{project.models.get(key).label} & {number(m.correlation.estimate, 2)} & {interval(m.correlation, 2)} & "
            f"{100 * m.wins_generic:.0f} & {100 * m.wins_rare:.0f} & {m.weak_token_wins}/{m.weak_token_facts}"
            for key, m in results.generic_answers[name].models.items()
        ]
        for name in ("main_nel", "held_out_nel")
    )
    return [*main, MIDRULE, *held_out]


def corpus(_: Project, results: PaperResults, spec: TableSpec) -> list[str]:
    return [
        f"{spec.labels[name]} & {number(c.rho, 4, phantom=True)} & {p_value(c.p)}" for name, c in results.corpus.items()
    ]


def prompt_variants(project: Project, results: PaperResults, _: TableSpec) -> list[str]:
    def shown(prompt: str) -> str:
        return escape(prompt).replace("\n", r"\textbackslash n").replace("{}", r"\{s\}")

    return [
        rf"\texttt{{{shown(variant.prompt)}}} & {number(results.prompt_variants[variant.name].rho, 4, phantom=True)}"
        for variant in lens_variants.prompt_variants(project)[1]
    ]


TABLES: dict[str, Callable[[Project, PaperResults, TableSpec], list[str]]] = {
    "relations": relations,
    "prominence": prominence,
    "reference_sets": reference_sets,
    "swap": swap,
    "readouts": readouts,
    "bear": bear,
    "scale": scale,
    "lens_layers": lens_layers,
    "fixed_lre": fixed_lre,
    "generic_answers": generic_answers,
    "corpus": corpus,
    "prompt_variants": prompt_variants,
}


def write_all(project: Project, results: PaperResults, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, settings in project.load("tables").items():
        spec = TableSpec.model_validate(settings)
        (directory / f"{name}.tex").write_text(table(spec, TABLES[name](project, results, spec)))
