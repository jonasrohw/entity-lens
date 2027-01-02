"""Compare every number printed in the paper with the value computed from the artifacts."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from entity_lens.config import Frozen, Project
from entity_lens.report import PaperResults

Value = float | int | str


class PrintedValue(Frozen):
    """`result` is a dotted path into the results. `percent` marks fractions that the paper prints in percent."""

    result: str
    printed: Value
    digits: int | None = None
    percent: bool = False
    location: str


class PaperValues(Frozen):
    values: tuple[PrintedValue, ...]


class Comparison(Frozen):
    entry: PrintedValue
    reproduced: Value | None
    status: str


def flatten(value: object, path: str = "") -> Iterator[tuple[str, Value]]:
    if isinstance(value, dict):
        for key, item in value.items():
            yield from flatten(item, f"{path}.{key}" if path else str(key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from flatten(item, f"{path}.{index}")
    elif isinstance(value, int | float | str):
        yield path, value


def compare(value: Value | None, entry: PrintedValue) -> Comparison:
    """Values match when they agree at the printed precision."""
    if value is None:
        return Comparison(entry=entry, reproduced=None, status="missing")
    if isinstance(value, str) or isinstance(entry.printed, str):
        return Comparison(entry=entry, reproduced=value, status="match" if value == entry.printed else "differs")
    shown = 100 * value if entry.percent else value
    if entry.digits is None:
        equal = shown == entry.printed
    else:
        equal = f"{shown:.{entry.digits}f}" == f"{entry.printed:.{entry.digits}f}"
    return Comparison(entry=entry, reproduced=shown, status="match" if equal else "differs")


def comparisons(project: Project, results: PaperResults) -> list[Comparison]:
    values = dict(flatten(results.model_dump(mode="json")))
    expected = PaperValues.model_validate(project.load("paper_values")).values
    return [compare(values.get(entry.result), entry) for entry in expected]


def markdown(rows: list[Comparison]) -> str:
    def show(value: Value | None) -> str:
        return f"{value:.6g}" if isinstance(value, float) else str(value)

    matched = sum(row.status == "match" for row in rows)
    lines = [
        f"{matched} of {len(rows)} printed values match the reproduction.",
        "",
        "| Result | Location | Paper | Reproduced | Status |",
        "|---|---|---:|---:|---|",
    ]
    lines += [
        f"| `{r.entry.result}` | {r.entry.location} | {show(r.entry.printed)} | {show(r.reproduced)} | {r.status} |"
        for r in rows
    ]
    return "\n".join(lines) + "\n"


def write(project: Project, results: PaperResults, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    values = dict(flatten(results.model_dump(mode="json")))
    (directory / "values.json").write_text(json.dumps(values, indent=1, ensure_ascii=False) + "\n")
    path = directory / "comparison.md"
    path.write_text(markdown(comparisons(project, results)))
    return path
