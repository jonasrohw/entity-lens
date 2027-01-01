"""When each lens predicts LRE faithfulness. Usage: analyze.py COLLECTED RESULTS_JSON [QWEN3_SCALE].

COLLECTED holds the output of collect.py. QWEN3_SCALE holds the per-relation JSON files of the Qwen3 scale sweep.
Facts count when the model's first answer token is the gold one, as in the paper's lens table.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from entity_lens import storage
from entity_lens.config import Project
from entity_lens.statistics import bootstrap_rho, median_log_rank, paired_difference_interval, spearman

LENSES = ("logit_lens", "differential_logit_lens", "nel", "cel")
PAIRS = (("nel", "logit_lens"), ("nel", "differential_logit_lens"), ("logit_lens", "differential_logit_lens"))
OLD_NAMES = dict(zip(LENSES, ("logit_lens", "differential_logit_lens", "raw_jacobian", "diff"), strict=True))
RESAMPLES, MIN_GROUP = 4000, 5
Scores = dict[str, dict[str, float]]


@dataclass
class Row:
    subject: str
    correct: bool
    reference: bool
    sharing: int
    ranks: dict[str, int]
    top: list[str]


@dataclass
class Relation:
    rows: list[Row]
    faithfulness: float


def sharing_counts(subjects: list[str], targets: list[int], references: list[str]) -> list[int]:
    answer = dict(zip(subjects, targets, strict=True))
    return [sum(answer[r] == t for r in references if r != s) for s, t in zip(subjects, targets, strict=True)]


def released(project: Project, model: str) -> dict[str, Relation]:
    relations = {}
    for name, saved in storage.load_measurements(project, model).items():
        if saved.year_audit and saved.year_audit.excluded:
            continue
        gold = {(r.subject, r.object): r.gold_id for r in saved.lre.rows}
        refs = [s.subject for s in saved.lens.split.references]
        rows = saved.lens.rows
        counts = sharing_counts([r.subject for r in rows], [r.target_id for r in rows], refs)
        hits = [r.hit for r in saved.lre.rows if r.target_id == r.gold_id]
        relations[name] = Relation(
            [
                Row(
                    r.subject,
                    r.target_id == gold[r.subject, r.object],
                    r.subject in refs,
                    n,
                    {k.value: v for k, v in r.ranks.items()},
                    [t for k, v in r.top_tokens.items() if k.value == "logit_lens" for t in v],
                )
                for r, n in zip(rows, counts, strict=True)
            ],
            float(np.mean(hits)) if hits else float("nan"),
        )
    return relations


def scale_sweep(folder: Path) -> dict[str, Relation]:
    relations = {}
    for file in sorted(folder.glob("measurements/*.json")):
        saved = json.loads(file.read_text())
        if saved["excluded"]:
            continue
        refs = [s["subject"] for s in saved["lens_split"]["references"]]
        rows = saved["lens"]["newline_known_for"]["rows"]
        counts = sharing_counts([r["subject"] for r in rows], [r["model_top1_id"] for r in rows], refs)
        hits = [r["hit"] for r in saved["faithfulness"]["rows"] if r["model_top1_id"] == r["gold_id"]]
        relations[saved["relation"]] = Relation(
            [
                Row(
                    r["subject"],
                    r["model_top1_id"] == r["gold_id"],
                    r["subject"] in refs,
                    n,
                    {lens: r[f"rank_{OLD_NAMES[lens]}"] for lens in LENSES},
                    r["top_logit_lens"][:5],
                )
                for r, n in zip(rows, counts, strict=True)
            ],
            float(np.mean(hits)) if hits else float("nan"),
        )
    return relations


def most_common_share(top: list[list[Any]]) -> float:
    """Share of subjects whose top five contain the model's single most frequent top-five token."""
    return Counter(t for tokens in top for t in set(tokens)).most_common(1)[0][1] / len(top)


def centering_cost(relations: dict[str, Relation], centred: str, raw: str) -> dict[str, Any]:
    """Within a relation: extra rank loss from centering when a reference shares the answer."""
    gaps = []
    for relation in relations.values():
        groups: dict[bool, list[float]] = {True: [], False: []}
        for row in relation.rows:
            if row.correct and not row.reference:
                cost = np.log10(row.ranks[centred] + 1) - np.log10(row.ranks[raw] + 1)
                groups[row.sharing > 0].append(float(cost))
        if min(map(len, groups.values())) >= MIN_GROUP:
            gaps.append(float(np.median(groups[True]) - np.median(groups[False])))
    return {"median": float(np.median(gaps)), "worse": sum(g > 0 for g in gaps), "relations": len(gaps)}


def relation_scores(relations: dict[str, Relation], lens: str) -> dict[str, float]:
    return {
        name: -median_log_rank([row.ranks[lens] for row in r.rows if row.correct])
        for name, r in relations.items()
        if np.isfinite(r.faithfulness) and any(row.correct for row in r.rows)
    }


def rho(scores: dict[str, float], relations: dict[str, Relation], drop: tuple[str, ...] = ()) -> float:
    names = [n for n in scores if n not in drop]
    value = spearman([scores[n] for n in names], [relations[n].faithfulness for n in names]).rho
    assert value is not None
    return value


def describe(relations: dict[str, Relation]) -> dict[str, Any]:
    scores: Scores = {lens: relation_scores(relations, lens) for lens in LENSES}
    unique = {row.subject: row.top for r in relations.values() for row in r.rows}
    recall = {
        lens: float(
            np.mean([np.mean([x.ranks[lens] < 100 for x in relations[n].rows if x.correct]) for n in scores[lens]])
        )
        for lens in LENSES
    }
    return {
        "relations": len(scores["nel"]),
        "rho": {lens: rho(scores[lens], relations) for lens in LENSES},
        "rho_without_name_gender": {lens: rho(scores[lens], relations, ("name_gender",)) for lens in LENSES},
        "top100": recall,
        "shared_token": most_common_share(list(unique.values())),
        "sharing_cost": {
            "logit": centering_cost(relations, "differential_logit_lens", "logit_lens"),
            "entity": centering_cost(relations, "cel", "nel"),
        },
    }


def pooled(models: dict[str, dict[str, Relation]]) -> dict[str, Any]:
    """Mean correlation difference over models. Relations are resampled jointly because the models share them."""
    scores = {m: {lens: relation_scores(r, lens) for lens in LENSES} for m, r in models.items()}
    common = sorted(set.intersection(*(set(s["nel"]) for s in scores.values())))
    indices = np.random.default_rng(20260921).integers(0, len(common), (RESAMPLES, len(common)))
    draws: dict[str, Any] = defaultdict(list)
    points: dict[str, list[float]] = defaultdict(list)
    for m, relations in models.items():
        y = np.array([relations[n].faithfulness for n in common])
        for lens in LENSES:
            x = np.array([scores[m][lens][n] for n in common])
            draws[lens].append(bootstrap_rho(x, y, indices))
            points[lens].append(float(spearman(list(x), list(y)).rho or 0.0))
    result: dict[str, Any] = {"relations": len(common), "mean": {k: float(np.mean(v)) for k, v in points.items()}}
    for a, b in PAIRS:
        interval = np.nanpercentile(np.mean(np.array(draws[a]) - np.array(draws[b]), 0), [2.5, 97.5])
        result[f"{a}-{b}"] = [float(np.mean(points[a]) - np.mean(points[b])), *map(float, interval)]
    return result


def centering_wins(models: dict[str, dict[str, Relation]]) -> dict[str, Any]:
    """How often centering improves the logit lens on faithful relations, by how many references share the answer."""
    wins: dict[str, list[bool]] = defaultdict(list)
    for relations in models.values():
        raw, centered = (relation_scores(relations, lens) for lens in LENSES[:2])
        for name in raw:
            counts = [row.sharing for row in relations[name].rows if row.correct and not row.reference]
            if relations[name].faithfulness >= 0.5 and counts:
                mean = float(np.mean(counts))
                wins["rare" if mean <= 0.5 else "often" if mean > 2 else "sometimes"].append(centered[name] > raw[name])
    return {group: {"share": float(np.mean(v)), "pairs": len(v)} for group, v in wins.items()}


def depth(path: Path, relations: dict[str, Relation]) -> dict[int, dict[str, Any]]:
    saved = torch.load(path, weights_only=False)
    result = {}
    for k, (layer, top) in enumerate(saved["top"].items()):
        row: dict[str, Any] = {}
        for label, tokens in top.items():
            row[f"shared_token/{label}"] = most_common_share(tokens.tolist())
            row[f"decodes_next_token/{label}"] = float((tokens[:, 0] == saved["following"]).float().mean())
            row[f"next_token_rank/{label}"] = float(np.median(saved["following_rank"][layer][label])) + 1
        by_label: Scores = {}
        for j, label in enumerate(("raw", "same_type", "other_type")):
            scores = {}
            for name, r in relations.items():
                ranks = [
                    x for x, source in zip(saved["ranks"][name][k, j].tolist(), r.rows, strict=True) if source.correct
                ]
                if ranks and np.isfinite(r.faithfulness):
                    scores[name] = -median_log_rank(ranks)
            row[f"rho/{label}"] = rho(scores, relations)
            by_label[label] = scores
        names = list(by_label["raw"])
        outcome = [relations[n].faithfulness for n in names]
        for first, second in (("other_type", "raw"), ("other_type", "same_type")):
            a, b = ([by_label[label][n] for n in names] for label in (first, second))
            interval = paired_difference_interval(a, b, outcome, seed=20260921, resamples=RESAMPLES, level=0.95)
            row[f"rho/{first}-{second}"] = [interval.estimate, interval.low, interval.high]
        result[int(layer)] = row
    return result


def controlled_references(path: Path) -> dict[str, Any]:
    """Median log10 rank change, positive when the first condition is worse. Relations are resampled."""
    contrasts = {f"{lens}: sharing - not sharing": (f"{lens}/sharing", f"{lens}/not_sharing") for lens in LENSES[1:]}
    contrasts["not sharing: cel - nel"] = ("cel/not_sharing", "nel/not_sharing")
    contrasts["sharing: cel - nel"] = ("cel/sharing", "nel/sharing")
    gaps: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for record in torch.load(path, weights_only=False):
        for label, (first, second) in contrasts.items():
            change = (record[first] + 1.0).log10() - (record[second] + 1.0).log10()
            gaps[label][record["relation"]] += change.tolist()
    result = {}
    for label, by_relation in gaps.items():
        medians = np.array([np.median(v) for v in by_relation.values()])
        draws = np.random.default_rng(20260921).integers(0, len(medians), (RESAMPLES, len(medians)))
        result[label] = {
            "median": float(np.median(medians)),
            "interval": [float(x) for x in np.percentile(np.median(medians[draws], 1), [2.5, 97.5])],
            "worse": int((medians > 0).sum()),
            "relations": len(medians),
            "facts": sum(map(len, by_relation.values())),
        }
    return result


def check_statistics() -> None:
    assert sharing_counts(["a", "b", "c"], [1, 1, 2], ["a", "c"]) == [0, 1, 0]
    assert most_common_share([["x", "x", "y"], ["x"], ["z"]]) == 2 / 3
    rows = [
        Row(
            str(i),
            correct=True,
            reference=False,
            sharing=int(i < 5),
            ranks={"nel": 0, "cel": 9 if i < 5 else 0},
            top=[],
        )
        for i in range(10)
    ]
    assert centering_cost({"r": Relation(rows, 1.0)}, "cel", "nel") == {"median": 1.0, "worse": 1, "relations": 1}


if __name__ == "__main__":
    check_statistics()
    collected, output = Path(sys.argv[1]), Path(sys.argv[2])
    project = Project()
    paper = {spec.key: released(project, spec.key) for spec in project.models.models}
    sweep = {}
    if len(sys.argv) > 3:
        sweep = {
            folder.name: scale_sweep(folder) for folder in sorted(Path(sys.argv[3]).glob("qwen3_*")) if folder.is_dir()
        }
    results: dict[str, Any] = {
        "models": {m: describe(r) for m, r in (paper | sweep).items()},
        "pooled": {"paper": pooled(paper)} | ({"sweep": pooled(sweep), "all": pooled(paper | sweep)} if sweep else {}),
        "centering_wins": {"paper": centering_wins(paper)} | ({"sweep": centering_wins(sweep)} if sweep else {}),
        "depth": {},
        "references": {},
    }
    readers: dict[str, Callable[[Path, str], Any]] = {
        "depth": lambda path, m: depth(path, paper[m]),
        "references": lambda path, _: controlled_references(path),
    }
    for part, reader in readers.items():
        for m in paper:
            if (path := collected / f"{m}_{part}.pt").exists():
                results[part][m] = reader(path, m)
    at_lens_layer = {m: d[project.models.get(m).lens_layer] for m, d in results["depth"].items()}
    columns = [[row[k] for row in at_lens_layer.values()] for k in ("next_token_rank/raw", "rho/raw")]
    results["next_token_rank_vs_logit_lens"] = spearman(columns[0], columns[1]).model_dump()
    output.write_text(json.dumps(results, indent=1) + "\n")
