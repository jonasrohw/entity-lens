"""Checklist analysis on saved vectors; a GPU only speeds up the unembedding. Usage: analyze.py OUT RESULTS_JSON."""

from __future__ import annotations

import gzip
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from scipy.stats import binomtest
from torch import Tensor

from entity_lens import modeling
from entity_lens.config import Project

BETA = 3.0
INF = float("inf")
BETAS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 20.0, 50.0, INF)
CAP, LARG, CUR, LANG = "country_capital_city", "country_largest_city", "country_currency", "country_language"
PUBLISHED = {CAP: {CAP: 12, LARG: 12, "neutral": 7, CUR: 6}, LARG: {LARG: 12, CAP: 8, "neutral": 4, CUR: 5}}
SYMMETRIC = ("months", "days", "letters", "numbers", "presidents", "emigrants")


class Head:
    """Final RMSNorm and unembedding of OLMo 3."""

    def __init__(self, spec: Any) -> None:
        folder = Path(snapshot_download(spec.hf_id, revision=spec.revision, local_files_only=True))
        index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]

        def read(name: str) -> Tensor:
            with safe_open(folder / index[name], "pt") as handle:
                return handle.get_tensor(name).float()

        self.scale, self.unembed = read("model.norm.weight"), read("lm_head.weight")
        self.eps = json.loads((folder / "config.json").read_text())["rms_norm_eps"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.unembed_fast = self.unembed.to(self.device)
        self.tokenizer = modeling.load_tokenizer(spec)

    def rms(self, hidden: Tensor) -> Tensor:
        return (hidden.pow(2).mean(-1, keepdim=True) + self.eps).sqrt()

    def logits(self, hidden: Tensor) -> Tensor:
        return self.project(hidden / self.rms(hidden))

    def project(self, hidden: Tensor) -> Tensor:
        return ((self.scale * hidden).to(self.device) @ self.unembed_fast.T).cpu()

    def margin(self, piece: Tensor, total: Tensor, a: Tensor, b: Tensor) -> Tensor:
        return ((self.scale * piece / self.rms(total)) * (self.unembed[a] - self.unembed[b])).sum(-1)

    def token(self, index: int) -> str:
        return self.tokenizer.decode([index]).strip()


def reference_rows(d: dict[str, Any], name: str, cohort: list[str], *, held_out: bool) -> list[list[int]]:
    index = {x: i for i, x in enumerate(d["references"])}
    if held_out:
        return [[i for x, i in index.items() if x not in d["subjects"]]] * len(cohort)
    if name in {"country", "person"}:
        return [[index[x] for x in cohort if x != s] for s in cohort]
    first, second = d["gold"].values()
    rows = []
    for s in cohort:
        if name == "emigrants":  # drop one mirrored person too, so both answer pools stay equal
            mirror = next(x for x in cohort if (first[x], second[x]) == (second[s], first[s]))
            rows.append([index[x] for x in cohort if x not in {s, mirror}])
        else:  # neither candidate answer may be in either anchor
            answers = {first[s], second[s]}
            rows.append([index[x] for x in cohort if x != s and not answers & {first[x], second[x]}])
    return rows


class Group:
    def __init__(self, d: dict[str, Any], name: str, cohort: list[str], *, held_out: bool = False) -> None:
        self.d, self.cohort = d, cohort
        self.refs = reference_rows(d, name, cohort, held_out=held_out)
        self.at = [d["subjects"].index(s) for s in cohort]
        self.f = {r: self._mean(v) for r, v in d["final"].items()}
        self.g = {k: self._mean(v) for k, v in d["self"].items()}
        self.w = {
            k: torch.stack([v[refs, a].mean(0) for refs, a in zip(self.refs, self.at, strict=True)])
            for k, v in d["term"].items()
        }

    def _mean(self, values: Tensor) -> Tensor:
        return torch.stack([values[refs].mean(0) for refs in self.refs])

    def step(self, jac: str, source: str | None = None) -> Tensor:
        key = (jac, source or jac)
        return self.w[key] - self.g[key]

    def gold(self, relation: str) -> Tensor:
        return torch.tensor([self.d["gold_id"].get(relation, {}).get(s, -1) for s in self.cohort])

    def clean(self, anchor: str, jac: str, beta: float = BETA, source: str | None = None) -> Tensor:
        return self.step(jac, source) if beta == INF else self.f[anchor] + beta * self.step(jac, source)


def confusion(prediction: Tensor, first: Tensor, second: Tensor) -> dict[str, int]:
    a, b = prediction == first, (prediction == second) & (second != first)
    return {"first": int(a.sum()), "second": int(b.sum()), "neither": int((~a & ~b).sum()), "n": len(first)}


def paired(a: Tensor, b: Tensor) -> float:
    wins, losses = int((a & ~b).sum()), int((~a & b).sum())
    return float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0


def cosine(a: Tensor, b: Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(a, b, dim=-1).mean())


def summary(values: Tensor) -> dict[str, float]:
    return {"mean": round(float(values.mean()), 3), "positive": int((values > 0).sum()), "n": len(values)}


def scoreboard(head: Head, g: Group, relation: str, rival: Tensor) -> dict[str, Any]:
    f, gbar, w = g.f[relation], g.g[relation, relation], g.w[relation, relation]
    total = f - BETA * gbar + BETA * w
    gold = g.gold(relation)
    pieces = {"output_mean": f, "centering": -BETA * gbar, "subject": BETA * w, "centered_subject": BETA * (w - gbar)}
    out = {k: head.margin(v, total, gold, rival) for k, v in pieces.items()}
    out["total"] = head.margin(total, total, gold, rival)
    logits = head.logits(total)
    row = torch.arange(len(gold))
    assert torch.allclose(out["total"], logits[row, gold] - logits[row, rival], atol=1e-2)
    assert torch.allclose(out["output_mean"] + out["centering"] + out["subject"], out["total"], atol=1e-2)
    return {k: summary(v) for k, v in out.items()} | {
        "rows": {k: [round(float(x), 2) for x in v] for k, v in out.items()}
    }


def experiment1(head: Head, d: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    cities = {i for r in (CAP, LARG) for i in d["gold_id"][r].values()}
    for label, held_out, cohort in (
        ("leave_one_out", False, d["published"]),
        ("held_out_anchor", True, d["published"]),
        ("all31_held_out_anchor", True, d["subjects"]),
    ):
        g = Group(d, "country", cohort, held_out=held_out)
        for relation, other in ((CAP, LARG), (LARG, CAP)):
            total = g.clean(relation, relation)
            order = head.logits(total).argsort(-1, descending=True)[:, :50].tolist()
            non_city = [next(t for t in row if t not in cities) for row in order]
            name = torch.tensor([head.tokenizer.encode(" " + s, add_special_tokens=False)[0] for s in cohort])
            out[f"{label}/{relation}"] = {
                "vs_other_city": scoreboard(head, g, relation, g.gold(other)),
                "vs_top_non_city": scoreboard(head, g, relation, torch.tensor(non_city)),
                "vs_country_name": scoreboard(head, g, relation, name),
                "top_non_city": [head.token(t) for t in non_city],
                "cohort": cohort,
            }
        # The same token pair and a fixed scale: how much does each piece move when only the relation changes?
        capital, largest = g.gold(CAP), g.gold(LARG)
        scale = (head.rms(g.clean(CAP, CAP)) * head.rms(g.clean(LARG, LARG))).sqrt()
        direction = head.scale * (head.unembed[capital] - head.unembed[largest]) / scale
        out[f"{label}/relation_contrast"] = {
            k: summary((v * direction).sum(-1))
            for k, v in {
                "output_mean": g.f[CAP] - g.f[LARG],
                "centered_subject": BETA * (g.step(CAP) - g.step(LARG)),
                "centered_subject_jacobian_only": BETA * (g.step(CAP, CAP) - g.step(LARG, CAP)),
                "centered_subject_state_only": BETA * (g.step(CAP, CAP) - g.step(CAP, LARG)),
            }.items()
        }
    return out


def swaps(head: Head, g: Group, pair: tuple[str, str], jacobians: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}

    def predict(hidden: Tensor) -> Tensor:
        return head.logits(hidden).argmax(-1)

    for anchor, other in (pair, pair[::-1]):
        gold, rival = g.gold(anchor), g.gold(other)
        own = predict(g.clean(anchor, anchor)) == gold
        for jac in jacobians:
            leaky = g.f[anchor] - BETA * g.g[anchor, anchor] + BETA * g.w[jac, jac]
            clean = predict(g.clean(anchor, jac))
            ratio = g.step(anchor).norm(dim=-1, keepdim=True) / g.step(jac).norm(dim=-1, keepdim=True)
            sweep = {str(b): confusion(predict(g.clean(anchor, jac, b)), gold, rival) for b in BETAS}
            out[f"{anchor}|{jac}"] = {
                "published_swap": confusion(predict(leaky), gold, rival),
                "clean_swap": confusion(clean, gold, rival),
                "clean_norm_matched": confusion(predict(g.f[anchor] + BETA * ratio * g.step(jac)), gold, rival),
                "clean_same_state": confusion(predict(g.clean(anchor, jac, source=anchor)), gold, rival)
                if (jac, anchor) in g.w
                else None,
                "sweep": sweep,
                "norm_ratio_to_own": round(float((1 / ratio).mean()), 3),
                "p_clean_vs_own": paired(own, clean == gold),
                "tokens": [head.token(int(t)) for t in clean],
            }
        for mean in pair:
            for center in pair:
                for subject in pair:
                    hidden = g.f[mean] - BETA * g.g[center, center] + BETA * g.w[subject, subject]
                    out[f"factorial/f={mean}|g={center}|W={subject}"] = confusion(
                        predict(hidden), g.gold(pair[0]), g.gold(pair[1])
                    )
    for jac in jacobians:
        logits = head.logits(g.step(jac))
        top = logits.argmax(-1)
        golds = [g.gold(r) for r in pair]
        out[f"no_anchor/{jac}"] = confusion(top, *golds) | {
            "median_rank": [int((logits > logits.gather(1, t[:, None])).sum(-1).median()) for t in golds],
            "tokens": [head.token(int(t)) for t in top],
        }
    return out


def relation_matrix(head: Head, g: Group, relations: list[str]) -> dict[str, Any]:
    out = {}
    for anchor in relations:
        for jac in [*relations, "neutral"]:
            keep = (g.gold(anchor) >= 0) & ((g.gold(jac) >= 0) | (jac in {"neutral", anchor}))
            prediction = head.logits(g.clean(anchor, jac)).argmax(-1)
            out[f"{anchor}|{jac}"] = confusion(prediction[keep], g.gold(anchor)[keep], g.gold(jac)[keep])
    return out


def experiment3(head: Head, g: Group) -> dict[str, Any]:
    d, jacobians = g.d, [CAP, LARG, CUR, LANG, "neutral"]

    def vocabulary(x: Tensor) -> Tensor:
        logits = head.project(x)
        return logits - logits.mean(-1, keepdim=True)

    def halves(source: str | None, space: Any) -> dict[str, float]:
        """Both sides of every comparison use disjoint references, so the diagonal is the noise ceiling."""
        rng, scores = random.Random(0), {(a, b): [] for a in jacobians for b in jacobians}
        members = [d["references"].index(s) for s in g.cohort]
        for _ in range(4):
            rng.shuffle(members)
            half = len(members) // 2
            left, right = members[:half], members[half:]

            def read(jac: str, refs: list[int]) -> Tensor:
                if source == "probe":
                    return d["probe"][jac][refs].mean(0).flatten()[None]
                key = (jac, source or jac)
                return space((d["term"][key][refs][:, g.at] - d["self"][key][refs][:, None]).mean(0))

            a, b = {j: read(j, left) for j in jacobians}, {j: read(j, right) for j in jacobians}
            for (x, y), values in scores.items():
                values.append(cosine(a[x], b[y]))
        return {f"{x}|{y}": round(float(np.mean(v)), 3) for (x, y), v in scores.items()}

    selectivity = {}
    for jac in jacobians:
        logits = vocabulary(g.step(jac))
        z = logits / logits.std(-1, keepdim=True)
        for attribute in (CAP, LARG, CUR, LANG):
            gold = g.gold(attribute)
            keep = gold >= 0
            # Subtract the other subjects' value for the same token, so a generic token boost does not count.
            own = z[torch.arange(len(gold)), gold.clamp(min=0)][keep]
            others = torch.stack([z[torch.arange(len(gold)) != i, gold[i]].mean() for i in range(len(gold)) if keep[i]])
            selectivity[f"{jac}|{attribute}"] = round(float((own - others).mean()), 2)
    identity = lambda x: x  # noqa: E731
    return {
        "cosine_own_state": halves(None, identity),
        "cosine_shared_capital_state": halves(CAP, identity),
        "cosine_shared_capital_state_logits": halves(CAP, vocabulary),
        "cosine_frobenius": halves("probe", identity),
        "step_norm": {j: round(float(g.step(j).norm(dim=-1).mean()), 2) for j in jacobians},
        "frobenius_norm": {
            j: round(float(d["probe"][j][: len(d["subjects"])].mean(0).pow(2).sum(-1).mean().sqrt()), 2)
            for j in jacobians
        },
        "gold_z_score": selectivity,
    }


def experiment4(head: Head, folder: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in SYMMETRIC:
        for file in sorted(folder.glob(f"{name}_L*.pt")):
            d = torch.load(file)
            pair = tuple(d["gold"])
            g = Group(d, name, d["subjects"])
            golds = {r: g.gold(r) for r in pair}
            record: dict[str, Any] = {
                "n": len(g.cohort),
                "n_references": sorted({len(r) for r in g.refs}),
                "first_token_collisions": len(g.cohort) - len(set(golds[pair[0]].tolist())),
                "model_correct": {r: int((d["target"][r][g.at] == golds[r]).sum()) for r in pair},
            }
            both = torch.stack([d["target"][r][g.at] == golds[r] for r in pair]).all(0)
            record["model_correct_both"] = int(both.sum())
            for a, b in (pair, pair[::-1]):
                arms = {
                    "own": (a, a),
                    "swap_W_and_state": (b, b),
                    "swap_W_only": (b, a),
                    "swap_state_only": (a, b),
                }
                record[a] = {}
                for arm, (jac, source) in arms.items():
                    predictions = {x: head.logits(g.clean(a, jac, x, source)).argmax(-1) for x in BETAS}
                    record[a][arm] = {str(x): confusion(p, golds[a], golds[b]) for x, p in predictions.items()}
                    record[a][arm + "/model_correct"] = {
                        str(x): confusion(p[both], golds[a][both], golds[b][both]) for x, p in predictions.items()
                    }
                board = scoreboard(head, g, a, golds[b])
                record[a]["scoreboard"] = {k: v for k, v in board.items() if k != "rows"}
            record["anchor_cosine"] = round(cosine(g.f[pair[0]], g.f[pair[1]]), 4)
            out[f"{name}/L{d['layer']}"] = record
    return out


def experiment5_beta(groups: dict[str, Group]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for g in groups.values():
        for relation in [r for r in g.d["final"] if r != "neutral"]:
            actual = g.d["final"][relation][g.at] - g.f[relation]
            linear = g.step(relation)
            best = (actual * linear).sum(-1) / linear.pow(2).sum(-1)
            record: dict[str, Any] = {
                "norm_ratio": round(float((actual.norm(dim=-1) / linear.norm(dim=-1)).median()), 2),
                "least_squares_beta": round(float(best.median()), 2),
                "cosine": round(cosine(actual, linear), 3),
            }
            if relation in g.d["path"]:
                path, at = g.d["path"][relation], torch.tensor(g.at)
                off = ~torch.eye(len(at), dtype=torch.bool)
                start = g.d["final"][relation][at][:, None]
                slope = (g.d["term"][relation, relation][at][:, at] - g.d["self"][relation, relation][at][:, None])[off]
                record["path"] = {}
                for k, t in enumerate(g.d["path_t"]):
                    moved = (path[at, k][:, at] - start)[off]
                    record["path"][str(t)] = {
                        "norm_ratio": round(float((moved.norm(dim=-1) / (t * slope.norm(dim=-1))).median()), 2),
                        "least_squares": round(
                            float(((moved * slope).sum(-1) / (t * slope.pow(2).sum(-1))).median()), 2
                        ),
                        "cosine": round(cosine(moved, slope), 3),
                    }
                full = (path[at, len(g.d["path_t"]) - 1][:, at])[off]
                true = g.d["final"][relation][at][None].expand(len(at), -1, -1)[off]
                record["patch_reaches_true_state_cosine"] = round(
                    cosine(full - start.expand(-1, len(at), -1)[off], true - start.expand(-1, len(at), -1)[off]), 3
                )
            out[relation] = record
    return out


def experiment5_identity(folder: Path, artifacts: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for model in ("olmo3_7b", "qwen3_8b_base"):
        rows = {}
        for file in sorted(folder.glob(f"identity_{model}_*.pt")):
            d = torch.load(file)
            saved = json.loads(
                gzip.decompress((artifacts / "measurements" / model / f"{d['relation']}.json.gz").read_bytes())
            )
            lre, audit = saved["lre"], saved["year_audit"]
            shown = {s["subject"] for part in ("demonstrations", "references") for s in lre["split"][part]}
            scored = torch.tensor([not (audit and audit["rows"][i]["ignored"]) for i in range(len(lre["rows"]))])
            held_out = scored & torch.tensor([r["subject"] not in shown for r in lre["rows"]])
            target = d["saved_target"]
            jacobian = torch.tensor([r["grid_predictions"] for r in lre["rows"]]) == target[:, None]
            identity = d["predictions"] == target[:, None, None]
            same = [d["betas"].index(b) for b in (0.5, 1.0, 1.5, 2.0, 3.0, 5.0)]
            record: dict[str, Any] = {
                "rows": int(scored.sum()),
                "held_out_rows": int(held_out.sum()),
                "ignored_years": int((~scored).sum()),
                "target_agreement": round(float((d["target"] == target).float().mean()), 4),
            }
            for label, keep in (("all", scored), ("held_out", held_out)):
                if keep.any():
                    hits = identity[keep].float().mean(0)
                    record[label] = {
                        "jacobian": round(float(jacobian[keep].float().mean(0).max()), 4),
                        "identity": round(float(hits[:, same].max()), 4),
                        "identity_wide_beta": round(float(hits.max()), 4),
                        "identity_no_anchor": round(float(hits[:, -1].max()), 4),
                        "anchor_alone": round(float(hits[:, 0].max()), 4),
                    }
            rows[d["relation"]] = record
        excluded = [name for name, r in rows.items() if not r["rows"]]
        rows = {name: r for name, r in rows.items() if r["rows"]}
        if rows:
            arms = ("jacobian", "identity", "identity_wide_beta", "identity_no_anchor", "anchor_alone")
            out[model] = {
                "n_relations": len(rows),
                "excluded_all_rows_ignored_years": excluded,
                "mean": {
                    label: {
                        a: round(float(np.mean([r[label][a] for r in rows.values() if label in r])), 3) for a in arms
                    }
                    for label in ("all", "held_out")
                },
                "identity_at_least_jacobian": sum(r["all"]["identity"] >= r["all"]["jacobian"] for r in rows.values()),
                "relations": rows,
            }
    return out


def relation_shares(head: Head, g: Group, first: str, second: str) -> dict[str, Any]:
    """How far changing only the relation moves logit(first gold) - logit(second gold), and what moves it.

    `model` uses the true final states, so its anchor/subject split does not depend on beta.
    """
    golds = [g.gold(r) for r in (first, second)]
    keep = ((golds[0] >= 0) & (golds[1] >= 0) & (golds[0] != golds[1])).nonzero()[:, 0]
    true = [g.d["final"][r][g.at] for r in (first, second)]
    direction = head.scale * (head.unembed[golds[0]] - head.unembed[golds[1]])
    direction = direction / (head.rms(true[0]) * head.rms(true[1])).sqrt()

    def move(a: Tensor, b: Tensor) -> np.ndarray:
        return ((a - b) * direction).sum(-1)[keep].numpy()

    anchor = move(g.f[first], g.f[second])
    linear = move(g.step(first), g.step(second))
    model = move(*true)
    draws = np.random.default_rng(0).integers(len(keep), size=(10000, len(keep)))

    def share(part: np.ndarray, whole: np.ndarray) -> list[float]:
        samples = part[draws].mean(1) / whole[draws].mean(1)
        return [round(float(x), 3) for x in (part.mean() / whole.mean(), *np.quantile(samples, [0.025, 0.975]))]

    score = {}
    for anchor_from in (first, second):
        for jac in (first, second):
            prediction = head.logits(g.clean(anchor_from, jac)).argmax(-1)[keep]
            counts = confusion(prediction, golds[0][keep], golds[1][keep])
            score[anchor_from, jac] = counts["first"] - counts["second"]
    by_anchor = sum(score[first, j] - score[second, j] for j in (first, second)) / 2
    by_jacobian = sum(score[a, first] - score[a, second] for a in (first, second)) / 2
    return {
        "n": len(keep),
        "model_move": round(float(model.mean()), 2),
        "anchor_move": round(float(anchor.mean()), 2),
        "jacobian_move_per_beta": round(float(linear.mean()), 2),
        "anchor_share_of_model": share(anchor, model),
        "anchor_share_of_lre": {str(b): share(anchor, anchor + b * linear) for b in (1.0, 2.0, 3.0, 5.0)},
        "beta_matching_model": round(float((model - anchor).mean() / linear.mean()), 2),
        "answer_flips": {"anchor": by_anchor, "jacobian": by_jacobian},
    }


def experiment6(head: Head, folder: Path, country: Group, held_out: Group, people: Group) -> dict[str, Any]:
    relations = [CAP, LARG, CUR, LANG]
    out = {
        f"{a}|{b}": relation_shares(head, country, a, b) for i, a in enumerate(relations) for b in relations[i + 1 :]
    }
    out["held_out_anchor"] = relation_shares(head, held_out, CAP, LARG)
    out["person"] = relation_shares(head, people, *people.d["gold"])
    for name in SYMMETRIC:
        d = torch.load(folder / f"{name}_L17.pt")
        out[name] = relation_shares(head, Group(d, name, d["subjects"]), *d["gold"])
    return out


def load_parts(folder: Path, name: str) -> dict[str, Any]:
    first, *rest = [torch.load(f) for f in sorted(folder.glob(f"{name}_L17*.pt"))]
    for part in rest:
        for key in ("term", "self", "probe", "path"):
            first[key] |= part[key]
    return first


def main(folder: Path, destination: Path) -> None:
    torch.set_num_threads(16)
    project = Project()
    head = Head(project.models.get("olmo3_7b"))
    results: dict[str, Any] = {}
    country, person = (load_parts(folder, n) for n in ("country", "person"))
    g = Group(country, "country", country["published"])
    for anchor, arms in PUBLISHED.items():
        for jac, expected in arms.items():
            hidden = g.f[anchor] - BETA * g.g[anchor, anchor] + BETA * g.w[jac, jac]
            hits = int((head.logits(hidden).argmax(-1) == g.gold(anchor)).sum())
            assert hits == expected, f"{anchor} with {jac}: {hits} hits, published {expected}"
    print("published swap table reproduced")
    people = Group(person, "person", person["subjects"])
    jacobians = [CAP, LARG, "neutral", CUR, LANG]
    results["1_scoreboard"] = experiment1(head, country)
    results["2_swaps"] = {
        "country22": swaps(head, g, (CAP, LARG), jacobians),
        "country31": swaps(head, Group(country, "country", country["subjects"]), (CAP, LARG), jacobians),
        "country22_held_out_anchor": swaps(
            head, Group(country, "country", country["published"], held_out=True), (CAP, LARG), jacobians
        ),
        "person": swaps(head, people, tuple(person["gold"]), [*person["gold"], "neutral"]),
        "matrix": relation_matrix(head, g, [CAP, LARG, CUR, LANG]),
    }
    results["3_w_similarity"] = experiment3(head, g)
    results["4_symmetric"] = experiment4(head, folder)
    results["5_beta"] = experiment5_beta({"country": g, "person": people})
    results["5_identity"] = experiment5_identity(folder, project.artifacts)
    held_out = Group(country, "country", country["published"], held_out=True)
    results["6_shares"] = experiment6(head, folder, g, held_out, people)
    destination.write_text(json.dumps(results, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
