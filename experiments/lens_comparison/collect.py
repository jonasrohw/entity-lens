"""Measurements behind the lens comparison. Usage: collect.py OUT MODEL PART [PART ...].

depth           direct readouts at every layer, centred on same-type or on other-type entities
references      all four readouts with references that share the subject's answer, or do not
"""

from __future__ import annotations

import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from entity_lens import checks, data, modeling, storage
from entity_lens.config import Project
from entity_lens.measure import TargetRanker, gender_alternatives, ranks_of
from entity_lens.modeling import LanguageModel, PromptCache
from entity_lens.records import Readout, RelationMeasurement

SEED, N_REFERENCES, BATCH = 17, 8, 256
START = time.monotonic()


def log(*parts: object) -> None:
    print(*parts, f"{time.monotonic() - START:.0f}s", flush=True)


def other_type_references(subjects: dict[str, list[str]]) -> dict[str, list[str]]:
    """Eight entities for each domain, each from a different other domain."""
    chosen = {}
    for domain in subjects:
        rng = random.Random(f"{SEED}{domain}")
        others = rng.sample(sorted(set(subjects) - {domain}), N_REFERENCES)
        chosen[domain] = [rng.choice(subjects[other]) for other in others]
    return chosen


def answer_classes(answers: dict[str, int]) -> dict[int, tuple[list[str], list[str], list[str]]]:
    """Tested subjects, sharing references and non-sharing references, for answers given to more than eight subjects."""
    names = sorted(answers)
    random.Random(SEED).shuffle(names)
    members = defaultdict(list)
    for name in names:
        members[answers[name]].append(name)
    classes = {}
    for answer, group in members.items():
        others = [g for a, g in members.items() if a != answer]
        # Round-robin over the other answers, so the non-sharing references are as diverse as the relation allows.
        mixed = [g[i] for i in range(max(map(len, others), default=0)) for g in others if i < len(g)][:N_REFERENCES]
        if len(group) > N_REFERENCES and len(mixed) == N_REFERENCES:
            classes[answer] = (group[N_REFERENCES:], group[:N_REFERENCES], mixed)
    return classes


def subject_states(lm: LanguageModel, prompt: str, names: list[str], layers: list[int]) -> Tensor:
    """cache_prompt's subject states for many prompts: equal lengths run together, so nothing is padded."""
    ids = [lm.encode(prompt.format(name))[0] for name in names]
    position = [lm.subject_position(prompt.format(n), n, len(i)) for n, i in zip(names, ids, strict=True)]
    by_length = defaultdict(list)
    for index, row in enumerate(ids):
        by_length[len(row)].append(index)
    states = torch.zeros(len(names), len(layers), lm.model.config.get_text_config().hidden_size)
    rows: list[int] = []

    def capture(k: int) -> Any:
        def hook(_module: object, _inputs: object, output: Any) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            states[rows, k] = hidden[range(len(rows)), [position[i] for i in rows]].float().cpu()

        return hook

    handles = [lm.blocks[layer - 1].register_forward_hook(capture(k)) for k, layer in enumerate(layers)]
    try:
        for group in by_length.values():
            for start in range(0, len(group), 64):
                rows[:] = group[start : start + 64]
                with torch.no_grad():
                    lm.model(input_ids=torch.stack([ids[i] for i in rows]))
    finally:
        for handle in handles:
            handle.remove()
    return states


class Ranker:
    """Answer ranks of one relation's rows, with the gender wordings of the published protocol."""

    def __init__(self, lm: LanguageModel, project: Project, relation: data.Relation, targets: list[int]) -> None:
        words = [lm.token(t) for t in targets]
        self.lm, self.targets = lm, targets
        self.alternatives = gender_alternatives(lm, relation, project.protocol, words)

    def __call__(self, hidden: Tensor) -> Tensor:
        ranks: list[int] = []
        for start in range(0, len(hidden), BATCH):
            part = slice(start, start + BATCH)
            ranker = TargetRanker(self.lm, self.targets[part], self.alternatives[part])
            with torch.no_grad():
                logits = self.lm.decode(hidden[part])
                ranks += ranker.expanded(logits, ranker.literal(logits))
        return torch.tensor(ranks)


def depth(lm: LanguageModel, project: Project, rows: dict[str, Any]) -> dict[str, Any]:
    layers = list(range(1, lm.n_layers + 1))
    prompt = project.protocol.prompts.lens_prompt(lm.spec)
    domains = {name: relation.domain for name, (relation, _) in rows.items()}
    subjects: dict[str, list[str]] = defaultdict(list)
    for relation, _ in rows.values():
        subjects[relation.domain] = sorted({*subjects[relation.domain], *(s.subject for s in relation.samples)})
    names = sorted({s for group in subjects.values() for s in group})
    index = {name: i for i, name in enumerate(names)}
    states = subject_states(lm, prompt, names, layers)
    log("states", tuple(states.shape))
    device, dtype = lm.output_device, next(lm.head.parameters()).dtype

    def at(which: list[int], layer: int) -> Tensor:
        return states[which, layer].to(device, dtype)

    with torch.no_grad():
        parts = [torch.arange(i, min(i + BATCH, len(names))) for i in range(0, len(names), BATCH)]
        following = torch.cat([lm.decode(at(p.tolist(), -1)).argmax(-1) for p in parts])
    generic = {d: [index[s] for s in refs] for d, refs in other_type_references(subjects).items()}
    result: dict[str, Any] = {
        "names": names,
        "following": following.cpu(),
        "top": {},
        "ranks": {},
        "following_rank": {},
    }
    for k, layer in enumerate(layers):
        tops: dict[str, list[Tensor]] = defaultdict(list)
        follow: dict[str, list[Tensor]] = defaultdict(list)
        home = {s: d for d, group in subjects.items() for s in group}
        for p in parts:
            raw = at(p.tolist(), k)
            centres = torch.stack([at(generic[home[names[i]]], k).mean(0) for i in p.tolist()])
            for label, hidden in (("raw", raw), ("other_type", raw - centres)):
                with torch.no_grad():
                    logits = lm.decode(hidden)
                tops[label].append(logits.topk(5).indices.cpu())
                follow[label].append(ranks_of(logits, following[p.to(device)]).cpu())
        result["top"][layer] = {label: torch.cat(v) for label, v in tops.items()}
        result["following_rank"][layer] = {label: torch.cat(v) for label, v in follow.items()}
    for name, (relation, saved) in rows.items():
        lens = saved.lens
        ranker = Ranker(lm, project, relation, [row.target_id for row in lens.rows])
        which = [index[row.subject] for row in lens.rows]
        refs = [s.subject for s in lens.split.references]
        ranks = []
        for k in range(len(layers)):
            raw, bank = at(which, k), at([index[s] for s in refs], k)
            keep = torch.tensor([[r != row.subject for r in refs] for row in lens.rows], device=device).to(dtype)
            same = keep @ bank / keep.sum(1, keepdim=True)
            other = at(generic[domains[name]], k).mean(0)
            ranks.append(torch.stack([ranker(raw), ranker(raw - same), ranker(raw - other)]))
        result["ranks"][name] = torch.stack(ranks)  # layer, (raw, same type, other type), row
        ours = result["ranks"][name][lm.spec.lens_layer - 1]
        for j, readout in enumerate((Readout.LOGIT_LENS, Readout.DIFFERENTIAL_LOGIT_LENS)):
            published = torch.tensor([row.ranks[readout] for row in lens.rows])
            log(name, readout, f"equal to the release: {(ours[j] == published).float().mean():.3f}")
    return result


def references(lm: LanguageModel, project: Project, rows: dict[str, Any]) -> list[dict[str, Any]]:
    layer, device = lm.spec.lens_layer, lm.output_device
    prompt = project.protocol.prompts.lens_prompt(lm.spec)
    records = []
    for name, (relation, saved) in rows.items():
        answers = {row.subject: row.target_id for row in saved.lens.rows}
        classes = answer_classes(answers)
        names = sorted({s for groups in classes.values() for group in groups for s in group})
        refs_used = {s for _, sharing, mixed in classes.values() for s in [*sharing, *mixed]}
        caches: dict[str, PromptCache] = {s: lm.cache_prompt(prompt.format(s), s, [layer]) for s in sorted(refs_used)}
        bank = (
            dict(zip(names, subject_states(lm, prompt, names, [layer])[:, 0].to(device), strict=True)) if names else {}
        )
        for answer, (tested, sharing, mixed) in classes.items():
            states = torch.stack([bank[s] for s in tested])
            ranker = Ranker(lm, project, relation, [answer] * len(tested))
            record = {"relation": name, "answer": answer, "subjects": tested, "logit_lens": ranker(states)}
            for label, refs in (("sharing", sharing), ("not_sharing", mixed)):
                centre = torch.stack([bank[r] for r in refs]).mean(0)
                moved, own = torch.zeros_like(states), torch.zeros_like(states[0])
                intervention = lm.intervention()
                with lm.hooked(layer, intervention):
                    for r in refs:
                        reference = caches[r]
                        directions = torch.cat([states, reference.states[layer][None]])
                        products = lm.jvps(intervention, reference, layer, directions).to(device)
                        moved, own = moved + products[:-1], own + products[-1]
                record |= {
                    f"differential_logit_lens/{label}": ranker(states - centre),
                    f"nel/{label}": ranker(moved / len(refs)),
                    f"cel/{label}": ranker((moved - own) / len(refs)),
                }
            records.append(record)
        log("references", name, len(classes), "answers")
    return records


def check_designs() -> None:
    classes = answer_classes(
        {f"a{i}": 0 for i in range(10)} | {f"b{i}": 1 for i in range(3)} | {"c": 2, **{f"d{i}": 3 for i in range(5)}}
    )
    assert set(classes) == {0}
    tested, sharing, mixed = classes[0]
    assert (len(tested), len(sharing), len(mixed)) == (2, 8, 8)
    assert not set(tested) & set(sharing)
    assert all(s[0] == "a" for s in tested + sharing)
    assert {s[0] for s in mixed} == {"b", "c", "d"}
    domains = {d: [f"{d}{i}" for i in range(3)] for d in "abcdefghij"}
    for domain, refs in other_type_references(domains).items():
        assert len({r[0] for r in refs}) == N_REFERENCES
        assert domain not in {r[0] for r in refs}


PARTS = {"depth": depth, "references": references}

if __name__ == "__main__":
    check_designs()
    out, key, parts = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
    out.mkdir(parents=True, exist_ok=True)
    project = Project()
    spec, runtime = project.models.get(key), project.protocol.runtime
    if spec.gpus > 1:
        # shortcut: bfloat16 so that the 27B model fits on two 48 GB cards, use float32 if larger cards are free.
        runtime = runtime.model_copy(update={"dtype": "bfloat16"})
    lm = modeling.load(spec, runtime)
    if parts != ["depth"]:
        checks.prepare(lm, project.protocol.checks)
    saved: dict[str, RelationMeasurement] = storage.load_measurements(project, key)
    relations = {r.key: r for r in data.entity_relations(project.data / "relations", project.protocol.dataset)}
    rows = {name: (relations[name], saved[name]) for name in sorted(saved)}
    log("loaded", key)
    for part in parts:
        torch.save(PARTS[part](lm, project, rows), out / f"{key}_{part}.pt")
        log("finished", part)
