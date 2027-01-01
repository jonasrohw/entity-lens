"""Save every vector the anchor-mechanism analysis needs. Usage: collect.py OUT JOB [JOB ...].

A job is a group (country, person, months, ...), group:shard:shards, or identity:model:shard:shards.
"""

from __future__ import annotations

import copy
import gzip
import json
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from entity_lens import checks, data, modeling
from entity_lens.config import Project
from entity_lens.data import Sample
from entity_lens.modeling import LanguageModel, PromptCache
from entity_lens.swap import demonstrations
from entity_lens.tokens import context, first_object_token, query

OLMO, QWEN = "olmo3_7b", "qwen3_8b_base"
N_PROBES = 64
PATH = (0.1, 0.25, 0.5, 1.0)
COUNTRY = ("country_capital_city", "country_largest_city", "country_currency", "country_language")
PERSON = ("person_plays_position_in_sport", "person_plays_pro_sport")
IDENTITY_BETAS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, float("inf"))

MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
NUMBERS = [
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
]
PRESIDENTS = [
    "George Washington",
    "John Adams",
    "Thomas Jefferson",
    "James Madison",
    "James Monroe",
    "John Quincy Adams",
    "Andrew Jackson",
    "Martin Van Buren",
    "William Henry Harrison",
    "John Tyler",
    "James K. Polk",
    "Zachary Taylor",
    "Millard Fillmore",
    "Franklin Pierce",
    "James Buchanan",
    "Abraham Lincoln",
    "Andrew Johnson",
    "Ulysses S. Grant",
    "Rutherford B. Hayes",
    "James A. Garfield",
    "Chester A. Arthur",
    "Grover Cleveland",
    "Benjamin Harrison",
    "Grover Cleveland",
    "William McKinley",
    "Theodore Roosevelt",
    "William Howard Taft",
    "Woodrow Wilson",
    "Warren G. Harding",
    "Calvin Coolidge",
    "Herbert Hoover",
    "Franklin D. Roosevelt",
    "Harry S. Truman",
    "Dwight D. Eisenhower",
    "John F. Kennedy",
    "Lyndon B. Johnson",
    "Richard Nixon",
    "Gerald Ford",
    "Jimmy Carter",
    "Ronald Reagan",
    "George H. W. Bush",
    "Bill Clinton",
    "George W. Bush",
    "Barack Obama",
    "Donald Trump",
    "Joe Biden",
    "Donald Trump",
]
# Two terms, or the same neighbour on both sides: predecessor and successor cannot be told apart.
AMBIGUOUS_PRESIDENTS = {"Grover Cleveland", "Bill Clinton", "Benjamin Harrison", "Donald Trump", "Joe Biden"}
# Every flow A -> B has an equally large flow B -> A, so both relations have the same answer multiset.
EMIGRANTS = {
    ("America", "France"): "Josephine Baker,Gertrude Stein,Man Ray,Mary Cassatt,Edith Wharton,Alice B. Toklas",
    ("France", "America"): "Louise Bourgeois,Raymond Loewy,Claudette Colbert,Jacques Pépin,Daniel Boulud,"
    "Pierre Charles L'Enfant",
    ("America", "England"): "Henry James,Stanley Kubrick,Terry Gilliam,James McNeill Whistler,Jacob Epstein,"
    "Harry Gordon Selfridge,Nancy Astor,Bill Bryson",
    ("England", "America"): "Charlie Chaplin,Alfred Hitchcock,Cary Grant,Bob Hope,Stan Laurel,"
    "Christopher Hitchens,Oliver Sacks,Samuel Gompers",
    ("Germany", "Austria"): "Ludwig van Beethoven,Johannes Brahms,Klemens von Metternich",
    ("Austria", "Germany"): "Adolf Hitler,Herbert von Karajan,Max Reinhardt",
}
EMIGRANT_DEMOS = {
    "Marie Curie": ("Poland", "France"),
    "T. S. Eliot": ("America", "England"),
    "Nikola Tesla": ("Croatia", "America"),
    "James Baldwin": ("America", "France"),
    "Pablo Picasso": ("Spain", "France"),
    "George Frideric Handel": ("Germany", "England"),
    "Albert Einstein": ("Germany", "America"),
    "Sigmund Freud": ("Austria", "England"),
}
ORDER_TEMPLATES = {
    "months": "The month {} {{}} is",
    "days": "The day {} {{}} is",
    "letters": "The letter {} {{}} is",
    "numbers": "The number {} {{}} is",
    "presidents": "The last name of the U.S. president {} {{}} is",
}
SYMMETRIC_LAYERS = (11, 14, 17, 20)


def order_items(domain: str) -> dict[str, tuple[str, str]]:
    if domain in {"months", "days"}:
        items = MONTHS if domain == "months" else DAYS
        return {x: (items[i - 1], items[(i + 1) % len(items)]) for i, x in enumerate(items)}
    if domain == "presidents":
        last = ["Van Buren" if p.endswith("Van Buren") else p.split()[-1] for p in PRESIDENTS]
        return {
            p: (last[i - 1], last[i + 1]) for i, p in enumerate(PRESIDENTS[:-1]) if i and p not in AMBIGUOUS_PRESIDENTS
        }
    items = LETTERS if domain == "letters" else NUMBERS
    return {items[i]: (items[i - 1], items[i + 1]) for i in range(1, len(items) - 1)}


def order_demonstrations(domain: str, side: int) -> str:
    """Eight demonstrations from the other domains, so that no test item or answer is shown."""
    word = ("before", "after")[side]
    rows = [(d, s) for s in range(3) for d in ("months", "letters", "numbers", "days") if d != domain][:8]
    lines = []
    for other, step in rows:
        items = order_items(other)
        subject = list(items)[2 + 2 * step]
        lines.append(f"{ORDER_TEMPLATES[other].format(word).format(subject)} {items[subject][side]}\n")
    return "".join(lines)


def symmetric_group(domain: str) -> dict[str, Any]:
    if domain == "emigrants":
        gold = {name: flow for flow, names in EMIGRANTS.items() for name in names.split(",")}
        templates = ("The country where {} was born is", "The country where {} lived and worked is")
        prefixes = [
            "".join(f"{t.format(n)} {g[i]}\n" for n, g in EMIGRANT_DEMOS.items()) for i, t in enumerate(templates)
        ]
        names = ("birth", "work")
    else:
        gold = order_items(domain)
        templates = tuple(ORDER_TEMPLATES[domain].format(word) for word in ("before", "after"))
        prefixes = [order_demonstrations(domain, side) for side in (0, 1)]
        names = ("before", "after")
    subjects = list(gold)
    return {
        "subjects": subjects,
        "references": subjects,
        "prompts": dict(zip(names, zip(prefixes, templates, strict=True), strict=True)),
        "gold": {name: {s: gold[s][i] for s in subjects} for i, name in enumerate(names)},
        "sources": dict.fromkeys(names, names),
        "path": [],
    }


def benchmark_group(project: Project, names: Sequence[str], subjects: Sequence[str]) -> dict[str, Any]:
    protocol = project.protocol
    relations = {n: data.load_relation(project.data / "relations", n, protocol.dataset) for n in names}
    demos = {n: demonstrations(r, set(subjects), protocol.split.n_demonstrations) for n, r in relations.items()}
    shown = {s.subject for rows in demos.values() for s in rows}
    union = {s.subject for r in relations.values() for s in r.samples}
    gold: dict[str, dict[str, str]] = {n: {} for n in names}
    for n, r in relations.items():
        for s in r.samples:
            gold[n].setdefault(s.subject, s.object)
    neutral = protocol.prompts.lens_prompt(project.models.get(OLMO))
    pair = tuple(names[:2])
    return {
        "subjects": list(subjects),
        "references": [*subjects, *(sorted(union - set(subjects) - shown) if names == COUNTRY else [])],
        "prompts": {n: (context(r.template, demos[n], protocol.prompts), r.template) for n, r in relations.items()}
        | {"neutral": ("", neutral)},
        "gold": gold,
        "sources": {n: tuple(dict.fromkeys([n, *pair])) for n in [*names, "neutral"]},
        "path": list(pair),
    }


def load_group(project: Project, name: str) -> dict[str, Any]:
    if name not in {"country", "person"}:
        return symmetric_group(name)
    saved = json.loads((project.artifacts / "swap" / "swap.json").read_text())
    if name == "person":
        return benchmark_group(project, PERSON, saved["athletes"])
    group = benchmark_group(project, COUNTRY, [c["name"] for c in saved["candidates"]])
    for c in saved["candidates"]:
        group["gold"]["country_capital_city"][c["name"]] = c["capital"]
        group["gold"]["country_largest_city"][c["name"]] = c["largest_city"]
    return group | {"published": saved["countries"]}


def prefix_cache(lm: LanguageModel, ids: Tensor) -> Any:
    if not len(ids):
        return None
    with torch.no_grad():
        return lm.model(input_ids=ids[None], use_cache=True).past_key_values


def expanded(prefix: Any, rows: int) -> dict[str, Any]:
    if prefix is None:
        return {}
    cache = copy.deepcopy(prefix)
    cache.batch_repeat_interleave(rows)
    return {"past_key_values": cache, "use_cache": True}


def batch_cache(
    lm: LanguageModel, prompts: Sequence[str], subjects: Sequence[str], layers: Sequence[int], batch: int = 32
) -> dict[str, Any]:
    """cache_prompt for many prompts at once: the shared few-shot prefix runs once, and nothing is padded."""
    ids = [lm.encode(p)[0] for p in prompts]
    position = [lm.subject_position(p, s, len(i)) for p, s, i in zip(prompts, subjects, ids, strict=True)]
    shared = 0
    while shared < min(position) and len({int(row[shared]) for row in ids}) == 1:
        shared += 1
    prefix = prefix_cache(lm, ids[0][:shared])
    by_length = defaultdict(list)
    for index, row in enumerate(ids):
        by_length[len(row)].append(index)
    width = lm.model.config.get_text_config().hidden_size
    states = torch.zeros(len(prompts), len(layers), width)
    final, target = torch.zeros(len(prompts), width), torch.zeros(len(prompts), dtype=torch.long)
    captured: dict[int, Tensor] = {}

    def hook(layer: int) -> Any:
        def capture(module: object, inputs: object, output: Any) -> None:
            captured[layer] = modeling._states(output)

        return capture

    handles = [lm.blocks[k - 1].register_forward_hook(hook(k)) for k in {*layers, lm.n_layers}]
    try:
        for rows in by_length.values():
            for start in range(0, len(rows), batch):
                chunk = rows[start : start + batch]
                with torch.no_grad():
                    suffix = torch.stack([ids[i][shared:] for i in chunk])
                    logits = lm.model(input_ids=suffix, **expanded(prefix, len(chunk))).logits[:, -1]
                at = (torch.arange(len(chunk)), torch.tensor([position[i] - shared for i in chunk]))
                for k, layer in enumerate(layers):
                    states[chunk, k] = captured[layer][at].float().cpu()
                final[chunk] = captured[lm.n_layers][:, -1].float().cpu()
                target[chunk] = logits.argmax(-1).cpu()
    finally:
        for handle in handles:
            handle.remove()
    single = lm.cache_prompt(prompts[0], subjects[0], layers)
    for ours, library in [(final[0], single.final), *((states[0, k], single.states[x]) for k, x in enumerate(layers))]:
        torch.testing.assert_close(ours, library.float().cpu(), rtol=1e-3, atol=2e-2)
    return {"ids": ids, "position": position, "states": states, "final": final, "target": target}


def patched_finals(lm: LanguageModel, ids: Tensor, position: int, layer: int, hidden: Tensor, prefix: Any) -> Tensor:
    """Final states of one reference prompt with its subject state replaced by each row of `hidden`."""
    captured: list[Tensor] = []
    past = expanded(prefix, len(hidden))

    def replace(module: object, inputs: object, output: Any) -> Any:
        states = modeling._states(output).clone()
        states[:, 0] = hidden
        return modeling._replace(output, states)

    handles = [
        lm.blocks[layer - 1].register_forward_hook(replace),
        lm.blocks[-1].register_forward_hook(lambda _m, _i, o: captured.append(modeling._states(o)[:, -1].cpu())),
    ]
    try:
        with torch.no_grad():
            lm.model(input_ids=ids[None, position:].expand(len(hidden), -1), **past)
    finally:
        for handle in handles:
            handle.remove()
    return captured[0]


def collect_group(lm: LanguageModel, project: Project, name: str, out: Path, shard: int = 0, shards: int = 1) -> None:
    group = load_group(project, name)
    subjects, references = group["subjects"], group["references"]
    layers = [lm.spec.lens_layer] if name in {"country", "person"} else list(SYMMETRIC_LAYERS)
    caches = {
        prompt: batch_cache(lm, [query(p, t, x, trailing=False) for x in references], references, layers)
        for prompt, (p, t) in group["prompts"].items()
    }
    gold_id = {
        r: {s: first_object_token(lm.tokenizer, g, trailing_space=False) for s, g in rows.items() if s in references}
        for r, rows in group["gold"].items()
    }
    device, n = lm.output_device, len(subjects)
    for k, layer in enumerate(layers):
        probes = torch.randn(
            N_PROBES, caches[next(iter(caches))]["final"].shape[1], generator=torch.Generator().manual_seed(0)
        )
        record: dict[str, Any] = {
            **{key: group[key] for key in ("subjects", "references", "gold", "prompts")},
            "published": group.get("published", subjects),
            "layer": layer,
            "gold_id": gold_id,
            "state": {p: c["states"][:, k] for p, c in caches.items()},
            "final": {p: c["final"] for p, c in caches.items()},
            "target": {p: c["target"] for p, c in caches.items()},
            "term": {},
            "self": {},
            "probe": {},
            "path": {},
            "path_t": PATH,
        }
        for jac, sources in list(group["sources"].items())[shard::shards]:
            cache = caches[jac]
            terms: dict[str, list[Tensor]] = {c: [] for c in sources}
            selfs: dict[str, list[Tensor]] = {c: [] for c in sources}
            probed, paths = [], []
            for i in range(len(references)):
                state = cache["states"][i, k].to(device)
                reference = PromptCache(cache["ids"][i][None], cache["position"][i], {layer: state}, state, state)
                directions = torch.cat(
                    [torch.cat([caches[c]["states"][:n, k], caches[c]["states"][i : i + 1, k]]) for c in sources]
                    + [probes]
                ).to(device)
                intervention = lm.intervention()
                with lm.hooked(layer, intervention):
                    products = lm.jvps(intervention, reference, layer, directions).cpu()
                for j, c in enumerate(sources):
                    terms[c].append(products[j * (n + 1) : j * (n + 1) + n])
                    selfs[c].append(products[j * (n + 1) + n])
                probed.append(products[-N_PROBES:])
                if jac in group["path"] and i < n:
                    steps = cache["states"][:n, k].to(device) - state
                    grid = torch.cat([state + t * steps for t in PATH])
                    ids, position = cache["ids"][i], cache["position"][i]
                    prefix = prefix_cache(lm, ids[:position])
                    finals = [patched_finals(lm, ids, position, layer, h, prefix) for h in grid.split(32)]
                    paths.append(torch.cat(finals).reshape(len(PATH), n, -1))
            for c in sources:
                record["term"][jac, c] = torch.stack(terms[c])
                record["self"][jac, c] = torch.stack(selfs[c])
            record["probe"][jac] = torch.stack(probed)
            if paths:
                record["path"][jac] = torch.stack(paths)
            print(f"{name} L{layer} {jac} done {time.monotonic() - START:.0f}s", flush=True)
        torch.save(record, out / f"{name}_L{layer}{f'_part{shard}' if shards > 1 else ''}.pt")


def collect_identity(lm: LanguageModel, project: Project, shard: int, shards: int, out: Path) -> None:
    """The LRE with its Jacobian replaced by the identity, on the split and rows of the saved LRE measurements."""
    files = sorted((project.artifacts / "measurements" / lm.spec.key).glob("*.json.gz"))
    files.sort(
        key=lambda f: (
            -len(data.load_relation(project.data / "relations", f.name[:-8], project.protocol.dataset).samples)
        )
    )
    for file in files[shard::shards]:
        saved = json.loads(gzip.decompress(file.read_bytes()))
        lre = saved["lre"]
        relation = data.load_relation(project.data / "relations", saved["relation"], project.protocol.dataset)
        prefix = context(
            relation.template, [Sample(**s) for s in lre["split"]["demonstrations"]], project.protocol.prompts
        )
        names = list(dict.fromkeys(s["subject"] for s in lre["split"]["evaluation"]))
        prompts = [query(prefix, relation.template, s, trailing=lre["trailing_space"]) for s in names]
        layers = list(lm.spec.lre_layers)
        cache = batch_cache(lm, prompts, names, layers)
        refs = [names.index(s["subject"]) for s in lre["split"]["references"]]
        rows = [names.index(r["subject"]) for r in lre["rows"]]
        device = lm.output_device
        anchor = cache["final"][refs].mean(0).to(device)
        predictions = torch.zeros(len(names), len(layers), len(IDENTITY_BETAS), dtype=torch.long)
        for k in range(len(layers)):
            centered = (cache["states"][:, k] - cache["states"][refs, k].mean(0)).to(device)
            for b, beta in enumerate(IDENTITY_BETAS):
                with torch.no_grad():
                    hidden = centered if beta == float("inf") else anchor + beta * centered
                    predictions[:, k, b] = torch.cat([lm.decode(h).argmax(-1).cpu() for h in hidden.split(256)])
        result = {
            "relation": relation.key,
            "layers": layers,
            "betas": IDENTITY_BETAS,
            "target": cache["target"][rows],
            "saved_target": torch.tensor([r["target_id"] for r in lre["rows"]]),
            "predictions": predictions[rows],
        }
        torch.save(result, out / f"identity_{lm.spec.key}_{relation.key}.pt")
        print(f"identity {lm.spec.key} {relation.key} {len(rows)} {time.monotonic() - START:.0f}s", flush=True)


def check_designs() -> None:
    flows = {flow: len(names.split(",")) for flow, names in EMIGRANTS.items()}
    assert all(flows[b, a] == count for (a, b), count in flows.items())
    assert order_items("months")["January"] == ("December", "February")
    assert order_items("presidents")["Abraham Lincoln"] == ("Buchanan", "Johnson")
    for domain in ORDER_TEMPLATES:
        assert order_demonstrations(domain, 0).count("\n") == 8
        assert all(before != after for before, after in order_items(domain).values())


START = time.monotonic()

if __name__ == "__main__":
    check_designs()
    out, jobs = Path(sys.argv[1]), sys.argv[2:]
    out.mkdir(parents=True, exist_ok=True)
    project = Project()
    key = QWEN if jobs[0].startswith("identity:qwen") else OLMO
    lm = modeling.load(project.models.get(key), project.protocol.runtime)
    checks.prepare(lm, project.protocol.checks)
    print(f"loaded {time.monotonic() - START:.0f}s", flush=True)
    for job in jobs:
        if job.startswith("identity:"):
            _, _, shard, shards = job.split(":")
            collect_identity(lm, project, int(shard), int(shards), out)
        else:
            name, *part = job.split(":")
            collect_group(lm, project, name, out, *map(int, part))
    print(f"finished {time.monotonic() - START:.0f}s", flush=True)
