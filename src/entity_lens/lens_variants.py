from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import torch

from entity_lens import data, pipeline, storage
from entity_lens.config import Project
from entity_lens.measure import TargetRanker, gender_alternatives, lens_readouts
from entity_lens.records import Readout, Record, read, write

LENSES = (Readout.CEL, Readout.NEL)


class Variant(NamedTuple):
    name: str
    prompt: str
    layer: int


class VariantMeasurement(Record):
    model: str
    relation: str
    prompt: str
    layer: int
    subjects: tuple[str, ...]
    ranks: dict[Readout, tuple[int, ...]]


def prompt_variants(project: Project) -> tuple[str, list[Variant]]:
    settings = project.experiments.prompt_variants
    layer = project.models.get(settings.model).lens_layer
    return settings.model, [Variant(f"prompt_{i}", prompt, layer) for i, prompt in enumerate(settings.prompts)]


def layer_variants(project: Project) -> tuple[str, list[Variant]]:
    settings = project.experiments.layer_sweep
    prompt = project.protocol.prompts.lens_prompt(project.models.get(settings.model))
    return settings.model, [Variant(f"layer_{layer}", prompt, layer) for layer in settings.layers]


def variant_path(project: Project, model: str, variant: Variant, relation: str) -> Path:
    return project.artifacts / "lens_variants" / model / variant.name / f"{relation}.json.gz"


def run(project: Project, model: str, variants: Sequence[Variant]) -> None:
    """Re-read the stored targets and splits of a model with another neutral prompt or lens layer."""
    relations = data.entity_relations(project.data / "relations", project.protocol.dataset)
    pending = [(v, r) for v in variants for r in relations if not variant_path(project, model, v, r.key).exists()]
    if not pending:
        return
    measurements = storage.load_measurements(project, model)
    lm = pipeline.load_checked(project, project.models.get(model), variants[0].name.split("_")[0] + "_variants")
    for variant, relation in pending:
        lens = measurements[relation.key].lens
        readouts = lens_readouts(lm, lens.split, variant.prompt, variant.layer)
        ranker = TargetRanker(
            lm,
            [row.target_id for row in lens.rows],
            gender_alternatives(lm, relation, project.protocol, [row.target for row in lens.rows]),
        )
        ranks = {}
        with torch.no_grad():
            for readout in LENSES:
                logits = lm.decode(readouts.hidden[readout])
                ranks[readout] = tuple(ranker.expanded(logits, ranker.literal(logits)))
        write(
            variant_path(project, model, variant, relation.key),
            VariantMeasurement(
                model=model,
                relation=relation.key,
                prompt=variant.prompt,
                layer=variant.layer,
                subjects=tuple(row.subject for row in lens.rows),
                ranks=ranks,
            ),
        )


def load(project: Project, model: str, variant: Variant) -> dict[str, VariantMeasurement]:
    relations = data.entity_relations(project.data / "relations", project.protocol.dataset)
    measured = {r.key: read(variant_path(project, model, variant, r.key), VariantMeasurement) for r in relations}
    for name, main in storage.load_measurements(project, model).items():
        if measured[name].subjects != tuple(row.subject for row in main.lens.rows):
            message = f"{variant.name}/{name} was measured on other rows than the main evaluation"
            raise RuntimeError(message)
    return measured
