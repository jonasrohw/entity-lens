from __future__ import annotations

import hashlib
import importlib.metadata
from pathlib import Path

import torch

from entity_lens import checks, data, modeling, storage
from entity_lens.config import ModelSpec, Project
from entity_lens.measure import answer_prior, measure_relation
from entity_lens.records import RuntimeChecks, WorkerRecord, write

PACKAGE_ROOT = Path(__file__).resolve().parent


def source_hashes() -> dict[str, str]:
    return {
        str(path.relative_to(PACKAGE_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(PACKAGE_ROOT.rglob("*.py"))
    }


def device_name(lm: modeling.LanguageModel) -> str:
    device = lm.output_device
    return torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)


def worker_record(lm: modeling.LanguageModel, runtime_checks: RuntimeChecks) -> WorkerRecord:
    return WorkerRecord(
        model=lm.spec.key,
        hf_id=lm.spec.hf_id,
        revision=lm.spec.revision,
        torch=torch.__version__,
        transformers=importlib.metadata.version("transformers"),
        device=device_name(lm),
        checks=runtime_checks,
        source_sha256=source_hashes(),
    )


def load_checked(project: Project, spec: ModelSpec, stage: str) -> modeling.LanguageModel:
    lm = modeling.load(spec, project.protocol.runtime)
    write(storage.worker_path(project, spec.key, stage), worker_record(lm, checks.prepare(lm, project.protocol.checks)))
    return lm


def evaluate_model(project: Project, key: str, *, bear: bool = False) -> None:
    protocol = project.protocol
    if bear:
        relations, path_of = data.bear_relations(storage.bear_directory(project)), storage.bear_path
    else:
        relations = data.entity_relations(project.data / "relations", protocol.dataset)
        path_of = storage.measurement_path
    pending = [r for r in relations if not path_of(project, key, r.key).exists()]
    if not pending:
        return
    lm = load_checked(project, project.models.get(key), "bear" if bear else "evaluation")
    prior = answer_prior(lm, protocol.answer_prior.contexts)
    for relation in sorted(pending, key=lambda r: -len(r.samples)):
        record = measure_relation(lm, relation, protocol, prior)
        write(path_of(project, key, relation.key), record)
        print(f"{key} {relation.key} faithfulness={record.lre.faithfulness:.4f} seconds={record.seconds:.0f}")


def evaluate_without_trailing_space(project: Project, key: str) -> None:
    protocol = project.protocol
    names = sorted(protocol.years.relations)
    pending = [name for name in names if not storage.numeric_object_path(project, key, name).exists()]
    if not pending:
        return
    lm = load_checked(project, project.models.get(key), "numeric_objects")
    prior = answer_prior(lm, protocol.answer_prior.contexts)
    for name in pending:
        relation = data.load_relation(project.data / "relations", name, protocol.dataset)
        write(
            storage.numeric_object_path(project, key, name),
            measure_relation(lm, relation, protocol, prior, trailing=False),
        )
