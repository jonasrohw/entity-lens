from __future__ import annotations

from pathlib import Path

from entity_lens import data
from entity_lens.config import Project
from entity_lens.records import RelationMeasurement, read


def measurement_path(project: Project, model: str, relation: str) -> Path:
    return project.artifacts / "measurements" / model / f"{relation}.json.gz"


def bear_path(project: Project, model: str, relation: str) -> Path:
    return project.artifacts / "bear" / model / f"{relation}.json.gz"


def bear_directory(project: Project) -> Path:
    return project.artifacts / "datasets" / "bear"


def worker_path(project: Project, model: str, stage: str) -> Path:
    return project.artifacts / "workers" / f"{model}_{stage}.json"


def numeric_object_path(project: Project, model: str, relation: str) -> Path:
    return project.artifacts / "numeric_objects" / model / f"{relation}.json.gz"


def load_measurements(project: Project, key: str) -> dict[str, RelationMeasurement]:
    relations = data.entity_relations(project.data / "relations", project.protocol.dataset)
    return {r.key: read(measurement_path(project, key, r.key), RelationMeasurement) for r in relations}


def load_bear(project: Project, key: str) -> dict[str, RelationMeasurement]:
    relations = data.bear_relations(bear_directory(project))
    return {r.key: read(bear_path(project, key, r.key), RelationMeasurement) for r in relations}


def load_numeric_objects(project: Project, key: str) -> dict[str, RelationMeasurement]:
    names = sorted(project.protocol.years.relations)
    return {name: read(numeric_object_path(project, key, name), RelationMeasurement) for name in names}
