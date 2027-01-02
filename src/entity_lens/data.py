from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path

import httpx
from pydantic import BaseModel, ConfigDict, Field

from entity_lens.config import BearConfig, DatasetConfig

RAW_URL = "https://raw.githubusercontent.com/{repository}/{commit}/{path}"
ATTEMPTS = 5
RETRIED = frozenset({429, 500, 502, 503, 504})
USER_AGENT = "entity-lens-reproduction/1.0"
TREE_URL = "https://api.github.com/repos/{repository}/git/trees/{commit}?recursive=1"


class Sample(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    subject: str
    object: str


class RelationProperties(BaseModel):
    model_config = ConfigDict(frozen=True, extra="allow")

    relation_type: str
    domain_name: str
    range_name: str
    symmetric: bool


class Relation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="allow")

    key: str = ""
    sha256: str = ""
    name: str
    prompt_templates: tuple[str, ...] = Field(min_length=1)
    properties: RelationProperties
    samples: tuple[Sample, ...]

    @property
    def template(self) -> str:
        return self.prompt_templates[0]

    @property
    def domain(self) -> str:
        return self.properties.domain_name


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(url: str) -> bytes:
    if not url.startswith("https://"):
        message = f"Refusing non-HTTPS download: {url}"
        raise ValueError(message)
    for attempt in range(ATTEMPTS):
        response = httpx.get(url, headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=60)
        if response.status_code not in RETRIED:
            break
        time.sleep(2**attempt)
    return response.raise_for_status().content


def remote_paths(config: DatasetConfig) -> dict[str, str]:
    listing = json.loads(fetch(TREE_URL.format(repository=config.repository, commit=config.commit)))
    paths: dict[str, str] = {}
    for entry in listing["tree"]:
        parts = entry["path"].split("/")
        if len(parts) == 3 and parts[0] == "data" and parts[2].endswith(".json"):
            paths[parts[2].removesuffix(".json")] = parts[1]
    return paths


def download(config: DatasetConfig, destination: Path) -> list[Path]:
    destination.mkdir(parents=True, exist_ok=True)
    categories = remote_paths(config)
    missing = set(config.sha256) - set(categories)
    if missing:
        message = f"Pinned relations are absent upstream: {sorted(missing)}"
        raise RuntimeError(message)
    written = []
    for name, expected in sorted(config.sha256.items()):
        target = destination / f"{name}.json"
        if not target.exists() or sha256_file(target) != expected:
            url = RAW_URL.format(
                repository=config.repository,
                commit=config.commit,
                path=f"data/{categories[name]}/{name}.json",
            )
            payload = fetch(url)
            actual = hashlib.sha256(payload).hexdigest()
            if actual != expected:
                message = f"{name}: downloaded SHA-256 {actual} does not match {expected}"
                raise RuntimeError(message)
            target.write_bytes(payload)
        written.append(target)
    return written


def verify(config: DatasetConfig, directory: Path) -> None:
    for name, expected in config.sha256.items():
        actual = sha256_file(directory / f"{name}.json")
        if actual != expected:
            message = f"{name}: SHA-256 {actual} does not match pinned {expected}"
            raise RuntimeError(message)


def read_relation(path: Path) -> Relation:
    relation = Relation.model_validate_json(path.read_bytes())
    return relation.model_copy(update={"key": path.stem, "sha256": sha256_file(path)})


def load_relation(directory: Path, name: str, config: DatasetConfig) -> Relation:
    relation = read_relation(directory / f"{name}.json")
    if relation.sha256 != config.sha256[name]:
        message = f"{name}: SHA-256 {relation.sha256} does not match pinned {config.sha256[name]}"
        raise RuntimeError(message)
    return relation


def download_bear(config: BearConfig, destination: Path) -> None:
    """Write the first rows of every BEAR relation with entity subjects in the format of the LRE dataset."""

    def table(path: str) -> list[dict[str, str]]:
        text = fetch(RAW_URL.format(repository=config.repository, commit=config.commit, path=path)).decode()
        return list(csv.DictReader(text.splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE))

    destination.mkdir(parents=True, exist_ok=True)
    for entry in table(config.templates):
        key = entry["relation_id"]
        if entry["role"] != "pretrained" or not key.startswith("bear_") or key in config.excluded:
            continue
        rows = sorted(table(f"{config.relations}/{key}.tsv"), key=lambda row: config.roles.index(row["role"]))
        domain, label = entry["relation"].split(" → ")
        relation = {
            "name": entry["relation"],
            "prompt_templates": [entry["template"]],
            "properties": {"relation_type": "factual", "domain_name": domain, "range_name": label, "symmetric": False},
            "samples": [{"subject": r["subject"], "object": r["pretrained_answer"]} for r in rows[: config.rows]],
        }
        (destination / f"{key}.json").write_text(json.dumps(relation, ensure_ascii=False, indent=1) + "\n")


def bear_relations(directory: Path) -> list[Relation]:
    paths = sorted(directory.glob("*.json"))
    if not paths:
        message = f"No BEAR relations in {directory}; run the bear-dataset stage"
        raise FileNotFoundError(message)
    return [read_relation(path) for path in paths]


def all_relation_names(config: DatasetConfig) -> list[str]:
    return sorted(config.sha256)


def entity_relations(directory: Path, config: DatasetConfig) -> list[Relation]:
    relations = [load_relation(directory, name, config) for name in all_relation_names(config)]
    return [relation for relation in relations if relation.domain in config.entity_domains]
