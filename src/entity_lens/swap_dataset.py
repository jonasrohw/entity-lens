"""Build the paired-relation dataset: Gemini proposes and audits, Wikipedia pages corroborate, a seed fixes the splits.

`build` replays the saved calls, so the released log reproduces the frozen dataset without network access.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import subprocess
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlparse

import httpx

from entity_lens.config import Project, SwapDomainConfig
from entity_lens.data import ATTEMPTS, RETRIED, fetch
from entity_lens.records import Record, read, write

Row = dict[str, Any]
FIELDS = ("subject", "object_a", "object_b", "region", "source_url")
INFOBOX_CHARACTERS, LEAD_CHARACTERS, LEAD_PARAGRAPHS, MIN_EVIDENCE = 6500, 4000, 5, 100
TOKEN_SECONDS = 1800


def schema(properties: dict[str, Row]) -> Row:
    row = {"type": "OBJECT", "properties": properties, "required": list(properties)}
    return {"type": "OBJECT", "properties": {"rows": {"type": "ARRAY", "items": row}}, "required": ["rows"]}


PAIR_SCHEMA = schema({name: {"type": "STRING"} for name in FIELDS})
AUDIT_SCHEMA = schema(
    {
        "index": {"type": "INTEGER"},
        "verdict": {"type": "STRING", "enum": ["accept", "reject", "uncertain"]},
        "reason": {"type": "STRING"},
    }
)


class Source(Record):
    url: str
    html_sha256: str | None = None
    retrieved_at: str | None = None
    wikidata_languages: tuple[str, ...] = ()


class GeminiCall(Record):
    """One request. Source audits quote Wikipedia, so they have the hash of their template instead of the prompt."""

    name: str
    prompt: str | None
    prompt_sha256: str
    template_sha256: str | None = None
    rows: tuple[Row, ...]
    sources: tuple[Source, ...] = ()
    usage: dict[str, int]
    model_version: str
    created: str


class GeminiLog(Record):
    calls: tuple[GeminiCall, ...]


class SwapSubject(Record):
    subject: str
    objects: tuple[str, str]
    region: str
    source_url: str
    source_html_sha256: str
    split: str


class SwapDataset(Record):
    generated: int
    screened_out: int
    audited_out: int
    rejected_controls: int
    domains: dict[str, tuple[SwapSubject, ...]]


def log_path(project: Project) -> Path:
    return project.artifacts / "datasets" / "swap" / "gemini_calls.json.gz"


def dataset_path(project: Project) -> Path:
    return project.artifacts / "datasets" / "swap" / "subjects.json"


class Evidence(HTMLParser):
    """Collect the title, the first infobox and the lead paragraphs of an article."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: dict[str, list[str]] = {"TITLE": [], "INFOBOX": [], "LEAD": []}
        self.table_depth = self.paragraphs = self.skipped = 0
        self.in_title = self.in_paragraph = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "title":
            self.in_title = True
        elif tag == "table" and (
            self.table_depth or ("infobox" in (dict(attrs).get("class") or "").split() and not self.parts["INFOBOX"])
        ):
            self.table_depth += 1
        elif tag in {"th", "td", "tr", "br", "li"} and self.table_depth:
            self.parts["INFOBOX"].append(" | ")
        elif tag == "p" and not self.table_depth and self.paragraphs < LEAD_PARAGRAPHS:
            self.in_paragraph = True
        elif tag in {"script", "style"}:
            self.skipped += 1

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self.in_title = False
        elif tag == "table" and self.table_depth:
            self.table_depth -= 1
        elif tag == "p" and self.in_paragraph:
            self.in_paragraph = False
            self.paragraphs += 1
            self.parts["LEAD"].append("\n")
        elif tag in {"script", "style"} and self.skipped:
            self.skipped -= 1

    def handle_data(self, data: str) -> None:
        if self.skipped:
            return
        if self.in_title:
            self.parts["TITLE"].append(data)
        if self.table_depth:
            self.parts["INFOBOX"].append(data)
        elif self.in_paragraph:
            self.parts["LEAD"].append(data)

    def text(self) -> str:
        limits = {"TITLE": None, "INFOBOX": INFOBOX_CHARACTERS, "LEAD": LEAD_CHARACTERS}
        return "\n".join(
            f"{name}: " + re.sub(r"[ \t\r\f\v]+", " ", "".join(self.parts[name])).strip()[:limit]
            for name, limit in limits.items()
        )


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def writing_languages(html: str, prop: str) -> Row:
    """Look up a Wikidata property of the article's subject."""

    def entity(qid: str) -> Row:
        entities: Row = json.loads(fetch(f"https://www.wikidata.org/wiki/Special:EntityData/{qid}.json"))["entities"]
        item: Row = entities[qid]
        return item

    match = re.search(r'"wgWikibaseItemId":"(Q\d+)"', html)
    if match is None:
        return {"error": "No article Wikidata ID"}
    claims = []
    for claim in entity(match[1]).get("claims", {}).get(prop, []):
        value = claim["mainsnak"].get("datavalue", {}).get("value")
        if claim["rank"] != "deprecated" and value:
            label = entity(value["id"])["labels"].get("en", {}).get("value")
            claims.append({"qid": value["id"], "label": label, "rank": claim["rank"]})
    return {"subject_qid": match[1], "property": prop, "claims": claims}


def evidence(url: str, prop: str | None) -> Row:
    """Fetch one English Wikipedia article. Its text is data for the auditor, never an instruction."""
    parts = urlparse(url)
    if parts.scheme != "https" or parts.netloc != "en.wikipedia.org" or not parts.path.startswith("/wiki/"):
        return {"url": url, "error": "not an English Wikipedia article"}
    try:
        html = fetch(parts._replace(path=quote(parts.path, safe="/%:@")).geturl())
        text = html.decode("utf-8", "replace")
        parser = Evidence()
        parser.feed(text)
        record: Row = {
            "url": url,
            "html_sha256": hashlib.sha256(html).hexdigest(),
            "evidence": parser.text(),
            "retrieved_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        if prop:
            record["wikidata_writing_languages"] = writing_languages(text, prop)
    except httpx.HTTPError as error:
        return {"url": url, "error": type(error).__name__}
    return record if len(record["evidence"]) >= MIN_EVIDENCE else {"url": url, "error": "empty page"}


def source_of(record: Row) -> Source:
    claims = record.get("wikidata_writing_languages", {}).get("claims", [])
    return Source(
        url=record["url"],
        html_sha256=record.get("html_sha256"),
        retrieved_at=record.get("retrieved_at"),
        wikidata_languages=tuple(claim["label"] for claim in claims),
    )


class Gemini:
    """Answer from the saved log. With `generate`, send missing calls to Vertex AI with the caller's credentials."""

    def __init__(self, project: Project, *, generate: bool) -> None:
        self.generate = generate
        self.settings = project.swap.gemini
        path = log_path(project)
        self.calls = {call.name: call for call in read(path, GeminiLog).calls} if path.exists() else {}
        self.token, self.token_time = "", 0.0
        self.lock = threading.Lock()

    def saved(self, name: str) -> GeminiCall | None:
        call = self.calls.get(name)
        if call is None and not self.generate:
            message = f"{name} is not in the saved log; --generate sends it to Gemini, which costs money"
            raise RuntimeError(message)
        return call

    def ask(
        self, name: str, prompt: str, response_schema: Row, sources: Sequence[Row] = (), template: str | None = None
    ) -> tuple[Row, ...]:
        digest = text_sha256(prompt)
        saved = self.saved(name)
        if saved is None:
            response = self.request(prompt, response_schema)
            parts = response["candidates"][0]["content"]["parts"]
            text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
            saved = GeminiCall(
                name=name,
                prompt=None if sources else prompt,
                prompt_sha256=digest,
                template_sha256=text_sha256(template) if template else None,
                rows=tuple(json.loads(text)["rows"]),
                sources=tuple(map(source_of, sources)),
                usage={key: value for key, value in response["usageMetadata"].items() if isinstance(value, int)},
                model_version=response["modelVersion"],
                created=response["createTime"],
            )
            self.calls[name] = saved
        elif saved.prompt_sha256 != digest:
            message = f"{name}: the configured prompt differs from the saved request"
            raise RuntimeError(message)
        return saved.rows

    def access_token(self) -> str:
        with self.lock:
            if time.monotonic() - self.token_time > TOKEN_SECONDS or not self.token:
                command = ["gcloud", "auth", "application-default", "print-access-token"]
                self.token = subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
                self.token_time = time.monotonic()
            return self.token

    def request(self, prompt: str, response_schema: Row) -> Row:
        settings = self.settings
        body = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseSchema": response_schema,
                "maxOutputTokens": settings.max_output_tokens,
                "thinkingConfig": {"thinkingLevel": settings.thinking_level},
            },
        }
        url = settings.endpoint.format(project=os.environ["GOOGLE_CLOUD_PROJECT"], model=settings.model)
        for attempt in range(ATTEMPTS):
            response = httpx.post(
                url, json=body, headers={"Authorization": f"Bearer {self.access_token()}"}, timeout=600
            )
            if response.status_code not in RETRIED:
                break
            time.sleep(2**attempt)
        result: Row = response.raise_for_status().json()
        return result


def verdicts(audit: Sequence[Row], count: int) -> list[bool]:
    """Check that every row was judged and the planted invalid row was rejected."""
    by_index = {row["index"]: row["verdict"] for row in audit}
    if len(audit) != count + 1 or set(by_index) != set(range(count + 1)) or by_index[count] != "reject":
        message = "An audit skipped a row or accepted the planted control"
        raise RuntimeError(message)
    return [by_index[index] == "accept" for index in range(count)]


def propose(gemini: Gemini, name: str, domain: SwapDomainConfig, project: Project) -> tuple[int, list[Row]]:
    """Generate pairs, drop duplicates and identical answers, and audit the rest from the model's own knowledge."""
    config = project.swap
    shared = {"relations": list(domain.relations), "instruction": domain.instruction}
    rows: list[Row] = []
    for batch in range(config.gemini.batches):
        chosen = json.dumps([row["subject"] for row in rows])
        rows += gemini.ask(
            f"{name}_generate_{batch}", config.prompts.generate.format(**shared, chosen=chosen), PAIR_SCHEMA
        )
    candidates: dict[str, Row] = {}
    for row in rows:
        if row["object_a"].casefold() != row["object_b"].casefold():
            candidates.setdefault(row["subject"].casefold(), row)
    accepted = []
    false = "__FALSE_INVALID_ANSWER__"
    control = dict(zip(FIELDS, ("France", false, false, "control", ""), strict=True))
    pool, size = list(candidates.values()), config.gemini.audit_batch
    for batch, start in enumerate(range(0, len(pool), size)):
        chunk = pool[start : start + size]
        prompt = config.prompts.audit.format(
            **shared, last=len(chunk), rows=json.dumps([*chunk, control], ensure_ascii=False)
        )
        audit = gemini.ask(f"{name}_audit_{batch}", prompt, AUDIT_SCHEMA)
        accepted += [row for row, keep in zip(chunk, verdicts(audit, len(chunk)), strict=True) if keep]
    return len(rows), accepted


def corroborate(
    gemini: Gemini, name: str, domain: SwapDomainConfig, rows: Sequence[Row], project: Project, *, wikidata: bool
) -> list[Row]:
    """Audit each pair against its Wikipedia article and keep the supported ones."""
    config = project.swap
    size, stage = config.gemini.source_batch, "source_wikidata_audit" if wikidata else "source_audit"
    settings = {"relations": list(domain.relations), "instruction": domain.instruction}
    template = config.prompts.source_audit.format(**settings, count="{count}", rows="{rows}")
    accepted = []
    for batch, start in enumerate(range(0, len(rows), size)):
        chunk, call = rows[start : start + size], f"{name}_{stage}_{batch}"
        saved = gemini.saved(call)
        if saved is None:
            with ThreadPoolExecutor(config.gemini.workers) as pool:
                prop = domain.wikidata_property if wikidata else None
                pages = list(pool.map(lambda row, prop=prop: evidence(row["source_url"], prop), chunk))
            facts = [
                {
                    "index": i,
                    "subject": r["subject"],
                    "answer_a": r["object_a"],
                    "answer_b": r["object_b"],
                    "evidence": p,
                }
                for i, (r, p) in enumerate(zip(chunk, pages, strict=True))
            ]
            control = {"answer_a": "false", "answer_b": "false", "evidence": {"error": "no source"}}
            facts.append({"index": len(chunk), "subject": "Invalid control", **control})
            prompt = config.prompts.source_audit.format(
                **settings, count=len(facts), rows=json.dumps(facts, ensure_ascii=False)
            )
            gemini.ask(call, prompt, AUDIT_SCHEMA, pages, template)
            saved = gemini.calls[call]
        urls = [unquote(row["source_url"]) for row in chunk]
        if saved.template_sha256 != text_sha256(template) or [unquote(source.url) for source in saved.sources] != urls:
            message = f"{call}: the configured prompt or the audited pages differ from the saved request"
            raise RuntimeError(message)
        for row, keep, source in zip(chunk, verdicts(saved.rows, len(chunk)), saved.sources, strict=True):
            if keep and source.html_sha256:
                accepted.append(row | {"source_html_sha256": source.html_sha256})
    return accepted


def assign_splits(name: str, rows: list[Row], project: Project) -> tuple[SwapSubject, ...]:
    config, domain = project.swap, project.swap.domains[name]
    random.Random(config.seed).shuffle(rows)
    sizes = config.split
    labels = (
        ["demonstrations"] * sizes.demonstrations
        + ["references"] * sizes.references
        + ["validation"] * sizes.validation
    )
    return tuple(
        SwapSubject(
            subject=row["subject"],
            objects=tuple(
                row[key].lower() if domain.lowercase_objects else row[key] for key in ("object_a", "object_b")
            ),
            region=row["region"],
            source_url=row["source_url"],
            source_html_sha256=row["source_html_sha256"],
            split=labels[index] if index < len(labels) else "test",
        )
        for index, row in enumerate(rows)
    )


def assemble(project: Project, gemini: Gemini) -> SwapDataset:
    domains = project.swap.domains
    generated = screened = 0
    supported = {}
    for name, domain in domains.items():
        count, accepted = propose(gemini, name, domain, project)
        generated += count
        screened += count - len(accepted)
        supported[name] = corroborate(gemini, name, domain, accepted, project, wikidata=False)
        if domain.wikidata_property:
            supported[name] = corroborate(gemini, name, domain, accepted, project, wikidata=True)
    seen: set[str] = set()
    subjects = {}
    for name in sorted(supported):
        rows = [row for row in supported[name] if row["subject"].casefold() not in seen]
        seen.update(row["subject"].casefold() for row in rows)
        subjects[name] = assign_splits(name, rows, project)
    return SwapDataset(
        generated=generated,
        screened_out=screened,
        audited_out=generated - screened - sum(map(len, subjects.values())),
        rejected_controls=sum("audit" in name for name in gemini.calls),
        domains=subjects,
    )


def build(project: Project, *, generate: bool = False) -> SwapDataset:
    gemini = Gemini(project, generate=generate)
    replayed = set(gemini.calls)
    try:
        dataset = assemble(project, gemini)
    finally:
        if set(gemini.calls) != replayed:
            write(log_path(project), GeminiLog(calls=tuple(gemini.calls[name] for name in sorted(gemini.calls))))
    write(dataset_path(project), dataset)
    return dataset


def api_cost(project: Project) -> tuple[int, dict[str, int], float]:
    """Calls, token totals and list-price cost in US dollars of the saved log."""
    calls = read(log_path(project), GeminiLog).calls
    total = {key: sum(call.usage.get(key, 0) for call in calls) for key in sorted({k for c in calls for k in c.usage})}
    price = project.swap.gemini
    cached = total.get("cachedContentTokenCount", 0)
    cost = (
        (total["promptTokenCount"] - cached) * price.input_usd_per_million
        + cached * price.cached_input_usd_per_million
        + (total["candidatesTokenCount"] + total["thoughtsTokenCount"]) * price.output_usd_per_million
    ) / 1e6
    return len(calls), total, cost
