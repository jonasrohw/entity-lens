from __future__ import annotations

import json
import subprocess

import httpx
import pytest

from entity_lens import swap_dataset
from entity_lens.config import Project
from entity_lens.records import read
from entity_lens.swap_dataset import Gemini, GeminiLog, SwapDataset

PAGE = (
    "<html><head><script>ignored</script></head><body><div id='mw-content-text'><p>"
    + "Anna Example was born in Oslo and wrote in Norwegian. " * 20
    + '</p></div></body><script>"wgWikibaseItemId":"Q1"</script></html>'
)


def test_released_log_rebuilds_the_released_dataset(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every prompt is rendered from the configuration and must equal the request that was sent."""
    project = Project()
    released = read(swap_dataset.dataset_path(project), SwapDataset)
    monkeypatch.setattr(swap_dataset, "dataset_path", lambda _: tmp_path / "subjects.json")
    monkeypatch.setattr(Gemini, "request", lambda *args: pytest.fail("the log is incomplete"))
    assert swap_dataset.build(project) == released
    assert (released.generated, released.screened_out, released.audited_out) == (960, 27, 97)
    assert sum(map(len, released.domains.values())) == 836
    assert released.rejected_controls == 100
    calls, tokens, cost = swap_dataset.api_cost(project)
    assert calls == 112
    assert tokens["promptTokenCount"] == 1_495_398
    assert cost == pytest.approx(3.64, abs=0.005)


def answer(body: dict[str, object]) -> list[dict[str, object]]:
    """A stand-in for Gemini: eight fixed pairs, and audits that reject only the planted control."""
    prompt = body["contents"][0]["parts"][0]["text"]
    if "Build 80 factual" in prompt:
        return [
            {
                "subject": f"Writer {i}",
                "object_a": "Oslo",
                "object_b": "Oslo" if i == 0 else "Norwegian",
                "region": "Europe",
                "source_url": f"https://en.wikipedia.org/wiki/Writer_{i}",
            }
            for i in range(8)
        ]
    rows = json.loads(prompt[prompt.index("[{") :])
    return [
        {"index": i, "verdict": "accept" if i < len(rows) - 1 else "reject", "reason": "x"} for i in range(len(rows))
    ]


def test_build_from_scratch_then_replay(project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    domain = project.swap.domains["authors"]
    split = project.swap.split.model_copy(update={"demonstrations": 1, "references": 1, "validation": 1})
    project.__dict__["swap"] = project.swap.model_copy(update={"domains": {"authors": domain}, "split": split})
    sent: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        text = json.dumps({"rows": answer(json.loads(request.content))})
        payload = {
            "candidates": [{"content": {"parts": [{"text": "thinking", "thought": True}, {"text": text}]}}],
            "usageMetadata": {"promptTokenCount": 5, "cachedContentTokenCount": 0, "candidatesTokenCount": 1},
            "modelVersion": "gemini",
            "createTime": "now",
        }
        return httpx.Response(200, json=payload, request=request)

    def post(url: str, **options: object) -> httpx.Response:
        return respond(httpx.Request("POST", url, json=options["json"], headers=options["headers"]))

    monkeypatch.setattr(swap_dataset.httpx, "post", post)
    monkeypatch.setattr(swap_dataset, "fetch", lambda url: PAGE.encode())
    monkeypatch.setattr(swap_dataset, "writing_languages", lambda html, prop: {"claims": [{"label": "Norwegian"}]})
    monkeypatch.setattr(
        swap_dataset.subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, stdout="token\n")
    )
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "example")
    with pytest.raises(RuntimeError, match="--generate"):
        swap_dataset.build(project)
    assert not sent
    dataset = swap_dataset.build(project, generate=True)
    assert dataset.generated == 16
    assert dataset.screened_out == 9
    assert len(dataset.domains["authors"]) == 7
    assert dataset.domains["authors"][0].split == "demonstrations"
    log = read(swap_dataset.log_path(project), GeminiLog)
    assert len(sent) == len(log.calls)
    sourced = [call for call in log.calls if call.sources]
    assert sourced
    assert all(call.prompt is None for call in sourced)
    count = len(sent)
    assert swap_dataset.build(project) == dataset
    assert len(sent) == count


def test_changed_prompt_is_not_replayed(project: Project) -> None:
    gemini = Gemini(Project(), generate=False)
    name, call = next((n, c) for n, c in gemini.calls.items() if c.prompt)
    assert gemini.ask(name, call.prompt, {}) == call.rows
    with pytest.raises(RuntimeError, match="differs from the saved request"):
        gemini.ask(name, call.prompt + " ", {})


def test_changed_source_audit_is_not_replayed(monkeypatch: pytest.MonkeyPatch) -> None:
    project = Project()
    prompts = project.swap.prompts.model_copy(update={"source_audit": "other {relations} {instruction} {count} {rows}"})
    project.__dict__["swap"] = project.swap.model_copy(update={"prompts": prompts})
    monkeypatch.setattr(swap_dataset, "write", lambda *args: pytest.fail("nothing may be written"))
    with pytest.raises(RuntimeError, match="differ from the saved request"):
        swap_dataset.build(project)


def test_audit_must_reject_the_control() -> None:
    rows = [{"index": 0, "verdict": "accept"}, {"index": 1, "verdict": "reject"}]
    assert swap_dataset.verdicts(rows, 1) == [True]
    with pytest.raises(RuntimeError, match="planted control"):
        swap_dataset.verdicts([rows[0], {"index": 1, "verdict": "accept"}], 1)
    with pytest.raises(RuntimeError, match="skipped a row"):
        swap_dataset.verdicts(rows[1:], 1)


def test_evidence_rejects_other_hosts_and_failed_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "error" in swap_dataset.evidence("https://example.com/wiki/A", None)

    def fail(url: str) -> bytes:
        raise httpx.ConnectError(url)

    monkeypatch.setattr(swap_dataset, "fetch", fail)
    assert swap_dataset.evidence("https://en.wikipedia.org/wiki/A", None)["error"] == "ConnectError"
