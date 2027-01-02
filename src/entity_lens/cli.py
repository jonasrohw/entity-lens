from __future__ import annotations

from typing import Annotated

import typer

from entity_lens import (
    answers,
    artifacts,
    data,
    lens_variants,
    modeling,
    pipeline,
    prominence,
    reference_sets,
    scheduler,
    storage,
    swap,
    swap_dataset,
)
from entity_lens.config import Project
from entity_lens.records import write as write_record

app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False, add_completion=False)
ModelOption = Annotated[
    list[str] | None, typer.Option("--model", help="Model keys; defaults to every configured model")
]


def _models(project: Project, keys: list[str] | None) -> list[str]:
    return keys or [model.key for model in project.models.every]


def _job(name: str, gpus: int, *arguments: str) -> scheduler.Job:
    return scheduler.Job(name=name, command=scheduler.cli_command(*arguments), gpus=gpus)


def _run(project: Project, jobs: list[scheduler.Job]) -> None:
    devices = scheduler.available_devices(project.protocol.runtime.idle_gpu_memory_mib)
    scheduler.run_jobs(jobs, project.artifacts / "logs", devices)


@app.command("download-data")
def download_data() -> None:
    project = Project()
    data.download(project.protocol.dataset, project.data / "relations")


@app.command("bear-dataset")
def build_bear_dataset() -> None:
    project = Project()
    data.download_bear(project.protocol.bear, storage.bear_directory(project))


@app.command("download-models")
def download_models(model: ModelOption = None) -> None:
    project = Project()
    for key in _models(project, model):
        print(modeling.download(project.models.get(key), project.protocol.download))


@app.command("evaluate")
def evaluate(model: str, *, bear: Annotated[bool, typer.Option(help="Use the BEAR relations")] = False) -> None:
    pipeline.evaluate_model(Project(), model, bear=bear)


@app.command("evaluate-all")
def evaluate_all(model: ModelOption = None) -> None:
    project = Project()
    jobs = []
    for key in _models(project, model):
        gpus = project.models.get(key).gpus
        jobs += [
            _job(f"evaluate_{key}", gpus, "evaluate", key),
            _job(f"evaluate_bear_{key}", gpus, "evaluate", key, "--bear"),
        ]
    _run(project, jobs)


@app.command("answers")
def generate_answers(model: str) -> None:
    answers.generate(Project(), model)


@app.command("answers-all")
def answers_all(model: ModelOption = None) -> None:
    project = Project()
    jobs = [_job(f"answers_{key}", project.models.get(key).gpus, "answers", key) for key in _models(project, model)]
    _run(project, jobs)


@app.command("numeric-objects")
def numeric_objects() -> None:
    project = Project()
    pipeline.evaluate_without_trailing_space(project, project.experiments.numeric_objects.model)


@app.command("prompt-variants")
def run_prompt_variants() -> None:
    project = Project()
    lens_variants.run(project, *lens_variants.prompt_variants(project))


@app.command("layer-variants")
def run_layer_variants() -> None:
    project = Project()
    lens_variants.run(project, *lens_variants.layer_variants(project))


@app.command("prominence")
def generate_prominence(shard: int) -> None:
    prominence.generate(Project(), shard)


@app.command("reference-sets")
def run_reference_sets() -> None:
    reference_sets.run(Project())


@app.command("swap-dataset")
def build_swap_dataset(
    *, generate: Annotated[bool, typer.Option(help="Send calls that are not saved to Gemini (billed)")] = False
) -> None:
    """Rebuild the swap dataset from the saved Gemini calls."""
    swap_dataset.build(Project(), generate=generate)


@app.command("swap")
def run_swap() -> None:
    swap.run(Project())


@app.command("experiments")
def experiments() -> None:
    project = Project()
    settings = project.experiments
    shards = [
        (f"prominence_{i}", settings.prominence.model, ["prominence", str(i)])
        for i in range(settings.prominence.shards)
    ]
    jobs = [
        ("numeric_objects", settings.numeric_objects.model, ["numeric-objects"]),
        ("prompt_variants", settings.prompt_variants.model, ["prompt-variants"]),
        ("layer_variants", settings.layer_sweep.model, ["layer-variants"]),
        ("reference_sets", settings.reference_sets.model, ["reference-sets"]),
        ("swap", project.swap.model, ["swap"]),
        *shards,
    ]
    _run(project, [_job(name, project.models.get(model).gpus, *arguments) for name, model, arguments in jobs])


@app.command("corpus-download")
def corpus_download(*, verify_checksums: bool = False) -> None:
    from entity_lens import corpus

    project = Project()
    if not corpus.scan_record_path(project).exists():
        corpus.download(project, verify_checksums=verify_checksums)


@app.command("corpus-scan")
def corpus_scan() -> None:
    from entity_lens import corpus

    project = Project()
    if not corpus.scan_record_path(project).exists():
        corpus.scan(project, project.settings.workers)
        corpus.facts(project)


@app.command("wikipedia")
def wikipedia_retrieval() -> None:
    from entity_lens import wikipedia

    project = Project()
    if not wikipedia.retrieval_path(project, wikipedia.load_config(project)).exists():
        wikipedia.prepare(project)
        wikipedia.retrieve(project, project.settings.workers)


@app.command("attribute-rates")
def attribute_rates(model: ModelOption = None) -> None:
    from entity_lens import wikipedia

    project = Project()
    config = wikipedia.load_config(project)
    for key in model or [spec.key for spec in project.models.models]:
        if not wikipedia.attribute_rates_path(project, config, key).exists():
            wikipedia.score(project, key)


@app.command("report")
def report() -> None:
    from entity_lens import figures, latex, paper_values
    from entity_lens import report as paper_report

    project = Project()
    results = paper_report.build(project)
    output = project.artifacts / "paper"
    write_record(output / "results.json", results)
    latex.write_all(project, results, output / "tex")
    figures.agreement(project, results, output / "fig_agreement.pdf")
    print(paper_values.write(project, results, output).read_text().splitlines()[0])


@app.command("manifest")
def manifest() -> None:
    project = Project()
    print(artifacts.write_manifest(project.artifacts))


@app.command("verify-artifacts")
def verify_artifacts() -> None:
    project = Project()
    artifacts.verify_manifest(project.artifacts)
