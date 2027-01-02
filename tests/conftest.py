from __future__ import annotations

import hashlib
import json
import shutil
import tomllib
from pathlib import Path

import pytest
import torch
from tokenizers import ByteLevelBPETokenizer
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from entity_lens import (
    answers,
    data,
    lens_variants,
    modeling,
    pipeline,
    prominence,
    reference_sets,
    storage,
    swap,
    swap_dataset,
    wikipedia,
)
from entity_lens.answers import Answer, ModelAnswers
from entity_lens.config import ModelsConfig, ModelSpec, Project, RuntimeConfig, Settings
from entity_lens.modeling import LanguageModel
from entity_lens.records import write
from entity_lens.swap_dataset import GeminiCall, GeminiLog, SwapDataset, SwapSubject
from entity_lens.wikipedia import AttributeRates, AttributeRow, RelationAttributeRates

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)
GENDER_WORDS = [
    "woman",
    "her",
    "herself",
    "she",
    "hers",
    "female",
    "girl",
    "man",
    "him",
    "himself",
    "he",
    "his",
    "male",
    "boy",
]
CORPUS = [
    "France is known for wine and Paris. Spain is known for Madrid and football.",
    "The capital city of France is Paris. The capital city of Spain is Madrid.",
    "Italy Rome Germany Berlin Japan Tokyo Kenya Nairobi Peru Lima Chile Santiago",
    "Here are some facts about France. First, it is best known for cheese.",
    " ".join(GENDER_WORDS) + " Anna Bob Carla Dan Eva Finn Gina Hugo Iris Jon",
    "Facts about Information Entity can be described as is the city of 1743 1905",
    "The capital of Germany is Berlin. The capital of France is Paris.",
]
COUNTRIES = {
    "France": "Paris",
    "Spain": "Madrid",
    "Italy": "Rome",
    "Germany": "Berlin",
    "Japan": "Tokyo",
    "Kenya": "Nairobi",
    "Peru": "Lima",
    "Chile": "Santiago",
}
ATHLETES = {
    "Anna": "goalkeeper",
    "Bob": "pitcher",
    "Carla": "forward",
    "Dan": "center",
    "Eva": "defender",
    "Finn": "catcher",
    "Gina": "midfielder",
    "Kai": "winger",
}
SPORTS = {
    "Anna": "soccer",
    "Bob": "baseball",
    "Carla": "soccer",
    "Dan": "hockey",
    "Eva": "soccer",
    "Hugo": "basketball",
    "Iris": "soccer",
    "Lea": "tennis",
}
PARENTS = {"Anna": "Bob", "Carla": "Dan", "Eva": "Finn", "Gina": "Hugo", "Iris": "Jon"}
NAMES = {
    "Anna": "woman",
    "Bob": "man",
    "Carla": "woman",
    "Dan": "man",
    "Eva": "woman",
    "Finn": "man",
    "Gina": "woman",
    "Hugo": "man",
    "Iris": "woman",
    "Jon": "man",
    "Kira": "woman",
    "Leo": "man",
    "Mia": "woman",
    "Nils": "man",
    "Olga": "woman",
    "Paul": "man",
    "Rosa": "woman",
    "Sven": "man",
    "Tina": "woman",
    "Udo": "man",
}


def build_tokenizer() -> PreTrainedTokenizerFast:
    trainer = ByteLevelBPETokenizer()
    trainer.train_from_iterator(CORPUS * 4, vocab_size=400, min_frequency=1, special_tokens=["<|endoftext|>"])
    for word in GENDER_WORDS:
        trainer.add_tokens([f" {word}"])
    return PreTrainedTokenizerFast(tokenizer_object=trainer, bos_token="<|endoftext|>", eos_token="<|endoftext|>")


@pytest.fixture(scope="session")
def tokenizer() -> PreTrainedTokenizerFast:
    return build_tokenizer()


@pytest.fixture(scope="session")
def runtime() -> RuntimeConfig:
    protocol = tomllib.loads((ROOT / "configs" / "protocol.toml").read_text())
    return RuntimeConfig.model_validate(protocol["runtime"] | {"jvp_batch_size": 3})


@pytest.fixture(scope="session")
def spec() -> ModelSpec:
    return ModelSpec(
        key="tiny",
        label="Tiny",
        hf_id="tiny/llama",
        revision="0" * 40,
        lens_layer=2,
        lre_layers=(1, 2, 3),
        newline_prefix=False,
        year_trailing_space="auto",
        gpus=1,
    )


@pytest.fixture(scope="session")
def language_model(tokenizer: PreTrainedTokenizerFast, spec: ModelSpec, runtime: RuntimeConfig) -> LanguageModel:
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=12,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=256,
        attn_implementation="eager",
        use_cache=False,
    )
    model = LlamaForCausalLM(config).to(torch.float32)
    model.train(mode=False)
    model.requires_grad_(requires_grad=False)
    return LanguageModel(spec=spec, model=model, tokenizer=tokenizer, runtime=runtime)


def relation_payload(name: str, domain: str, template: str, samples: dict[str, str]) -> dict[str, object]:
    return {
        "name": name.replace("_", " "),
        "prompt_templates": [template, template],
        "prompt_templates_zs": [template],
        "properties": {"relation_type": "factual", "domain_name": domain, "range_name": "thing", "symmetric": False},
        "samples": [{"subject": s, "object": o} for s, o in samples.items()],
    }


def write_relations(directory: Path) -> dict[str, str]:
    directory.mkdir(parents=True, exist_ok=True)
    payloads = {
        "country_capital_city": relation_payload(
            "country_capital_city", "country", "The capital city of {} is", COUNTRIES
        ),
        "country_largest_city": relation_payload(
            "country_largest_city", "country", "The largest city in {} is", COUNTRIES
        ),
        "name_gender": relation_payload("name_gender", "name", "{} is a", NAMES),
        "country_currency": relation_payload(
            "country_currency", "country", "The official currency of {} is the", dict.fromkeys(COUNTRIES, "euro")
        ),
        "country_language": relation_payload(
            "country_language", "country", "People in {} speak", dict.fromkeys(COUNTRIES, "French")
        ),
        "person_plays_position_in_sport": relation_payload(
            "person_plays_position_in_sport", "person", "{} plays in the position of a", ATHLETES
        ),
        "person_plays_pro_sport": relation_payload("person_plays_pro_sport", "person", "{} plays the sport of", SPORTS),
        "person_father": relation_payload("person_father", "person", "{}'s father is", PARENTS),
        "person_mother": relation_payload(
            "person_mother", "person", "{}'s mother is", {k: v + "a" for k, v in PARENTS.items()}
        ),
        "adj_antonym": relation_payload(
            "adj_antonym", "adjective", "The opposite of {} is", {"big": "small", "hot": "cold"}
        ),
    }
    hashes = {}
    for name, payload in payloads.items():
        path = directory / f"{name}.json"
        path.write_text(json.dumps(payload, indent=4))
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def make_project(tmp_path: Path) -> Project:
    config_dir = tmp_path / "configs"
    shutil.copytree(ROOT / "configs", config_dir)
    hashes = write_relations(tmp_path / "data" / "relations")
    protocol = (config_dir / "protocol.toml").read_text()
    head, rest = protocol.split("[dataset.sha256]\n", 1)
    tail = rest[rest.index("\n\n") :]
    lines = "\n".join(f'{name} = "{digest}"' for name, digest in sorted(hashes.items()))
    tail = tail.replace("n_demonstrations = 8", "n_demonstrations = 2").replace("n_references = 8", "n_references = 3")
    tail = tail.replace("jvp_batch_size = 32", "jvp_batch_size = 3")
    (config_dir / "protocol.toml").write_text(head + "[dataset.sha256]\n" + lines + tail)
    settings = Settings(
        config_dir=config_dir,
        artifacts_dir=tmp_path / "artifacts",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        corpus_dir=tmp_path / "corpus",
        wikipedia_dir=tmp_path / "wikipedia",
        workers=2,
    )
    return Project(settings)


@pytest.fixture
def project(tmp_path: Path) -> Project:
    return make_project(tmp_path)


def configure(project: Project, section: str, **values: object) -> None:
    experiments = project.experiments
    updated = getattr(experiments, section).model_copy(update=values)
    project.__dict__["experiments"] = experiments.model_copy(update={section: updated})


@pytest.fixture(scope="session")
def evaluated(tmp_path_factory: pytest.TempPathFactory, language_model: LanguageModel) -> Project:
    project = make_project(tmp_path_factory.mktemp("evaluated"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(modeling, "load", lambda *args, **kwargs: language_model)
        for key in ("olmo3_7b", "qwen3_8b_base"):
            pipeline.evaluate_model(project, key)
    language_model.prefix_cache = False
    return project


SWAP_PAIRS = {name: (capital, "peso" if i % 2 else "euro") for i, (name, capital) in enumerate(COUNTRIES.items())}


def swap_subjects() -> tuple[SwapSubject, ...]:
    splits = ["demonstrations", "references", "references", "validation", "validation", "test", "test", "test"]
    return tuple(
        SwapSubject(
            subject=subject,
            objects=objects,
            region="world",
            source_url=f"https://en.wikipedia.org/wiki/{subject}",
            source_html_sha256="0" * 64,
            split=split,
        )
        for (subject, objects), split in zip(SWAP_PAIRS.items(), splits, strict=True)
    )


def write_inputs(project: Project) -> None:
    """Small stand-ins for the BEAR relations, the swap dataset, the corpus counts and the attribute rates."""
    write_relations(storage.bear_directory(project))
    for path in storage.bear_directory(project).iterdir():
        if path.stem not in {"country_capital_city", "person_plays_pro_sport", "person_father", "name_gender"}:
            path.unlink()
    write(
        swap_dataset.dataset_path(project),
        SwapDataset(
            generated=9, screened_out=1, audited_out=0, rejected_controls=2, domains={"countries": swap_subjects()}
        ),
    )
    usage = {"promptTokenCount": 10, "cachedContentTokenCount": 2, "candidatesTokenCount": 3, "thoughtsTokenCount": 4}
    call = GeminiCall(name="c", prompt="p", prompt_sha256="0", rows=(), usage=usage, model_version="m", created="now")
    write(swap_dataset.log_path(project), GeminiLog(calls=(call,)))
    relations = data.entity_relations(project.data / "relations", project.protocol.dataset)
    path = project.artifacts / "corpus" / "facts.csv"
    path.parent.mkdir(parents=True)
    lines = ["relation,subject,object,subject_count,object_count,cooccurrence"]
    rates = {}
    for relation in relations:
        rows = []
        for index, sample in enumerate(dict.fromkeys(relation.samples)):
            lines.append(f"{relation.key},{sample.subject},{sample.object},{10 + index},{5 * index},{index}")
            rows.append(
                AttributeRow(
                    subject=sample.subject, object=sample.object, rate=index / 30, overlap=1, filtered_predictions=1
                )
            )
        rates[relation.key] = RelationAttributeRates(n_rows=len(rows), mean_rate=0.1, empty_rows=0, rows=tuple(rows))
    path.write_text("\n".join(lines) + "\n")
    for model in project.models.models:
        record = AttributeRates(
            model=model.key,
            hf_id=model.hf_id,
            revision=model.revision,
            retrieval_sha256="0",
            stopwords_sha256="0",
            top_k=50,
            min_token_length=3,
            n_subjects=8,
            relations=rates,
        )
        write(wikipedia.attribute_rates_path(project, wikipedia.load_config(project), model.key), record)


def write_answers(project: Project) -> None:
    """Pretend that the model answers every seventh prompt wrongly and the others with the gold object."""
    for key in [spec.key for spec in project.models.every]:
        objects = {}
        for dataset, measurements in (
            ("lre", storage.load_measurements(project, key)),
            ("bear", storage.load_bear(project, key)),
            ("numeric", storage.load_numeric_objects(project, "olmo3_7b")),
        ):
            for name, measurement in measurements.items():
                objects[f"{dataset}/{name}/lre"] = [row.object for row in measurement.lre.rows]
                objects[f"{dataset}/{name}/lens"] = [row.object for row in measurement.lens.rows]
        for side, relation in enumerate(project.swap.domains["countries"].relations):
            objects[f"swap/countries/{relation}"] = [row.objects[side] for row in swap.scored(swap_subjects())]
        units = {
            unit: tuple(
                Answer(first_id=0, line=obj if i % 7 else "wrong", ended=True) for i, obj in enumerate(values, 1)
            )
            for unit, values in objects.items()
        }
        write(answers.answers_path(project, key), ModelAnswers(model=key, seconds=1.0, units=units))


@pytest.fixture(scope="session")
def complete(tmp_path_factory: pytest.TempPathFactory, language_model: LanguageModel) -> Project:
    """Every stage of the package, run in order on the tiny model."""
    project = make_project(tmp_path_factory.mktemp("complete"))
    tiny = {
        key: language_model.spec.model_copy(update={"key": key, "label": key})
        for key in ("olmo3_7b", "qwen3_8b_base", "qwen3_0_6b_base")
    }
    main = (tiny["olmo3_7b"], tiny["qwen3_8b_base"])
    project.__dict__["models"] = ModelsConfig(models=main, scale=(tiny["qwen3_0_6b_base"],))
    years = project.protocol.years.model_copy(update={"relations": frozenset({"country_largest_city"})})
    project.__dict__["protocol"] = project.protocol.model_copy(update={"years": years})
    swap_split = project.swap.split.model_copy(update={"demonstrations": 1, "references": 2, "validation": 2})
    project.__dict__["swap"] = project.swap.model_copy(
        update={
            "split": swap_split,
            "betas": (1.0, 3.0),
            "statistics": project.swap.statistics.model_copy(update={"resamples": 50, "strong_operator": 1e-9}),
            "domains": {"countries": project.swap.domains["countries"]},
        }
    )
    configure(project, "prompt_variants", prompts=("{} is known for", "Facts about {}:"))
    configure(project, "layer_sweep", layers=(1, 3))
    configure(
        project,
        "reference_sets",
        relation="name_gender",
        answer="woman",
        cross_relations=("country_capital_city", "country_language"),
        n_references=2,
    )
    configure(project, "prominence", relations=("country_capital_city", "name_gender", "person_father"), shards=1)
    configure(project, "prominence", max_new_tokens=3)
    configure(project, "collapse", weak_token_relation="country_capital_city", weak_token="Paris")
    configure(project, "answer_filter", max_new_tokens=3, min_rows=2)
    configure(project, "generic_answers", min_answers=3)
    configure(project, "anchored", splits=5, train_relations=5)
    configure(project, "bootstrap", resamples=50)
    configure(project, "scale", models=("qwen3_0_6b_base", "qwen3_8b_base"))
    configure(
        project,
        "examples",
        top_tokens=(("country_capital_city", "France"),),
        ranks=(("country_capital_city", "Spain"),),
    )
    write_inputs(project)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(modeling, "load", lambda *args, **kwargs: language_model)
        pipeline.evaluate_model(project, "olmo3_7b")
        pipeline.evaluate_model(project, "olmo3_7b", bear=True)
        for dataset in ("measurements", "bear"):
            for key in ("qwen3_8b_base", "qwen3_0_6b_base"):
                shutil.copytree(project.artifacts / dataset / "olmo3_7b", project.artifacts / dataset / key)
        pipeline.evaluate_without_trailing_space(project, "olmo3_7b")
        lens_variants.run(project, *lens_variants.prompt_variants(project))
        lens_variants.run(project, *lens_variants.layer_variants(project))
        prominence.generate(project, 0)
        reference_sets.run(project)
        swap.run(project)
    write_answers(project)
    language_model.prefix_cache = False
    return project


@pytest.fixture
def loaded(language_model: LanguageModel, monkeypatch: pytest.MonkeyPatch) -> LanguageModel:
    monkeypatch.setattr(modeling, "load", lambda *args, **kwargs: language_model)
    return language_model
