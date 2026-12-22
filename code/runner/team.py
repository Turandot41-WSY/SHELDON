"""Run a prompt chain on saved observations with optional RDF and replay.

Call tree:
main()
|-- from_config or options -> template or prompts -> parse -> roster -> selection
|-- audit -> reconstruct -> run_steps -> compare saved messages, RDF and verdict
|-- preview -> prepare -> plain_view or fields and render
+-- chat_backend, mlx_backend or hf_backend -> process -> plain_steps or run_steps
    +-- reconstruct -> review -> summarize
"""

import argparse
import random
import tomllib
from datetime import UTC, datetime
from pathlib import Path

from backend import chat_backend, hf_backend, mlx_backend
from chain import SYSTEM, TEMPLATE, message, parse
from inputs import (
    APRACE_PATH,
    CONTEXT,
    RECORDS,
    SARCASM_PATH,
    plain_view,
    prepare,
    roster,
    vocabulary,
)
from journal import audit, process, summarize, write
from omni import MODEL, MODEL_DIR, REV, ROOT, read


def options(argv):
    """Choose one action and a dataset size.

    Processing flow:
    export, preview, offline audit or fresh run -> select allowed options
    """
    parser = argparse.ArgumentParser(
        prog="python run.py chain", description=__doc__.splitlines()[0]
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--template", type=Path, help="Create your own editable six step file"
    )
    action.add_argument(
        "--preview",
        action="store_true",
        help="Show the plan and first request without weights",
    )
    action.add_argument(
        "--model", help="Transformers chat model ID, local folder or mlx for Qwen3 Omni"
    )
    action.add_argument(
        "--audit", type=Path, help="Read back a saved run without model weights"
    )
    parser.add_argument(
        "--prompt", type=Path, help="Custom chain file, defaults to code/six-steps.txt"
    )
    parser.add_argument(
        "--dataset",
        choices=("full", "context"),
        help="All 1,359 targets or 916 with three preceding turns",
    )
    parser.add_argument("--weights", type=Path, help="Local MLX snapshot")
    parser.add_argument("--revision", help="Hugging Face model revision")
    parser.add_argument(
        "--max-new-tokens", type=int, default=128, help="Per free response"
    )
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--limit", type=int, help="How many clips to run (default 1)")
    size.add_argument(
        "--all", action="store_true", help="Use all clips in this dataset"
    )
    size.add_argument("--clip", help="Use one clip ID")
    parser.add_argument(
        "--seed", type=int, help="Shuffle before selecting --limit clips"
    )
    parser.add_argument(
        "--rdf",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Select one graph edge or use all observations",
    )
    parser.add_argument(
        "--trace",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save exchanges and allow offline replay",
    )
    parser.add_argument("--endpoint", default="", help="Exact chat completions URL")
    parser.add_argument("--api-key-env", default="SHELDON_API_KEY")
    parser.add_argument("--aprace", type=Path, default=APRACE_PATH)
    parser.add_argument("--sarcasm", type=Path, default=SARCASM_PATH)
    parser.add_argument(
        "--data-file", type=Path, help="Prepared Drive JSONL for the selected dataset"
    )
    a = parser.parse_args(argv)
    if a.template or a.audit:
        if (
            a.dataset
            or a.prompt
            or a.weights
            or a.revision
            or a.clip
            or a.limit is not None
            or a.data_file
            or a.endpoint
            or not a.rdf
            or not a.trace
            or a.all
            or a.seed is not None
        ):
            parser.error("Use --template FILE or --audit FOLDER on its own")
        return a
    if not a.dataset:
        parser.error("Choose --dataset full or --dataset context")
    if a.endpoint and (a.weights or a.revision):
        parser.error("Use --weights or --revision only with local models")
    if a.weights and a.model != "mlx":
        parser.error("Use --weights with --model mlx")
    if a.revision and a.model in ("mlx", None):
        parser.error("Use --revision with a Transformers model")
    if a.seed is not None and a.limit is None:
        parser.error("Use --seed with --limit")
    if a.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    return a


def selection(a, pool):
    """Choose only released IDs before opening any labels.

    Processing flow:
    sorted IDs -> optional shuffle -> subset or all keys
    """
    keys = sorted(pool)
    if a.clip:
        if a.clip not in pool:
            raise ValueError("Clip is outside this dataset")
        return [a.clip]
    if a.all:
        return keys
    if a.seed is not None:
        random.Random(a.seed).shuffle(keys)
    count = a.limit
    if count is None:
        count = 1
    if not 1 <= count <= len(keys):
        raise ValueError(f"Choose between 1 and {len(keys)} clips")
    return keys[:count]


def preview(key, item, steps, rdf, vocab):
    """Show the first real request. Later prompts depend on the chosen relation.

    Processing flow:
    unscored task plan -> first graph view -> exact first input
    """
    for index, (stage, task) in enumerate(steps, 1):
        print(f"{index}. [{stage}] {task}")
    state = prepare(key, item, rdf, vocab)
    stage, task = steps[0]
    if rdf:
        from scene import fields, render

        data = fields(state, key)
        view = render(state, key, data, stage, None, vocab)
    else:
        data = {}
        view = plain_view(state, stage, vocab)
    user, _ = message(stage, task, view, [], data)
    print(f"\n{key} · first request\n{SYSTEM}\n\n{user}")


EXAMPLE = ROOT / "rdf-chain" / MODEL_DIR / "example"


def from_config(argv):
    """Translate a small TOML file into the same validated chain options.

    Processing flow:
    read the selected TOML file -> choose the sample size and switches -> validate runner options
    """
    parser = argparse.ArgumentParser(
        prog="python run.py team",
        description="Run the settings in start/experiment.toml.",
    )
    parser.add_argument("--config", type=Path, default=ROOT / "start/experiment.toml")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--preview",
        action="store_true",
        help="Show the plan and first request without inference",
    )
    actions.add_argument(
        "--datasets", action="store_true", help="Show input sources and Drive copies"
    )
    actions.add_argument(
        "--audit", type=Path, help="Replay a traced run without model calls"
    )
    args = parser.parse_args(argv)
    if args.audit:
        return options(["--audit", str(args.audit)])
    if args.datasets:
        print("full | 1359 targets |", RECORDS)
        print(
            "https://drive.google.com/file/d/111yJNDQTdFbLWwOiXtGNFXfyOgp_YS_B/view?usp=drivesdk"
        )
        print("context | 916 targets plus 3 turns |", RECORDS, "and", CONTEXT)
        print(
            "https://drive.google.com/file/d/1t49NxD50DHNcL7ouutzyLf2ztpnxyyXv/view?usp=drivesdk"
        )
        return None
    with args.config.open("rb") as f:
        cfg = tomllib.load(f)
    model = cfg.pop("model", None)
    if not isinstance(model, str) or not model.strip():
        parser.error("model must be a model ID or directory")
    opts = ["--model", model]
    if args.preview:
        opts = ["--preview"]
    for flag in ("rdf", "trace"):
        on = cfg.pop(flag, False)
        if not isinstance(on, bool):
            parser.error(f"{flag} must be true or false")
        if on:
            opts.append("--" + flag)
        else:
            opts.append("--no-" + flag)
    size = cfg.pop("samples", 1)
    if size == "all":
        opts.append("--all")
    elif type(size) is int:
        opts.extend(["--limit", str(size)])
    elif isinstance(size, str) and size:
        opts.extend(["--clip", size])
    else:
        parser.error("samples must be a count, a clip ID or 'all'")
    if "api_key_env" in cfg:
        key_env = cfg.pop("api_key_env")
        if not isinstance(key_env, str):
            parser.error("api_key_env must name an environment variable")
        opts.extend(["--api-key-env", key_env])
    for name in (
        "dataset",
        "endpoint",
        "max_new_tokens",
        "seed",
        "revision",
    ):
        value = cfg.pop(name, "")
        if value != "":
            opts.extend(["--" + name.replace("_", "-"), str(value)])
    for name in ("prompt", "aprace", "sarcasm", "data_file", "weights"):
        path = cfg.pop(name, "")
        if path:
            opts.extend(["--" + name.replace("_", "-"), str(ROOT / path)])
    if cfg:
        parser.error("Unknown settings: " + ", ".join(cfg))
    return options(opts)


def main(argv, configured=False):
    """Run the selected chain once per target, with isolated model history.

    Processing flow:
    copy, preview or audit -> model setup -> collect responses -> evaluate
    """
    if configured:
        a = from_config(argv)
    else:
        a = options(argv)
    if a is None:
        return
    if a.template:
        with a.template.open("x", encoding="utf-8") as out:
            out.write(TEMPLATE.read_text(encoding="utf-8"))
        print(f"Edit {a.template} and pass it with --prompt.")
        return
    if a.audit:
        # Keep the workshop slides and commands from the previous release usable.
        if (
            a.audit.as_posix() in ("code/example", "code/example/edited")
            and not a.audit.exists()
        ):
            a.audit = EXAMPLE.parent / a.audit.relative_to("code")
        settings = read(a.audit / "settings.json")
        if not settings.get("trace", True):
            raise ValueError("This run has trace disabled. Enable trace for replay.")
        data_file = None
        if settings.get("input_snapshot"):
            data_file = a.audit / "inputs" / Path(settings["input_snapshot"]).name
        audit(a.audit, roster(settings["dataset"], data_file), settings)
        return
    text = (a.prompt or TEMPLATE).read_text(encoding="utf-8-sig")
    steps = parse(text, a.rdf)
    pool = roster(a.dataset, a.data_file)
    vocab = vocabulary(a.aprace, a.sarcasm)
    keys = selection(a, pool)
    print(f"{a.dataset} · {len(keys)} of {len(pool)} clips")
    print("Source:", a.data_file or RECORDS)
    if not a.data_file and a.dataset == "context":
        print("Context:", CONTEXT)
    print("Prompt:", a.prompt or TEMPLATE, "| RDF:", a.rdf, "| Trace:", a.trace)
    print("APRACE:", a.aprace, "| Sarcasm:", a.sarcasm)
    if a.preview:
        preview(keys[0], pool[keys[0]], steps, a.rdf, vocab)
        return
    settings = {
        "model": a.model,
        "rdf": a.rdf,
        "trace": a.trace,
        "revision": a.revision,
        "aprace": a.aprace.name,
        "sarcasm": a.sarcasm.name,
        "dataset": a.dataset,
        "keys": keys,
        "seed": a.seed,
        "max_new_tokens": a.max_new_tokens,
        "decoding": "greedy",
    }
    if a.data_file:
        settings["data_file"] = a.data_file.name
    if a.endpoint:
        settings.update(backend="chat", endpoint=a.endpoint, decoding="server")
        respond = chat_backend(a.model, a.endpoint, a.api_key_env)
    elif a.model == "mlx":
        settings.update(model=MODEL, revision=REV, backend="mlx")
        if a.weights:
            settings.update(weights=a.weights.name, revision="local")
        respond = mlx_backend(a.weights)
    else:
        settings["backend"] = "transformers"
        respond = hf_backend(a.model, a.revision, settings)
    folder = ROOT / "runs" / "chain" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True)
    print(folder, flush=True)
    (folder / "prompts.txt").write_text(text, encoding="utf-8")
    if a.trace:
        write(folder / "vocabulary.json", vocab)
        settings["vocabulary_saved"] = True
        if a.data_file:
            settings["input_snapshot"] = a.data_file.name
            (folder / "inputs").mkdir()
            (folder / "inputs" / a.data_file.name).write_bytes(a.data_file.read_bytes())
    write(folder / "settings.json", settings)
    rows = []
    for index, key in enumerate(keys, 1):
        row = process(
            folder,
            key,
            pool[key],
            steps,
            a.max_new_tokens,
            respond,
            vocab=vocab,
            rdf=a.rdf,
            trace=a.trace,
        )
        rows.append(row)
        print(
            f"{index}/{len(keys)} {key} {row['status']} {row.get('prediction', '')}",
            flush=True,
        )
    summarize(folder, rows, a.trace)
