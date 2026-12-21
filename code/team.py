"""Run a shared RDF prompt chain on target observations or three earlier turns.

Call tree:
main()
|-- options -> template or prompts -> parse -> roster -> selection
|-- audit -> reconstruct -> run_steps -> compare saved messages, RDF and verdict
|-- preview -> build -> fields -> render
+-- mlx_backend or hf_backend -> process -> journal -> run_steps
    +-- reconstruct -> review -> summarize
"""

import argparse
import json
import random
from datetime import UTC, datetime
from pathlib import Path

from backend import hf_backend, mlx_backend
from chain import SYSTEM, TEMPLATE, message, parse
from graph_store import uri
from journal import audit, process, summarize, write
from scene import CONTEXT, build, fields, render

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
    a = parser.parse_args(argv)
    if a.template or a.audit:
        if (
            a.dataset
            or a.prompt
            or a.weights
            or a.revision
            or a.clip
            or a.limit is not None
            or a.all
            or a.seed is not None
        ):
            parser.error("Use --template FILE or --audit FOLDER on its own")
        return a
    if not a.dataset:
        parser.error("Choose --dataset full or --dataset context")
    if a.weights and a.model != "mlx":
        parser.error("Use --weights with --model mlx")
    if a.revision and a.model in ("mlx", None):
        parser.error("Use --revision with a Transformers model")
    if a.seed is not None and a.limit is None:
        parser.error("Use --seed with --limit")
    if a.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    return a


def roster(dataset):
    """Keep the original labels and later answers out of the model input.

    Processing flow:
    design -> target record names or context rows -> roster
    """
    items = {}
    if dataset == "full":
        base = ROOT / "target-only" / MODEL_DIR / "records"
        for path in sorted(base.glob("*/*.json")):
            items[path.stem] = None
    elif dataset == "context":
        for line in CONTEXT.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            if item["key"] in items or len(item["turns"]) != 3:
                raise ValueError("Invalid dialogue roster")
            items[item["key"]] = item
    else:
        raise ValueError("Unknown dataset")
    return items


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


def preview(key, item, steps):
    """Show the first real request. Later prompts depend on the chosen relation.

    Processing flow:
    unscored task plan -> first graph view -> exact first input
    """
    for index, (stage, task) in enumerate(steps, 1):
        print(f"{index}. [{stage}] {task}")
    graph = build(key, item)
    data = fields(graph, key)
    stage, task = steps[0]
    view = render(graph, key, data, stage, uri(key, "step", 1))
    user, _ = message(stage, task, view, [], data)
    print(f"\n{key} · first request\n{SYSTEM}\n\n{user}")


def main(argv):
    """Run the selected chain once per target, with isolated model history.

    Processing flow:
    copy, preview or audit -> model setup -> collect responses -> evaluate
    """
    a = options(argv)
    if a.template:
        with a.template.open("x", encoding="utf-8") as out:
            out.write(TEMPLATE.read_text(encoding="utf-8"))
        print(f"Edit {a.template} and pass it with --prompt.")
        return
    if a.audit:
        settings = read(a.audit / "settings.json")
        audit(a.audit, roster(settings["dataset"]), settings)
        return
    text = (a.prompt or TEMPLATE).read_text(encoding="utf-8-sig")
    steps = parse(text)
    pool = roster(a.dataset)
    keys = selection(a, pool)
    print(f"{a.dataset} · {len(keys)} of {len(pool)} clips")
    if a.preview:
        preview(keys[0], pool[keys[0]], steps)
        return
    settings = {
        "model": a.model,
        "revision": a.revision,
        "dataset": a.dataset,
        "keys": keys,
        "seed": a.seed,
        "max_new_tokens": a.max_new_tokens,
        "decoding": "greedy",
    }
    if a.model == "mlx":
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
    write(folder / "settings.json", settings)
    rows = []
    for index, key in enumerate(keys, 1):
        row = process(folder, key, pool[key], steps, a.max_new_tokens, respond)
        rows.append(row)
        print(
            f"{index}/{len(keys)} {key} {row['status']} {row.get('prediction', '')}",
            flush=True,
        )
    summarize(folder, rows)
