"""Run the graph experiment through run.py on the public context split.

Call tree:
run.main()
+-- run_graph -> select_items -> examples -> build and validate candidate edges
    |-- preview -> render the selector and decision instructions
    |-- replay -> read saved scores and reconstruct each exact input
    |-- predict -> rank the links and the two verdicts, then run a target control
    +-- export -> check inputs -> verify RDF paths -> score against references
"""

import hashlib
import json
import shutil

from evidence import STAGES, export
from inference import examples, predict
from omni import MODEL, MODEL_DIR, REV, ROOT, compact
from paths import HERE, choices, with_transcripts
from rank import LINK, instruction

from run import context_rows, digest, save_json, select_items

RELEASE = ROOT / "with-context" / MODEL_DIR / "graph"


def replay(items, path):
    """Select frozen score rows and reject duplicates or incomplete selections.

    Processing flow:
    release rows -> selected keys -> individual stage scores
    """
    frozen = {}
    scores = {}
    for branch in STAGES:
        scores[branch] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        key = record["key"]
        if key not in items:
            continue
        if key in frozen:
            raise ValueError(f"{key}: duplicate release row")
        frozen[key] = record
        for branch, values in record["scores"].items():
            if branch not in scores:
                raise ValueError(f"{key}: unknown stage")
            scores[branch][key] = values
    if frozen.keys() != items.keys():
        raise ValueError("Incomplete score release")
    return scores, frozen


def directory(args, items, graphs, failed, prompt, release):
    """Isolate cached work by actual inputs, inference implementation and decoder.

    Processing flow:
    data and program identity -> distinct run folder -> store effective instructions and code
    """
    settings = {
        "model": MODEL,
        "revision": REV,
        "prompt": prompt,
        "replay": args.replay,
        "keys": list(items),
        "errors": failed,
        "files": {},
    }
    files = [
        *HERE.glob("*.py"),
        HERE.parent / "graph_store.py",
        HERE.parent / "trace.rq",
        HERE.parent / "shapes.ttl",
        HERE.parent / "requirements.txt",
        ROOT / "run.py",
        ROOT / "code/runner/omni.py",
        ROOT / "code/runner/prompts.py",
        ROOT / "requirements.txt",
        ROOT / "APRACE.json",
        ROOT / "references.csv",
        ROOT / "with-context" / "sarcasm-ontology.json",
    ]
    if args.replay:
        settings["release"] = digest(release)
    if args.transcripts:
        settings["transcript_columns"] = ["KEY", "SENTENCE"]
        settings["transcript_file"] = args.transcripts.name
    if args.weights:
        if not (args.weights / "config.json").is_file():
            raise ValueError("Expected the pinned weights folder with config.json")
        settings["local_weights"] = {}
        for path in sorted(args.weights.iterdir()):
            if path.is_file():
                stat = path.stat()
                settings["local_weights"][path.name] = [stat.st_size, stat.st_mtime_ns]
    for path in sorted(files):
        settings["files"][path.relative_to(ROOT).as_posix()] = digest(path)
    settings["views"] = hashlib.sha256(compact(graphs).encode("utf-8")).hexdigest()
    code = hashlib.sha256(compact(settings).encode("utf-8")).hexdigest()[:16]
    folder = ROOT / "runs" / "with-context" / ("graph-" + code)
    save_json(folder / "settings.json", settings)
    for path in files:
        dest = folder / "source" / path.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copyfile(path, dest)
    return folder


def run_graph(args):
    """Route one selection to preview, offline replay or fresh Qwen3 inference.

    Processing flow:
    selected keys -> evidence graphs -> menu and verdict scores -> trace and accuracy
    """
    items = context_rows()
    if args.clip is not None:
        if args.clip not in items:
            raise ValueError("Unknown clip on the context split")
        items = {args.clip: items[args.clip]}
    else:
        items = select_items(items, args.limit, args.seed)
    release = RELEASE / "scores.jsonl"
    if args.transcripts:
        items = with_transcripts(items, args.transcripts)
        release = RELEASE / "transcript-scores.jsonl"
    path = args.prompt or HERE / "decision.txt"
    prompt = path.read_text(encoding="utf-8-sig").strip()
    if not prompt or "[P1]" in prompt or "[next]" in prompt or "<|im_" in prompt:
        raise ValueError(
            "Use one plain decision instruction. See with-context/code/decisions/decision.txt"
        )
    graphs, failed = examples(items)
    if args.preview:
        if not graphs:
            raise ValueError(str(failed))
        key = next(iter(graphs))
        print(key, LINK, choices(graphs[key]), instruction("context", prompt), sep="\n\n")
        return
    folder = directory(args, items, graphs, failed, prompt, release)
    print(folder, flush=True)
    frozen = None
    if args.replay:
        scores, frozen = replay(items, release)
    else:
        scores = predict(graphs, prompt, folder, args.weights, control=True)
    export(items, graphs, failed, prompt, scores, folder, frozen)
