"""Score the released replies or test a prompt on selected clips.

Call tree:
main()
|-- team or chain -> team.main -> observations, optional graph, prompts and decision
|-- arguments -> run_graph (optional evidence routing)
|-- arguments -> write_template (optional text export)
|-- load_protocol + select_items -> preview (no model) or continue
|-- experiment -> import the design's Qwen3 module
|-- generate (inference only) -> run_directory -> for each missing clip
|   +-- CustomExperiment.run or design.Experiment.run -> MLX -> JSON
+-- decisions -> score selected records -> results.csv and report
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "code/runner"))

from omni import MODEL, MODEL_DIR, REV, ROOT, read
from prompts import (
    CustomExperiment,
    context_text,
    custom_turns,
    load_protocol,
    verdict,
    write_template,
)

DESIGNS = ("target-only", "with-context")
POS, NEG = "sarcastic", "non_sarcastic"


def experiment(design):
    """Load the selected design's runner and its original label parser."""
    path = ROOT / design / MODEL_DIR / "experiment.py"
    spec = importlib.util.spec_from_file_location("experiment", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def context_rows():
    """Index the preceding dialogue in its released order.

    Processing flow:
    one row per target -> ordered dictionary keyed by clip ID
    """
    path = ROOT / "with-context" / "SHELDON-context.jsonl"
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        rows[item["key"]] = item
    return rows


def report(name, rows):
    """Report accuracy on every target and macro F1 on valid decisions.

    Processing flow:
    prediction pairs -> confusion counts -> scores for this condition
    """
    if not rows:
        return
    pairs = []
    positive = 0
    for row in rows:
        pairs.append((row["reference"], row["prediction"]))
        if row["reference"] == POS:
            positive += 1
    tp, tn = pairs.count((POS, POS)), pairs.count((NEG, NEG))
    fp, fn = pairs.count((NEG, POS)), pairs.count((POS, NEG))
    negative = len(rows) - positive
    invalid = len(rows) - tp - tn - fp - fn

    def pct(a, b):
        """Show a dash for a missing class.

        Processing flow:
        denominator -> percentage or dash
        """
        if not b:
            return "—"
        return f"{100 * a / b:.2f}%"

    def f1(n):
        """Compute the F1 score for one class from valid replies.

        Processing flow:
        correct count and mistakes -> harmonic mean or zero for an absent class
        """
        denominator = 2 * n + fp + fn
        if not denominator:
            return 0
        return 2 * n / denominator

    macro = "—"
    if len(rows) > invalid:
        macro = pct(f1(tp) + f1(tn), 2)
    print(
        f"{name:20} {len(rows):5} {pct(tp + tn, len(rows)):>9} {pct(tp, positive):>11} "
        f"{pct(tn, negative):>11} {macro:>10} {fp:4} {fn:4} {invalid:7}"
    )


def arguments():
    """Resolve the action before loading any media or weights.

    Processing flow:
    design and file -> action -> sample size and default video folder
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.epilog = "Run start/experiment.toml with python run.py team. For the RDF chain, use python run.py chain --help."
    parser.add_argument("design", choices=DESIGNS, nargs="?")
    parser.add_argument("--prompt", type=Path, help="Text file for a new experiment")
    parser.add_argument("--graph", action="store_true", help="Select RDF evidence for fresh context decisions")
    parser.add_argument("--transcripts", type=Path, help="Optional KEY,SENTENCE CSV for the graph experiment")
    parser.add_argument("--replay", action="store_true", help="Rebuild the released graph decisions offline")
    parser.add_argument("--template", type=Path, help="Save the six editable steps and exit")
    parser.add_argument("--preview", action="store_true", help="Show the first input offline")
    parser.add_argument("--videos", type=Path, help="Folder of target MP4s")
    parser.add_argument("--weights", type=Path, help="Local copy of the pinned MLX weights")
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--limit", type=int, help="Number of clips, including resumed clips")
    size.add_argument("--clip", help="Run one target by its dataset key, without .mp4")
    parser.add_argument("--audio-mask", type=Path, help="Reviewed audio intervals by clip, in seconds")
    size.add_argument("--all", action="store_true", help="Use every clip in this design")
    parser.add_argument(
        "--paired", action="store_true", help="Use the same 916 targets for either design"
    )
    parser.add_argument("--seed", type=int, help="Shuffle before selection with this seed")
    parser.add_argument("--export", action="store_true", help="Rebuild the archived results.csv")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit requires a positive integer. Use --all for the full dataset.")
    if args.transcripts and not args.graph:
        parser.error("--transcripts requires with-context --graph")
    if args.replay and not args.graph:
        parser.error("--replay requires with-context --graph")
    if args.graph:
        if args.design != "with-context" or args.template or args.export or args.videos or args.audio_mask:
            parser.error("Use with-context --graph with saved P1 observations and the supplied turns")
        if args.replay and (args.prompt or args.weights):
            parser.error("--replay uses the released prompt and saved scores")
        if args.clip is not None and args.seed is not None:
            parser.error("Select a single clip or a shuffled sample")
        if not args.all and args.limit is None and args.clip is None:
            args.limit = 1
        return args
    if not args.design and (args.prompt or args.template or args.videos or args.preview):
        parser.error("Choose target-only or with-context")
    if args.clip is not None and (not args.design or args.seed is not None):
        parser.error("--clip requires one design and cannot be combined with --seed")
    if args.audio_mask and not (args.videos or args.prompt):
        parser.error("--audio-mask requires --videos or --prompt")
    if args.template and (
        args.prompt
        or args.clip is not None
        or args.videos
        or args.preview
        or args.weights
        or args.limit
        or args.all
        or args.paired
        or args.seed is not None
        or args.export
    ):
        parser.error("Use --template FILE on its own with a design")
    if args.prompt:
        args.videos = args.videos or ROOT / "data" / "utterance_videos"
        if not args.all and args.limit is None and args.clip is None:
            args.limit = 1
    if args.weights and not args.videos:
        parser.error("--weights requires --videos or --prompt")
    if (
        args.export
        and (args.limit or args.clip is not None or args.paired or args.seed is not None or args.preview)
        and not args.videos
    ):
        parser.error("Use --export only for complete archived tables in their original order")
    return args


def select_items(items, limit, seed):
    """Give inference and scoring the same ordered sample.

    Processing flow:
    all eligible IDs -> optional shuffle -> first N IDs
    """
    keys = list(items)
    if limit is not None and limit > len(keys):
        raise ValueError(f"--limit exceeds {len(keys)} available clips. Use --all.")
    if seed is not None:
        random.Random(seed).shuffle(keys)
    selected = {}
    for key in keys[:limit]:
        selected[key] = items[key]
    return selected


def audio_windows(path, items):
    """Require a reviewed interval list for every selected clip.

    Processing flow:
    clip key -> ordered seconds from audio start -> reject overlaps and missing keys
    """
    from prompts import parse_object

    windows = parse_object(path.read_text(encoding="utf-8-sig"))
    for key in items:
        intervals = windows.get(key)
        if not isinstance(intervals, list):
            raise TypeError(f"{path}: missing interval list for {key}")
        previous = 0
        for pair in intervals:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError(f"{key}: expected [start_seconds, end_seconds]")
            for value in pair:
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise ValueError(f"{key}: expected finite seconds")
            start, end = pair
            if not previous <= start < end:
                raise ValueError(f"{key}: intervals must be positive in duration and cannot overlap")
            previous = end
    return windows


def preview(protocol, items):
    """Show the first input without loading MLX or the video.

    Processing flow:
    first ID -> system prompt -> custom conversation or six steps
    """
    key = next(iter(items))
    item = items[key]
    if "audio_mask_s" in protocol:
        print("Audio mask in seconds:", protocol["audio_mask_s"][key])
    print(f"Preview only. First target: {key}.mp4\n[system]\n{protocol['system']}")
    if "turns" in protocol:
        for i, prompt in enumerate(custom_turns(protocol, item), 1):
            print(f"\n[Turn {i}]\n{prompt}")
    else:
        for name, prompt in protocol["prompts"].items():
            print(f"\n[{name}]\n{prompt}")
            if name == "P1" and item is not None:
                print(context_text(item))
        print("\nShared ontologies and guides are omitted from this preview.")


def digest(path):
    """Identify a file by its bytes even if a teammate reuses the filename."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    """Publish a complete file even if an experiment stops mid write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")
    Path(f.name).replace(path)


def run_directory(args, protocol):
    """Identify the experiment independently of the selected sample size.

    Processing flow:
    prompts, model and input files -> experiment signature -> local directory
    """
    design = ROOT / args.design
    files = [
        ROOT / "run.py",
        ROOT / "code/runner/omni.py",
        ROOT / "code/runner/prompts.py",
        ROOT / "references.csv",
        ROOT / "requirements.txt",
        design / "protocol.json",
    ]
    if args.design == "with-context":
        files.append(design / "SHELDON-context.jsonl")
    if "turns" not in protocol:
        files += [
            design / MODEL_DIR / "experiment.py",
            ROOT / "APRACE.json",
            design / "sarcasm-ontology.json",
        ]
        if args.design == "with-context":
            files.append(design / "directness-guide.md")

    settings = {
        "design": args.design,
        "model": MODEL,
        "revision": REV,
        "protocol": protocol,
        "files": {},
    }
    for path in files:
        settings["files"][path.relative_to(ROOT).as_posix()] = digest(path)
    if args.weights:
        if not (args.weights / "config.json").is_file():
            raise ValueError(f"Missing config.json under --weights {args.weights}")
        # A local directory can change independently of the pinned download.
        settings["local_weights"] = {}
        for path in args.weights.iterdir():
            if path.is_file():
                stat = path.stat()
                settings["local_weights"][path.name] = [stat.st_size, stat.st_mtime_ns]
    signature = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    method = "six-steps"
    if "turns" in protocol:
        method = "custom"
    if "audio_mask_s" in protocol:
        method += "-masked"
    directory = ROOT / "runs" / args.design / f"{method}-{signature[:16]}"
    # Save the executed source and shared materials alongside the effective prompts.
    for path in files:
        copy = directory / "source" / path.relative_to(ROOT)
        if not copy.exists():
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_bytes(path.read_bytes())
    save_json(directory / "settings.json", settings)
    return directory


def generate(args, module, items, protocol):
    """Keep clip replies across sample sizes, with a separate table per selection.

    Processing flow:
    chosen clips -> existing records -> generate missing replies -> selected paths
    """
    clips = {}
    for key in items:
        path = args.videos / (key + ".mp4")
        if not path.is_file():
            raise ValueError(f"Missing {path}. Set --videos to your utterance_videos folder.")
        clips[key] = path

    directory = run_directory(args, protocol)
    selection = "all"
    if args.clip:
        selection = args.clip
    if args.limit is not None:
        selection = f"first-{args.limit}"
    if args.paired:
        selection = "paired-" + selection
    if args.seed is not None:
        selection += f"-seed-{args.seed}"
    records = {}
    selected = {}
    pending = 0
    for key, path in clips.items():
        name = f"{key}-{digest(path)[:16]}.json"
        records[key] = directory / "records" / name
        selected[key] = name
        if not records[key].exists():
            pending += 1
    # Keep an earlier result table intact if the actual video files change.
    batch = hashlib.sha256(json.dumps(selected).encode()).hexdigest()[:12]
    output = directory / f"{selection}-{batch}"
    save_json(
        output / "selection.json",
        {
            "seed": args.seed,
            "paired": args.paired,
            "count": len(items),
            "records": selected,
        },
    )
    print(f"{output}\n{pending} new, {len(items) - pending} resumed", flush=True)
    model = None
    for i, (key, dest) in enumerate(records.items(), 1):
        if dest.exists():
            continue
        if model is None:
            weights = args.weights
            if weights is None:
                from huggingface_hub import snapshot_download

                weights = snapshot_download(MODEL, revision=REV)
            engine = module.Experiment
            if "turns" in protocol:
                engine = CustomExperiment
            model = engine(weights, protocol)
        print(f"{i}/{len(items)} {key}", flush=True)
        save_json(dest, model.run(clips[key], items[key]))
    return output, records


def decisions(output, records, module, protocol, references):
    """Score only the records selected for this invocation.

    Processing flow:
    selected replies -> final turn, paired decisions or retry -> one row per verdict
    """
    for key, path in records.items():
        record = read(path)
        if "turns" in protocol:
            branches = {"custom": {"P5": record["replies"][-1]}}
            parse = verdict
        elif "conditions" in protocol:
            branches = {}
            for name in protocol["conditions"]:
                branches[name] = record[name]
            parse = module.verdict
        else:
            branches = {"baseline": record.get("retry", record)}
            parse = module.verdict
        for name, response in branches.items():
            yield {
                "key": key,
                "condition": name,
                "reference": references[key],
                "prediction": parse(response["P5"]) or "invalid",
                "retry": int("retry" in record),
                "p6": int("P6" in response),
                "record": Path(os.path.relpath(path, output)).as_posix(),
            }


def main():
    """Run the requested action from the repository root or another directory.

    Processing flow:
    arguments -> template or sample -> preview, inference or archived replies -> scores
    """
    if sys.argv[1:2] in (["chain"], ["team"]):
        shared = ROOT / "with-context" / "code"
        sys.path[:0] = [str(shared / "decisions"), str(shared)]
        try:
            from team import main as team_main

            team_main(sys.argv[2:], configured=sys.argv[1] == "team")
        except ImportError as error:
            raise SystemExit(f"{error}. See the model setup in README.md.") from None
        return
    args = arguments()
    if args.graph:
        code = ROOT / "with-context" / "code"
        sys.path[:0] = [str(code / "decisions"), str(code)]
        try:
            from entry import run_graph
        except ModuleNotFoundError as exc:
            raise SystemExit(f"{exc}. Install with python -m pip install -r with-context/code/requirements.txt") from None
        run_graph(args)
        return
    if args.template:
        write_template(args.design, args.template)
        print(f"Edit {args.template}, then use --prompt {args.template}")
        return
    with (ROOT / "references.csv").open(encoding="utf-8", newline="") as f:
        refs = {}
        for row in csv.DictReader(f):
            refs[row["key"]] = row["reference"]
    context = context_rows()
    designs = DESIGNS
    if args.design:
        designs = [args.design]
    for design in designs:
        protocol = load_protocol(design, args.prompt)
        if design == "with-context":
            pool = context
        elif args.paired:
            pool = dict.fromkeys(context)
        else:
            pool = dict.fromkeys(refs)
        if args.clip is not None:
            if args.clip not in pool:
                raise ValueError(f"Unknown clip for {design}: {args.clip}")
            items = {args.clip: pool[args.clip]}
        else:
            items = select_items(pool, args.limit, args.seed)
        if args.audio_mask:
            protocol["audio_mask_s"] = audio_windows(args.audio_mask, items)
        print(f"{design} | {len(items)} of {len(pool)} clips")
        if args.preview:
            preview(protocol, items)
            return
        module = experiment(design)
        if args.videos:
            output, records = generate(args, module, items, protocol)
        else:
            output = ROOT / design / MODEL_DIR
            records = {}
            # The released CSVs follow sorted filenames, even where JSONL order differs.
            order = items
            if args.export:
                order = sorted(items)
            for key in order:
                records[key] = output / "records" / key[0] / (key + ".json")
        rows = list(decisions(output, records, module, protocol, refs))
        if args.export or args.videos:
            table = output / "results.csv"
            with table.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            print(f"Predictions: {table}")
        print(
            "Condition                N  Accuracy  Recall (+)  Recall (-)   F1 valid   FP   FN Invalid"
        )
        if "turns" in protocol:
            report("Custom", rows)
        elif design == "target-only":
            report("Target only", rows)
            paired = []
            for row in rows:
                if row["key"] in context:
                    paired.append(row)
            if len(paired) < len(rows):
                report("Target only (paired)", paired)
        else:
            for branch in protocol["conditions"]:
                branch_rows = []
                for row in rows:
                    if row["condition"] == branch:
                        branch_rows.append(row)
                report(branch, branch_rows)


if __name__ == "__main__":
    try:
        main()
    except ImportError as error:
        raise SystemExit(
            f"{error}. For new predictions, install requirements.txt on Apple Silicon. "
            "Use --preview to inspect your prompt offline."
        ) from None
    except (OSError, TypeError, ValueError, KeyError, RuntimeError) as error:
        raise SystemExit(f"Error: {error}") from None
