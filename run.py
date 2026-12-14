"""Score the archived replies or generate a new set of replies."""

import argparse
import csv
import importlib.util
import json
from pathlib import Path

from omni import MODEL, MODEL_DIR, REV, ROOT, read

DESIGNS = ("target-only", "with-context")
POS, NEG = "sarcastic", "non_sarcastic"


def experiment(design):
    path = ROOT / design / MODEL_DIR / "experiment.py"
    spec = importlib.util.spec_from_file_location("experiment", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def context_rows():
    path = ROOT / "with-context" / "SHELDON-context.jsonl"
    return {
        item["key"]: item
        for item in map(json.loads, path.read_text(encoding="utf-8").splitlines())
    }


def generate(args, module, items):
    directory = ROOT / "runs" / args.design
    model = None
    for i, (key, item) in enumerate(items.items(), 1):
        if args.limit and i > args.limit:
            break
        dest = directory / "records" / key[0] / (key + ".json")
        if dest.exists():
            continue
        clip = args.videos / (key + ".mp4")
        if not clip.is_file():
            raise FileNotFoundError(clip)
        if model is None:
            weights = args.weights
            if weights is None:
                from huggingface_hub import snapshot_download

                weights = snapshot_download(MODEL, revision=REV)
            model = module.Experiment(weights)
        print(f"{i}/{len(items)} {key}", flush=True)
        record = model.run(clip, item)
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = dest.with_suffix(".tmp")
        temp.write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        temp.replace(dest)
    return directory


def decisions(directory, design, module, references):
    for path in sorted((directory / "records").glob("*/*.json")):
        key = path.stem
        record = read(path)
        if design == "target-only":
            branches = {"baseline": record.get("retry", record)}
        else:
            branches = {name: record[name] for name in module.PROTOCOL["conditions"]}
        for name, response in branches.items():
            yield dict(
                key=key,
                condition=name,
                reference=references[key],
                prediction=module.verdict(response["P5"]) or "invalid",
                retry=int("retry" in record),
                p6=int("P6" in response),
                record=path.relative_to(directory).as_posix(),
            )


def report(name, rows):
    if not rows:
        return
    pairs = [(row["reference"], row["prediction"]) for row in rows]
    tp, tn = pairs.count((POS, POS)), pairs.count((NEG, NEG))
    fp, fn = pairs.count((NEG, POS)), pairs.count((POS, NEG))
    positive = sum(ref == POS for ref, _ in pairs)
    negative = len(rows) - positive
    invalid = len(rows) - tp - tn - fp - fn

    def pct(a, b):
        return f"{100 * a / b:.2f}%" if b else "—"

    def f1(n):
        return 2 * n / (2 * n + fp + fn) if 2 * n + fp + fn else 0

    macro = pct(f1(tp) + f1(tn), 2) if len(rows) > invalid else "—"
    print(
        f"{name:20} {len(rows):5} {pct(tp + tn, len(rows)):>9} {pct(tp, positive):>11} "
        f"{pct(tn, negative):>11} {macro:>10} {fp:4} {fn:4} {invalid:7}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", choices=DESIGNS, nargs="?")
    parser.add_argument(
        "--videos",
        type=Path,
        help="Generate replies using the extracted utterance_videos folder",
    )
    parser.add_argument(
        "--weights", type=Path, help="Local copy of the pinned MLX weights"
    )
    parser.add_argument("--limit", type=int, help="Run the first N targets")
    parser.add_argument(
        "--export", action="store_true", help="Rebuild results.csv from saved replies"
    )
    args = parser.parse_args()
    if args.videos and not args.design:
        parser.error("Choose a design for inference")
    if (args.limit is not None or args.weights) and not args.videos:
        parser.error("Use --videos for inference")
    with (ROOT / "references.csv").open(encoding="utf-8", newline="") as f:
        refs = {row["key"]: row["reference"] for row in csv.DictReader(f)}
    context = context_rows()
    print(
        "Condition                N  Accuracy  Recall (+)  Recall (-)   F1 valid   FP   FN Invalid"
    )
    for design in [args.design] if args.design else DESIGNS:
        module = experiment(design)
        directory = ROOT / design / MODEL_DIR
        if args.videos:
            items = context if design == "with-context" else dict.fromkeys(refs)
            directory = generate(args, module, items)
        rows = list(decisions(directory, design, module, refs))
        if not rows:
            continue
        if args.export or args.videos:
            with (directory / "results.csv").open(
                "w", encoding="utf-8", newline=""
            ) as stream:
                writer = csv.DictWriter(
                    stream, fieldnames=rows[0].keys(), lineterminator="\n"
                )
                writer.writeheader()
                writer.writerows(rows)
        if design == "target-only":
            report("Target only", rows)
            report("Target only (paired)", [r for r in rows if r["key"] in context])
        else:
            for branch in module.PROTOCOL["conditions"]:
                report(branch, [r for r in rows if r["condition"] == branch])


if __name__ == "__main__":
    main()
