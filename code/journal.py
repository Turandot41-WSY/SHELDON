"""Save one run per invocation. Verify recorded decisions without calling a model."""

import csv
import json

from chain import parse, review, run_steps
from rdflib import Graph
from scene import build

from omni import ROOT, compact

COLUMNS = (
    "key",
    "status",
    "prediction",
    "reference",
    "edge",
    "relation",
    "aprace",
    "target",
    "target_source",
    "cue",
    "cue_source",
    "record",
    "error",
)


def write(path, value):
    """Preserve UTF8 settings for repeat runs."""
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def labels():
    """Load references only for reporting, after every selected model call has finished.

    Processing flow:
    released key and label pairs -> lookup by clip
    """
    refs = {}
    with (ROOT / "references.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            refs[row["key"]] = row["reference"]
    return refs


def journal(path, graph, key, steps, limit, respond):
    """Flush every interaction before parsing the next turn.

    Processing flow:
    messages -> append raw exchanges -> serialize graph even on interruption
    """
    with (path / "steps.jsonl").open("x", encoding="utf-8") as file:

        def save(row):
            """Commit a complete request and reply to the local log."""
            file.write(compact(row) + "\n")
            file.flush()

        try:
            return run_steps(graph, key, steps, limit, respond, save)
        finally:
            graph.serialize(destination=path / "graph.ttl", format="turtle")


def reconstruct(path, key, item, steps, limit):
    """Check inputs, outputs, provenance and links against a fresh graph built from sources.

    Processing flow:
    source observations -> regenerate requests from recorded choices -> compare RDF and turns
    """
    records = []
    for line in (path / "steps.jsonl").read_text(encoding="utf-8").splitlines():
        records.append(json.loads(line))
    replayed = []

    def replay(system, user, allowed, budget):
        """Take only the raw reply. The rebuilt request must match the corresponding log.

        Processing flow:
        expected step -> require a recorded answer -> use the stored model text
        """
        index = len(replayed)
        if index >= len(records) or "reply" not in records[index]:
            raise ValueError(f"{key}: missing reply at step {index + 1}")
        return records[index]["reply"]

    graph = build(key, item)
    result = run_steps(graph, key, steps, limit, replay, replayed.append)
    if records != replayed:
        raise ValueError(f"{key}: changed or extra model exchange")
    saved = Graph().parse(
        data=(path / "graph.ttl").read_text(encoding="utf-8"), format="turtle"
    )
    if len(graph) != len(saved) or graph - saved:
        raise ValueError(
            f"{key}: saved RDF does not match the evidence and model replies"
        )
    return result, records


def process(folder, key, item, steps, limit, respond):
    """Report a broken clip explicitly without giving it a guessed verdict.

    Processing flow:
    graph -> complete journal -> independent reconstruction -> readable result or error
    """
    path = folder / "clips" / key
    path.mkdir(parents=True)
    try:
        graph = build(key, item)
        result = journal(path, graph, key, steps, limit, respond)
        check, records = reconstruct(path, key, item, steps, limit)
        if result != check:
            raise ValueError("Decision replay mismatch")
        (path / "review.md").write_text(review(key, result, records), encoding="utf-8")
        return {
            "key": key,
            "status": "traced",
            "record": f"clips/{key}/review.md",
            **result,
        }
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        write(path / "error.json", {"key": key, "error": str(exc)})
        return {
            "key": key,
            "status": "incomplete",
            "error": str(exc),
            "record": f"clips/{key}/error.json",
        }


def summarize(folder, rows):
    """Use all selected clips in the denominator and keep failures visible.

    Processing flow:
    attach evaluation labels -> save rows -> report coverage and accuracy
    """
    refs = labels()
    traced = correct = 0
    with (folder / "results.csv").open("x", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            row["reference"] = refs[row["key"]]
            traced += int(row["status"] == "traced")
            correct += int(row.get("prediction") == row["reference"])
            writer.writerow(row)
    print(
        f"{traced}/{len(rows)} traced. {correct}/{len(rows)} correct ({correct / len(rows):.2%})."
    )
    print(folder / "results.csv")
    if not traced:
        raise ValueError(
            "No complete decisions. Inspect the error column and the raw logs."
        )


def audit(folder, pool, settings):
    """Replay the recorded run against released sources. No generation or fitting occurs.

    Processing flow:
    selection -> compare completed rows with reconstructed decisions -> report incomplete clips
    """
    steps = parse((folder / "prompts.txt").read_text(encoding="utf-8"))
    refs = labels()
    checked = 0
    with (folder / "results.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    keys = []
    for row in rows:
        key = row["key"]
        if key not in pool or key in keys or row["reference"] != refs[key]:
            raise ValueError(f"{key}: invalid selection or reference")
        keys.append(key)
        if row["status"] != "traced":
            if row["status"] != "incomplete" or row["prediction"]:
                raise ValueError(f"{key}: invalid status")
            continue
        path = folder / "clips" / key
        result, records = reconstruct(
            path, key, pool[key], steps, settings["max_new_tokens"]
        )
        for field, value in result.items():
            if row[field] != value:
                raise ValueError(f"{key}: inconsistent {field}")
        if (path / "review.md").read_text(encoding="utf-8") != review(
            key, result, records
        ):
            raise ValueError(f"{key}: review differs from transcript")
        checked += 1
    if not checked or keys != settings["keys"]:
        raise ValueError("Missing or unexpected selection")
    print(
        f"{checked}/{len(rows)} decisions reproduced from saved replies. {len(rows) - checked} incomplete."
    )
