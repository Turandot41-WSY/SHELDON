"""Save one run per invocation. Verify recorded decisions without calling a model."""

import csv
import json

from chain import parse, plain_steps, review, run_steps
from inputs import prepare, vocabulary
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


def execute(state, key, steps, limit, respond, save, vocab, rdf, trace):
    """Run the same tasks with all observations or with one selected link.

    Processing flow:
    read the RDF switch -> select the observation or graph runner -> return its verdict
    """
    if rdf:
        return run_steps(state, key, steps, limit, respond, save, vocab, trace)
    return plain_steps(state, steps, limit, respond, save, vocab)


def journal(path, state, key, steps, limit, respond, vocab, rdf):
    """Keep actual requests and replies only for traced runs.

    Processing flow:
    request -> save each reply as JSONL -> close the log and save any RDF graph
    """
    with (path / "steps.jsonl").open("x", encoding="utf-8") as file:

        def save(row):
            """Flush the current exchange before asking the next question."""
            file.write(compact(row) + "\n")
            file.flush()

        try:
            return execute(state, key, steps, limit, respond, save, vocab, rdf, True)
        finally:
            if rdf:
                state.serialize(destination=path / "graph.ttl", format="turtle")


def reconstruct(path, key, item, steps, limit, vocab=None, rdf=True):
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

    vocab = vocab or vocabulary()
    state = prepare(key, item, rdf, vocab)
    result = execute(
        state, key, steps, limit, replay, replayed.append, vocab, rdf, True
    )
    if records != replayed:
        raise ValueError(f"{key}: changed or extra model exchange")
    if rdf:
        from rdflib import Graph

        saved = Graph().parse(
            data=(path / "graph.ttl").read_text(encoding="utf-8"), format="turtle"
        )
        if len(state) != len(saved) or state - saved:
            raise ValueError(
                f"{key}: saved RDF does not match the evidence and model replies"
            )
    elif (path / "graph.ttl").exists():
        raise ValueError("Unexpected graph for direct mode")
    return result, records


def process(
    folder, key, item, steps, limit, respond, *, vocab=None, rdf=True, trace=True
):
    """Report a broken clip explicitly without giving it a guessed verdict.

    Processing flow:
    graph -> complete journal -> independent reconstruction -> readable result or error
    """
    path = folder / "clips" / key
    if trace or rdf:
        path.mkdir(parents=True)
    vocab = vocab or vocabulary()
    try:
        state = prepare(key, item, rdf, vocab)
        if not trace:
            if rdf:
                # The input graph has no selection, exchange or decision history.
                state.serialize(destination=path / "graph.ttl", format="turtle")
            result = execute(state, key, steps, limit, respond, None, vocab, rdf, False)
            return {
                "key": key,
                "status": "complete",
                "prediction": result["prediction"],
            }
        result = journal(path, state, key, steps, limit, respond, vocab, rdf)
        check, records = reconstruct(path, key, item, steps, limit, vocab, rdf)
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
        if not trace:
            return {"key": key, "status": "incomplete", "error": str(exc)}
        write(path / "error.json", {"key": key, "error": str(exc)})
        return {
            "key": key,
            "status": "incomplete",
            "error": str(exc),
            "record": f"clips/{key}/error.json",
        }


def summarize(folder, rows, trace=True):
    """Use all selected clips in the denominator and keep failures visible.

    Processing flow:
    attach evaluation labels -> save rows -> report coverage and accuracy
    """
    refs = labels()
    completed = correct = 0
    with (folder / "results.csv").open("x", encoding="utf-8", newline="") as out:
        cols = COLUMNS
        if not trace:
            cols = ("key", "status", "prediction", "reference", "error")
        writer = csv.DictWriter(out, fieldnames=cols, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            row["reference"] = refs[row["key"]]
            completed += int(row["status"] in ("traced", "complete"))
            correct += int(row.get("prediction") == row["reference"])
            writer.writerow(row)
    print(
        f"{completed}/{len(rows)} complete. {correct}/{len(rows)} correct ({correct / len(rows):.2%})."
    )
    print(folder / "results.csv")
    if not completed:
        raise ValueError(
            "No complete decisions. Inspect the error column and the raw logs."
        )


def audit(folder, pool, settings):
    """Replay the recorded run against released sources. No generation or fitting occurs.

    Processing flow:
    selection -> compare completed rows with reconstructed decisions -> report incomplete clips
    """
    if not settings.get("trace", True):
        raise ValueError("This run has trace disabled. Enable trace for replay.")
    rdf = settings.get("rdf", True)
    if settings.get("vocabulary_saved"):
        vocab = json.loads((folder / "vocabulary.json").read_text(encoding="utf-8"))
    else:
        vocab = vocabulary()
    steps = parse((folder / "prompts.txt").read_text(encoding="utf-8"), rdf)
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
            path, key, pool[key], steps, settings["max_new_tokens"], vocab, rdf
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
