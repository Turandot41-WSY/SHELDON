"""Read the same observations and vocabulary for direct and RDF prompts."""

import json
import re
from pathlib import Path

from omni import MODEL_DIR, ROOT, read
from paths import CONTEXT, evidence

APRACE_PATH = ROOT / "APRACE.json"
SARCASM_PATH = ROOT / "with-context/sarcasm-ontology.json"
RECORDS = ROOT / "target-only" / MODEL_DIR / "records"


def vocabulary(aprace=APRACE_PATH, sarcasm=SARCASM_PATH):
    """Read the definitions from the two configured files, once per run.

    Processing flow:
    read both files -> check the required fields -> retain definitions for the run
    """
    roles = read(aprace)["classes"]
    types = read(sarcasm)
    for row in roles:
        if not row["id"] or not row["description"]:
            raise ValueError("Missing APRACE id or description")
    rule = types["binary_definition"]
    if not roles or not rule["id"] or not rule["text"] or not types["category_records"]:
        raise ValueError("Provide APRACE classes and a sarcasm definition and types")
    for row in types["category_records"]:
        if not row["id"] or not row["source_definition_paraphrase"]:
            raise ValueError("Missing sarcasm category or definition")
    return {"roles": roles, "types": types}


def plain_view(facts, stage, vocab):
    """Supply raw observations without selecting links or asking for edge IDs.

    Processing flow:
    read available cues -> include the definitions for this stage -> assemble the user message
    """
    lines = ["Target T (speaker identity unknown): " + facts["T"]["text"]]
    for name, fact in facts.items():
        if name != "T":
            speaker = fact.get("speaker", "")
            lines.append(f"{name} {speaker}".strip() + ": " + fact["text"])
    if stage != "observe":
        lines.append("APRACE")
        for role in vocab["roles"]:
            lines.append(role["id"] + ": " + role["description"])
    if stage in ("decide", "if sarcastic"):
        types = vocab["types"]
        lines.append("Sarcasm: " + types["binary_definition"]["text"])
        for entry in types["category_records"]:
            lines.append(entry["id"] + ": " + entry["source_definition_paraphrase"])
    return "\n".join(lines)


def roster(dataset, data_file=None):
    """Select bundled records or a published JSONL input file.

    Processing flow:
    select an input source -> check IDs and turn counts -> index observations by clip
    """
    if dataset not in ("full", "context"):
        raise ValueError("Choose dataset full or context")
    if dataset == "full" and not data_file:
        records = {}
        for path in sorted(RECORDS.glob("*/*.json")):
            records[path.stem] = None
        return records
    if data_file:
        known = roster(dataset)
    items = {}
    path = Path(data_file or CONTEXT)
    turns = 0
    if dataset == "context":
        turns = 3
    with path.open(encoding="utf-8-sig") as src:
        for index, line in enumerate(src, 1):
            row = json.loads(line)
            key = row["key"]
            if not isinstance(key, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", key):
                raise ValueError(f"Bad clip ID on line {index}")
            if (
                key in items
                or not isinstance(row["turns"], list)
                or len(row["turns"]) != turns
            ):
                raise ValueError(
                    f"Duplicate ID or wrong dataset on line {index}. Expected {turns} earlier turns."
                )
            for turn in row["turns"]:
                if (
                    not isinstance(turn, dict)
                    or not isinstance(turn.get("speaker"), str)
                    or not isinstance(turn.get("utterance"), str)
                    or not {"turn", "source_row"} <= turn.keys()
                ):
                    raise ValueError(f"Invalid dialogue turn on line {index}")
            item = {"key": key, "turns": row["turns"]}
            if data_file:
                if key not in known:
                    raise ValueError(f"Unknown {dataset} clip on line {index}")
                if not isinstance(row.get("observations"), dict):
                    raise ValueError(
                        "Use the Drive input JSONL with observations and turns"
                    )
                item.update(
                    observations=row["observations"],
                    target_only=not turns,
                    _file=path.name,
                )
            items[key] = item
    if not items:
        raise ValueError("The dataset is empty")
    return items


def prepare(key, item, rdf, vocab):
    """Import the RDF libraries only when a graph is requested.

    Processing flow:
    read observations -> optionally build an RDF graph -> return the selected representation
    """
    if rdf:
        from scene import build

        return build(key, item, vocab)
    return evidence(key, item)
