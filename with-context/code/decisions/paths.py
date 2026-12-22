"""Build candidate links from the target clip and the three supplied turns."""

import csv
import re
from pathlib import Path

from omni import MODEL_DIR, ROOT, read
from prompts import parse_object

HERE = Path(__file__).resolve().parent
BASE = ROOT / "target-only" / MODEL_DIR / "records"
CONTEXT = ROOT / "with-context" / "SHELDON-context.jsonl"
FIELDS = {
    "E4": ("voice", "deliveredWith", "Activities.InteractionMode.Paraverbal"),
    "E5": ("face", "accompaniedByExpression", "Activities.InteractionMode.Nonverbal.Mimicry"),
    "E6": ("body", "accompaniedByMovement", "Activities.InteractionMode.Nonverbal.EntireBody"),
}
EXCLUDE = re.compile(
    r"sarcas|ironi[cy]|\baudience\b|\blaugh track\b|\bcanned laughter\b|"
    r"\bbackground\b|\bcrowd\b|not visible|not discernible|\bunknown\b|"
    r"^(?:n/a|none|null|unavailable)\.?$",
    re.IGNORECASE,
)


def source(key):
    """Locate the original P1 text in the released target record."""
    return BASE / key[0] / (key + ".json")


def with_transcripts(items, path):
    """Use one separate source of target words for the entire requested selection.

    Processing flow:
    CSV -> project to KEY and SENTENCE -> reject missing keys -> attach target words
    """
    lines = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"KEY", "SENTENCE"} <= set(reader.fieldnames or []):
            raise ValueError("Transcript CSV must provide KEY and SENTENCE")
        for row in reader:
            key = row["KEY"]
            if key not in items:
                continue
            if key in lines or not (row["SENTENCE"] or "").strip():
                raise ValueError(f"{key}: duplicate or empty transcript")
            lines[key] = row["SENTENCE"]
    if items.keys() != lines.keys():
        raise ValueError("Every selected key needs a supplied sentence")
    joined = {}
    for key, item in items.items():
        joined[key] = {**item, "sentence": lines[key]}
    return joined


def evidence(key, item):
    """Combine the selected transcript, target P1 observations and preceding turns.

    Processing flow:
    target observations -> remove verdicts and distracting cues -> attach dialogue sources
    """
    if item is None:
        item = {"key": key, "turns": [], "target_only": True}
    try:
        if "observations" in item:
            p1 = item["observations"]
        else:
            p1 = parse_object(read(source(key))["P1"])
    except (ValueError, TypeError):
        if "sentence" not in item:
            raise ValueError("Unreadable target P1") from None
        p1 = {}
    speech = p1.get("speech")
    origin = "P1.speech"
    if "sentence" in item:
        speech = item["sentence"]
        origin = "SENTENCE"
    if not isinstance(speech, str) or not speech.strip():
        raise ValueError("Missing target transcript")
    facts = {"T": {"text": speech, "modality": "T", "source": origin}}
    expected_turns = 3
    if item.get("target_only"):
        expected_turns = 0
    if item["key"] != key or len(item["turns"]) != expected_turns:
        raise ValueError("Wrong clip or dialogue length")
    for i, row in enumerate(item["turns"], 1):
        if not row["utterance"].strip() or row["utterance"].startswith("#"):
            continue
        facts[f"C{i}"] = {
            "text": row["utterance"],
            "modality": "context",
            "source": f"{row['turn']} row {row['source_row']}",
            "speaker": row["speaker"],
        }
    for field, _, _ in FIELDS.values():
        text = p1.get(field)
        if isinstance(text, str) and text.strip() and not EXCLUDE.search(text.strip()):
            facts[field] = {"text": text, "source": f"P1.{field}", "modality": field}
    return facts


def build(key, item):
    """Construct a graph whose endpoints and support are clip specific evidence IDs.

    Processing flow:
    factual observations -> typed candidate links -> SHACL -> retrieve paths from RDF
    """
    from graph_store import APRACE, add_edge, check_graph, evidence_graph, graph_input

    facts = evidence(key, item)
    graph = evidence_graph(key, facts)
    candidates = {}
    for i in range(1, 4):
        candidates[f"E{i}"] = (f"C{i}", "possibleReplyTo", "Activities.Act.Communication")
    candidates.update(FIELDS)
    for code, (end, relation, category) in candidates.items():
        if end not in facts:
            continue
        if category not in APRACE or category == relation:
            raise ValueError("Unsupported predicate or category")
        link = {
            "id": code,
            "source": "T",
            "relation": relation,
            "target": end,
            "aprace_id": category,
            "evidence_ids": ["T", end],
            "uncertainty": "Candidate evidence for the target. Relevance is not established.",
        }
        add_edge(graph, key, link, facts)
    ok, problems = check_graph(graph)
    if not ok:
        raise ValueError(problems)
    data = graph_input(graph)
    if not 3 <= len(data["edges"]) <= 6 or data["observations"] != facts:
        raise ValueError("Graph did not preserve the evidence")
    return graph, data


def cue(data, code):
    """Follow a link to the original observation, including source speaker if known.

    Processing flow:
    candidate ID -> check support at both endpoints -> render the cue and optional speaker
    """
    edge = data["edges"][code]
    target = data["observations"][edge["target"]]
    if set(edge["evidence_ids"]) != {"T", edge["target"]} or edge["source"] != "T":
        raise ValueError("Link does not connect the target and its support")
    if "speaker" in target:
        return target["speaker"] + ": " + target["text"]
    return target["text"]


def choices(data):
    """Render only present links in stable ID order.

    Processing flow:
    graph links -> numbered candidates -> target words
    """
    lines = []
    for code in sorted(data["edges"]):
        end = data["edges"][code]["target"]
        kind = end
        if end.startswith("C"):
            kind = "earlier line"
        lines.append(code + " (" + kind + "): " + cue(data, code))
    lines.append("Target: " + data["observations"]["T"]["text"])
    lines.append(
        "Which link best explains what the target is responding to or how it was said? "
        "Answer with one E number. E0 means no relevant evidence."
    )
    return "\n".join(lines)


def focus(data, code):
    """Give the verdict model only the target and the selected graph path."""
    target = data["observations"]["T"]["text"]
    edge = data["edges"][code]
    return f"{code} {edge['relation']}: {cue(data, code)}\nTarget: {target}"
