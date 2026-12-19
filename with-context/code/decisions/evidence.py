"""Rebuild every routed decision from its saved allowed token scores and source fields."""

import csv
import hashlib
import json
import math
from collections import Counter

from graph_store import TRACE, S, add_decision, check_graph, uri
from inference import jobs_for
from paths import CONTEXT, build, source
from rank import BRANCHES, instruction
from rdflib import Graph, Literal
from rdflib.plugins.sparql import prepareQuery

from omni import ROOT, compact
from run import save_json

STAGES = ("link", *BRANCHES, "target")
LABELS = {"Yes": "sarcastic", "No": "non_sarcastic"}
QUERY = prepareQuery(TRACE)
COLUMNS = (
    "key",
    "status",
    "target_video",
    "target",
    "edge",
    "relation",
    "aprace_id",
    "evidence",
    "cue",
    "cue_speaker",
    "target_source",
    "cue_source",
    "link_margin",
    "context",
    "context_margin",
    "context-ontology",
    "ontology_margin",
    "target_control",
    "reference",
)


def inputs(graphs, scores, prompt):
    """Reconstruct the exact stage inputs without loading any reference labels.

    Processing flow:
    selection -> recompute legal IDs and user messages -> validate scores before reuse
    """
    prompts = {}
    requests = {}
    for branch in STAGES:
        mode = branch
        if mode == "target":
            mode = "context"
        prompts[branch] = instruction(mode, prompt)
        jobs = jobs_for(branch, graphs, scores)
        if set(jobs) != set(scores[branch]):
            raise ValueError(f"{branch}: missing or unexpected model decisions")
        for key, (user, allowed) in jobs.items():
            raw = scores[branch][key]
            if set(raw) != set(allowed):
                raise ValueError(f"{key} {branch}: scores do not match available choices")
            for value in raw.values():
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise ValueError(f"{key} {branch}: nonnumeric score")
            requests.setdefault(key, {})[branch] = {"user": user, "scores": raw}
    return prompts, requests


def digest_view(key, view, prompts, requests):
    """Bind each recorded decision to its key, source graph, prompts and allowed scores."""
    payload = json.dumps(
        [key, view, prompts, requests], sort_keys=True, ensure_ascii=False, allow_nan=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def winner(request):
    """Apply greedy decoding with the same stable token order used by inference."""
    raw = request["scores"]
    values = sorted(raw.values(), reverse=True)
    label = max(sorted(raw), key=raw.get)
    return label, values[0] - values[1]


def locate(key, fact):
    """Resolve a graph observation to its source file and field.

    Processing flow:
    source type -> transcript column, dialogue row or P1 field
    """
    if fact["source"] == "SENTENCE":
        return f"transcripts#KEY={key}.SENTENCE"
    if fact["modality"] == "context":
        return CONTEXT.relative_to(ROOT).as_posix() + "#" + key + " " + fact["source"]
    return source(key).relative_to(ROOT).as_posix() + "#" + fact["source"]


def attach(key, graph, view, req, row):
    """Add the selected path only when the exact endpoints can be recovered.

    Processing flow:
    chosen ID -> verify two source fields -> attach verdicts -> query and compare RDF paths
    """
    selected, row["link_margin"] = winner(req["link"])
    if selected == "0":
        row["status"] = "abstained"
        return
    code = "E" + selected
    link = view["edges"][code]
    other = link["target"]
    facts = view["observations"]
    row.update(
        status="traced",
        edge=code,
        relation=link["relation"],
        aprace_id=link["aprace_id"],
        evidence=other,
        cue=facts[other]["text"],
        cue_speaker=facts[other].get("speaker", ""),
        cue_source=locate(key, facts[other]),
    )
    expected = set()
    for branch, margin in zip(BRANCHES, ("context_margin", "ontology_margin"), strict=True):
        token, row[margin] = winner(req[branch])
        row[branch] = LABELS[token]
        # Only the selected path was sent to this call. No free text citation is inferred.
        add_decision(graph, key, branch, row[branch], [], [code])
        decision = uri(key, "decision", branch)
        graph.add((decision, S.input, Literal(req[branch]["user"])))
        graph.add(
            (decision, S.selection, Literal("Qwen3 selected " + code + " before classification"))
        )
        for evidence_id in ("T", other):
            expected.add(
                (
                    key,
                    branch,
                    row[branch],
                    "explicit link",
                    code,
                    evidence_id,
                    facts[evidence_id]["text"],
                )
            )
    ok, report = check_graph(graph)
    if not ok:
        raise ValueError(report)
    found = set()
    for result in graph.query(QUERY):
        found.add(tuple(map(str, result)))
    if found != expected:
        raise ValueError(f"{key}: incomplete path or mismatched evidence")
    row["target_control"] = LABELS[winner(req["target"])[0]]


def trace_rows(items, graphs, failed, requests, folder):
    """Reopen sources independently and reject any mismatch with the inference graph.

    Processing flow:
    one row per selected key -> rebuild graph -> follow each verdict to its two inputs
    """
    merged = Graph()
    merged.bind("s", S)
    rows = []
    with (folder / "requests.jsonl").open("w", encoding="utf-8") as log:
        for key, item in items.items():
            row = {"key": key, "target_video": item["target_mp4"]}
            rows.append(row)
            if key in failed:
                row["status"] = "no_graph"
                log.write(compact({"key": key, "error": failed[key]}) + "\n")
                continue
            graph, view = build(key, item)
            if view != graphs[key]:
                raise ValueError(f"{key}: source changed during inference")
            for code, fact in view["observations"].items():
                graph.add((uri(key, "evidence", code), S.origin, Literal(locate(key, fact))))
            graph.add((uri(key, "evidence", "T"), S.video, Literal(item["target_mp4"])))
            target = view["observations"]["T"]
            row.update(target=target["text"], target_source=locate(key, target))
            attach(key, graph, view, requests[key], row)
            log.write(compact({"key": key, "requests": requests[key]}) + "\n")
            merged += graph
    merged.serialize(destination=folder / "graph.ttl", format="turtle")
    return rows


def metrics(rows):
    """Count complete traces and errors on all selected keys, including exclusions.

    Processing flow:
    finished paths -> join references -> coverage, paired changes and classification counts
    """
    with (ROOT / "references.csv").open(encoding="utf-8") as stream:
        truth = {}
        for record in csv.DictReader(stream):
            truth[record["key"]] = record["reference"]
    tally = Counter(
        total=len(rows),
        no_graph=0,
        abstained=0,
        traced=0,
        link_ties=0,
        graphs=0,
        traceable_decisions=0,
        control_changes=0,
        corrected=0,
        lost=0,
    )
    links = Counter()
    correct = Counter()
    for row in rows:
        key = row["key"]
        row["reference"] = truth[key]
        tally[row["status"]] += 1
        if row["status"] != "no_graph":
            tally["graphs"] += 1
        if row["status"] != "traced":
            continue
        links[row["edge"]] += 1
        tally["traceable_decisions"] += len(BRANCHES)
        tally["link_ties"] += row["link_margin"] == 0
        if min(row["link_margin"], row["context_margin"], row["ontology_margin"]) > 0:
            tally["strict_winners"] += 1
        tally["context_ties"] += row["context_margin"] == 0
        tally["ontology_ties"] += row["ontology_margin"] == 0
        for branch in (*BRANCHES, "target_control"):
            correct[branch] += row[branch] == truth[key]
        if row["context"] != row["target_control"]:
            tally["control_changes"] += 1
            if row["context"] == truth[key]:
                tally["corrected"] += 1
            else:
                tally["lost"] += 1
    return {**tally, "selected_edges": dict(links), "correct": dict(correct)}


def export(items, graphs, failed, prompt, scores, folder, frozen=None):
    """Validate the score records and write results, evidence, prompts and a summary.

    Processing flow:
    actual requests -> verify replay provenance -> trace graph -> score after classification
    """
    systems, requests = inputs(graphs, scores, prompt)
    save_json(folder / "instructions.json", systems)
    with (folder / "scores.jsonl").open("w", encoding="utf-8") as stream:
        for key in items:
            req = requests.get(key, {})
            record = {
                "key": key,
                "digest": digest_view(key, graphs.get(key), systems, req),
                "scores": {},
            }
            for branch, request in req.items():
                record["scores"][branch] = request["scores"]
            if frozen is not None and record != frozen[key]:
                raise ValueError(f"{key}: replay does not match the saved run")
            stream.write(compact(record) + "\n")
    rows = trace_rows(items, graphs, failed, requests, folder)
    summary = metrics(rows)
    with (folder / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if len(rows) == 1:
        row = rows[0]
        print(row["key"], row["status"])
        if row["status"] == "traced":
            print("Target", row["target"])
            print(row["edge"], row["relation"], row["evidence"], row["cue"])
            print(
                "Plain",
                row["context"],
                "| Ontology",
                row["context-ontology"],
                "| Reference",
                row["reference"],
            )
    save_json(folder / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    print(folder / "results.csv")
    return summary
