"""Audit saved context records or replay a reviewed case with isolated evidence.

Call tree:
main()
|-- records -> saved P1 to P5, three turns per clip
|-- audit -> inspect_clip per record -> check_graph (SHACL) -> write_trace (SPARQL)
|-- paired -> select_cases -> probe per clip -> references -> table
+-- probe -> propose -> check_graph -> graph_input -> ask Qwen3 -> write_trace
"""

import argparse
import csv
import json
import re
import shutil
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[1] / "code/runner")]

from graph_store import (
    APRACE,
    TRACE,
    add_decision,
    add_edge,
    check_graph,
    evidence_graph,
    identifiers,
    valid_ids,
)
from omni import MODEL, MODEL_DIR, REV, ROOT, read
from prompts import parse_object, verdict

from run import context_rows, digest, save_json

DESIGN = ROOT / "with-context"
FIELDS = {"id", "source", "relation", "target", "aprace_id", "evidence_ids", "uncertainty"}
AUDIENCE = re.compile(
    r"\b(?:audience laugh\w*|laugh track|canned laughter|background laughter)\b", re.IGNORECASE
)


def obj(raw):
    """Use the original strict parser. Never guess a truncated field.

    Processing flow:
    model reply -> parse one JSON object -> empty mapping on failure
    """
    try:
        return parse_object(raw)
    except (ValueError, TypeError):
        return {}


def table(path, rows):
    """Write a table whose column order matches the first record."""
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def records(path, contexts):
    """Load each paired target once, from released or newly generated records.

    Processing flow:
    CSV rows -> check branch and record path -> one file per clip
    """
    if path is None:
        path = DESIGN / MODEL_DIR / "results.csv"
    paths = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["key"]
            record = (path.parent / row["record"]).resolve()
            if key not in contexts or row["condition"] not in ("context", "context-ontology"):
                raise ValueError("Select results.csv from a with-context six step run")
            if key in paths and paths[key] != record:
                raise ValueError(f"{key}: inconsistent record paths")
            paths[key] = record
    if not paths:
        raise ValueError("No clips in the selected results table")
    return paths


def observations(item, p1):
    """Give the three original source turns precedence over any model copies.

    Processing flow:
    C1 to C3 -> keep unique clip observations -> remove conflicting IDs
    """
    facts = {}
    for i, t in enumerate(item["turns"], 1):
        facts[f"C{i}"] = {
            "text": t["utterance"],
            "source": t["turn"],
            "speaker": t["speaker"],
            "modality": "context",
        }
    ambiguous = set()
    observations = p1.get("observations")
    if not isinstance(observations, list):
        return facts, ambiguous
    for entry in observations:
        if not isinstance(entry, dict):
            continue
        code = entry.get("id")
        if not isinstance(code, str) or not re.fullmatch(r"[TAV]\d+", code):
            continue
        if code in facts or code in ambiguous:
            ambiguous.add(code)
            facts.pop(code, None)
            continue
        text = entry.get("text")
        if isinstance(text, str) and text.strip() and entry.get("modality") == code[0]:
            facts[code] = entry
    return facts, ambiguous


def graph_checks(p1, p2):
    """Repeat the historical checks separately from the stricter RDF admission rules.

    Processing flow:
    P2 fields and edge count -> APRACE membership and P1 references -> pass flags
    """
    edges = p2.get("edges")
    shape = isinstance(edges, list) and 3 <= len(edges) <= 6
    known = identifiers(p1) | {"C1", "C2", "C3"}
    legal = resolved = shape
    if shape:
        for edge in edges:
            if (
                not isinstance(edge, dict)
                or not FIELDS <= edge.keys()
                or not isinstance(edge["evidence_ids"], list)
            ):
                shape = legal = resolved = False
                break
            category = edge["aprace_id"]
            if not isinstance(category, str) or category not in APRACE:
                legal = False
            if not edge["evidence_ids"] or not valid_ids(edge["evidence_ids"], known):
                resolved = False
    return {
        "p1_json": bool(p1),
        "p2_json": bool(p2),
        "shape": shape,
        "aprace": legal,
        "references": resolved,
        "original_pass": bool(p1 and legal and resolved),
    }


def admission(key, facts, ambiguous, edges, checks):
    """Keep invalid proposals out of the accepted graph and return actionable reasons.

    Processing flow:
    parse flags -> check IDs and endpoints -> accept the RDF graph or report problems
    """
    issues = []
    if not checks["p1_json"]:
        issues.append("P1 unreadable")
    if not checks["p2_json"]:
        issues.append("P2 unreadable")
    elif not checks["shape"]:
        issues.append("P2 fields or link count")
    if ambiguous:
        issues.append("duplicate observation")
    if len(facts) <= 3:
        issues.append("no usable clip observation")
    if issues:
        return None, issues
    g = evidence_graph(key, facts)
    seen = set()
    for edge in edges:
        for field in ("id", "source", "relation", "target", "aprace_id"):
            if not isinstance(edge[field], str) or not edge[field].strip():
                return None, ["empty or malformed field"]
        if not valid_ids(edge["evidence_ids"]):
            return None, ["malformed evidence list"]
        code = edge["id"]
        if code in seen or not re.fullmatch(r"E\d+", code):
            return None, ["duplicate or invalid edge ID"]
        seen.add(code)
        for role in ("source", "target"):
            value = edge[role].strip()
            if value.lower() in {"unknown", "unspecified", "null", "none"}:
                issues.append("unidentified endpoint")
            if re.fullmatch(r"[TCAVE]\d+", value) and value not in facts:
                issues.append("unresolved endpoint")
        add_edge(g, key, edge, facts)
    ok, _ = check_graph(g)
    if not ok:
        issues.append("SHACL violation")
    if not checks["aprace"]:
        issues.append("unknown APRACE ID")
    if not checks["references"]:
        issues.append("missing evidence")
    if issues:
        return None, sorted(set(issues))
    return g, []


def audience_ids(facts):
    """Identify explicit audience sounds in archived audio descriptions.

    Processing flow:
    audio descriptions -> match explicit audience terms -> cue IDs
    """
    audience = set()
    for code, event in facts.items():
        if event["modality"] == "A" and AUDIENCE.search(event["text"]):
            audience.add(code)
    return audience


def transcript_candidates(facts):
    """Exclude any P1 transcript copied from a preceding turn by source ID.

    Processing flow:
    P1 words -> exclude C1 to C3 -> candidate target IDs
    """
    targets = []
    for code, event in facts.items():
        if code.startswith("T") and event.get("source") not in ("C1", "C2", "C3"):
            targets.append(code)
    return targets


def inspect_clip(key, record, item, truth):
    """Keep P5 direct citations distinct from inferred graph paths.

    Processing flow:
    P1 and P2 -> admit supported statements -> flag P4 ties -> trace both P5 branches
    """
    p1 = obj(record["shared"]["P1"])
    p2 = obj(record["shared"]["P2"])
    facts, ambiguous = observations(item, p1)
    checks = graph_checks(p1, p2)
    edges = p2.get("edges") or []
    graph, issues = admission(key, facts, ambiguous, edges, checks)
    accepted = graph is not None
    if not accepted:
        graph = evidence_graph(key, facts)
    p4 = obj(record["shared"].get("P4", ""))
    sincere, ironic = p4.get("sincere_reading"), p4.get("sarcastic_reading")
    tied = False
    if isinstance(sincere, dict) and isinstance(ironic, dict):
        left = sincere.get("supporting_evidence_ids")
        right = ironic.get("supporting_evidence_ids")
        tied = bool(
            isinstance(left, list)
            and left
            and isinstance(right, list)
            and valid_ids(left + right)
            and set(left) == set(right)
            and sincere.get("weakening_evidence_ids") == []
            and ironic.get("weakening_evidence_ids") == []
        )
    audience = audience_ids(facts)
    row = dict(
        key=key,
        **checks,
        tied_support=tied,
        rdf_admitted=accepted,
        issues="|".join(issues),
        audience_ids=" ".join(sorted(audience)),
        reference=truth,
    )
    speaker = str(p1.get("target_speaker") or "").strip().lower()
    row["unspecified_target_speaker"] = bool(p1 and speaker in {"", "unknown", "unspecified"})
    row["ambiguous_transcript"] = bool(p1 and len(transcript_candidates(facts)) != 1)
    row["category_as_predicate"] = 0
    row["links_checked"] = 0
    if checks["original_pass"]:
        for edge in edges:
            if edge["relation"] == edge["aprace_id"]:
                row["category_as_predicate"] += 1
        row["links_checked"] = len(edges)
    known = identifiers(p1) | identifiers(p2) | {"C1", "C2", "C3"}
    links = set()
    if accepted:
        for edge in edges:
            links.add(edge["id"])
    for name in ("context", "context-ontology"):
        raw = record[name]["P5"]
        label = verdict(raw) or "invalid"
        cited = obj(raw).get("decisive_evidence_ids")
        if not valid_ids(cited):
            cited = []
        ids = set(cited)
        used = set()
        for code in ids:
            if re.fullmatch(r"E\d+", code):
                used.add(code)
        row[name + "_label"] = label
        row[name + "_unresolved"] = bool(ids - known)
        row[name + "_edge_cited"] = bool(used)
        row[name + "_audience_cited"] = bool(ids & audience)
        row[name + "_audience_only"] = bool(ids) and ids <= audience
        row[name + "_traceable"] = bool(
            label != "invalid" and ids and ids <= (facts.keys() | links)
        )
        if row[name + "_traceable"]:
            add_decision(graph, key, name, label, ids - used, used)
    return row, graph


def write_trace(graph, folder, clips=None):
    """Query each clip separately so joins never scan unrelated evidence.

    Processing flow:
    save RDF -> query links per clip -> emit direct and indirect evidence rows
    """
    from rdflib.plugins.sparql import prepareQuery

    graph.serialize(destination=folder / "graph.ttl", format="turtle")
    query = prepareQuery(TRACE)
    with (folder / "trace.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        for index, clip in enumerate(clips or [graph]):
            results = clip.query(query)
            if index == 0:
                writer.writerow(results.vars)
            writer.writerows(results)


def references():
    """Load reference labels for scoring after selecting the samples.

    Processing flow:
    reference rows -> associate clip keys with labels -> lookup for scoring
    """
    truth = {}
    with (ROOT / "references.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            truth[row["key"]] = row["reference"]
    return truth


def audit(paths, contexts, folder):
    """Count all selected records, including failed parses and rejected links.

    Processing flow:
    inspect each record -> count failures across clips -> save tables, RDF and traces
    """
    from rdflib import Graph

    truth = references()
    graph = Graph()
    rows = []
    clips = []
    for key, path in paths.items():
        row, clip = inspect_clip(key, read(path), contexts[key], truth[key])
        rows.append(row)
        clips.append(clip)
        graph += clip
    summary = Counter(clips=len(rows))
    for row in rows:
        for field, value in row.items():
            if isinstance(value, int):
                summary[field] += int(value)
        if row["context_unresolved"] and not row["p1_json"]:
            summary["unresolved_and_bad_p1"] += 1
        if row["audience_ids"]:
            summary["audience_noted"] += 1
        if row["context_audience_only"] and row["reference"] == "non_sarcastic":
            summary["audience_only_negatives"] += 1
            if row["context_label"] == "sarcastic":
                summary["audience_only_false_alarms"] += 1
    table(folder / "audit.csv", rows)
    save_json(folder / "summary.json", dict(summary))
    print(json.dumps(summary, indent=2), flush=True)
    write_trace(graph, folder, clips)


def select_cases(paths, contexts):
    """Select by original citation alone and record ambiguous target IDs.

    Processing flow:
    audience citations alone -> resolve target candidates -> separate ambiguous cases
    """
    selected = {}
    excluded = {}
    for key, path in paths.items():
        record = read(path)
        facts, ambiguous = observations(contexts[key], obj(record["shared"]["P1"]))
        audience = audience_ids(facts)
        cited = obj(record["context"]["P5"]).get("decisive_evidence_ids")
        if not cited or not valid_ids(cited, audience):
            continue
        targets = transcript_candidates(facts)
        if ambiguous or len(targets) != 1:
            excluded[key] = {"target_candidates": targets, "duplicate_ids": sorted(ambiguous)}
            continue
        case = {"clip": key, "target": targets[0], "audience": sorted(audience)}
        selected[key] = (case, facts)
    return selected, excluded


def paired(paths, contexts, folder, weights):
    """Compare audience and relation availability, then score against references.

    Processing flow:
    selected cases -> vary audience and links within each clip -> attach labels for scoring
    """
    from decisions.probe import load_engine, probe

    selected, excluded = select_cases(paths, contexts)
    save_json(folder / "selection.json", {"clips": list(selected), "excluded": excluded})
    print(f"{len(selected)} selected, {len(excluded)} ambiguous", flush=True)
    if not selected:
        raise ValueError("No audience-only decisions with a unique transcript candidate")
    engine = load_engine(weights)
    comparisons = []
    for index, (key, (case, facts)) in enumerate(selected.items(), 1):
        print(f"{index}/{len(selected)} {key}", flush=True)
        branch = folder / key
        branch.mkdir()
        rows = probe(case, facts, engine, branch, write_trace)
        row = {"clip": key, "target": case["target"], "audience": " ".join(case["audience"])}
        passes = 0
        for result in rows:
            row[result["condition"]] = result["prediction"]
            passes += int(result["trace_ok"])
        row.setdefault("without_links", "")
        row.setdefault("without_audience_or_links", "")
        row["trace_passes"] = passes
        row["outputs"] = len(rows)
        comparisons.append(row)
    truth = references()
    for row in comparisons:
        row["reference"] = truth[row["clip"]]
    table(folder / "comparison.csv", comparisons)


def main():
    """Select the original records or a teammate's six step results.

    Processing flow:
    arguments -> select records and save inputs -> audit or run model comparisons
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("audit", "probe", "paired"))
    parser.add_argument("--results", type=Path, help="Context results.csv, default is the archive")
    parser.add_argument("--case", type=Path, help="Reviewed probe case, default is case.json")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--clip", help="Restrict audit or paired selection to one key")
    args = parser.parse_args()
    if args.case and args.action != "probe":
        parser.error("--case selects inputs for probe only")
    contexts = context_rows()
    paths = records(args.results, contexts)
    if args.action == "probe":
        if args.clip:
            parser.error("Use --case to specify the probe clip and reviewed evidence IDs")
        case = read(args.case or HERE / "case.json")
        key = case["clip"]
    else:
        key = args.clip
    if key:
        if key not in paths:
            parser.error(f"Clip {key} is absent from the selected records")
        paths = {key: paths[key]}
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    folder = ROOT / "runs" / "with-context" / f"{args.action}-{stamp}"
    folder.mkdir(parents=True)
    print(folder, flush=True)
    source = folder / "source"
    source.mkdir()
    for path in [
        *HERE.glob("*.py"),
        HERE / "decisions" / "probe.py",
        HERE / "shapes.ttl",
        HERE / "trace.rq",
        HERE / "requirements.txt",
        ROOT / "code/runner/prompts.py",
        ROOT / "run.py",
        ROOT / "code/runner/omni.py",
    ]:
        target = source / path.name
        if path.parent.name == "decisions":
            target = source / "decisions" / path.name
            target.parent.mkdir(exist_ok=True)
        shutil.copyfile(path, target)
    hashes = {}
    for key_id, path in paths.items():
        hashes[key_id] = digest(path)
    save_json(
        folder / "inputs.json",
        {
            "model": MODEL,
            "revision": REV,
            "action": args.action,
            "records": hashes,
            "context": digest(DESIGN / "SHELDON-context.jsonl"),
            "aprace": digest(ROOT / "APRACE.json"),
            "references": digest(ROOT / "references.csv"),
        },
    )
    if args.action == "audit":
        audit(paths, contexts, folder)
    elif args.action == "paired":
        paired(paths, contexts, folder, args.weights)
    else:
        from decisions.probe import load_engine, probe

        p1 = obj(read(paths[key])["shared"]["P1"])
        facts, ambiguous = observations(contexts[key], p1)
        if ambiguous or not p1:
            parser.error("Need readable P1 with unique observation IDs")
        probe(case, facts, load_engine(args.weights), folder, write_trace)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as error:
        raise SystemExit(f"Error: {error}") from None
