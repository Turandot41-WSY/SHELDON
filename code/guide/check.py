"""Check the released inputs, model requests and recorded decisions offline.

Call tree:
main()
|-- scan -> build -> fields -> render
|-- audit -> reconstruct -> run_steps
|-- check_example -> build -> fields -> inspect_requests
|-- reject_edits -> audit
+-- check_routes -> run_steps -> inspect_requests
"""

import argparse
import json
import sys
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
SHARED = ROOT / "with-context/code"
sys.path[:0] = [
    str(ROOT),
    str(ROOT / "code/runner"),
    str(SHARED / "decisions"),
    str(SHARED),
]

from chain import TEMPLATE, parse, run_steps
from graph_store import S, uri
from journal import audit
from rdflib import Graph
from scene import build, fields, render
from team import roster

EXAMPLE = ROOT / "rdf-chain/Qwen3-Omni-30B-A3B-Instruct/example"
KEY = "1_S11E16_170_u"
HERE = Path(__file__).resolve().parent


def scan(dataset):
    """Count inputs with checked paths, before any model calls.

    Processing flow:
    released observations -> RDF validation -> selector and decision views
    """
    pool = roster(dataset)
    count = 0
    missing = set()
    for key, item in pool.items():
        try:
            graph = build(key, item)
            data = fields(graph, key)
            render(graph, key, data, "select", uri(key, "step", 2))
            code = min(data["edges"])
            graph.add((uri(key), S.selected, uri(key, "edge", code)))
            render(graph, key, data, "decide", uri(key, "step", 5))
            count += 1
        except ValueError as exc:
            missing.add(key)
            print(f"  {dataset} excluded {key} | {exc}")
    expected = {"2_162_u"}
    if dataset == "full":
        expected.add("1_213_u")
    if missing != expected or len(pool) != {"full": 1359, "context": 916}[dataset]:
        raise ValueError(f"{dataset} input coverage changed. Check released sources.")
    print(f"{dataset} | {count}/{len(pool)} inputs have a complete path", flush=True)


def reject_edits(pool, settings):
    """Require the audit to catch each isolated change in a temporary copy.

    Processing flow:
    mutate one field -> replay -> check the specific rejection
    """
    clip = Path("clips") / KEY
    changes = [
        (
            clip / "steps.jsonl",
            '"reply":"3"',
            '"reply":"9"',
            "Invalid model reply at step 2",
        ),
        (
            clip / "steps.jsonl",
            "Target T (speaker",
            "Other T (speaker",
            "changed or extra model exchange",
        ),
        (clip / "graph.ttl", "s:uses ", "s:removed ", "saved RDF does not match"),
        (
            "results.csv",
            ",traced,sarcastic,",
            ",traced,non_sarcastic,",
            "inconsistent prediction",
        ),
        (clip / "review.md", "**sarcastic**", "**non_sarcastic**", "review differs"),
    ]
    for file, before, after, reason in changes:
        with TemporaryDirectory() as tmp:
            folder = copytree(EXAMPLE, Path(tmp) / "copy")
            path = folder / file
            content = path.read_text(encoding="utf-8")
            if before not in content:
                raise ValueError(f"Missing test field in {file}")
            path.write_text(content.replace(before, after, 1), encoding="utf-8")
            try:
                audit(folder, pool, settings)
            except ValueError as exc:
                if reason not in str(exc):
                    raise
                print(f"Rejected edit to {path.name} | {reason}")
            else:
                raise ValueError(f"Unexpectedly accepted edit to {file}")


def inspect_requests(records, graph, code, menu):
    """Compare actual model inputs with the graph and decision provenance.

    Processing flow:
    after selection -> only the selected evidence row -> decision and source records
    """
    chosen = uri(KEY, "edge", code)
    decision = uri(KEY, "decision", "chain")
    if set(graph.objects(decision, S.uses)) != {chosen}:
        raise ValueError("Decision points to the wrong link")
    expected = set()
    for name in menu[code]["evidence_ids"]:
        expected.add(uri(KEY, "evidence", name))
    if set(graph.objects(decision, S.cites)) != expected:
        raise ValueError("Wrong source observations")
    if (decision, S.selection, uri(KEY, "step", 2)) not in graph or (
        decision,
        S.generatedBy,
        uri(KEY, "step", 5),
    ) not in graph:
        raise ValueError("Wrong selection or verdict step")
    for record in records[2:]:
        ref = uri(KEY, "step", record["step"])
        if set(graph.objects(ref, S.reads)) != {chosen}:
            raise ValueError("Wrong RDF read set")
        for candidate in menu:
            if (candidate + " | T " in record["user"]) != (candidate == code):
                raise ValueError("Wrong evidence row in request")
        terms = set(graph.objects(uri(KEY), S.applies))
        if record["stage"] in ("decide", "if sarcastic"):
            terms.update(graph.objects(uri(KEY), S.criterion))
            terms.update(graph.objects(uri(KEY), S.considersType))
        if set(graph.objects(ref, S.consults)) != terms:
            raise ValueError("Wrong ontology terms for this stage")
        for term in terms:
            if str(graph.value(term, S.definition, any=False)) not in record["user"]:
                raise ValueError("Definition missing from request")
        if records[0]["reply"] in record["user"]:
            raise ValueError("Observation reply leaked into later history")


def check_example(item):
    """Show which evidence rows the released chat model received at each step.

    Processing flow:
    build the initial graph -> match logged rows and RDF reads -> report graph growth
    """
    folder = EXAMPLE / "clips" / KEY
    before = build(KEY, item)
    menu = fields(before, KEY)["edges"]
    after = Graph().parse(
        data=(folder / "graph.ttl").read_text(encoding="utf-8"), format="turtle"
    )
    if before - after or len(before) != 217 or len(after) != 334:
        raise ValueError("The published example graph has changed")
    print(f"{KEY} | before chat: {len(before)} triples, {len(menu)} candidates")
    records = []
    for line in (folder / "steps.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        records.append(row)
        names = []
        for message_line in row["user"].splitlines():
            if " | T " in message_line:
                names.append(message_line.split(" | ", 1)[0])
        expected = ["E3"]
        if row["step"] <= 2:
            expected = sorted(menu)
        step = uri(KEY, "step", row["step"])
        reads = set()
        for link in after.objects(step, S.reads):
            reads.add(str(after.value(link, S.id, any=False)))
        if names != expected or reads != set(expected):
            raise ValueError(
                f"Evidence in request {row['step']} differs from the graph"
            )
        reply = "text"
        if row["allowed"]:
            reply = row["reply"]
        print(
            f"P{row['step']} {row['stage']} | evidence: {', '.join(names)} | reply: {reply}"
        )
    inspect_requests(records, after, "E3", menu)
    print(
        f"After chat: {len(after)} triples ({len(after - before)} added) | decision uses E3 and cites T, C3"
    )


def check_routes(item, settings):
    """Rebuild the saved controlled runs. Only the selector digit was set by the test.

    Processing flow:
    saved downstream replies -> regenerate all messages -> inspect graph and requests
    """
    steps = parse(TEMPLATE.read_text(encoding="utf-8"))
    for code in ("E1", "E3", "E4"):
        graph = build(KEY, item)
        menu = fields(graph, KEY)["edges"]
        saved = json.loads(
            (HERE / "routes" / f"{code}.json").read_text(encoding="utf-8")
        )
        baseline = (
            (EXAMPLE / "clips" / KEY / "steps.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        )
        if (
            saved[0] != json.loads(baseline[0])
            or saved[1]["user"] != json.loads(baseline[1])["user"]
        ):
            raise ValueError(
                "Controlled runs require the same observation and selection input"
            )
        records = []

        def replay(system, user, allowed, limit, saved=saved, records=records):
            """Supply one recorded response without a model."""
            return saved[len(records)]["reply"]

        result = run_steps(
            graph, KEY, steps, settings["max_new_tokens"], replay, records.append
        )
        if records != saved or result["edge"] != code:
            raise ValueError(f"Inconsistent exchanges for {code}")
        inspect_requests(records, graph, code, menu)
        print(
            f"{code} | {len(records) - 2} later requests match | {result['prediction']}"
        )


def main():
    """Check the example by default and optionally scan both datasets.

    Processing flow:
    example -> isolated edits -> controlled inputs -> optional dataset scan
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--scan", action="store_true", help="Also build every released graph"
    )
    args = parser.parse_args()
    settings = json.loads((EXAMPLE / "settings.json").read_text(encoding="utf-8"))
    pool = roster("context")
    audit(EXAMPLE, pool, settings)
    check_example(pool[KEY])
    reject_edits(pool, settings)
    check_routes(pool[KEY], settings)
    if args.scan:
        scan("full")
        scan("context")


if __name__ == "__main__":
    main()
