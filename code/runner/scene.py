"""Build the graph before inference and retrieve the actual evidence for each turn."""

from graph_store import (
    S,
    add_edge,
    category_node,
    check_graph,
    evidence_graph,
    graph_input,
    identifiers,
    uri,
)
from inputs import vocabulary
from omni import ROOT
from paths import CONTEXT, FIELDS, evidence, source
from rdflib import RDF, RDFS, Literal

LINKS = {
    "E1": ("C1", "possibleReplyTo", "Activities.Act.Communication"),
    "E2": ("C2", "possibleReplyTo", "Activities.Act.Communication"),
    "E3": ("C3", "possibleReplyTo", "Activities.Act.Communication"),
    **FIELDS,
}


def build(key, item, vocab=None):
    """Connect only observed endpoints. A candidate relation is not a verified social fact.

    Processing flow:
    P1 and optional dialogue -> evidence with sources -> typed links -> two vocabularies
    """
    vocab = vocab or vocabulary()
    categories = identifiers(vocab["roles"])
    facts = evidence(key, item)
    for code, fact in facts.items():
        path = source(key)
        if code.startswith("C"):
            path = CONTEXT
        location = path.relative_to(ROOT).as_posix()
        if item and "_file" in item:
            location = item["_file"] + "/" + key
        fact["source"] = location + "#" + fact["source"]
    graph = evidence_graph(key, facts)
    clip = uri(key)
    for edge, (end, predicate, category) in LINKS.items():
        if end not in facts:
            continue
        if category not in categories:
            raise ValueError(f"Unknown category {category}")
        add_edge(
            graph,
            key,
            {
                "id": edge,
                "source": "T",
                "relation": predicate,
                "target": end,
                "aprace_id": category,
                "evidence_ids": ["T", end],
                "uncertainty": "An available cue. Its relevance is unknown.",
            },
            facts,
            categories,
        )
        graph.add((clip, S.candidate, uri(key, "edge", edge)))
    for role in vocab["roles"]:
        term = category_node(graph, role["id"], categories)
        graph.add((clip, S.applies, term))
        graph.add((term, S.definition, Literal(role["description"])))
    rule = vocab["types"]["binary_definition"]
    term = uri("sarcasm", rule["id"])
    graph.add((clip, S.criterion, term))
    graph.add((term, S.definition, Literal(rule["text"])))
    for record in vocab["types"]["category_records"]:
        term = uri("sarcasm", record["id"])
        graph.add((clip, S.considersType, term))
        graph.add((term, RDFS.label, Literal(record["id"])))
        graph.add((term, S.definition, Literal(record["source_definition_paraphrase"])))
    return graph


def fields(graph, key):
    """Recover the target and candidates through RDF and reject broken endpoints.

    Processing flow:
    SHACL -> SPARQL projection -> exact clip, type and provenance checks
    """
    ok, reason = check_graph(graph)
    if not ok:
        raise ValueError(reason)
    data = graph_input(graph)
    facts = data["observations"]
    if "T" not in facts:
        raise ValueError("Missing target")
    expected = set()
    for name in facts:
        ref = uri(key, "evidence", name)
        if (ref, S.clip, Literal(key)) not in graph or not facts[name].get("source"):
            raise ValueError(f"No source for {name}")
    for edge, (end, predicate, category) in LINKS.items():
        if end not in facts:
            continue
        expected.add(edge)
        stmt = uri(key, "edge", edge)
        if (uri(key), S.candidate, stmt) not in graph:
            raise ValueError(f"Missing {edge}")
        for prop, value in (
            (RDF.subject, uri(key, "evidence", "T")),
            (RDF.object, uri(key, "evidence", end)),
            (RDF.predicate, uri("relation", predicate)),
            (S.category, uri("aprace", category)),
        ):
            if graph.value(stmt, prop, any=False) != value:
                raise ValueError(f"Disconnected {edge}")
        link = data["edges"].get(edge)
        if not link or set(link["evidence_ids"]) != {"T", end}:
            raise ValueError(f"Missing supporting observations for {edge}")
    if not expected or set(data["edges"]) != expected:
        raise ValueError("No complete evidence path")
    return data


def definitions(graph, key, predicate, vocab):
    """Read the definitions behind the APRACE, binary or subtype prompt.

    Processing flow:
    clip vocabulary links -> graph definitions -> stable model text
    """
    terms = []
    if predicate == S.applies:
        for role in vocab["roles"]:
            terms.append((uri("aprace", role["id"]), role["id"], role["description"]))
    elif predicate == S.criterion:
        rule = vocab["types"]["binary_definition"]
        terms.append((uri("sarcasm", rule["id"]), "Sarcasm", rule["text"]))
    else:
        for r in vocab["types"]["category_records"]:
            terms.append(
                (uri("sarcasm", r["id"]), r["id"], r["source_definition_paraphrase"])
            )
    lines = []
    for term, name, expected in terms:
        text = graph.value(term, S.definition, any=False)
        if (uri(key), predicate, term) not in graph or str(text) != expected:
            raise ValueError(f"Missing or changed ontology entry {name}")
        lines.append(f"{name}: {text}")
    return "\n".join(lines)


def render(graph, key, data, stage, step, vocab=None):
    """Scope access to the candidate menu or the one relation selected by the model.

    Processing flow:
    current choice -> reachable evidence -> role definitions and task criterion
    """
    vocab = vocab or vocabulary()
    early = stage in ("observe", "select")
    choice = graph.value(uri(key), S.selected, any=False)
    if early:
        allowed = sorted(data["edges"])
    else:
        code = ""
        if choice is not None:
            code = str(graph.value(choice, S.id, any=False))
        if code not in data["edges"] or choice != uri(key, "edge", code):
            raise ValueError("Missing selected graph link")
        allowed = [code]
    obs = data["observations"]
    lines = ["Target T (speaker identity unknown): " + obs["T"]["text"]]
    for code in allowed:
        edge = data["edges"][code]
        end = edge["target"]
        fact = obs[end]
        value = fact["text"]
        if fact.get("speaker"):
            value = "Earlier speaker " + fact["speaker"] + ": " + value
        lines.append(
            f"{code} | T {edge['relation']} {end} | {edge['aprace_id']} | {value}"
        )
        if step is not None:
            graph.add((step, S.reads, uri(key, "edge", code)))
    if stage != "observe":
        lines.append("APRACE\n" + definitions(graph, key, S.applies, vocab))
        for term in graph.objects(uri(key), S.applies):
            if step is not None:
                graph.add((step, S.consults, term))
    if stage in ("decide", "if sarcastic"):
        for predicate in (S.criterion, S.considersType):
            lines.append(definitions(graph, key, predicate, vocab))
            for term in graph.objects(uri(key), predicate):
                if step is not None:
                    graph.add((step, S.consults, term))
    return "\n".join(lines)


def select(graph, key, data, digit, step):
    """Bind the model's choice to one existing statement.

    Processing flow:
    selected digit -> candidate membership -> graph link for the next turn
    """
    code = "E" + digit
    if code not in data["edges"]:
        raise ValueError("Selection did not name an offered relation")
    ref = uri(key, "edge", code)
    graph.add((uri(key), S.selected, ref))
    if step is not None:
        graph.add((step, S.chose, ref))
    return code
