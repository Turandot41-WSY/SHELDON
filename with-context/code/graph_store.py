"""Represent candidate relations as RDF statements and check their provenance."""

from pathlib import Path
from urllib.parse import quote

from pyshacl import validate
from rdflib import RDF, RDFS, Graph, Literal, Namespace, URIRef

from omni import ROOT, read

HERE = Path(__file__).parent
S = Namespace("urn:sheldon:")
SHAPES = Graph().parse(HERE / "shapes.ttl", format="turtle")
TRACE = (HERE / "trace.rq").read_text(encoding="utf-8")
LINKS = """
PREFIX s: <urn:sheldon:>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?id ?subject ?relation ?object ?category ?support WHERE {
    ?edge a rdf:Statement ; s:id ?id ; rdf:subject/s:id ?subject ;
          rdf:predicate/rdfs:label ?relation ; rdf:object/s:id ?object ;
          s:category/rdfs:label ?category ; s:supportedBy/s:id ?support .
} ORDER BY ?id ?support
"""


def valid_ids(values, pool=None):
    """Check ID types and optionally require every ID in the supplied vocabulary.

    Processing flow:
    ID list -> reject missing strings or absent members -> validity
    """
    if not isinstance(values, list):
        return False
    for value in values:
        if not isinstance(value, str) or (pool is not None and value not in pool):
            return False
    return True


def identifiers(value):
    """Collect declared identifiers, including nested APRACE classes.

    Processing flow:
    JSON object or list -> collect child IDs recursively -> union of IDs
    """
    result = set()
    if isinstance(value, dict):
        if isinstance(value.get("id"), str):
            result.add(value["id"])
        for child in value.values():
            result.update(identifiers(child))
    elif isinstance(value, list):
        for child in value:
            result.update(identifiers(child))
    return result


APRACE = identifiers(read(ROOT / "APRACE.json")["classes"])


def uri(*parts):
    """Keep clip, entity, observation, relation and vocabulary IDs distinct.

    Processing flow:
    identifier parts -> escape delimiters -> scoped resource name
    """
    encoded = []
    for value in parts:
        encoded.append(quote(str(value), safe=""))
    return URIRef("urn:sheldon:" + ":".join(encoded))


def category_node(g, name, categories=APRACE):
    """Resolve a category and its parents in the selected APRACE file.

    Processing flow:
    known category -> walk parent IDs recursively -> add subclass links
    """
    node = uri("aprace", name)
    if name in categories:
        g.add((node, RDF.type, S.ApraceClass))
        g.add((node, RDF.type, RDFS.Class))
        g.add((node, RDFS.label, Literal(name)))
        parent = name.rpartition(".")[0]
        if parent in categories:
            g.add((node, RDFS.subClassOf, category_node(g, parent, categories)))
    return node


def evidence_graph(key, facts):
    """Create one graph per clip with no gold labels or old explanations.

    Processing flow:
    clip and observations -> assign local evidence IDs -> typed RDF resources
    """
    graph = Graph()
    graph.bind("s", S)
    for code, fact in facts.items():
        node = uri(key, "evidence", code)
        graph.add((node, RDF.type, S.Evidence))
        graph.add((node, S.clip, Literal(key)))
        graph.add((node, S.id, Literal(code)))
        for field in ("text", "modality", "source", "speaker"):
            if fact.get(field):
                graph.add((node, S[field], Literal(fact[field])))
    return graph


def add_edge(g, key, edge, facts, categories=APRACE):
    """Describe the claim without asserting it as a fact about the world.

    References:
    RDF Schema 1.1, section 5.3, https://www.w3.org/TR/rdf-schema/#ch_reificationvocab

    Processing flow:
    candidate claim -> resolve endpoints -> attach category, evidence and uncertainty
    """
    statement = uri(key, "edge", edge["id"])
    g.add((statement, RDF.type, RDF.Statement))
    g.add((statement, S.clip, Literal(key)))
    g.add((statement, S.id, Literal(edge["id"])))
    for field, role in (("source", RDF.subject), ("target", RDF.object)):
        value = edge[field]
        if value in facts:
            node = uri(key, "evidence", value)
        else:
            node = uri(key, "entity", value)
            g.add((node, S.id, Literal(value)))
        g.add((statement, role, node))
    relation = uri("relation", edge["relation"])
    g.add((relation, RDFS.label, Literal(edge["relation"])))
    g.add((statement, RDF.predicate, relation))
    g.add((statement, S.category, category_node(g, edge["aprace_id"], categories)))
    for code in edge["evidence_ids"]:
        g.add((statement, S.supportedBy, uri(key, "evidence", code)))
    if edge.get("uncertainty"):
        g.add((statement, S.uncertainty, Literal(str(edge["uncertainty"]))))


def add_decision(g, key, name, label, evidence, edges):
    """Link only the IDs explicitly cited by this decision.

    Processing flow:
    verdict -> attach direct evidence -> attach explicitly cited statements
    """
    node = uri(key, "decision", name)
    g.add((node, RDF.type, S.Decision))
    g.add((node, S.clip, Literal(key)))
    g.add((node, S.branch, Literal(name)))
    g.add((node, S.label, Literal(label)))
    for code in evidence:
        g.add((node, S.cites, uri(key, "evidence", code)))
    for code in edges:
        g.add((node, S.uses, uri(key, "edge", code)))


def check_graph(graph):
    """Reject missing fields, unsupported vocabulary and dangling citations.

    Processing flow:
    candidate graph -> SHACL constraints -> conformance and report
    """
    ok, _, message = validate(graph, shacl_graph=SHAPES, inference="none")
    return ok, message


def graph_input(graph):
    """Query the same RDF representation that is written to the run directory.

    Processing flow:
    evidence nodes and SPARQL rows -> group support by link ID -> model input
    """
    facts = {}
    for node in graph.subjects(RDF.type, S.Evidence):
        code = str(graph.value(node, S.id))
        facts[code] = {"text": str(graph.value(node, S.text))}
        for field in ("speaker", "modality", "source"):
            value = graph.value(node, S[field])
            if value is not None:
                facts[code][field] = str(value)
    links = {}
    for row in graph.query(LINKS):
        code = str(row.id)
        if code not in links:
            links[code] = {
                "source": str(row.subject),
                "relation": str(row.relation),
                "target": str(row.object),
                "aprace_id": str(row.category),
                "evidence_ids": [],
            }
        links[code]["evidence_ids"].append(str(row.support))
    return {"observations": dict(sorted(facts.items())), "edges": links}
