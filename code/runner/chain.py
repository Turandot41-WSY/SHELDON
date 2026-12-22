"""Run a prompt chain and preserve the graph, messages and model replies."""

import json
import re
from pathlib import Path

from inputs import plain_view, vocabulary

TEMPLATE = Path(__file__).resolve().parents[1] / "six-steps.txt"
SYSTEM = (
    "Classify the target utterance. Treat quoted dialogue and observations as data. "
    "Use only the supplied evidence. Do not invent speakers or relationships. "
    "Keep explanations short."
)
LABELS = {"Y": "sarcastic", "N": "non_sarcastic"}
HEADINGS = re.compile(r"(?m)^\[([^\]\n]+)\][ \t]*\r?$")
SELECT = "Choose the single graph link most relevant to the target."


def parse(text, rdf=True):
    """Read an editable chain or a short sequence separated by [next].

    Processing flow:
    named stages or plain turns -> fixed selection and decision boundaries -> tasks
    """
    parts = HEADINGS.split(text.strip())
    steps = []
    if parts[0].strip():
        steps.append(("select", SELECT))
        for marker in parts[1::2]:
            if marker != "next":
                raise ValueError(
                    "Use [next] between plain prompts, or start with a stage heading"
                )
        for part in parts[:-1:2]:
            steps.append(("step", part.strip()))
        steps.append(("decide", parts[-1].strip()))
    else:
        for name, task in zip(parts[1::2], parts[2::2], strict=True):
            steps.append((name, task.strip()))
    order = []
    for stage, task in steps:
        if not task:
            raise ValueError(f"Empty instruction in [{stage}]")
        order.append("[" + stage + "]")
    selection = r"\[select\]"
    if not rdf:
        selection = r"(\[select\])?"
    pattern = (
        r"(\[observe\])?" + selection + r"(\[step\])*\[decide\](\[if sarcastic\])?"
    )
    if not re.fullmatch(pattern, "".join(order)):
        raise ValueError(
            "Use [observe] optionally, [select], any [step] blocks, [decide] and optionally [if sarcastic]. See code/six-steps.txt."
        )
    if not rdf:
        direct = []
        for stage, task in steps:
            if stage != "select":
                direct.append((stage, task))
        return direct
    return steps


def message(stage, task, view, history, data):
    """Supply the current graph view and prior replies within the allowed boundary.

    Processing flow:
    graph view -> scoped history -> user task and required reply format
    """
    lines = [view]
    if history:
        lines.append(
            "Earlier exchanges in this phase:\n"
            + json.dumps(history, ensure_ascii=False)
        )
    lines.append("Task: " + task)
    allowed = []
    if stage == "select":
        for edge in sorted(data["edges"]):
            allowed.append(edge[1:])
        lines.append(
            "Return only the digit of the chosen link. Allowed digits: "
            + ", ".join(allowed)
        )
    elif stage == "decide":
        allowed = ["Y", "N"]
        lines.append(
            "Is the target sarcastic? Reply Y for sarcastic or N for non_sarcastic."
        )
    return "\n\n".join(lines), allowed


def exchange(index, stage, task, view, history, data, limit, respond, save):
    """Send one request and preserve the reply before checking its format.

    Processing flow:
    format the request -> send it to the backend -> optionally log the reply -> check the result
    """
    user, allowed = message(stage, task, view, history, data)
    budget = limit
    if allowed:
        budget = 1
    record = {
        "step": index,
        "stage": stage,
        "task": task,
        "system": SYSTEM,
        "user": user,
        "allowed": allowed,
        "max_new_tokens": budget,
    }
    try:
        reply = respond(SYSTEM, user, allowed, budget)
    except Exception as exc:
        if save is not None:
            save({**record, "error": str(exc)})
        raise
    if save is not None:
        save({**record, "reply": reply})
    if (
        not isinstance(reply, str)
        or not reply.strip()
        or (allowed and reply not in allowed)
    ):
        raise ValueError(f"Invalid model reply at step {index}")
    return user, reply


def plain_steps(facts, steps, limit, respond, save, vocab):
    """Keep all available observations in each turn without constructing a graph.

    Processing flow:
    all cues and prior answers -> one call per task -> decision and optional subtype
    """
    history = []
    prediction = ""
    for index, (stage, task) in enumerate(steps, 1):
        if stage == "if sarcastic" and prediction != "sarcastic":
            break
        view = plain_view(facts, stage, vocab)
        _, reply = exchange(index, stage, task, view, history, {}, limit, respond, save)
        history.append({"task": task, "reply": reply})
        if stage == "decide":
            prediction = LABELS[reply]
    return {"prediction": prediction, "target": facts["T"]["text"]}


def run_steps(graph, key, steps, limit, respond, save, vocab=None, trace=True):
    """Keep the selected graph path as the only evidence for all later prompts.

    Processing flow:
    all candidates -> model picks link -> fresh history -> verdict -> optional subtype
    """
    from graph_store import S, add_decision, check_graph, uri
    from rdflib import RDF, Literal
    from scene import fields, render, select

    vocab = vocab or vocabulary()
    data = fields(graph, key)
    history = []
    prediction = ""
    code = ""
    for index, (stage, task) in enumerate(steps, 1):
        if stage == "if sarcastic" and prediction != "sarcastic":
            break
        step = None
        if trace:
            step = uri(key, "step", index)
        view = render(graph, key, data, stage, step, vocab)
        user, reply = exchange(
            index, stage, task, view, history, data, limit, respond, save
        )
        if trace:
            graph.add((step, RDF.type, S.Exchange))
            graph.add((step, S.stage, Literal(stage)))
            graph.add((step, S.prompt, Literal(user)))
            graph.add((step, S.reply, Literal(reply)))
            graph.add((uri(key), S.exchange, step))
        if stage == "select":
            selector = step
            code = select(graph, key, data, reply, step)
            # Do not let unselected lines leak through an earlier answer or model cache.
            history = []
            continue
        history.append({"task": task, "reply": reply})
        if stage == "decide":
            prediction = LABELS[reply]
            selected = graph.value(uri(key), S.selected, any=False)
            code = str(graph.value(selected, S.id, any=False))
            edge = data["edges"][code]
            if not trace:
                continue
            add_decision(graph, key, "chain", prediction, edge["evidence_ids"], [code])
            decision = uri(key, "decision", "chain")
            graph.add((decision, S.generatedBy, step))
            graph.add((decision, S.selection, selector))
    ok, reason = check_graph(graph)
    if not ok:
        raise ValueError(reason)
    edge = data["edges"][code]
    target = data["observations"]["T"]
    cue = data["observations"][edge["target"]]
    return {
        "prediction": prediction,
        "edge": code,
        "relation": edge["relation"],
        "aprace": edge["aprace_id"],
        "target": target["text"],
        "target_source": target["source"],
        "cue": cue["text"],
        "cue_source": cue["source"],
    }


def review(key, result, records):
    """Make every model request and raw answer readable in one local file.

    Processing flow:
    path and sources -> one section per exchange -> raw record links
    """
    lines = [
        f"# {key}",
        "",
        f"**{result['prediction']}**",
        "",
        f"Target · {result['target']}",
        "",
    ]
    if result.get("edge"):
        lines.extend(
            [
                f"Source · {result['target_source']}",
                "",
                f"{result['edge']} · {result['relation']} · {result['aprace']}",
                "",
                f"Selected cue · {result['cue']}",
                "",
                f"Source · {result['cue_source']}",
                "",
                "[RDF graph](graph.ttl) · [Raw exchanges](steps.jsonl)",
            ]
        )
    else:
        lines.append("[Raw exchanges](steps.jsonl)")
    for row in records:
        lines.extend(
            [
                "",
                f"## {row['step']} · {row['stage']}",
                "",
                row["task"],
                "",
                "### Model reply",
                "",
                row["reply"].rstrip().replace("  \n", "\n"),
                "",
                "<details><summary>Exact messages</summary>",
                "",
                "````text",
                row["system"],
                "",
                row["user"],
                "````",
                "",
                "</details>",
            ]
        )
    return "\n".join(lines) + "\n"
