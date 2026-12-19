"""Generate new, graph restricted decisions from saved clip observations."""

import json
from pathlib import Path

from paths import build, choices, focus
from probe import load_engine
from rank import BRANCHES, instruction, rank


def examples(items):
    """Keep failed extractions in the denominator with their reason.

    Processing flow:
    selection -> clip observations -> verified RDF views and explicit failures
    """
    graphs = {}
    failed = {}
    for key, item in items.items():
        try:
            _, graphs[key] = build(key, item)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            failed[key] = str(exc)
    print(f"{len(graphs)}/{len(items)} graphs", flush=True)
    return graphs, failed


def jobs_for(branch, graphs, scores):
    """Construct exact inputs for the next stage from admitted RDF paths.

    Processing flow:
    candidate menu -> model selected edge or abstention -> isolated verdict input
    """
    jobs = {}
    for key, data in graphs.items():
        if branch == "link":
            options = ["0"]
            for code in data["edges"]:
                options.append(code[1:])
            jobs[key] = (choices(data), options)
            continue
        menu = scores["link"][key]
        selected = max(sorted(menu), key=menu.get)
        if selected == "0":
            continue
        user = focus(data, "E" + selected)
        if branch == "target":
            user = "Target: " + data["observations"]["T"]["text"]
        user += "\nIs the target utterance sarcastic? Answer Yes or No."
        jobs[key] = (user, ["Yes", "No"])
    return jobs


def predict(graphs, prompt, folder, weights, control=False):
    """Score each stage with a clean instruction cache and checkpoint each clip.

    Processing flow:
    RDF choices -> frozen model selection -> two independent verdicts -> optional ablation
    """
    engine = None
    scores = {}
    stages = ["link", *BRANCHES]
    if control:
        stages.append("target")
    for branch in stages:
        mode = branch
        if mode == "target":
            mode = "context"
        system = instruction(mode, prompt)
        jobs = jobs_for(branch, graphs, scores)
        print(branch, len(jobs), flush=True)
        scores[branch] = {}
        path = Path(folder) / (branch + ".jsonl")
        if path.exists():
            for line in path.read_text().splitlines():
                entry = json.loads(line)
                scores[branch][entry["key"]] = entry["scores"]
                jobs.pop(entry["key"])
        if jobs and engine is None:
            engine = load_engine(weights)
        with path.open("a", encoding="utf-8") as stream:
            for key, values in rank(engine, system, jobs):
                scores[branch][key] = values
                stream.write(json.dumps({"key": key, "scores": values}) + "\n")
                stream.flush()
    return scores
