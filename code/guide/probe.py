"""Vary one graph choice and regenerate the rest of the example with MLX.

Call tree:
main()
|-- mlx_backend -> independent requests
+-- probe -> run_steps -> inspect_requests -> JSON
"""

import argparse
import json
from pathlib import Path

from check import (
    EXAMPLE,
    KEY,
    build,
    fields,
    inspect_requests,
    parse,
    roster,
    run_steps,
)


def probe(code, item, original, steps, limit, engine):
    """Reuse the observation and force a valid choice before fresh generation.

    Processing flow:
    fixed observation -> forced selector -> live analysis and verdict -> trace checks
    """
    graph = build(KEY, item)
    menu = fields(graph, KEY)["edges"]
    records = []

    def respond(system, user, allowed, budget):
        """Keep the original request up to the intervention.

        Processing flow:
        compare shared inputs -> reuse or intervene -> model for all later calls
        """
        index = len(records)
        if index >= 2:
            return engine(system, user, allowed, budget)
        if system != original[index]["system"] or user != original[index]["user"]:
            raise ValueError("The initial requests differ from the example")
        if index == 0:
            return original[0]["reply"]
        if code[1:] not in allowed:
            raise ValueError("The graph does not offer this link")
        return code[1:]

    result = run_steps(graph, KEY, steps, limit, respond, records.append)
    inspect_requests(records, graph, code, menu)
    print(code, result["prediction"], flush=True)
    return records


def main():
    """Write controlled exchanges to a new directory without replacing a run.

    Processing flow:
    read the published example -> load model -> run each choice independently
    """
    from backend import mlx_backend

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", type=Path, help="Local MLX model directory")
    parser.add_argument(
        "--out", type=Path, required=True, help="New directory for the three traces"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    original = []
    example = EXAMPLE / "clips" / KEY / "steps.jsonl"
    for line in example.read_text(encoding="utf-8").splitlines():
        original.append(json.loads(line))
    steps = parse((EXAMPLE / "prompts.txt").read_text(encoding="utf-8"))
    settings = json.loads((EXAMPLE / "settings.json").read_text(encoding="utf-8"))
    item = roster("context")[KEY]
    engine = mlx_backend(args.weights)
    for code in ("E1", "E3", "E4"):
        exchanges = probe(
            code, item, original, steps, settings["max_new_tokens"], engine
        )
        path = args.out / (code + ".json")
        path.write_text(
            json.dumps(exchanges, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
