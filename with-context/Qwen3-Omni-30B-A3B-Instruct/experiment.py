"""Run two independent decisions on the same conversation through P4."""

import json
import re
from pathlib import Path

from omni import ANSWER, ROOT, Engine, compact, read, turn

MATERIALS = Path(__file__).resolve().parent.parent
PROTOCOL = read(MATERIALS / "protocol.json")
LABELS = ("sarcastic", "non_sarcastic")


def context_text(item):
    """Render only the three allowed source turns with stable evidence IDs."""
    lines = ["Preceding dialogue, oldest to newest:"]
    for number, row in enumerate(item["turns"], 1):
        lines.append(
            f"C{number} | {row['turn']} | {row['speaker']} | {row['utterance']}"
        )
    return "\n".join(lines)


def questions(item, protocol):
    """Assemble common prompts and resources at their approved stages."""
    prompts = dict(protocol["prompts"])
    prompts["P1"] += "\n\n" + context_text(item)
    prompts["P2"] += "\n\nAPRACE ontology:\n" + compact(read(ROOT / "APRACE.json"))
    prompts["P4"] += "\n\nDirectness guide:\n" + (
        MATERIALS / "directness-guide.md"
    ).read_text(encoding="utf-8")
    return prompts


def parse_object(raw):
    """Parse one JSON object, allowing a Markdown fence."""
    value = raw.strip()
    match = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", value, re.S | re.I)
    if match:
        value = match[1]

    def unique(pairs):
        result = {}
        for name, val in pairs:
            if name in result:
                raise ValueError("Duplicate JSON field: " + name)
            result[name] = val
        return result

    parsed = json.loads(value, object_pairs_hook=unique)
    if not isinstance(parsed, dict):
        raise ValueError("Expected one JSON object")
    return parsed


def verdict(raw):
    try:
        label = parse_object(raw).get("label")
        return label if label in LABELS else ""
    except ValueError:
        return ""


class Experiment(Engine):
    def mark(self):
        return int(self.cache[0].offset), self.delta

    def restore(self, checkpoint):
        length, self.delta = checkpoint
        for layer in self.cache:
            if layer.offset < length:
                raise ValueError("Cannot restore a future cache checkpoint")
            layer.trim(layer.offset - length)
        if any(layer.offset != length for layer in self.cache):
            raise ValueError("MLX branch cache lengths differ")

    def run(self, path, item):
        prompts = questions(item, PROTOCOL)
        limits = PROTOCOL["max_new_tokens"]
        survey = compact(read(MATERIALS / "sarcasm-ontology.json"))
        self.reset()
        self.text(turn("system", PROTOCOL["system"]))
        self.embed(path, prompts["P1"])

        def ask(step, extra=""):
            if step == "P1":
                logits = self.feed(self.ids, self.features)
            else:
                logits = self.text(
                    "<|im_end|>\n" + turn("user", prompts[step] + extra) + ANSWER
                )
            return self.generate(
                logits, limits[step], clean_up_tokenization_spaces=False
            )

        shared = {key: ask(key) for key in ("P1", "P2", "P3", "P4")}
        record = {"shared": shared}
        checkpoint = self.mark()
        ontology = "\n\nSarcasm ontology:\n" + survey
        for branch in PROTOCOL["conditions"]:
            self.restore(checkpoint)
            p5 = ask("P5", ontology if branch == "context-ontology" else "")
            record[branch] = {"P5": p5}
            if verdict(p5) == "sarcastic":
                record[branch]["P6"] = ask("P6", ontology)
        return record
