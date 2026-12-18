"""Run two independent decisions on the same conversation through P4."""

from pathlib import Path

from omni import ANSWER, ROOT, Engine, compact, read, turn
from prompts import context_text, verdict

MATERIALS = Path(__file__).resolve().parent.parent


def questions(item, protocol):
    """Assemble common prompts and resources at their approved stages."""
    prompts = dict(protocol["prompts"])
    prompts["P1"] += "\n\n" + context_text(item)
    prompts["P2"] += "\n\nAPRACE ontology:\n" + compact(read(ROOT / "APRACE.json"))
    prompts["P4"] += "\n\nDirectness guide:\n" + (
        MATERIALS / "directness-guide.md"
    ).read_text(encoding="utf-8")
    return prompts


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
        prompts = questions(item, self.protocol)
        limits = self.protocol["max_new_tokens"]
        survey = compact(read(MATERIALS / "sarcasm-ontology.json"))
        self.reset()
        self.text(turn("system", self.protocol["system"]))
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
        for branch in self.protocol["conditions"]:
            self.restore(checkpoint)
            p5 = ask("P5", ontology if branch == "context-ontology" else "")
            record[branch] = {"P5": p5}
            if verdict(p5) == "sarcastic":
                record[branch]["P6"] = ask("P6", ontology)
        return record
