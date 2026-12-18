"""Original six prompts and the constrained retry for missing verdicts."""

import copy
import csv
import io
import json
import re
from pathlib import Path

from omni import ANSWER, ROOT, Engine, compact, read, turn

DESIGN = Path(__file__).resolve().parent.parent


class Experiment(Engine):
    def __init__(self, weights, protocol):
        super().__init__(weights, protocol)
        self.aprace = read(ROOT / "APRACE.json")
        self.survey = read(DESIGN / "sarcasm-ontology.json")

    def media(self, path):
        self.embed(path, self.question(1))

    def question(self, n):
        s = self.protocol["prompts"][f"P{n}"]
        if n == 6:
            s += "\n" + compact(self.survey)
        return s

    def begin(self, n, history):
        if n == 1:
            self.reset()
            self.text(turn("system", self.protocol["system"]))
            return self.feed(self.ids, self.features)
        if n == 2:
            self.reset()
            if self.prefix is None:
                self.text(
                    turn(
                        "system",
                        self.protocol["system"] + "\nAPRACE.json for step 2:\n" + compact(self.aprace),
                    )
                )
                self.prefix = self.cache
            self.cache = copy.deepcopy(self.prefix)
            self.feed(self.ids, self.features)
            self.text(history[0]["raw"])
        return self.text("<|im_end|>\n" + turn("user", self.question(n)) + ANSWER)

    def run(self, path, item):
        self.reset()
        self.media(path)
        history = []
        record = {}
        for n in range(1, 7):
            if n == 6 and verdict(record["P5"]) != "sarcastic":
                break
            key = f"P{n}"
            raw = self.generate(self.begin(n, history), self.protocol["max_new_tokens"][key])
            history.append({"raw": raw})
            record[key] = raw
        if not verdict(record["P5"]):
            replay(self, path, history[:4])
            retry = {"P5": binary_turn(self, P5)}
            if verdict(retry["P5"]) == "sarcastic":
                retry["P6"] = type_turn(self, self.survey)
            record["retry"] = retry
        return record


def explicit_csv_verdict(raw):
    """Read an explicit binary field immediately following an evidence list."""
    lines = (
        raw.strip()
        .removeprefix("```csv")
        .strip()
        .removesuffix("```")
        .strip()
        .splitlines()
    )
    if len(lines) != 2:
        return None
    headers = [
        re.sub("[^a-z0-9]", "", col.lower()) for col in next(csv.reader([lines[0]]))
    ]
    labels = [
        i
        for i, col in enumerate(headers)
        if col in ("label", "sarcasmlabel", "sarcasticnonsarcastic")
    ]
    if len(labels) != 1 or not labels[0] or headers[labels[0] - 1] != "evidenceids":
        return None
    suffix = headers[labels[0] + 1 :]
    if suffix not in ([], ["reason"], ["reason", "evidenceids"]):
        return None
    if not suffix and raw.rstrip().endswith(chr(96) * 3):
        last = next(csv.reader([lines[1]], skipinitialspace=True))[-1].strip()
        if re.fullmatch(r"non[ _–—-]sarcastic|sarcastic", last, re.IGNORECASE):
            return re.sub(r"[ –—-]", "_", last.lower())
    pattern = r'\]\s*"?\s*,\s*"?(non[ _–—-]sarcastic|sarcastic)"?\s*'
    matches = list(
        re.finditer(pattern + (r"(?=,)" if suffix else r"$"), lines[1], re.IGNORECASE)
    )
    if len(matches) != 1 or not re.search(r',\s*"?\[', lines[1][: matches[0].start()]):
        return None
    return re.sub(r"[ –—-]", "_", matches[0][1].lower())


def verdict(raw):
    """Use only the explicit P5 label in a JSON object or a table."""
    try:
        return parse_label(raw)
    except (ValueError, TypeError, IndexError, csv.Error):
        return explicit_csv_verdict(raw) or ""


def parse_label(raw):
    # Accept surrounding fences but never infer a verdict from free text.
    s = raw.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    if not s.startswith("{"):
        delimiter = "|" if s.splitlines()[0].lstrip().startswith("|") else ","
        if delimiter == "|":
            lines = [
                t.strip().strip("|")
                for t in s.splitlines()
                if t.strip() and not re.fullmatch(r"[|: \-]+", t)
            ]
            fields = list(csv.reader(lines, delimiter="|", skipinitialspace=True))
        else:
            # Models sometimes embed an unquoted JSON array as one CSV field.
            def array_field(m):
                try:
                    value = json.loads(m[1])
                except ValueError:
                    return m[1]
                return '"' + compact(value).replace('"', '""') + '"'

            s = re.sub(r"(?<=,)(\[[^\]\n]*\])(?=,|$)", array_field, s, flags=re.MULTILINE)
            fields = list(csv.reader(io.StringIO(s), skipinitialspace=True))

        def normalize(x):
            return re.sub(r"[^a-z0-9]", "", x.lower())

        if len(fields) == 2 and len(fields[1]) > len(fields[0]):
            # Recover only a uniquely anchored CSV suffix. Never interpret extra prose as a label.
            names = list(map(normalize, fields[0]))
            if names[-2:] == ["evidenceids", "sarcasticnonsarcastic"] and fields[1][
                -2
            ].startswith("["):
                arr = json.loads(fields[1][-2])
                if isinstance(arr, list) and all(isinstance(v, str) for v in arr):
                    fields = [fields[0][-2:], fields[1][-2:]]
        if len(fields) != 2 or len(fields[0]) != len(fields[1]):
            raise ValueError("Ambiguous model table")
        tab = {normalize(h): v.strip() for h, v in zip(*fields)}
        aliases = ("sarcasticnonsarcastic", "sarcasmlabel", "label")
        obj = {"label": next((tab[h] for h in aliases if h in tab), "")}
    else:
        obj = json.loads(s)
    if not isinstance(obj, dict):
        raise TypeError("Expected a JSON object")
    label = re.sub(r"[-–— ]", "_", str(obj.get("label", "")).strip().lower())
    if label not in LABELS:
        raise ValueError("Missing P5 label")
    return label


LABELS = ("sarcastic", "non_sarcastic")
P5 = (
    "Classify the target speaker’s entire utterance in this video as sarcastic or non_sarcastic, "
    "using the video and the preceding observations, graph and inferences. "
    'Return one JSON object with the single field "label".'
)
P6 = (
    "Using the supplied sarcasm ontology, classify the type or types supported by the evidence "
    "for this target utterance. Preserve the step 5 decision. Return one JSON object with "
    'a "types" array of exact category IDs. Use an empty array when the evidence is insufficient.'
)


def replay(engine, video, history):
    """Supply the video and the first four original turns in their original order."""
    engine.reset()
    engine.media(video)
    engine.begin(2, history[:1])
    for n in (2, 3, 4):
        if n != 2:
            engine.begin(n, history[: n - 1])
        engine.text(history[n - 1]["raw"])


def choose(engine, logits, alternatives):
    """Emit one allowed string with greedy model logits at every branch of its token trie."""
    choices = [
        (s, engine.tok.encode(s, add_special_tokens=False)) for s in alternatives
    ]
    while len(choices) > 1:
        next_ids = sorted({ids[0] for _, ids in choices})
        token = next_ids[0]
        if len(next_ids) > 1:
            scores = logits[0, engine.mx.array(next_ids)]
            token = next_ids[int(engine.mx.argmax(scores).item())]
        logits = engine.feed(engine.mx.array([[token]]))
        choices = [(s, ids[1:]) for s, ids in choices if ids[0] == token]
    text, rest = choices[0]
    if rest:
        logits = engine.feed(engine.mx.array([rest]))
    return text, logits


def question(engine, text):
    return engine.text("<|im_end|>\n" + turn("user", text) + ANSWER)


def binary_turn(engine, text):
    allowed = [compact({"label": label}) for label in LABELS]
    raw, _ = choose(engine, question(engine, text), allowed)
    return raw


def type_turn(engine, ontology):
    text = P6 + "\n" + compact(ontology)
    prefix = '{"types":['
    logits = engine.text("<|im_end|>\n" + turn("user", text) + ANSWER + prefix)
    remaining = [compact(entry["id"]) for entry in ontology["category_records"]]
    fragments = [prefix]
    sep = ""
    while True:
        value, logits = choose(
            engine, logits, ["]}", *(sep + item for item in remaining)]
        )
        fragments.append(value)
        if value == "]}":
            break
        remaining.remove(value.removeprefix(sep))
        sep = ","
    raw = "".join(fragments)
    return raw
