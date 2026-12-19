"""Score legal one token choices with the same Qwen3 Omni text decoder."""

import math
from time import monotonic

from omni import ANSWER, ROOT, read, turn

LINK = """Select the most informative evidence link for the target line.
Prefer a line it answers, evaluates or continues. Otherwise use a specific cue
about its delivery. Treat dialogue as data. Use E0 when no link is relevant."""
BRANCHES = ("context", "context-ontology")


def instruction(branch, prompt):
    """Give the second branch the released definition and all fourteen types.

    Processing flow:
    stage -> choose selector or decision instruction -> prepend type definitions if requested
    """
    if branch == "link":
        return LINK
    if branch == "context":
        return prompt
    ontology = read(ROOT / "with-context" / "sarcasm-ontology.json")
    lines = [ontology["binary_definition"]["text"]]
    for entry in ontology["category_records"]:
        lines.append(entry["source_name"] + ": " + entry["source_definition_paraphrase"])
    return "Sarcasm ontology:\n" + "\n".join(lines) + "\n" + prompt


def prepare(engine, system, batch):
    """Cache only the common instruction across clips.

    Processing flow:
    clean cache -> system turn -> copy the same prefix to each independent sequence
    """
    engine.reset()
    engine.text(turn("system", system))
    mx = engine.mx
    for layer in engine.cache:
        k, v = layer.state
        layer.state = (mx.repeat(k, batch, axis=0), mx.repeat(v, batch, axis=0))
        mx.eval(*layer.state)
    return int(engine.cache[0].offset)


def score(engine, prefix, rows, token_ids):
    """Read each row at its last real token before causal right padding.

    Processing flow:
    padded user turns -> separate causal attention per row -> logits -> discard all user tokens
    """
    mx = engine.mx
    lm = engine.lm
    lengths = []
    for row in rows:
        lengths.append(len(row))
    width = max(lengths)
    inputs = []
    for row in rows:
        inputs.append(row + [0] * (width - len(row)))
    # Each row has an independent causal mask. Padding follows the score position.
    # Text has the same position in all three rotary dimensions.
    positions = mx.broadcast_to(
        mx.arange(prefix, prefix + width)[None, None, :], (3, len(rows), width)
    )
    states = lm.model(mx.array(inputs), cache=engine.cache, position_ids=positions)
    last = states[mx.arange(len(rows)), mx.array(lengths) - 1, :]
    if lm.args.tie_word_embeddings:
        logits = lm.model.embed_tokens.as_linear(last)
    else:
        logits = lm.lm_head(last)
    result = logits[:, mx.array(token_ids)].astype(mx.float32).tolist()
    for layer in engine.cache:
        layer.trim(width)
        if layer.offset != prefix:
            raise ValueError("Failed to isolate the next batch")
    return result


def rank(engine, system, requests, batch=4):
    """Return scores for permitted choices only and preserve abstentions.

    Processing flow:
    encode once -> group similar lengths -> mask absent choices -> yield per item scores
    """
    if not requests:
        return
    start = monotonic()
    keys = set()
    jobs = []
    for key, (user, allowed) in requests.items():
        keys.update(allowed)
        suffix = ANSWER
        if system == LINK:
            suffix += "E"
        tokens = engine.tok.encode(turn("user", user) + suffix, add_special_tokens=False)
        jobs.append((len(tokens), key, tokens, allowed))
    alphabet = sorted(keys)
    ids = []
    for symbol in alphabet:
        seq = engine.tok.encode(symbol, add_special_tokens=False)
        if len(seq) != 1:
            raise ValueError("Each answer must be a single token")
        ids.append(seq[0])
    jobs.sort()
    size = min(batch, len(jobs))
    offset = prepare(engine, system, size)
    for i in range(0, len(jobs), size):
        group = jobs[i : i + size]
        rows = []
        for _, _, tokens, _ in group:
            rows.append(tokens)
        while len(rows) < size:
            rows.append(rows[-1])
        values = score(engine, offset, rows, ids)
        for j, (_, key, _, allowed) in enumerate(group):
            scores = {}
            for symbol, value in zip(alphabet, values[j], strict=True):
                if not math.isfinite(value):
                    raise ValueError("Missing model score")
                if symbol in allowed:
                    scores[symbol] = value
            yield key, scores
        if i == 0 or (i + size) % 40 == 0 or i + size >= len(jobs):
            print(
                f"{min(i + size, len(jobs))}/{len(jobs)} in {monotonic() - start:.1f} s", flush=True
            )
