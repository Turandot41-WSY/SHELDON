"""Local chat adapters. Only a link choice and a binary verdict restrict generation."""

from omni import ANSWER, MODEL, REV, Engine, turn


def pick(tokenizer, allowed):
    """Build the allowed next tokens for a constrained reply.

    Processing flow:
    offered symbols -> distinct reversible tokens -> reject incompatible templates
    """
    codes = []
    for symbol in allowed:
        ids = tokenizer.encode(symbol, add_special_tokens=False)
        if len(ids) != 1 or tokenizer.decode(ids) != symbol or ids[0] in codes:
            raise ValueError(f"Chat tokenizer must encode {symbol} as a distinct token")
        codes.append(ids[0])
    return codes


def mlx_backend(weights):
    """Load Qwen3 Omni on Apple Silicon and isolate every serialized request."""
    from huggingface_hub import snapshot_download

    engine = Engine(weights or snapshot_download(MODEL, revision=REV), {})

    def answer(system, user, allowed, limit):
        """Generate a comment or a single offered answer from a fresh cache.

        Processing flow:
        chat turns -> reset -> allowed token or free generation
        """
        engine.reset()
        text = turn("system", system) + turn("user", user) + ANSWER
        logits = engine.text(text)
        if allowed:
            ids = pick(engine.tok, allowed)
            chosen = int(engine.mx.argmax(logits[0, engine.mx.array(ids)]).item())
            return allowed[chosen]
        return engine.generate(logits, limit)

    return answer


def hf_backend(name, revision, settings):
    """Load a compatible local or Hugging Face causal chat model on CPU."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        name, revision=revision, trust_remote_code=False
    )
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, trust_remote_code=False
    ).eval()
    settings["resolved_revision"] = getattr(model.config, "_commit_hash", None)

    def answer(system, user, allowed, limit):
        """Render the supplied messages without silent truncation.

        Processing flow:
        template -> context length check -> constrained token or greedy text
        """
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        if system not in text or user not in text:
            raise ValueError(
                "The chat template must preserve the system and user messages"
            )
        inputs = tok(text, add_special_tokens=False, return_tensors="pt")
        length = inputs["input_ids"].shape[1]
        budget = limit
        if allowed:
            budget = 1
        if length + budget > getattr(
            model.config, "max_position_embeddings", float("inf")
        ):
            raise ValueError(
                "Request exceeds the model context. Shorten the chain or use a larger window."
            )
        with torch.inference_mode():
            if allowed:
                ids = pick(tok, allowed)
                last = model(**inputs, use_cache=False).logits[0, -1]
                return allowed[int(last[ids].argmax().item())]
            output = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=limit,
                pad_token_id=tok.eos_token_id,
            )
            return tok.decode(output[0, length:], skip_special_tokens=True)

    return answer
