"""Qwen3 Omni on Apple Silicon. Both experiments use the same media and MLX decoder."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = "Qwen3-Omni-30B-A3B-Instruct"
REV = "93b3cbddd65ed4babff8f22fba491cdba7a21778"
MODEL = "mlx-community/Qwen3-Omni-30B-A3B-Instruct-4bit"


def compact(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def decode(path):
    import av
    import numpy as np

    with av.open(str(path)) as f:
        stream = f.streams.video[0]
        duration = (
            float(stream.duration * stream.time_base)
            if stream.duration
            else f.duration / 1e6
        )
        grid = [(i + 0.5) * duration / 8 for i in range(8)]
        frames, times = [], []
        for frame in f.decode(video=0):
            t = frame.time
            if grid and t >= grid[0]:
                image = frame.to_image()
                image.thumbnail((384, 288))
                frames.append(image)
                times.append(round(t, 3))
                while grid and grid[0] <= t:
                    grid.pop(0)
                if not grid:
                    break
    with av.open(str(path)) as f:
        resample = av.AudioResampler(format="fltp", layout="mono", rate=16000)
        samples = []
        first = None
        for chunk in f.decode(audio=0):
            if first is None:
                first = chunk.time
            samples.extend(a.to_ndarray().reshape(-1) for a in resample.resample(chunk))
        samples.extend(a.to_ndarray().reshape(-1) for a in resample.resample(None))
    audio = np.concatenate(samples)
    if (
        not frames
        or not audio.size
        or not np.isfinite(audio).all()
        or not np.any(audio)
    ):
        raise ValueError("Missing frames or invalid/silent audio")
    return (
        frames,
        audio,
        {"frame_times_s": times, "audio_start_s": first, "samples_16khz": len(audio)},
    )


def mask_audio(audio, intervals):
    """Mute reviewed intervals on the decoded 16 kHz timeline, preserving duration.

    Processing flow:
    seconds from first sample -> half-open sample ranges -> fade inside each range
    """
    import numpy as np

    edited = audio.copy()
    for start, end in intervals:
        left, right = round(start * 16000), round(end * 16000)
        if not 0 <= left < right <= len(audio):
            raise ValueError(f"Invalid audio interval {start} to {end} s for {len(audio)/16000} s")
        edited[left:right] = 0
        # A 10 ms taper reduces clicks. Never change samples outside the window.
        width = min(160, (right - left) // 3)
        if width >= 2:
            fade = (1 + np.cos(np.linspace(0, np.pi, width))) / 2
            if left:
                edited[left:left+width] = audio[left:left+width] * fade
            if right < len(audio):
                edited[right-width:right] = audio[right-width:right] * fade[::-1]
    if not np.any(edited):
        raise ValueError("Mask removes the entire audio signal")
    return edited


def turn(role, text):
    return "<|im_start|>" + role + "\n" + text + "<|im_end|>\n"


ANSWER = "<|im_start|>assistant\n"


class Engine:
    def __init__(self, model, protocol):
        import mlx.core as mx
        from mlx_vlm import load

        self.protocol = protocol
        self.mx = mx
        mx.set_cache_limit(2 * 1024**3)
        self.model, self.proc = load(str(model))
        self.lm = self.model.language_model
        self.tok = self.proc.tokenizer
        self.prefix = None

    def reset(self):
        self.cache = self.lm.make_cache()
        self.lm._rope_deltas = None
        self.lm._position_ids = None
        self.delta = 0

    def feed(self, ids, features=None):
        mx = self.mx
        base = int(self.cache[0].offset)
        if features is not None:
            self.delta = int(features.rope_deltas.item())
        for start in range(0, ids.shape[1], 256):
            stop = min(start + 256, ids.shape[1])
            kw = {}
            if features is not None:
                kw["inputs_embeds"] = features.inputs_embeds[:, start:stop]
                pos = features.position_ids[..., start:stop] + base
                if features.deepstack_visual_embeds is not None:
                    kw["deepstack_visual_embeds"] = features.deepstack_visual_embeds[
                        :, start:stop
                    ]
            else:
                pos = mx.broadcast_to(
                    mx.arange(base + start + self.delta, base + stop + self.delta)[
                        None, None, :
                    ],
                    (3, 1, stop - start),
                )
            out = self.lm(ids[:, start:stop], cache=self.cache, position_ids=pos, **kw)
            mx.eval([c.state for c in self.cache])
        return out.logits[:, -1, :]

    def text(self, s):
        return self.feed(self.mx.array([self.tok.encode(s, add_special_tokens=False)]))

    def generate(self, logits, limit, **options):
        mx = self.mx
        output = []
        for i in range(limit):
            token = int(mx.argmax(logits).item())
            if token in (
                self.tok.eos_token_id,
                self.tok.convert_tokens_to_ids("<|im_end|>"),
            ):
                break
            output.append(token)
            offset = int(self.cache[0].offset) + self.delta
            out = self.lm(
                mx.array([[token]]),
                cache=self.cache,
                position_ids=mx.full((3, 1, 1), offset),
            )
            logits = out.logits[:, -1, :]
        return self.tok.decode(output, skip_special_tokens=True, **options)

    def embed(self, path, prompt):
        frames, audio, meta = decode(path)
        if "audio_mask_s" in self.protocol:
            audio = mask_audio(audio, self.protocol["audio_mask_s"][path.stem])
        slots = "".join(
            f"{t:.3f}s <|vision_start|><|image_pad|><|vision_end|>\n"
            for t in meta["frame_times_s"]
        )
        slots += "Audio: <|audio_start|><|audio_pad|><|audio_end|>\n"
        inputs = dict(
            self.proc(
                text=turn("user", slots + prompt) + ANSWER,
                images=frames,
                audio=[audio],
                sampling_rate=16000,
                return_attention_mask=True,
            )
        )
        self.ids = inputs.pop("input_ids")
        self.features = self.model.get_input_embeddings(self.ids, **inputs)
        self.mx.eval(self.features.inputs_embeds)
