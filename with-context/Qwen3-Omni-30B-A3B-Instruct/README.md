# Qwen3-Omni-30B-A3B-Instruct · Three preceding turns

[Procedure](../) · [Inference](experiment.py) · [Predictions](results.csv) · [Replies](records/)

| Setting | Value |
|---|---|
| Weights | [MLX Community, 4 bit](https://huggingface.co/mlx-community/Qwen3-Omni-30B-A3B-Instruct-4bit/tree/93b3cbddd65ed4babff8f22fba491cdba7a21778) · affine groups of 64 |
| Runtime | Apple M4 Pro, 48 GiB · Python 3.12.16 · MLX 0.32.5 · mlx-vlm 0.8.3 |
| Custom text prompts | 512 tokens per turn, greedy decoding. Score the final JSON `label` as `sarcastic` or `non_sarcastic`. |
| Target | Up to 8 frames at interval midpoints, at most 384 × 288 pixels · full audio at 16 kHz, mono |
| Decoding | Greedy, temperature 0 · prefill in blocks of 256 tokens |
| Context window | 65,536 tokens · three preceding turns in P1 |
| Token limits, P1 to P6 | 700 / 950 / 350 / 750 / 320 / 400 |

After [setup](../../#reproduce-the-results), run one target from the repository root. Replace `--limit 1` with `--all` for the full experiment.

```sh
python run.py with-context --videos data/utterance_videos --limit 1
```

Save the P4 cache position and restore it before each P5. Only the second branch receives the ontology at P5. Each positive verdict triggers its own P6.

| Branch | Correct | Accuracy | Sarcasm recall | False alarms | Invalid P5 |
|---|---:|---:|---:|---:|---:|
| Context | 583/916 | 63.65% | 237/422 | 145 | 3 |
| Context + ontology | 555/916 | 60.59% | 253/422 | 162 | 47 |

The parser accepts an explicit binary label in one JSON object. Macro F1 was 63.33% on 913 valid Context labels and 63.75% on 869 valid Context + ontology labels.

## Audience laughter

The [optional study](../code/) uses the same weights and greedy decoding. Each text replay allows 80 tokens for relation choices and 240 for the verdict. Compare [audio edits](audio-comparison.csv) with [text replays](audience-comparison.csv). The [example graph](1_S10E04_105_u.ttl) shows the citations for one decision.
