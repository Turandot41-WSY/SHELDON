# Qwen3-Omni-30B-A3B-Instruct · Target only

[Procedure](../) · [Inference](experiment.py) · [Predictions](results.csv) · [Replies](records/)

| Setting | Value |
|---|---|
| Weights | [MLX Community, 4 bit](https://huggingface.co/mlx-community/Qwen3-Omni-30B-A3B-Instruct-4bit/tree/93b3cbddd65ed4babff8f22fba491cdba7a21778) · affine groups of 64 |
| Runtime | Apple M4 Pro, 48 GiB · Python 3.12.16 · MLX 0.32.5 · mlx-vlm 0.8.3 |
| Custom text prompts | 512 tokens per turn, greedy decoding. Score the final JSON `label` as `sarcastic` or `non_sarcastic`. |
| Target | Up to 8 frames at interval midpoints, at most 384 × 288 pixels · full audio at 16 kHz, mono |
| Decoding | Greedy, temperature 0 · prefill in blocks of 256 tokens |
| Token limits, P1 to P6 | 320 / 650 / 210 / 280 / 200 / 220 |

After [setup](../../code/guide/RESULTS.md#reproduce-the-results), run one target from the repository root. Replace `--limit 1` with `--all` for the full experiment.

```sh
python run.py target-only --videos data/utterance_videos --limit 1
```

P1 observes the clip. P2 adds APRACE and replays P1. P3–P5 continue that conversation. A positive P5 triggers P6. The [retry record](records/1/1_8042_u.json) keeps both attempts when the first label is missing.

| Targets | Correct | Accuracy | Macro F1 | Sarcasm recall | False alarms |
|---|---:|---:|---:|---:|---:|
| All 1,359 | 768 | 56.51% | 49.95% | 138/688 | 41 |
| Matched 916 | 552 | 60.26% | 52.51% | 91/422 | 33 |
