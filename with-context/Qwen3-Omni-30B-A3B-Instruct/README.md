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

After [setup](../../code/guide/RESULTS.md#reproduce-the-results), run one target from the repository root. Replace `--limit 1` with `--all` for the full experiment.

```sh
python run.py with-context --videos data/utterance_videos --limit 1
```

Save the P4 cache position and restore it before each P5. Only the second branch receives the ontology at P5. Each positive verdict triggers its own P6.

| Branch | Correct | Accuracy | Sarcasm recall | False alarms | Invalid P5 |
|---|---:|---:|---:|---:|---:|
| Context | 583/916 | 63.65% | 237/422 | 145 | 3 |
| Context + ontology | 555/916 | 60.59% | 253/422 | 162 | 47 |

The parser accepts an explicit binary label in one JSON object. Macro F1 was 63.33% on 913 valid Context labels and 63.75% on 869 valid Context + ontology labels.

## Graph decisions

[Run or replay](../code/decisions/) · [Results and sources](graph/results.csv) · [Example RDF](graph/1_7357_u.ttl) · [Scores](graph/scores.jsonl)

Qwen3 uses the same pinned weights. The selector scores one token after `E` and may abstain with `E0`. Each classifier scores Yes and No from a fresh conversation. The control removes the selected cue. The ontology branch includes the project definition and 14 type descriptions.

| Target words | Graphs | Both decisions traced | No score ties | Plain correct | Ontology correct | Control correct |
|---|---:|---:|---:|---:|---:|---:|
| Target P1 | 915 | 905 | 866 | 540 | 501 | 545 |
| [Supplied transcript](graph/transcript-results.csv) | 916 | 904 | 871 | 535 | 507 | 535 |

All counts use 916 clips. A trace requires both endpoints of the selected statement to match their original source fields. The fourth column excludes ties in selection or either verdict. The original six steps scored 583 and 555 correct. The new decisions use different inputs and prompts.

With P1 words, `2_162_u` had an unreadable target record. Qwen3 abstained on ten other clips. Among the 905 remaining clips, adding the chosen cue changed 145 plain verdicts, fixing 70 errors and introducing 75.

A separate [transcript comparison](../code/decisions/#supply-target-transcripts) found 452 exact matches after normalization. Of the 905 traced clips, 721 had at most one word edit per five reference words. Traceability alone cannot establish that the speech or its interpretation is correct.

With supplied transcripts, 126 of 915 comparable clips changed their selected link or abstention. The [supplied transcript scores](graph/transcript-scores.jsonl) reuse 251 identical selection inputs and their 248 identical sets of classifier inputs. The remaining requests ran with the same weights.

## Audience laughter

The [optional study](../code/) uses the same weights and greedy decoding. Each text replay allows 80 tokens for relation choices and 240 for the verdict. Compare [audio edits](audio-comparison.csv) with [text replays](audience-comparison.csv). The [example graph](1_S10E04_105_u.ttl) shows the citations for one decision.
