# One example · “You’re right. That’s so much better.”

[Read all six exchanges](clips/1_S11E16_170_u/review.md) · [Copy the prompts](prompts.txt) · [Run this clip](../) · [Results](results.csv)

Sheldon suggests treating a game as a source of information. The target speaker replies, “You’re right. That’s so much better.”

| Step | What happened |
|---|---|
| P1 | Qwen3 Omni summarized the recorded observations. |
| P2 | It chose `3`. E3 links the target T to Sheldon’s preceding turn C3. |
| P3 | Python supplied T and C3 with APRACE. The model identified Sheldon as the likely partner. |
| P4 | The model compared sincere agreement with mockery. |
| P5 | It received both ontologies and answered `Y` for sarcastic. |
| P6 | It classified the utterance as a critique. |

In [graph.ttl](clips/1_S11E16_170_u/graph.ttl), follow the decision through `s:uses` to E3. Its subject is T and its object is C3. Compare those lines with the [exact model inputs](clips/1_S11E16_170_u/steps.jsonl).

## Change just one question

We replaced the second `[step]` in [the edited prompt file](edited/prompts.txt).

```text
[step]
Give one sincere reading and one sarcastic reading. Which detail separates them?
```

Qwen3 Omni replied in part

> T feigns agreement, using "You're right" and "so much better" to mock Sheldon's suggestion as overly simplistic or unhelpful.

The [complete reply](edited/clips/1_S11E16_170_u/review.md) also mentions tone. The saved P4 input contains no voice cue. Both versions selected E3 and returned `Y`. The trace lets a reviewer spot the unsupported claim.
