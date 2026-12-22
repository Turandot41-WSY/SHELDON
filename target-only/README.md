# Experiment 1 · Target clip only

[Qwen3 Omni settings](./Qwen3-Omni-30B-A3B-Instruct/) · [Editable prompts](original-six-steps.txt) · [Protocol](protocol.json) · [Predictions](./Qwen3-Omni-30B-A3B-Instruct/results.csv) · [Example 1_7449_u](./Qwen3-Omni-30B-A3B-Instruct/records/1/1_7449_u.json)

[Test your own prompt chain on the full set](../start/#choose-the-inputs) with `dataset = "full"`.

For each of 1,359 utterances, start a fresh conversation with the target video and its soundtrack. The reference label is used only for scoring.

[Try your own video prompt](../code/guide/RESULTS.md#change-one-of-the-six-steps) with `python run.py target-only --prompt target-only/original-six-steps.txt --limit 1`. Compare P1–P6 with the [first archived reply](Qwen3-Omni-30B-A3B-Instruct/records/1/1_10004_u.json). All six replies matched in our rerun. P5 predicted `sarcastic` for a `non_sarcastic` target.

![SHELDON midterm presentation, slide 35. The six stages end with conditional type assignment.](workflow.png)

| Step | Model task |
|---|---|
| P1 · Observe | Record spoken words, voice, facial expressions and gestures. |
| P2 · Build the graph | Add [APRACE](../APRACE.json) and link participants and actions to observations. |
| P3 · Infer | Explain the social interaction using the graph. |
| P4 · Interpret | Identify direct or indirect communication and its supporting cues. |
| P5 · Decide | Label the target utterance `sarcastic` or `non_sarcastic`. |
| P6 · Classify | For a sarcastic verdict, assign supported [sarcasm types](sarcasm-ontology.json). Keep P5 fixed. |

P5 yielded 1,290 labels on the first attempt. For the other 69, replay P1–P4 and restrict generation to the two labels. The final score is **768/1,359 (56.51%)**. Matching the [context sample](../with-context/) by clip ID gives **552/916 (60.26%)**.

[APRACE · Hoppler et al.](https://doi.org/10.3389/fpsyg.2021.743074) · [Sarcasm taxonomy](https://doi.org/10.1016/j.array.2026.101483)
