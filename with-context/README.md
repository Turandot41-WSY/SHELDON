# Experiment 2 · Three preceding turns

[Qwen3 Omni settings](./Qwen3-Omni-30B-A3B-Instruct/) · [Six prompts](protocol.json) · [Predictions](./Qwen3-Omni-30B-A3B-Instruct/results.csv) · [Example 1_7449_u](./Qwen3-Omni-30B-A3B-Instruct/records/1/1_7449_u.json)

Of 1,359 targets, 916 have at least three preceding nonempty dialogue rows. Pair each target clip and soundtrack with the [last three rows](SHELDON-context.jsonl), oldest first, keeping the supplied speaker labels. The model receives the prior dialogue as text. It never sees the reference transcript or label.

[Try your own prompt](../#try-a-prompt) with `python run.py with-context --prompt prompt.txt --limit 5`. The six steps below apply to the released protocol and its [editable template](../#change-one-of-the-six-steps).

![SHELDON midterm presentation, slide 39. Two independent verdicts start from the same P4 history.](workflow.png)

| Step | Model task |
|---|---|
| P1 · Observe | Identify the target speaker and tag the words, sound, actions and preceding turns C1–C3. |
| P2 · Build the graph | Link [APRACE](../APRACE.json) relations to observations and turns. |
| P3 · Infer | Identify the addressee, what prompted the reply and what the speaker evaluates. |
| P4 · Interpret | Apply the [directness guide](directness-guide.md), compare sincere and sarcastic readings, then save the conversation state. |
| P5 · Decide | Start both branches from P4. **Context** uses the saved history. **Context + ontology** also sees [14 types and their definitions](sarcasm-ontology.json). |
| P6 · Classify | For a sarcastic verdict in either branch, supply the ontology and assign types. Keep P5 fixed. |

Score one P5 verdict per branch and target. Context scored **583/916 (63.65%)** and Context + ontology scored **555/916 (60.59%)**. Missing labels count as unsuccessful decisions.
