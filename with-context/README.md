# Experiment 2 · Three preceding turns

[Qwen3 Omni settings](./Qwen3-Omni-30B-A3B-Instruct/) · [Six prompts](protocol.json) · [Predictions](./Qwen3-Omni-30B-A3B-Instruct/results.csv) · [Example 1_7449_u](./Qwen3-Omni-30B-A3B-Instruct/records/1/1_7449_u.json)

[Test your own prompt chain on 916 clips](../start/#choose-the-inputs) with `dataset = "context"`.

**For the earlier single link study**, [run the graph experiment](code/decisions/). Qwen3 selects a link before classification. The [results](Qwen3-Omni-30B-A3B-Instruct/graph/results.csv) show both endpoints, the source fields and the verdict without that link.

## Original six steps

Of 1,359 targets, 916 have at least three preceding nonempty dialogue rows. Pair each target clip and soundtrack with the [last three rows](SHELDON-context.jsonl), oldest first, keeping the supplied speaker labels. The model receives the prior dialogue as text. It never sees the reference transcript or label.

[Try your own video prompt](../code/guide/RESULTS.md#change-one-of-the-six-steps) with `python run.py with-context --prompt code/short.txt --limit 5`. The six steps below apply to the released protocol and its [editable template](../code/guide/RESULTS.md#change-one-of-the-six-steps).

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

## Graph and audio experiments

[Findings, example graph and sources](code/) · [Results by clip](Qwen3-Omni-30B-A3B-Instruct/audience-comparison.csv)

### Inspect the saved graphs

Run from the repository root with Python 3.12. This audit reads the 916 archived targets offline. To inspect your own six step run, append `--results "/path/to/results.csv"`.

```sh
python -m pip install -r with-context/code/requirements.txt
python with-context/code/study.py audit
```

Open `audit.csv` in the printed folder for failed checks and `trace.csv` for evidence citations. [RDFLib](https://rdflib.readthedocs.io/en/stable/intro_to_creating_rdf/) writes `graph.ttl`. [The shapes](code/shapes.ttl) check typed links with [pySHACL](https://github.com/RDFLib/pySHACL). [The SPARQL query](code/trace.rq) distinguishes direct citations from explicitly cited links.

### Test a sound in the original clip

After [model setup](../code/guide/RESULTS.md#prepare-the-model-and-videos), run both commands. They use the same video, preceding dialogue and [decision prompt](code/audio-prompt.txt). Compare the two printed CSVs and raw replies.

```sh
python run.py with-context --clip 1_S10E04_105_u --prompt with-context/code/audio-prompt.txt
python run.py with-context --clip 1_S10E04_105_u --prompt with-context/code/audio-prompt.txt --audio-mask with-context/code/mask.json
```

The [reviewed window](code/mask.json) covers the first 0.65 seconds of audio. The code silences that interval with a 10 ms taper inside the boundary. It preserves the frames, audio length and original file. Laughter that overlaps speech can remain.

For both original P5 branches, replace `--prompt with-context/code/audio-prompt.txt` in both commands with `--videos data/utterance_videos`.

For another clip, listen first. Copy the JSON and enter the clip key and intervals in seconds from the first decoded audio sample. Use `[]` for a reviewed clip with no safe interval. A mask suppresses **all** sounds within its window.

### Test what changes a decision

After installing both sets of requirements, run the [reviewed case](code/case.json) on Apple Silicon. To test another clip, supply its own reviewed IDs with `--case PATH`.

```sh
python with-context/code/study.py probe
```

Each decision starts with the same target words and prior turns in a fresh conversation. The model sees only the selected evidence, with no video or previous verdict. Compare the full input with removing the audience cue, deleting the jacket colour and withholding the proposed relations.

The program asks which earlier turn the target answers or evaluates. It supplies stable IDs, attaches APRACE categories and checks evidence before querying the graph. The original P2–P6 never enter these decisions. Inspect `decision.json` for the exact inputs, reply and quote or citation errors.

To repeat the [comparison across clips](code/#compare-the-same-clips), run `python with-context/code/study.py paired`. The output folder contains `selection.json`, `comparison.csv` and the input and reply for each decision.
