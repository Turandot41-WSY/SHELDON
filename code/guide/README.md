# Follow one SHELDON decision

[Install and run](../../README.md#try-a-prompt) · [Six prompts](../six-steps.txt) · [Recorded example](../example/clips/1_S11E16_170_u/review.md) · [Test output](checks.txt)

## From video to verdict

![Four stages of the recorded context example](figures/pipeline.png)

The **original video experiment** produced the observations. **`python run.py chain` starts at stage 2** and reuses them. Stage 3 contains the prompt chain. Its first prompt summarizes the saved text. Only the earlier video experiment used P1 to observe the clip itself.

| Stage | Code and inputs | What it produces |
|---|---|---|
| 1 · Observe once | [Qwen3 Omni](../../target-only/Qwen3-Omni-30B-A3B-Instruct/experiment.py) processes the video in the original experiment. | A saved [P1 record](../../target-only/Qwen3-Omni-30B-A3B-Instruct/records/1/1_S11E16_170_u.json) with speech, voice, face and body descriptions. |
| 2 · Build | [scene.py](../scene.py) applies project rules to those observations and optional dialogue. | A graph with candidate links, sources and ontology definitions. Python uses [RDFLib](https://rdflib.readthedocs.io/en/stable/) to create, query and save RDF. |
| 3 · Ask | [chain.py](../chain.py) combines the task in your prompt file with text retrieved from the graph. [backend.py](../backend.py) passes the messages to your model. | A link choice, analysis and a verdict in separate replies. |
| 4 · Record | [journal.py](../journal.py) logs each exchange and reconstructs the decision. | [Messages](../example/clips/1_S11E16_170_u/steps.jsonl), [RDF](../example/clips/1_S11E16_170_u/graph.ttl), [review](../example/clips/1_S11E16_170_u/review.md) and [results](../example/results.csv). |

The [original video runner](../../README.md#prepare-the-model-and-videos) reads MP4s for listed dataset IDs. The shared chain reads the released records. Dropping a new MP4 into the video folder does not register it for the chain.

## Run your own prompt

![Edit a prompt, preview the input, run a clip, inspect and replay the result](figures/experiment.png)

From the repository root, create a working copy once with `python run.py chain --template my-chain.txt`. Open `my-chain.txt` next to `run.py`. For a first comparison, replace the **second** `[step]` block with this text.

```text
[step]
Give one sincere reading and one sarcastic reading. Which detail separates them?
```

Keep `[select]` and `[decide]`. You can repeat or remove `[step]` blocks. The optional `[if sarcastic]` reply describes the subtype after a Y decision. Preview shows the plan and the first request. The model's choice determines later requests.

```sh
python run.py chain --dataset context --prompt my-chain.txt --clip 1_S11E16_170_u --preview
python run.py chain --dataset context --prompt my-chain.txt --clip 1_S11E16_170_u --model HuggingFaceTB/SmolLM2-135M-Instruct --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac
```

Run once without `--prompt my-chain.txt` for the template baseline. Keep the same clip and model when comparing prompts. For another chat model, change `--model` and update or remove `--revision`. Replace `--clip 1_S11E16_170_u` with `--limit 10 --seed 42` or `--all` to expand the run. Use `--dataset full` to omit earlier dialogue. Both datasets reuse saved observations.

## Build the graph

![E3 connects the target to an earlier turn. Each endpoint has a source and the link has an APRACE category.](figures/statement.png)

In clip `1_S11E16_170_u` the target says “You’re right. That’s so much better.” Sheldon has just described a game as a source of information. The target might be responding to him. The speaker of the target remains unknown.

1. [paths.py](../../with-context/code/decisions/paths.py) reads [P1.speech](../../target-only/Qwen3-Omni-30B-A3B-Instruct/records/1/1_S11E16_170_u.json) and any [earlier dialogue](../../with-context/SHELDON-context.jsonl). Voice, face and body descriptions must pass a text filter. The filter can drop references to a laugh track. It does not edit audio.
2. [scene.py](../scene.py) and [graph_store.py](../../with-context/code/graph_store.py) use RDFLib to build a graph per clip. RDF represents a relationship as a subject, predicate and object. E3 identifies the candidate statement `T possibleReplyTo C3`. Its source observations are T and C3. Its [APRACE](../../APRACE.json) category is `Activities.Act.Communication`. E1–E3 refer to earlier lines. E4–E6 refer to voice, face and body when available.
3. [SHACL rules](../../with-context/code/shapes.ttl) check the graph structure. SPARQL retrieves the links. Python checks the clip, endpoints, category and sources and checks definitions against the ontology files. A missing path leaves the clip incomplete.

## What reaches the model

![The model chooses E3. The next request contains T, C3 and the relevant definitions.](figures/selection.png)

The chat model receives a system message and a user message. The latter includes evidence rendered as text, the task and any allowed history. The MP4 and the Turtle file stay outside the chat. [See the exact messages](../example/clips/1_S11E16_170_u/steps.jsonl) or open **Exact messages** in the [readable review](../example/clips/1_S11E16_170_u/review.md).

| [Template](../six-steps.txt) | What Python sends in this example | What the model returns |
|---|---|---|
| P1 · `[observe]` | Target T and all six candidate rows as text | A summary of the saved observations |
| P2 · `[select]` | The same rows, APRACE, the previous exchange and allowed digits | `3`, which selects E3 |
| P3 · `[step]` | Fresh conversation with T, E3, C3 and APRACE | Identifies Sheldon as the likely partner |
| P4 · `[step]` | Same evidence and the P3 exchange | Sincere and sarcastic readings |
| P5 · `[decide]` | Same evidence, P3 and P4, APRACE and the [Sarcasm Ontology](../../with-context/sarcasm-ontology.json) | `Y` for sarcastic |
| P6 · `[if sarcastic]` | The selected evidence, both vocabularies and the exchanges since selection | A critique and an explanation. The verdict stays fixed. |

Python clears the P1 and P2 history after selection. These are the first two lines of the P5 user message. The rest contains definitions, earlier analysis, the task and the allowed answers.

```text
Target T (speaker identity unknown): You're right. That's so much better.
E3 | T possibleReplyTo C3 | Activities.Act.Communication | Earlier speaker SHELDON: Think of it as a source of information about one of the lesser known campaigns of World War II.
```

**Python records the path.** The model chooses one existing link. Python saves the selected ID, the evidence it supplied and the step that produced the verdict. The model never has to write a path or a graph file.

In [graph.ttl](../example/clips/1_S11E16_170_u/graph.ttl), follow `s:generatedBy` to step 5 and `s:selection` to step 2. Compare `s:chose`, `s:reads` and `s:uses`. All three point to E3 for the selection, later requests and decision respectively. `s:cites` leads to T and C3. C3 came from T05, source row 3146. `s:consults` records the definitions supplied to each step.

## Verify a run

Open the folder printed under `runs/chain/`. [results.csv](../example/results.csv) lists every selected clip, including failures. Follow `record` to `review.md` or `error.json`. Compare the raw messages in `steps.jsonl` with `graph.ttl`. The run root also contains `prompts.txt` and `settings.json`.

```sh
python run.py chain --audit code/example
python code/guide/check.py --scan
```

Replace `code/example` with your run folder. [journal.py](../journal.py) rebuilds each completed graph from the sources, replays the saved replies and compares requests, RDF triples, CSV fields and the review. The audit prints its result in the terminal. Add `> audit.txt` to save it. The [full check output](checks.txt) comes from [check.py](check.py). Omit `--scan` for the short test.

| Check | Observed result |
|---|---|
| Input graphs before inference | 1,357 of 1,359 full targets and 915 of 916 context targets had a complete path. The log names each failure. |
| Recorded run | The example starts with 217 RDF triples. The six exchanges and decision add 117, giving 334 in the saved graph. The audit reproduced the verdict. |
| Single edits to temporary copies | The audit rejected an invalid selection, a changed request, a missing RDF link, a changed verdict and an edited review. |

### Change the selected evidence

We kept the first reply and the selector input fixed. We set the selector digit ourselves and ran steps 3 through 6 again with [the same Qwen3 Omni model](../example/settings.json). The original model chose E3. The links below open the full exchanges for each controlled run.

| Link supplied | Partner in the new analysis | Verdict |
|---|---|---|
| [E1 · Bernadette’s line](routes/E1.json) | Bernadette | Sarcastic |
| [E3 · Sheldon’s line](routes/E3.json) | Sheldon | Sarcastic |
| [E4 · “Satisfied, relieved.”](routes/E4.json) | Unnamed | Sarcastic |

All 12 later requests contained only their assigned evidence link. The analysis changed with the cue. The verdict stayed the same in this clip. The audit verifies the supplied input and recorded path. It cannot establish why the model chose Y or whether the interpretation is correct.

After [MLX setup](../../README.md#prepare-the-model-and-videos), run `python code/guide/probe.py --out runs/probe-1` on Apple Silicon to generate fresh exchanges. Choose a new output directory each time.

## Files and diagrams

![From the entry command and recorded observations through the graph and model to the run folder](figures/structure.png)

Editable ProcessOn files · [Pipeline](figures/pipeline.pos) · [Structure](figures/structure.pos) · [Experiment](figures/experiment.pos) · [RDF statement](figures/statement.pos) · [Model inputs](figures/selection.pos)

The diagrams use editable text, rectangles and straight arrows. To redraw these figures with Python, install `matplotlib==3.11.2` and run `python code/guide/draw.py`. The renderer supports the shapes in these five files. The previews use Times New Roman.
