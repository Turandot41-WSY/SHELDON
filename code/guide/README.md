# Follow one SHELDON decision

[Install and run](../../README.md#try-a-prompt) · [Six prompts](../six-steps.txt) · [Recorded example](../example/clips/1_S11E16_170_u/review.md) · [Test output](checks.txt)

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

[chain.py](../chain.py) sends text retrieved from the graph to the [model adapter](../backend.py). In the [recorded conversation](../example/clips/1_S11E16_170_u/steps.jsonl), step 2 returns `3` from the offered digits. The runner clears the first two turns before step 3. Clearing history and saving the graph are Python operations. Neither sends a prompt.

It sends the target, E3, C3 and APRACE definitions to later analysis steps. Only replies made after selection can enter their history. Step 5 adds the [Sarcasm Ontology](../../with-context/sarcasm-ontology.json) definition and subtypes. It returns `Y`. Step 6 cannot change that verdict.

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
| Recorded run | The audit reproduced the decision for 1 of 1 clips. |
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

Editable ProcessOn files · [Structure](figures/structure.pos) · [Experiment](figures/experiment.pos) · [RDF statement](figures/statement.pos) · [Model inputs](figures/selection.pos)

The diagrams use editable text, rectangles and straight arrows. To redraw these figures with Python, install `matplotlib==3.11.2` and run `python code/guide/draw.py`. The renderer supports the shapes in these four files. The previews use Times New Roman.
