# Follow a verdict back to its evidence

[Results by clip](../../Qwen3-Omni-30B-A3B-Instruct/graph/results.csv) · [Coverage and accuracy](../../Qwen3-Omni-30B-A3B-Instruct/#graph-decisions) · [Decision prompt](decision.txt)

## Rebuild the saved decisions

Use Python 3.12 in the [repository root](../../../start/#get-the-current-code).

```sh
python -m pip install -r with-context/code/requirements.txt
python run.py with-context --graph --replay --all
```

The runner rebuilds each graph from the original observations, checks the inputs against the saved scores and follows the selected link to both sources. Inspect one case with `--clip 1_S10E04_105_u` in place of `--all`.

### Two decisions to inspect

| Target | Selected link | What changed |
|---|---|---|
| [1_7357_u](../../Qwen3-Omni-30B-A3B-Instruct/graph/1_7357_u.ttl) | E3 connects “I'm starting to get a sense of it” to “Oh, you have no idea how annoying this is.” | The cue changed the plain verdict to sarcastic, matching the reference. |
| [1_S10E04_105_u](../../../target-only/Qwen3-Omni-30B-A3B-Instruct/records/1/1_S10E04_105_u.json) | E2 selects a line that ends mid sentence. The next turn contains the rest. | The cue changed a correct literal verdict to a false alarm. |

## Test your own decision rule

On an [Apple Silicon Mac](../../../code/guide/RESULTS.md#prepare-the-model-and-videos), save [decision.txt](decision.txt) as `my-graph.txt` beside `run.py`. Edit the instructions and keep the Yes or No answer format. The supplied observations replace the video download for this experiment.

```sh
python run.py with-context --graph --prompt my-graph.txt --limit 5
```

Use `--limit 20 --seed 42` for a repeatable sample or `--all` for 916 targets. A changed prompt gets a separate folder. Rerunning the same selection resumes saved work.

## Read the evidence

1. Read the target words and available voice, face and body observations from the original clip’s [P1 record](../../../target-only/Qwen3-Omni-30B-A3B-Instruct/records/). Join the [preceding dialogue](../../SHELDON-context.jsonl) by clip ID. Exclude broken dialogue cells and nonverbal descriptions matching the exclusion list, including audience laughter and explicit sarcasm labels.
2. Python [builds and checks](paths.py) three to six RDF statements. E1–E3 represent possible replies to earlier turns. E4–E6 connect words to delivery, expression or movement. The APRACE category and relation occupy separate fields.
3. [Qwen3 selects](rank.py) a link or abstains with E0. Each new decision sees only the target and that link’s cue. The ontology branch adds the definition and 14 type descriptions. The control receives only the target words.
4. [The exporter](evidence.py) checks that each verdict leads to the correct link, target and cue in the same clip. It then joins the reference labels for scoring.

The selector chooses the ID before classification. The binary classifier answers Yes or No. The trace records the input it received. Changing the verdict after removing the cue is a separate measurement.

| File | What to check |
|---|---|
| `results.csv` | Read `target`, `relation`, `cue` and the two source locations. Compare `context` with `target_control`. |
| `requests.jsonl` and `instructions.json` | Inspect each input and the model scores for the available choices. The margin is the difference between the two highest allowed token scores. Equal scores use the first option in sorted order. |
| `graph.ttl` | Follow `s:uses` from the decision to the chosen statement, then `s:supportedBy` to each observation and `s:origin` to its source. |
| `summary.json` | Count missing graphs and abstentions in the full selection. |

## Supply target transcripts

Download [the original CSV from MUStReason](https://github.com/anisha0325/MUStReason/blob/b105992193554164e798dfb0e65711594f237829/inputs/mustard-sarcasm-labelled.csv) into `data/`. This separate condition takes all target words from `SENTENCE`, matched by `KEY`. Only these two columns enter the input builder.

```sh
python run.py with-context --graph --replay --all --transcripts data/mustard-sarcasm-labelled.csv
```

For your own CSV, omit `--replay`. Supply a unique row for every selected target. To measure transcription errors after a run using P1 words, pass its output table to [transcripts.py](transcripts.py).

```sh
python with-context/code/decisions/transcripts.py path/to/results.csv data/mustard-sarcasm-labelled.csv
```
