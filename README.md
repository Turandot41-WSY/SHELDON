# SHELDON · Commonsense Scene Understanding

*Sarcasm and Humour Evaluation in Large Datasets using Observational Nuances*

**IT:U Interdisciplinary Transformation University Austria**<br>
Alan Cacique Tamariz · Sankhamala Pal · Shiyi Wang · Varshith Chakrapani<br>
Supervised by Kimberly Garcia · Coached by Aswathy Sreekala

[Try a prompt](#try-a-prompt) · [How it works](#from-video-to-verdict) · [Verification](code/guide/#verify-a-run) · [Read a real run](code/example/clips/1_S11E16_170_u/review.md) · [Original six prompts](#change-one-of-the-six-steps) · [Results](#results) · [School submission](https://github.com/Turandot41-WSY/SHELDON/archive/refs/tags/v1.0.zip)

## From video to verdict

`python run.py chain` starts with **saved observations**. Python builds the graph and sends your chat model **text** from that graph with each prompt. The model picks a link, explains its reading and returns a verdict. Python records which evidence reached each step.

![In the context example, Qwen3 Omni observes the clip once. Python builds the graph, sends evidence as text and saves the model’s choices.](code/guide/figures/pipeline.png)

[Who does what in the code](code/guide/#from-video-to-verdict) · [See the six requests and replies](code/guide/#what-reaches-the-model) · [Check the saved path](code/guide/checks.txt)

| Dataset | Clips | What the chain receives |
|---|---:|---|
| `--dataset full` | 1,359 | Target words and available voice, face and body descriptions from [P1](target-only/Qwen3-Omni-30B-A3B-Instruct/records/) |
| `--dataset context` | 916 | The same observations plus [three earlier dialogue turns](with-context/SHELDON-context.jsonl) |

Both sets are included. The released inputs yield a graph path for 1,357 full targets and 915 context targets. These counts describe evidence availability before inference. Changing the chat model keeps the recorded observations fixed. For fresh video analysis use the [original experiment](#reproduce-the-results).

## Try a prompt

[Run diagram](code/guide/figures/experiment.png) · [Worked prompt edit](code/guide/#run-your-own-prompt)

### Get the current code

```sh
git clone https://github.com/Turandot41-WSY/SHELDON.git
cd SHELDON
```

Run all commands beside `run.py` using Python 3.12.

#### Update an existing copy

Save your own prompts as `my-*.txt`. Commit or stash other edits before updating.

```sh
git switch main
git fetch origin
git pull --ff-only origin main
```

If Git reports diverging branches, keep the old folder. From its parent run `git clone https://github.com/Turandot41-WSY/SHELDON.git SHELDON-team`. Copy only your personal prompt files into `SHELDON-team` and continue there. Do not merge the old history back into main.

### Install and try one clip

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS or Linux**

```sh
python3.12 -m venv .venv
source .venv/bin/activate
```

In a new terminal repeat only the activation line. If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of `python`.

**All platforms** · Install dependencies and replay the recorded example without model weights.

```sh
python -m pip install -r code/requirements.txt
python run.py chain --audit code/example
python run.py chain --template my-chain.txt
```

Edit `my-chain.txt` in UTF-8. Start with the [six stage template](code/six-steps.txt) or replace the entire file with your own instructions. In this short form, the program selects evidence first and uses the last prompt for the decision.

```text
Explain what the speaker is responding to. Compare the words with the selected cue.
[next]
Does the speaker imply criticism through apparent agreement?
```

```sh
python run.py chain --dataset context --prompt my-chain.txt --preview
python run.py chain --dataset context --prompt my-chain.txt --model HuggingFaceTB/SmolLM2-135M-Instruct --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac --limit 1
```

The first prediction downloads the small test model. To switch models, replace the ID after `--model` and remove the example `--revision` or supply the new model’s revision.

- **Transformers on CPU** accepts a model ID or local directory. Use a causal chat model with system messages and single tokens for digits, Y and N.
- **Qwen3 Omni on Apple Silicon** uses `--model mlx` after [MLX setup](#prepare-the-model-and-videos).

```sh
python run.py chain --dataset context --model mlx --clip 1_S11E16_170_u
```

| To change the run | Replace the matching option |
|---|---|
| Target observations only | `--dataset full` |
| One specific clip | `--clip 1_S11E16_170_u` |
| Ten repeatable samples | `--limit 10 --seed 42` |
| Every clip in that dataset | `--all` |

### Follow a decision

Open `results.csv` in the printed run folder under `runs/chain/`. Each row points to `clips/ID/review.md` with the task, actual messages, raw reply and original evidence locations. The same folder holds `steps.jsonl` and `graph.ttl`. The run saves `prompts.txt` and `settings.json`. Repeat `python run.py chain --audit code/example` with your run folder in place of `code/example`.

| Editable stage | Model interaction |
|---|---|
| `[observe]` | Describe the available observations. Optional. |
| `[select]` | Choose a link from the graph. The digit 3 selects E3. |
| `[step]` | Analyze the chosen link. Add, remove or repeat these blocks. |
| `[decide]` | Use the selected evidence, earlier analysis in this phase and both ontologies. Y means sarcastic and N means non_sarcastic. |
| `[if sarcastic]` | Optionally describe the subtype. The verdict stays fixed. |

The selector sees all available links. Later turns receive only the chosen path and replies made after selection. The [example](code/example/clips/1_S11E16_170_u/review.md) follows E3 to the third earlier turn. See [the graph](code/example/clips/1_S11E16_170_u/graph.ttl) for the observation source and ontology links.

The program rebuilds each decision from source observations and saved replies. Incomplete cases count as errors. A trace shows what the model received. It cannot tell us how much the model relied on each word.

## Reproduce the results

Run `python run.py` for the two original experiments using saved replies. [Full dataset](https://drive.google.com/file/d/1cSWh4oAzt63MNDe9kMuq_kOKRjjrq6QU/view?usp=drive_link) · [Context on Drive](https://drive.google.com/file/d/1uvGAH5qp6XzmHa27c6b4_jlH6h3XIun0/view?usp=drivesdk) · [Dataset authors](https://github.com/spbanonymo/Sarcasm-Sight-and-Sound) · [MUStReason paper](https://aclanthology.org/2026.lrec-1.769/) · [Benchmark code](https://github.com/anisha0325/MUStReason)

### Prepare the model and videos

Fresh video experiments require Apple Silicon. In the activated environment run `python -m pip install -r requirements.txt -r with-context/code/requirements.txt`. Qwen3 Omni needs about 20 GiB for weights. Extract the target videos to `data/utterance_videos/` for video runs. The shared chain uses saved observations and needs no video download.

### Change one of the six steps

[Original six prompts](target-only/original-six-steps.txt) · [Original context protocol](with-context/protocol.json) · [Graph and audio studies](with-context/#graph-and-audio-experiments)

<details>
<summary>Read the original system prompt and P1 through P6 verbatim</summary>

```text
[system]
Respond in English. Return one compact JSON object only. A program saves the files from your fields. Keep claims grounded in the supplied clip.

[P1]
Analyze the video, focus on facial expressions, body language and utterances. Save the observations as a JSON record for the following steps.

Fields: speech (exact spoken words), voice (audible delivery), face (expressions), body (gestures). Use short strings. Use null for unavailable evidence.

[P2]
Based on the analysis you made, and the ontology below create a knowledge graph representative of it. Output the knowledge graph as json file and the image of it.

Fields: edges (3 to 6 objects). Each object has source, relation, target, aprace (an exact ontology ID), evidence (one of speech, voice, face, body). Use short strings. The edges define the graph and its image.

[P3]
Based on the knowledge graph you created make inferences about the social interactions.

Fields: inference (one or two sentences), evidence_ids (list of relevant observation keys).

[P4]
Based on the inferences you made, can you tell me whether it's an indirect communication or direct one. If indirect one what type of indirect clues? Give the output as a csv file with columns name of the video, direct/indirect, verbal clues, non–verbal cues, meaning and one extra column named evidence_ids that can support your inference. Continue to step 5 for every video.

Fields: mode (direct, indirect or undetermined), verbal_clues, non_verbal_cues, meaning, evidence_ids (list of observation keys). The program adds the video name.

[P5]
Taking into account all the analysis and inferences you have made from the video based on the ontology proportionated, label the video as sarcastic or non–sarcastic. Update the same csv file with an additional column named sarcastic/non–sarcastic.

Fields: label (sarcastic or non_sarcastic), reason (one sentence), evidence_ids (list of observation keys). Classify the spoken utterance in this clip.

[P6]
Only if you labeled the video as sarcasm; based on the provided sarcasm ontology below, classify to a greater extent the sarcasm label. Update the same csv file with an additional column named type of sarcasm. Preserve the sarcastic/non–sarcastic label from step 5.

Fields: types (list of exact survey category IDs or [] if unsupported), reason (one sentence).
```
</details>

The original video protocol asks the model to generate a graph at P2. The team template builds RDF first and uses P2 to select evidence. Only the team chain enforces that path.

```sh
python run.py target-only --template my-original.txt
python run.py target-only --prompt my-original.txt --limit 1
python run.py with-context --template my-context.txt
python run.py with-context --prompt my-context.txt --limit 1
```

Edit an exported file before running its matching command. Keep `[system]` and `[P1]` through `[P6]` for these video protocols.

## Results

In the original experiments on the same 916 clips, the revised protocol detected **237 of 422** sarcastic utterances, up from 91. False alarms rose from 33 to 145. Prompts and token limits also changed, so the difference cannot be attributed to dialogue alone.

| Study | Model | Method | Targets | Accuracy | Macro F1 | Sarcasm recall |
|---|---|---|---:|---:|---:|---:|
| [MUStReason, Table 2](https://aclanthology.org/2026.lrec-1.769.pdf#page=6) | Qwen2.5-Omni | Zero shot without reasoning | — | 49.6% | 39.5% | — |
| MUStReason | Qwen2.5-Omni | Zero shot with reasoning | — | 48.9% | 34.3% | — |
| MUStReason | Qwen2.5-Omni | In-context learning | — | 55.0% | 42.2% | — |
| MUStReason | Qwen2.5-Omni | Multimodal CoT | — | 57.0% | 56.9% | — |
| MUStReason | Qwen2.5-Omni | PragCoT | — | 59.5% | 59.3% | — |
| [Experiment 1](target-only/) | [Qwen3-Omni](target-only/Qwen3-Omni-30B-A3B-Instruct/) | Target only | 1,359 | 56.51% | 49.95% | 20.06% |
| Experiment 1 | Qwen3-Omni | Matched subset | 916 | 60.26% | 52.51% | 21.56% |
| [Experiment 2](with-context/) | [Qwen3-Omni](with-context/Qwen3-Omni-30B-A3B-Instruct/) | Context | 916 | **63.65%** | 63.33% | 56.16% |
| Experiment 2 | Qwen3-Omni | Context + ontology | 916 | 60.59% | 63.75% | 59.95% |

For SHELDON, accuracy and recall count invalid outputs as errors. Macro F1 uses valid labels. The paper reports a separate evaluation.

## Repository

![Repository structure and data flow](code/guide/figures/structure.png)

[Editable ProcessOn figures](code/guide/#files-and-diagrams) · [Python renderer](code/guide/draw.py)

```text
SHELDON/
├── README.md, run.py                 Shared commands and example prompts
├── code/                              Shared prompt chain
│   ├── team.py, six-steps.txt          Select data and load your prompts
│   ├── scene.py                        Build RDF and retrieve the allowed evidence
│   ├── chain.py, backend.py            Send text and collect model replies
│   ├── journal.py                      Save and replay each decision
│   ├── example/                       Recorded messages, graph and verdict
│   └── guide/                         Diagrams, controlled runs and verification
├── target-only/                       Experiment 1 and saved video observations
│   ├── Qwen3-Omni-30B-A3B-Instruct/    README.md, experiment.py, results.csv, records/
│   ├── original-six-steps.txt          Editable copy of the original prompts
│   └── README.md, workflow.png, protocol.json, sarcasm-ontology.json
├── with-context/                      Experiment 2
│   ├── Qwen3-Omni-30B-A3B-Instruct/    README.md, experiment.py, results.csv, records/
│   ├── README.md, workflow.png, protocol.json, sarcasm-ontology.json
│   ├── code/                           Shared graph storage, SHACL rules and evidence extraction
│   └── SHELDON-context.jsonl, directness-guide.md
└── prompts.py, omni.py, requirements.txt, APRACE.json, references.csv
```
