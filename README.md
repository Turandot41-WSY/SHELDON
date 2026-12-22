# SHELDON · Commonsense Scene Understanding

*Sarcasm and Humour Evaluation in Large Datasets using Observational Nuances*

**IT:U Interdisciplinary Transformation University Austria**<br>
Alan Cacique Tamariz · Sankhamala Pal · Shiyi Wang · Varshith Chakrapani<br>
Supervised by Kimberly Garcia · Coached by Aswathy Sreekala

[Try a prompt](#try-a-prompt) · [How it works](#from-video-to-verdict) · [Verification](code/guide/#verify-a-run) · [Prompt and reply](#one-prompt-and-its-reply) · [Original six prompts](#change-one-of-the-six-steps) · [Results](#results) · [School submission](https://github.com/Turandot41-WSY/SHELDON/archive/refs/tags/v1.0.zip)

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

![Set up SHELDON on Windows, macOS or Linux, edit my-chain.txt, choose a model and replay your run](code/guide/figures/experiment.png)

[Open the full diagram](code/guide/figures/experiment.png) · [Editable diagram](code/guide/figures/experiment.pos) · [Compare two runs](code/guide/#run-your-own-prompt)

**Edit your questions in `my-chain.txt`. Choose the chat model with `--model` in the terminal.** Run commands in the `SHELDON` folder beside `run.py`. Both datasets come with the repository.

### Get the current code

**1. Install Git and Python 3.12, then clone the repository.**

```sh
git clone https://github.com/Turandot41-WSY/SHELDON.git
cd SHELDON
```

<details>
<summary>Update an existing copy</summary>

Keep your prompts in `my-*.txt` files. Git ignores them. Commit or stash other edits before updating.

```sh
git switch main
git fetch origin
git pull --ff-only origin main
```

If the branches have diverged, keep the old folder. From its parent run `git clone https://github.com/Turandot41-WSY/SHELDON.git SHELDON-team`. Copy your personal prompt files into `SHELDON-team` and continue there.

</details>

**2. Create and activate the environment for your system.**

Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS or Linux

```sh
python3.12 -m venv .venv
source .venv/bin/activate
```

In a new terminal repeat only the activation line. If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of `python`.

**3. Install dependencies, check the example and create your file once.**

```sh
python -m pip install -r code/requirements.txt
python run.py chain --audit code/example
python run.py chain --template my-chain.txt
```

The audit should reproduce one decision without loading a model. The last command copies [the shared template](code/six-steps.txt) to `SHELDON/my-chain.txt`. Skip it if your file already exists.

### One prompt and its reply

On clip `1_S11E16_170_u`, the target says “You’re right. That’s so much better.” Qwen3 Omni selected E3, linking this line to Sheldon’s suggestion that the game could teach them history.

**4. Edit `my-chain.txt` and preview one clip.**

In `my-chain.txt`, replace only the **second** `[step]` (P4) with the block below. Keep `[select]` and `[decide]`. Save as UTF-8.

```text
[step]
Give one sincere reading and one sarcastic reading. Which detail separates them?
```

**Qwen3 Omni’s reply, excerpt**

> T feigns agreement, using "You're right" and "so much better" to mock Sheldon's suggestion as overly simplistic or unhelpful.

At P4, Python sent the two lines (T and C3), the APRACE definitions and the P3 exchange. The model also mentioned tone, even though it had no voice observation (E4) in that request. Both runs returned `Y` for sarcasm at P5.

| Run | Copy all six prompts | Inspect questions and answers |
|---|---|---|
| Shared template | [prompts.txt](code/example/prompts.txt) | [Original run](code/example/clips/1_S11E16_170_u/review.md) |
| Edited P4 | [prompts.txt](code/example/edited/prompts.txt) | [Edited run](code/example/edited/clips/1_S11E16_170_u/review.md) |

<details>
<summary>Compare the original question, the complete edited reply and both saved runs</summary>

**Original P4**

```text
[step]
Is the meaning direct or indirect? Give the strongest sincere and sarcastic readings of the selected evidence.
```

**Full reply to the edited P4**

**Sincere reading:** T genuinely agrees with Sheldon, appreciating his perspective as an informative source. The phrase "You're right" affirms Sheldon's input, and "so much better" reflects a positive shift in understanding.

**Sarcastic reading:** T feigns agreement, using "You're right" and "so much better" to mock Sheldon's suggestion as overly simplistic or unhelpful.

**Detail that separates them:** The **tone** of the utterance. Sincere reading implies genuine approval; sarcastic reading implies the opposite.

In either review, expand **Exact messages** to see what Python added to the question. To replay both runs without downloading a model, use these commands.

```sh
python run.py chain --audit code/example
python run.py chain --audit code/example/edited
```

</details>

```sh
python run.py chain --dataset context --prompt my-chain.txt --clip 1_S11E16_170_u --preview
```

Look for your edit in the plan. Preview shows the first request. The model's choice determines later requests.

**5. Replace `--preview` with `--model` and a model ID to run that clip.**

```sh
python run.py chain --dataset context --prompt my-chain.txt --clip 1_S11E16_170_u --model HuggingFaceTB/SmolLM2-135M-Instruct
```

The first run downloads this small test model. To switch, replace `HuggingFaceTB/SmolLM2-135M-Instruct` with another compatible Hugging Face ID or local model folder. The CPU runner needs a causal chat model that preserves system messages and encodes each choice digit, Y and N as a single token.

| What to change | Which option to use |
|---|---|
| Prompt file | Replace `--prompt my-chain.txt` with `--prompt my-second.txt` after saving your second file. Omit the option for the shared template. |
| Dataset | `--dataset context` includes three earlier turns. `--dataset full` uses target observations only. |
| Sample size | Replace `--clip 1_S11E16_170_u` with **one** of `--limit 1`, `--limit 10 --seed 42` or `--all`. |

<details>
<summary>Switch to Qwen3 Omni on Apple Silicon</summary>

Install MLX in the active environment. Keep the same prompt and clip. The model needs about 20 GiB of weights. For local weights, append `--weights` and the snapshot directory.

```sh
python -m pip install -r requirements.txt
python run.py chain --dataset context --prompt my-chain.txt --clip 1_S11E16_170_u --model mlx
```

</details>

### Follow a decision

**6. Open the run folder printed in the terminal.** Under `runs/chain/`, each run has a timestamp. Open `results.csv` and follow the `record` column to `clips/ID/review.md` or `error.json`. The run saves your prompt in `prompts.txt` and model settings in `settings.json`.

Compare the exact requests and replies in `steps.jsonl` with the evidence in `graph.ttl` beside the review. To [replay your run](code/guide/#verify-a-run), replace `RUN_ID` below with the timestamp of that folder.

```sh
python run.py chain --audit runs/chain/RUN_ID
```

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
├── my-chain.txt                       Your local prompt file after step 3
├── runs/chain/                        Your local results after step 5
├── code/                              Shared prompt chain
│   ├── team.py, six-steps.txt          Select data and load your prompts
│   ├── scene.py                        Build RDF and retrieve the allowed evidence
│   ├── chain.py, backend.py            Send text and collect model replies
│   ├── journal.py                      Save and replay each decision
│   ├── example/                       Shared run and edited P4 run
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
