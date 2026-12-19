# SHELDON · Commonsense Scene Understanding

*Sarcasm and Humour Evaluation in Large Datasets using Observational Nuances*

**IT:U Interdisciplinary Transformation University Austria**<br>
Alan Cacique Tamariz · Sankhamala Pal · Shiyi Wang · Varshith Chakrapani<br>
Supervised by Kimberly Garcia · Coached by Aswathy Sreekala

[Trace a decision](#trace-a-decision) · [Start here](#try-a-prompt) · [Update an existing copy](#update-an-existing-copy) · [Target only](target-only/) · [With context](with-context/) · [Results](#results) · [School submission v1.0](https://github.com/Turandot41-WSY/SHELDON/archive/refs/tags/v1.0.zip)

## Trace a decision

From the [current checkout](#1-get-the-current-code), use Python 3.12 to rebuild the graph and both decisions offline. This example needs neither videos nor model weights.

```sh
python -m pip install -r with-context/code/requirements.txt
python run.py with-context --graph --replay --clip 1_7357_u
```

**905 of 916 clips** have a complete path for both decisions. Open `results.csv` in the printed folder. Follow `edge` to `cue` and `cue_source`. Replace `--clip 1_7357_u` with `--all` for all 916 clips.

[Run your own graph prompt](with-context/code/decisions/) · [All decisions](with-context/Qwen3-Omni-30B-A3B-Instruct/graph/results.csv) · [Coverage and accuracy](with-context/Qwen3-Omni-30B-A3B-Instruct/#graph-decisions)

## Try a prompt

Use Git and Python 3.12. Windows, Linux and macOS support previews and scoring. **New predictions require an Apple Silicon Mac.**

### 1. Get the current code

**First time** · Open a terminal and clone the current version. If you have the school ZIP, clone into a separate folder. The ZIP predates `--prompt`.

```sh
git clone https://github.com/Turandot41-WSY/SHELDON.git
cd SHELDON
```

Run the remaining commands inside `SHELDON`, beside `run.py`. On a fresh clone, [write your prompt](#2-write-and-preview-your-prompt).

#### Update an existing copy

In your existing `SHELDON` folder, run `git status --short`. Save any edits to `prompt.txt` as `my-prompt.txt`. Commit or stash changes to tracked files before updating.

```sh
git switch main
git pull --ff-only origin main
```

Git ignores `my*.txt`, `data/` and `runs/`. To reuse a saved prompt, [activate your environment](#3-prepare-the-model-and-videos) and [run it](#4-run-your-first-experiment).

### 2. Write and preview your prompt

Open [prompt.txt](prompt.txt) and choose **Save As** → **my-prompt.txt** beside `run.py`. Paste your instructions and save as UTF-8. For multiple turns, put `[next]` on its own line.

```text
Describe how the target speaker delivers the line.
[next]
Use the words and tone to decide whether the target is sarcastic.
```

Preview without videos or model weights. On Windows, replace `python3.12` with `py -3.12`.

```sh
python3.12 run.py with-context --prompt my-prompt.txt --preview
```

Check the clip ID, dialogue lines C1–C3 and your instructions. The runner adds a JSON label request to the final turn.

### 3. Prepare the model and videos

Download [MUStARD++ Balanced](https://drive.google.com/file/d/1cSWh4oAzt63MNDe9kMuq_kOKRjjrq6QU/view?usp=drive_link) from the [dataset authors](https://github.com/spbanonymo/Sarcasm-Sight-and-Sound). Extract `utterance_videos/` into `data/` so that `data/utterance_videos/1_10004_u.mp4` exists. The [dialogue](with-context/SHELDON-context.jsonl) is included.

**First setup on Mac** · The first prediction downloads about 20 GiB of weights.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Returning users** · Run `source .venv/bin/activate` in each new terminal. Repeat the install command if `requirements.txt` changed.

For files stored elsewhere, append `--videos "/path/to/utterance_videos"` or `--weights "/path/to/weights"` to your run command.

### 4. Run your first experiment

Start with one clip. This is also the default when you use `--prompt` without a sample size.

```sh
python run.py with-context --prompt my-prompt.txt --limit 1
```

Open the `results.csv` path printed in the terminal. Compare `prediction` with `reference`. The `record` column gives the path to the model’s reply.

| Goal | Command |
|---|---|
| First 10 clips with dialogue | `python run.py with-context --prompt my-prompt.txt --limit 10` |
| All 916 clips with dialogue | `python run.py with-context --prompt my-prompt.txt --all` |
| All 1,359 targets with video and sound only | `python run.py target-only --prompt my-prompt.txt --all` |

To compare the same ten random clips, use `--paired --seed 42 --limit 10` with each design.

**Try another idea** · Edit `my-prompt.txt`, save and repeat the command. A new prompt gets its own folder under `runs/`. With unchanged settings, increasing the limit runs only the extra clips.

Each table covers only the IDs in `selection.json`. Its parent folder holds the prompts in `settings.json`, replies in `records/` and code in `source/`.

### Change one of the six steps

Run the [original six prompts](target-only/original-six-steps.txt) on the first clip. This file includes the system instruction and P1–P6 verbatim. P6 runs only when P5 predicts sarcasm.

```sh
python run.py target-only --prompt target-only/original-six-steps.txt --limit 1
```

To change one step, save the file as `my-steps.txt` beside `run.py`. Edit the instructions under `[P5]` to test a different decision rule. Keep the section headings.

```sh
python run.py target-only --prompt my-steps.txt --limit 5
```

For the **context** version, export its prompts once. Edit `my-context.txt` before the second command.

```sh
python run.py with-context --template my-context.txt
python run.py with-context --prompt my-context.txt --limit 5
```

[Test background laughter and inspect RDF evidence](with-context/#graph-and-audio-experiments) · Select one clip with `--clip 1_S10E04_105_u` in place of `--limit`.

## Reproduce the results

Run `python run.py` to score saved replies without loading the model. For fresh predictions with the original prompts, complete [setup](#3-prepare-the-model-and-videos) and choose a command below. Replace `--limit 1` with `--all` for the full design.

```sh
python run.py target-only --videos data/utterance_videos --limit 1
python run.py with-context --videos data/utterance_videos --limit 1
```

[916 dialogue triples on Google Drive](https://drive.google.com/file/d/1uvGAH5qp6XzmHa27c6b4_jlH6h3XIun0/view?usp=drivesdk) · [Included copy](with-context/SHELDON-context.jsonl) · [MUStReason data and code](https://github.com/anisha0325/MUStReason) · [Saha et al., LREC 2026](https://aclanthology.org/2026.lrec-1.769/)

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

```text
SHELDON/
├── README.md, prompt.txt              Start here for a new prompt
├── target-only/                       Experiment 1
│   ├── Qwen3-Omni-30B-A3B-Instruct/    README.md, experiment.py, results.csv, records/
│   ├── original-six-steps.txt          Editable copy of the original prompts
│   └── README.md, workflow.png, protocol.json, sarcasm-ontology.json
├── with-context/                      Experiment 2
│   ├── Qwen3-Omni-30B-A3B-Instruct/    README.md, experiment.py, results.csv, records/
│   ├── README.md, workflow.png, protocol.json, sarcasm-ontology.json
│   ├── code/                           Graph decisions, evidence and audio tests
│   └── SHELDON-context.jsonl, directness-guide.md
└── run.py, prompts.py, omni.py, requirements.txt, APRACE.json, references.csv
```
