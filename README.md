# SHELDON · Commonsense Scene Understanding

*Sarcasm and Humour Evaluation in Large Datasets using Observational Nuances*

**IT:U Interdisciplinary Transformation University Austria**<br>
Alan Cacique Tamariz · Sankhamala Pal · Shiyi Wang · Varshith Chakrapani<br>
Supervised by Kimberly Garcia · Coached by Aswathy Sreekala

[Try a prompt](#try-a-prompt) · [Target only](target-only/) · [With context](with-context/) · [Results](#results) · [School submission v1.0](https://github.com/Turandot41-WSY/SHELDON/archive/refs/tags/v1.0.zip)

## Try a prompt

Clone the current code. With Python 3.12 on Windows, macOS or Linux, preview the first input without downloading the model or videos.

```sh
git clone https://github.com/Turandot41-WSY/SHELDON.git
cd SHELDON
python run.py with-context --prompt prompt.txt --preview
```

[prompt.txt](prompt.txt) is an example about audience laughter. Save a copy as `my-prompt.txt` and replace the text with your own instructions. For multiple turns, put `[next]` on a line between prompts. The runner requests a JSON label on the last turn and saves every reply.

**New inference requires [Apple Silicon setup](#reproduce-the-results).** Use one of these commands after setup. With `--prompt`, the default is one clip.

```sh
python run.py with-context --prompt my-prompt.txt --limit 5
python run.py with-context --prompt my-prompt.txt --all
```

| To test | Choose |
|---|---|
| Target video and sound | `target-only` · 1,359 clips |
| Also show the three earlier lines | `with-context` · 916 clips |
| Compare the same random clips across designs | Use `--paired --seed 42 --limit 10` with each design. |

By default, `--limit N` takes the first N clips in dataset order. Repeating a command resumes it. Increasing N reuses completed clips. Editing the prompt starts a separate run. Each score covers only the requested sample.

### Change one of the six steps

Export a template for your design. Edit the text under any heading from `[system]` to `[P6]`. Keep the headings and use the same design when running it.

```sh
python run.py with-context --template my-steps.txt
python run.py with-context --prompt my-steps.txt --limit 5
```

A file containing only `[P5]` on the first line and a new decision prompt below it also works. The other steps keep their original prompts. A plain prompt runs its own conversation without the six steps or their ontologies.

**Output** · Open the printed `results.csv` for predictions and links to replies. Each method under `runs/` keeps its effective prompts in `settings.json`, the executed code in `source/` and the selected IDs in each sample's `selection.json`. Git ignores `runs/` and `my*.txt`.

## Reproduce the results

Score the archived replies on any supported platform with `python run.py`. Use `--limit 5` for a subset. Without `--prompt` or `--videos`, this command reads the released records.

For new predictions, extract `utterance_videos/` from [MUStARD++ Balanced](https://github.com/spbanonymo/Sarcasm-Sight-and-Sound) into `data/`. On an Apple Silicon Mac with Python 3.12, install the MLX runtime. The first inference downloads about 20 GiB of weights.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the original six steps on one video. Replace `--limit 1` with `--all` for the whole design. Use `--videos PATH` for another video folder and `--weights PATH` for local model files.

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
│   └── README.md, workflow.png, protocol.json, sarcasm-ontology.json
├── with-context/                      Experiment 2
│   ├── Qwen3-Omni-30B-A3B-Instruct/    README.md, experiment.py, results.csv, records/
│   ├── README.md, workflow.png, protocol.json, sarcasm-ontology.json
│   └── SHELDON-context.jsonl, directness-guide.md
└── run.py, prompts.py, omni.py, requirements.txt, APRACE.json, references.csv
```
