# SHELDON · Commonsense Scene Understanding

*Sarcasm and Humour Evaluation in Large Datasets using Observational Nuances*

**IT:U Interdisciplinary Transformation University Austria**<br>
Alan Cacique Tamariz · Sankhamala Pal · Shiyi Danny Wang · Varshith Chakrapani<br>
Supervised by Kimberly Garcia · Coached by Aswathy Sreekala

[Experiment 1 · Target only](target-only/) · [Experiment 2 · With context](with-context/) · [Run the experiments](#reproduce-the-results)

## Results

On the same 916 clips, the revised protocol detected **237 of 422** sarcastic utterances, up from 91. False alarms rose from 33 to 145. Prompts and token limits also changed, so the difference cannot be attributed to dialogue alone.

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

## Reproduce the results

[Download the submission](https://github.com/Turandot41-WSY/SHELDON/archive/refs/tags/v1.0.zip) or clone it. Score the saved replies with Python 3.12 on Windows, macOS or Linux.

```sh
git clone https://github.com/Turandot41-WSY/SHELDON.git
cd SHELDON
python run.py
```

For inference on Apple Silicon, extract `utterance_videos/` from [MUStARD++ Balanced](https://github.com/spbanonymo/Sarcasm-Sight-and-Sound) into `data/`. The first run downloads about 20 GiB of weights. Add `--limit 1` for one clip. Repeat a command to resume in `runs/`.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py target-only --videos data/utterance_videos
python run.py with-context --videos data/utterance_videos
```

[916 dialogue triples on Google Drive](https://drive.google.com/file/d/1uvGAH5qp6XzmHa27c6b4_jlH6h3XIun0/view?usp=drivesdk) · [Included copy](with-context/SHELDON-context.jsonl) · [MUStReason data and code](https://github.com/anisha0325/MUStReason) · [Saha et al., LREC 2026](https://aclanthology.org/2026.lrec-1.769/)

## Repository

```text
SHELDON/
├── README.md
├── target-only/                       Experiment 1
│   ├── Qwen3-Omni-30B-A3B-Instruct/    README.md, experiment.py, results.csv, records/
│   └── README.md, workflow.png, protocol.json, sarcasm-ontology.json
├── with-context/                      Experiment 2
│   ├── Qwen3-Omni-30B-A3B-Instruct/    README.md, experiment.py, results.csv, records/
│   ├── README.md, workflow.png, protocol.json, sarcasm-ontology.json
│   └── SHELDON-context.jsonl, directness-guide.md
└── run.py, omni.py, requirements.txt, APRACE.json, references.csv
```
