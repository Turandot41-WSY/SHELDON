# SHELDON · Commonsense Scene Understanding

Test a sarcasm prompt on recorded video observations. **Edit [start/experiment.toml](start/experiment.toml) and [start/prompt.txt](start/prompt.txt)**. Python loads [APRACE](APRACE.json) and the [Sarcasm Ontology](with-context/sarcasm-ontology.json) automatically.

[Copy setup commands](start/#get-the-current-code) · [Connect an API](start/#use-a-chat-api) · [See a real prompt and reply](rdf-chain/Qwen3-Omni-30B-A3B-Instruct/example/) · [Results and benchmark](code/guide/RESULTS.md#results)

## Try a prompt

![Six steps from cloning SHELDON to reading the prediction. Choose Windows or macOS and Linux, then edit experiment.toml and prompt.txt.](code/guide/figures/setup/quickstart.png)

```sh
python run.py team --preview
python run.py team
```

The default runs one context clip on CPU with SmolLM2. Open `results.csv` in the folder Python prints. Set `samples` to a count, `"all"` or a clip ID. Use `[next]` on its own line between questions.

**Both switches start off.** Set `rdf = true` to let the model select one evidence link. Set `trace = true` to save each request and reply for [review and replay](start/#review-a-run).

## Choose a dataset in start/experiment.toml

| Setting | Input included in the repository | Google Drive |
|---|---|---|
| `dataset = "full"` | 1,359 targets with speech and available voice, face and body cues | [Full JSONL](https://drive.google.com/file/d/111yJNDQTdFbLWwOiXtGNFXfyOgp_YS_B/view?usp=drivesdk) |
| `dataset = "context"` | 916 targets with the same observations and three earlier turns | [Context JSONL](https://drive.google.com/file/d/1t49NxD50DHNcL7ouutzyLf2ztpnxyyXv/view?usp=drivesdk) |

Leave `data_file = ""` to use the included data. [Use a Drive file](start/#choose-the-inputs) · [Original videos](https://drive.google.com/file/d/1cSWh4oAzt63MNDe9kMuq_kOKRjjrq6QU/view?usp=drive_link)

<details>
<summary>Repository map and the six step command line tutorial</summary>

![How the two switches control evidence and output files](code/guide/figures/setup/structure.png)

![Alternative workflow with the six prompts, a model ID and a clip ID supplied on the command line](code/guide/figures/experiment.png)

</details>

## Experiments

| Method | Model | Inspect |
|---|---|---|
| [Target only](target-only/) | [Qwen3 Omni](target-only/Qwen3-Omni-30B-A3B-Instruct/) | [Original six prompts](target-only/original-six-steps.txt) |
| [With context](with-context/) | [Qwen3 Omni](with-context/Qwen3-Omni-30B-A3B-Instruct/) | [Three earlier turns](with-context/protocol.json) |
| [RDF chain](rdf-chain/) | [Qwen3 Omni](rdf-chain/Qwen3-Omni-30B-A3B-Instruct/) | [Example with all six exchanges](rdf-chain/Qwen3-Omni-30B-A3B-Instruct/example/) |

[Repository map](start/#repository-map) · [How RDF works](code/guide/) · [MUStReason paper](https://aclanthology.org/2026.lrec-1.769/) · [School submission](https://github.com/Turandot41-WSY/SHELDON/archive/refs/tags/v1.0.zip)

**IT:U Interdisciplinary Transformation University Austria**<br>
Alan Cacique Tamariz · Sankhamala Pal · Shiyi Wang · Varshith Chakrapani<br>
Supervised by Kimberly Garcia · Coached by Aswathy Sreekala
