# Run your own SHELDON experiment

[Settings](experiment.toml) · [Prompt](prompt.txt) · [One recorded run](../rdf-chain/Qwen3-Omni-30B-A3B-Instruct/example/) · [RDF guide](../code/guide/)

## Get the current code

Install Git and Python 3.12. Run the following in a terminal.

```sh
git clone https://github.com/Turandot41-WSY/SHELDON.git
cd SHELDON
```

Already cloned? Save your changes, then use `git switch main` and `git pull --ff-only origin main`. Personal files named `my-*.toml` and `my-*.txt` are ignored by Git.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If activation is blocked, replace `python` with `.\.venv\Scripts\python.exe` in the remaining commands.

**macOS or Linux**

```sh
python3.12 -m venv .venv
source .venv/bin/activate
```

**Run one clip on CPU**

```sh
python -m pip install -r code/requirements.txt
python run.py team --preview
python run.py team
```

The preview prints input paths, the tasks and the first request. The first local run downloads SmolLM2. This small model checks the setup. Use the same clip and change one setting at a time to compare models or prompts.

## Edit two files

Both files are in `start/`. Run commands from the parent directory beside `run.py`.

1. Open [experiment.toml](experiment.toml). Set `model` to a Hugging Face model ID or local directory. Leave `endpoint` empty for local inference. Choose a causal chat model whose template preserves system messages and represents each choice digit, `Y` and `N` with one token.
2. Open [prompt.txt](prompt.txt). Write one question, or use `[next]` between questions. The last question asks for the binary verdict. Python adds the evidence, definitions and required reply format.
3. Run `python run.py team --preview` and `python run.py team` again from the repository root.

```text
Who is the speaker responding to? Identify one detail that supports your reading.
[next]
Does the target express criticism by appearing to agree?
```

For a personal setup, copy both files from `start/` to `my-run.toml` and `my-prompt.txt` in the repository root. Set `prompt = "my-prompt.txt"` in your copy and run `python run.py team --config my-run.toml`. Paths in the configuration start at the repository root. On Windows use forward slashes in TOML paths.

## Use a chat API

Set these fields in [experiment.toml](experiment.toml). Replace the ID and URL with values from your server. It must accept the Chat Completions format and return `choices[0].message.content`.

```toml
model = "your-served-model"
endpoint = "http://localhost:8000/v1/chat/completions"
api_key_env = "SHELDON_API_KEY"
```

If authentication is required, set `SHELDON_API_KEY` in your terminal environment. Use HTTPS for a remote server. Keep credentials out of files and URLs. The server receives the prompt, observation text, relevant definitions and available conversation history. It must return a single offered digit for selection and `Y` or `N` for the verdict.

The API path with `rdf = false` uses Python 3.12 alone. For RDF or replay of the saved graph, install `python -m pip install -r with-context/code/requirements.txt`. The CPU setup above already includes these packages.

## Choose the inputs

Run `python run.py team --datasets` to see local paths and Google Drive links. Both options read observations already extracted by Qwen3 Omni. Use [the original video procedure](../code/guide/RESULTS.md#prepare-the-model-and-videos) to change the video observer.

| `dataset` | Included sources | Optional download |
|---|---|---|
| `"full"` | [P1 observations](../target-only/Qwen3-Omni-30B-A3B-Instruct/records/) | [SHELDON-full-1359.jsonl](https://drive.google.com/file/d/111yJNDQTdFbLWwOiXtGNFXfyOgp_YS_B/view?usp=drivesdk) |
| `"context"` | The same P1 fields plus [three earlier turns](../with-context/SHELDON-context.jsonl) | [SHELDON-context-916.jsonl](https://drive.google.com/file/d/1t49NxD50DHNcL7ouutzyLf2ztpnxyyXv/view?usp=drivesdk) |

To use a [Drive copy](https://drive.google.com/drive/folders/1ck1U3ZBXs0yDKnh1QIZ_6wr4QGIt_4wx), save it in `data/` and set the matching pair below. Each row has `key`, `observations` and `turns`. Python scores predictions against [references.csv](../references.csv) after inference.

```toml
dataset = "context"
data_file = "data/SHELDON-context-916.jsonl"
samples = "1_S11E16_170_u"
```

For the full set, use `dataset = "full"` with `data_file = "data/SHELDON-full-1359.jsonl"`. Set `samples = 10` for the first ten IDs, add `seed = 42` to shuffle before taking ten, or use `samples = "all"` for the entire selection. Use `seed` only with a count.

The original record for `2_162_u` has no readable target observation. In `full`, `1_213_u` has target text but lacks a second endpoint for RDF. The runner counts incomplete cases as errors. [Input checks](../code/guide/checks.txt)

## Choose the ontology files

`aprace` points to [APRACE.json](../APRACE.json). `sarcasm` points to [sarcasm-ontology.json](../with-context/sarcasm-ontology.json). To test edited definitions, change these paths to copies with the same JSON fields and IDs. Python reads APRACE for analysis and both files for the verdict. The optional observation stage sees the evidence before analysis.

## Review a run

Open `runs/chain/<run ID>/results.csv`. Every run includes the prompt and settings. The `record` column in traced runs points to each clip's review or error.

| `rdf` | `trace` | Evidence sent to the model | Extra output for each complete clip |
|---|---|---|---|
| false | false | All available observations | None |
| false | true | All available observations | `steps.jsonl` and `review.md` |
| true | false | The model selects a link. Later tasks see its endpoints. | `graph.ttl` with input evidence |
| true | true | The same selected link | Exchanges, review and `graph.ttl` with the verdict path |

For either traced mode, replace `RUN_ID` with the folder name and run `python run.py team --audit runs/chain/RUN_ID`. Replay uses saved answers and checks reconstructed messages and results. The [RDF guide](../code/guide/#verify-a-run) explains the additional graph checks.

## Repository map

![The runner loads the observations and ontologies. RDF controls evidence selection. Trace controls the saved history.](../code/guide/figures/setup/structure.png)

```text
SHELDON/
├── run.py                                  Run commands from this directory
├── start/                                  Edit experiment.toml and prompt.txt
├── APRACE.json, references.csv             Social concepts and scoring labels
├── target-only/Qwen3-Omni-30B-A3B-Instruct/      Original target observations
├── with-context/                           Dialogue, Sarcasm Ontology and video experiments
│   └── Qwen3-Omni-30B-A3B-Instruct/
├── rdf-chain/Qwen3-Omni-30B-A3B-Instruct/        RDF settings
│   └── example/                            Six requests, replies and evidence graph
├── code/runner/                            Model adapters, inputs and execution
├── code/guide/                             RDF walkthrough and original results
└── runs/chain/                             Your local results
```

[Original results and prompts](../code/guide/RESULTS.md) · [Editable setup figure](../code/guide/figures/setup/quickstart.pos) · [Editable map](../code/guide/figures/setup/structure.pos)
