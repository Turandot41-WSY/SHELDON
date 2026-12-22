# Qwen3 Omni · RDF chain

[Example](example/) · [Experiment settings](experiment.toml) · [Six prompts](example/prompts.txt) · [Recorded parameters](example/settings.json)

| Setting | Value |
|---|---|
| Model | `mlx-community/Qwen3-Omni-30B-A3B-Instruct-4bit` |
| Snapshot | `93b3cbddd65ed4babff8f22fba491cdba7a21778` |
| Input | `1_S11E16_170_u` and three preceding turns |
| Decoding | Greedy, up to 128 tokens per free answer, one token per choice |
| Procedure | Observe, select a link, analyze, compare readings, decide, describe the subtype if sarcastic |
| Result | The model selected E3 and returned Y. The reference label is sarcastic. |

This example follows one clip. [The original experiment scores](../../code/guide/RESULTS.md#results) cover larger sets.

**Replay the saved answers** on any supported system, from the repository root.

```sh
python -m pip install -r with-context/code/requirements.txt
python run.py team --audit rdf-chain/Qwen3-Omni-30B-A3B-Instruct/example
```

**Generate new answers** on an Apple Silicon Mac with about 20 GiB available for weights.

```sh
python -m pip install -r requirements.txt -r with-context/code/requirements.txt
python run.py team --config rdf-chain/Qwen3-Omni-30B-A3B-Instruct/experiment.toml
```

To try another chat model, copy this [configuration](experiment.toml) to `my-run.toml` in the repository root. [Set the model and endpoint](../../start/#edit-two-files) and run `python run.py team --config my-run.toml`.
