# SHELDON · Original video experiments

[Try a new prompt](../../start/) · [Results and benchmark](#results) · [RDF example](../../rdf-chain/Qwen3-Omni-30B-A3B-Instruct/example/)

## Reproduce the results

Run `python run.py` for the two original experiments using saved replies. [Original videos](https://drive.google.com/file/d/1cSWh4oAzt63MNDe9kMuq_kOKRjjrq6QU/view?usp=drive_link) · [Earlier turns on Drive](https://drive.google.com/file/d/1uvGAH5qp6XzmHa27c6b4_jlH6h3XIun0/view?usp=drivesdk) · [Dataset authors](https://github.com/spbanonymo/Sarcasm-Sight-and-Sound) · [MUStReason paper](https://aclanthology.org/2026.lrec-1.769/) · [Benchmark code](https://github.com/anisha0325/MUStReason)

### Prepare the model and videos

Fresh video experiments require Apple Silicon. In the activated environment run `python -m pip install -r requirements.txt -r with-context/code/requirements.txt`. Qwen3 Omni needs about 20 GiB for weights. Extract the target videos to `data/utterance_videos/` for video runs. The shared chain uses saved observations and needs no video download.

### Change one of the six steps

[Original six prompts](../../target-only/original-six-steps.txt) · [Original context protocol](../../with-context/protocol.json) · [Graph and audio studies](../../with-context/#graph-and-audio-experiments)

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

The original video protocol asks the model to generate a graph at P2. The [RDF chain](../../rdf-chain/) builds RDF before the first prompt and uses P2 to select evidence.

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
| [Experiment 1](../../target-only/) | [Qwen3-Omni](../../target-only/Qwen3-Omni-30B-A3B-Instruct/) | Target only | 1,359 | 56.51% | 49.95% | 20.06% |
| Experiment 1 | Qwen3-Omni | Matched subset | 916 | 60.26% | 52.51% | 21.56% |
| [Experiment 2](../../with-context/) | [Qwen3-Omni](../../with-context/Qwen3-Omni-30B-A3B-Instruct/) | Context | 916 | **63.65%** | 63.33% | 56.16% |
| Experiment 2 | Qwen3-Omni | Context + ontology | 916 | 60.59% | 63.75% | 59.95% |

For SHELDON, accuracy and recall count invalid outputs as errors. Macro F1 uses valid labels. The paper reports a separate evaluation.
