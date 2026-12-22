# Experiment 3 · RDF evidence selection

[Qwen3 Omni](Qwen3-Omni-30B-A3B-Instruct/) · [Run settings](Qwen3-Omni-30B-A3B-Instruct/experiment.toml) · [Read the example](Qwen3-Omni-30B-A3B-Instruct/example/)

![From the original video observation to a recorded RDF decision](../code/guide/figures/pipeline.png)

1. Python reads the target speech, available voice, face and body cues and optional dialogue. RDFLib stores candidate links between the target and each cue, their sources and the ontology definitions.
2. The model sees these candidates as text and chooses one. Python clears the earlier conversation and sends the selected evidence with the next questions. APRACE guides the social analysis. The Sarcasm Ontology supplies the decision rule and possible subtypes.
3. With `trace = true`, Python records each exchange and links the verdict to the evidence. Replay checks the path and the exact inputs. It cannot establish how the model weighed a cue.

[Follow E3 through six prompts](../code/guide/#what-reaches-the-model) · [Check the path](../code/guide/#verify-a-run) · [Use a different model or switch off RDF](../start/)

The [input scan](../code/guide/checks.txt) found a complete path for 1,357 of 1,359 targets and 915 of 916 context records. These counts measure input coverage before inference.
