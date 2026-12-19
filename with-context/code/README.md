# Testing the effect of audience laughter

For the full set of 916 targets, see [Graph decisions](decisions/). The 17 clips below were selected for a separate experiment on laughter.

[Run the experiments](../#graph-and-audio-experiments) · [Archived example](../Qwen3-Omni-30B-A3B-Instruct/records/1/1_S10E04_105_u.json) · [RDF example](../Qwen3-Omni-30B-A3B-Instruct/1_S10E04_105_u.ttl)

The original Context verdict for `1_S10E04_105_u` cited only `A01` and placed laughter after the line. Laughter was already audible before the speaker began. The reference label is `non_sarcastic`.

## Change the sound

In the [original MUStARD study](https://aclanthology.org/P19-1455.pdf#page=3), the authors used audience laughter to segment scenes from *The Big Bang Theory*. To test this cue in SHELDON, we changed the decoded audio before passing it to the model.

We reduced the RMS audio level by 25.3 dB over the first 0.65 s. All later samples matched exactly. [Both six step branches](../Qwen3-Omni-30B-A3B-Instruct/audio-comparison.csv) changed from `sarcastic` to the correct `non_sarcastic`. The short prompt still predicted `sarcastic`.

[After masking](../Qwen3-Omni-30B-A3B-Instruct/1_S10E04_105_u-masked.json), the target words stayed the same. P5 cited the line and C3. P1 dropped both the laughter and a visual description. P2 produced six links instead of eight. This single clip shows sensitivity to the edited audio. Several later observations changed together.

## Compare the same clips

P1 [mentions audience laughter](study.py) in 59 of 916 clips. Context cited it in 29 and cited it alone in 20. Of those 20, 16 were sarcastic. The original model detected 15 and raised three false alarms.

We excluded three clips with multiple possible target lines. Each replay uses fresh text input with the same P1 transcript, visual observations and three preceding turns. Removing the cue deletes its **description**. No audio enters this test.

| Change to the input | Correct | False alarms | Missed sarcasm |
|---|---:|---:|---:|
| Audience cue and proposed links | 14/17 | 3 | 0 |
| Remove the audience cue | 14/17 | 2 | 1 |
| Remove the proposed links | 15/17 | 2 | 0 |
| Remove both | 16/17 | 0 | 1 |

[Predictions by clip](../Qwen3-Omni-30B-A3B-Instruct/audience-comparison.csv) · Removing the cue alone corrected `1_S12E08_135_u` but missed sarcasm in `1_S12E18_290_u`. This selected sample has only three negatives. Test on independent clips before changing defaults.

Each relation request produced two links on the first attempt. All 68 labels were valid. **67 of 68** passed the trace checks. With all cues, `1_S11E10_240_u` mixed link IDs into the observation list. Its label counted toward accuracy.

We adapted [ERASER](https://aclanthology.org/2020.acl-main.408.pdf#page=5) for evidence removal and [CheckList](https://aclanthology.org/2020.acl-main.442.pdf#page=3) for a control. Removing the jacket colour in the example left the verdict unchanged.

## Trace the reasoning

| Original output | Engineering change |
|---|---|
| Of 816 readable P1 replies, 99 left the speaker unspecified and 147 had zero or multiple target transcripts. | Flag each problem separately. Require one candidate or a reviewed target ID for replay. |
| 398 of 916 P2 replies parsed. Only 214 had the requested fields and 3 to 6 links. | Ask which turns the target answers and evaluates. Allow `null`. Python builds the links. |
| Of 150 graphs passing the original checks, 22 had an unidentified endpoint. | Admit 128 graphs after checking endpoints, IDs, classes and citations. Keep usable observations from rejected graphs. |
| 660 of 886 links used a category as the relation. | Store `T04 respondsTo C3` as a hypothesis under `Activities.Act.Communication`. |
| 595 pairs of readings shared support without counterevidence. None of the 1,832 P5 replies listed an edge in its decisive evidence field. | Check the target quote. [Trace](trace.rq) observation IDs and link IDs separately. Test the same decision without links. |

A missing citation leaves actual use unknown. In the example, both proposed relations passed validation and the verdict was still wrong.

## Why these tools

[Graph implementation](graph_store.py) · [Validation rules](shapes.ttl) · [Decision prompts](decisions/probe.py)

- Bryon Jacob’s [knowledge layer](https://bryon.io/why-rdf-is-the-natural-knowledge-layer-for-ai-systems-a5fd0b43d4c5) and [triples](https://bryon.io/rdf-triples-smallest-atom-of-meaning-largest-scope-of-use-339b1e5f3661) explain the shared identifiers. RDFLib gives each clip its own evidence IDs. [RDF statements](https://www.w3.org/TR/rdf-schema/#ch_reificationvocab) let us attach evidence to a proposed relation.
- [RDFS and OWL](https://bryon.io/from-facts-to-knowledge-the-layer-cake-of-rdfs-and-owl-e84819d8075d) distinguish vocabulary from inference. We use RDFS for the APRACE hierarchy and [SHACL](https://www.w3.org/TR/shacl/#ClassConstraintComponent) for missing or invalid references. No ontology rule assigns sarcasm.
- [SPARQL](https://bryon.io/sparql-querying-by-graph-thinking-in-graph-6defb09b5a51), [property graphs and RDF](https://bryon.io/property-graphs-vs-rdf-whats-the-real-difference-37a81a9f98a3) and [data integration](https://bryon.io/the-rdf-epiphany-when-you-realize-youve-been-building-it-all-along-a609adbdff9b) informed the choice of portable Turtle files. Teammates can [query paths](https://www.w3.org/TR/sparql11-query/#propertypaths) locally without running a graph server.
