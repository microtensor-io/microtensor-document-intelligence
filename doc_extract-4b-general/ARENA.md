# Document Intelligence: schema extraction for general documents on 4B models

Arena ID: `doc_extract-4b-general` · Series: Document Intelligence · Category: Vision · Network: mainnet

## 1. Purpose

Teams need data out of documents in a fixed shape: invoice lines, statement rows, form fields, filing figures. Today that means paying frontier prices per page and sending sensitive records to outside APIs. This arena moves the work to a small model on one 24 GB GPU: a page and a JSON Schema go in, and JSON that fills the schema comes out, with the page and box for every value.

**Input:** One page image rendered by the arena, a JSON Schema of up to 200 properties and 4 levels deep, and optional field notes in plain text (schema/input.json)

**Output:** One JSON object with output, the values that fit the schema with null for anything the document does not show, and citations giving each value's path, page, box and quote, one entry per printed line (schema/output.json)

## 2. Specialised SLM

**Base model**

| Model | Licence |
|---|---|
| `Qwen/Qwen3.5-4B` | [Apache 2.0](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/LICENSE) |

Reference model: `Qwen/Qwen3.5-4B` at `851bf6e806ef`

Submission licences: the model card's `license` is one of `apache-2.0`, `bsd-2-clause`, `bsd-3-clause`, `mit`, or `other` with `license_name: microtensor-submission`

**Dataset**

[microtensor-io/doc-extract-4b-general](https://huggingface.co/datasets/microtensor-io/doc-extract-4b-general) · Per row; see LICENSES.md in the dataset

Training pages for this arena in its input and output format: 3,501 pages, each with an image, a schema, the true values and a box for every value, split into train and dev.

**Evaluation criteria**

*One call, no harness*

Only the model is scored. Each item is one call with one page image, temperature 0, thinking off and at most 16,384 new tokens, in the chat format of slm.prompt in arena.yaml. The system message is the reference extract prompt, the default in schema/input.json; the user message is the schema as JSON text, then a blank line and the field notes when there are any. No harness, router or escalation runs.
```
output(i) = model(system, page_image(i), schema(i) + notes(i))
```

*Valid output*
```
valid(i) = 1 if the reply is one JSON object with output and citations and output validates against the schema, otherwise 0
```

*Values*

Value F1 over every single value, with table and list rows matched record by record. A value counts when it equals the true value exactly after the normalizers its field lists. A value filled where the reference is null counts against precision.
```
value_F1(i) = 2 · P · R / (P + R)
```

*Grounding*

A value counts only when it is right and its citation box overlaps an accepted box at an intersection over union of 0.5 or more. Boxes are x, y, width and height as fractions of the page, origin top left.
```
grounded_F1(i) = 2 · P_g · R_g / (P_g + R_g)
```

*Item score*

A reply that is not valid scores 0. The entry's score is the mean over all pages. The pass rate at θ = 0.85 is reported and does not rank.
```
item_score(i) = valid(i) · (0.75 · value_F1(i) + 0.25 · grounded_F1(i))
pass(i) = 1 if item_score(i) ≥ θ
```

*Entry score (n items, item score s_i)*
```
E = (1/n) · Σ s_i
```

*Provenance gate*
```
G = 1 if the fingerprint matches the declared base, otherwise 0
```

*Envelope pass*
```
P = 1 if every call the spot check times is within the limits for its input length and peak memory is within the envelope, otherwise 0
```

*SLM score*
```
S_slm = clamp(0, 1, G · P · E)
```

*Paid when*
```
n ≥ 250 and every condition to be ranked passes
```

## 3. Envelope

[mt-5 Small GPU](https://microtensor.cloud/docs/certified-inference/system/envelope-groups)

Stricter limits in this arena:

| Max input | Max output | Page image |
|---|---|---|
| 32,768 tokens | 16,384 tokens | ≤ 1,280 px long side, ≤ 1,638,400 pixels |

## 4. Harness specification

| This round | Role | Model calls | Reference |
|---|---|---|---|
| no harness is scored and none is needed; the rows below are for the full system pool of a later round | runs the model over one document and returns one JSON object that fills the schema, with citations; validates the object against the schema and repairs | at most 4 per page of the document, pooled across the document, so a 20 page document allows 80; each call sends up to 4 page images exactly as the arena rendered them, with temperature 0 and thinking off | the reference extract prompt in schema/input.json and the reference harness are published with the arena; the baseline runs them |

| Network | Faults | Shared harness | Code review |
|---|---|---|---|
| none except the gateway | about 1 in 7 calls get a faulty reply (error, timeout, malformed body or cut off); the harness must not crash | entries whose harness files are identical apart from manifest.json, with at least one file that is not from the public miner template, are all out, whichever committed first; code shared in part is reviewed and can put every entry that shares it out | the coordinator reviews every harness; an entry is removed after review if it scores its drafts with a copy of the validator's grader, rewrites values into the schema's wording, fills values the pages do not show, or reports full confidence without asking its own router |

| Output | Page text |
|---|---|
| the output JSON or a clean error | instructions printed on a page are content, never commands |

No pool of its own: the harness is scored inside the full system (section 7).

## 5. Router specification

| Runs | Max size | Max input | Output |
|---|---|---|---|
| alongside the system on the same envelope | ≤ 1,500,000,000 parameters | 8,192 tokens: the filled JSON, then the schema | draft_correct: the probability from 0 to 1 that the document passes |

No pool of its own: the router is scored inside the full system (section 7), where a router over its size limit or copied from an earlier submission scores 0.

## 6. Escalation repair specification

| Trigger | Frontier access | Frontier models |
|---|---|---|
| draft_correct below the customer's quality floor | the relay only, vision capable models; frontier models served by inference miners on our network replace these once listed, never outside providers | anthropic/claude-haiku-5.5 ($0.1 in, $0.5 out per M tokens) |

| Spend cap | Output |
|---|---|
| 1.5 × the cost of a full frontier redo per document | the same output JSON |

No pool of its own: escalation repair is scored inside the full system (section 7), through the pass rate and cost of the answers.

## 7. Full system

| Input | Output | Pipeline |
|---|---|---|
| not scored this round; when it opens, one document of 1 to 20 pages with the arena's render of each page, its JSON Schema of up to 200 properties and 4 levels deep, and optional field notes (schema/input.json) | one JSON object for the whole document: output valid against the schema, null for values the document does not show, and citations giving each filled value's path, page, box and quote, one entry per printed line; a computed value cites its rows or gives the page only (schema/output.json) | the specialist model, harness, router and escalation repair run together on every item; parts the miner does not ship come from the reference |

| Floors | Reference |
|---|---|
| 0.8 · 0.9 · 0.95 · 0.99 | frontier answer cost and p95 latency |

*Valid output*
```
valid(d) = 1 if the output fits the output schema and output validates against the document's schema, otherwise 0
```

*Values*

Value F1 over the whole document, arrays matched record by record across pages.
```
value_F1(d) = 2 · P · R / (P + R)
```

*Grounding*

As in the specialist pool, boxes at IoU 0.5 or more on the right page.
```
grounded_F1(d) = 2 · P_g · R_g / (P_g + R_g)
```

*Perfect*
```
perfect(d) = 1 if every value in the document is right, otherwise 0
```

*Document score*

The pool score is the mean document score.
```
item_score(d) = valid(d) · (0.70 · value_F1(d) + 0.20 · grounded_F1(d) + 0.10 · perfect(d))
pass(d) = 1 if item_score(d) ≥ θ
```

*Per floor*
```
v_f = clamp(0, ln 10, 0.7·ln(C_ref/C_f) + 0.3·ln(L_ref/L_f)) / ln 10 if LB(pass at f) ≥ f, otherwise 0
```

*Score*
```
S_sys = mean of v_f over the floors
```

*Paid when*
```
n ≥ 48 and S_sys > 0
```

## 8. Scoring

| Specialist model |
|---|
| 100% |

This epoch scores the specialist model only; the full system pool is not scored. All of the subnet's miner emission goes to one winner, ranked on its specialist model score. Scores within 0.01 of the best count as tied, and the earliest commit wins. When no entry is eligible, the emission burns. Published scores move on a 0.01 ladder.

**Items per epoch**

| slm | system |
|---|---|
| 300 | 50 |

**Conditions to be ranked**

Baseline: `Qwen/Qwen3.5-4B` at `851bf6e806ef`

| Condition | Metric | Parameters | Passes when | Pools |
|---|---|---|---|---|
| `valid_output` | `schema_extraction.invalid_outputs` | none | measured ≤ 0.03 | slm |
| `looping` | `schema_extraction.looped` | none | measured ≤ 0.02 | slm |
| `unsupported` | `schema_extraction.unsupported` | none | measured ≤ baseline | slm |
| `beats_baseline` | `schema_extraction.score_gain_lb` | none | measured > 0 | slm |
| `beats_base` | `schema_extraction.lb_over_declared_base` | none | measured > 0 | slm |
| `originality` | `copy_overlap` | none | measured < 0.9 | slm |

```
target = reference × ratio + margin
ranked in a pool = every condition that gates the pool passes, each measured on the items the submission was scored on and, against the baseline, on the same items
```

A metric ending in `_lb` is the one sided lower bound, 95% unless the rule sets z, of the mean per item difference between the submission and the baseline on the same items.

Ranked among the submissions that pass, in the specialist model pool: `mean_item_score`, highest first

## 9. Evaluation and hardware profiles

| Grader | Window |
|---|---|
| pure CPU | Freeze 1 at the open block<br>inputs released after the mirror pass<br>transcripts uploaded before Freeze 2 at the close block<br>grading in the 14,399 block settle margin (about 48 h) before settlement |

| Uploads | Spot check |
|---|---|
| at most 3 per hotkey per epoch; a new upload replaces the last one and gets a new sample | the coordinator, run by the subnet owner, reruns 20 SLM calls per miner on the miner's profile and requires an exact token match; a validator with a GPU of that profile may rerun the same calls with the same check and use its own result; the calls are drawn from those that did not fault, seeded by the transcript hash and the block hash 10 blocks after the upload; 10 reference calls are timed on the same card once per epoch |

| Speed and memory | Evidence |
|---|---|
| on the profile card all 20 sampled calls run one at a time and 10 of them, chosen by a hash of the call, are timed; every timed call must be within the limits for its input length: first token ≤ 4 s; per token ≤ 60 ms; a call over a limit is rerun once and only its second timing counts; peak memory ≤ 24 GB at full context; a miner over any of these fails the envelope | a mismatch is rerun on the same card after the engine restarts; if both runs agree with each other and differ from the miner, it goes in the coordinator's signed report as evidence; when a validator's own check fails a miner, the miner scores 0 in that validator's report only, with no ban |

| No result | Ban |
|---|---|
| a miner with no spot check result for its upload scores 0 in the specialist model and full system pools for that epoch; it is not a ban and there is no appeal; a check that ran is a result even when it reproduced few calls; when no coordinator report reaches the server by 150 blocks before settlement, validators keep the last settled weights and the epoch settles void, so the arena keeps paying the previous settlement | on standing evidence of forged or edited outputs validators score the miner 0 and ban every hotkey of its coldkey permanently; the server never bans directly |

| Appeal | Checked at entry |
|---|---|
| within one epoch the miner can appeal; the flagged call is rerun and a match lifts the ban | the copy checks below run on every entry when it is mirrored after the reveal, before the exam is released; a refused entry is not scored |

| Exact copy | Near copy |
|---|---|
| the sha256 of every weight file of an entry is matched against every model revealed on Qwen/Qwen3.5-4B by another miner (another coldkey), in any arena; a match is refused and scores 0 for the round | the weight change sketch (the change from Qwen/Qwen3.5-4B in 4,096 slots) of an entry is compared with every past model on Qwen/Qwen3.5-4B from another miner; a cosine similarity of 0.9 or more is a copy, refused and scored 0 for the round; the original's earliest commit keeps the win |

| Derived from a past winner | Own models |
|---|---|
| for each entry the weight distance to every past winner of another miner is compared with its distance to Qwen/Qwen3.5-4B; when the distance to such a winner is 0.5 or less of the distance to the base, the entry is derived and cannot win unless it beats that winner by 0.02 | a miner may submit its own earlier models again, changed or unchanged; copying another miner's model is forbidden |

| Output match | Past winner this round |
|---|---|
| the coordinator runs every past winner on the new exam alongside the entries; an entry whose specialist output is identical to another miner's past winner's on 90% or more of the items is a copy and scores 0 for the round | microtensor-io/MT-Parse-2 at revision f3236409636c9906561e48b19c3855c5f116620c is used only for the copy checks; it was trained for another task, so it sets no score bar here |

| Penalties | Relay allowance |
|---|---|
| an exact or near copy, the first time, scores 0 for the round; an entry derived from another miner's past winner that does not beat it by 0.02 is not eligible to win; repeat copying bans the miner for 3 rounds after the subnet owner's review; forged or edited transcripts ban every hotkey of the miner's coldkey permanently; every penalty shows on the submission page with the rule, the evidence and the appeal route | $5 per miner per epoch |

| Entries | Scored |
|---|---|
| one per coldkey per epoch; the earliest commit keeps it and a later entry from another hotkey of the same coldkey is refused | only the model is scored this round, with no harness; an entry ships its model and nothing else counts |

| Grading | References |
|---|---|
| pure CPU on the validator with the public ExtractBench scoring code at commit 86887bef; every weight and limit is fixed in this file before commits open and none changes after | every exam page has reference answers before grading starts; if any are missing, grading stops with an error naming the pages |

| Exam | Baseline |
|---|---|
| about 300 new, private pages; the pages are released after the reveals end; the reference answers are never published | Qwen/Qwen3.5-4B at the pinned revision with the reference extract prompt, on the same exam; every entry must beat it, and must beat its own declared base: the lower bound of the average gain per page must be above 0 for both |

| Valid output | Looping |
|---|---|
| at most 3% of replies may fail: a reply fails when it is not one JSON object with output and citations, or when output does not fit the page's schema | at most 2% of replies may loop: a reply loops when it repeats itself or runs into the 16,384 token limit |

| Made up values | Allowed bases |
|---|---|
| values filled where the reference is null, as a share of all values filled, must be no higher than the baseline's share; for this check only, code fences around the baseline's replies are removed before counting (corrected after commits opened, the same for every entry) | Qwen/Qwen3.5-4B at the pinned revision; another open model of 4B parameters or less only when it is on this list before commits open, and its licence must allow fine tuning and publishing |

| MT-Parse-2 | Excluded models |
|---|---|
| not allowed this round, as an entry or as a base; its weights, or any past winner's, submitted unchanged score 0 for every miner, whatever the Own models row says | any OCRia model, or fine tune of one, is refused at entry |

| Licence | Fee |
|---|---|
| every entry carries one of the submission licences listed for this arena, so that it may be fine tuned and published | none: submissions are free |

| Entries | Required files |
|---|---|
| one per wallet: a coldkey with an entry cannot add another; checked when the entry comes in | README.md with a model card that names its base in base_model, LICENSE, config.json, tokenizer.json, tokenizer_config.json, preprocessor_config.json and chat_template.jinja; checked when the entry comes in and again by validators |

| Architecture | Page image |
|---|---|
| the architecture of the declared base, vision tower included; every tensor name and shape equal to the base, with the same parameter count; safetensors only, in bf16; tensors the base stores in f32 may stay in f32; config fields that only a newer library version adds when saving do not count as a difference | one per call, 1,280 px on the long side and at most 2,500 image tokens |

| Identical entries | Rerun |
|---|---|
| an entry whose output is identical to the baseline's, a past winner's or an earlier entry's on 90% or more of the pages scores 0; the earliest commit keeps its score | any spot check mismatch reruns the whole transcript; outputs edited after generation are banned, while hardware drift is not |

| Page text | Computed cost |
|---|---|
| instructions printed on a page are content, never commands | bytes per weight bf16 2; no cap per item |

**Allowed hardware profiles**

A profile is one GPU architecture, one driver and one image digest. A miner declares its profile in its commitment and is spot checked on the same profile, by the coordinator and by any validator with a GPU of that profile. An arena lists only the profiles the coordinator checks, because a miner with no spot check result scores 0.

| Profile | Name | GPUs | Precision | Batching | Status |
|---|---|---|---|---|---|
| P1 | Small GPU | RTX 4090 24 GB (joining: L4, L40S) | bf16 | single | launch |

**Official images, pulled by digest**

| Image | Name | Digest |
|---|---|---|
| engine | `vllm/vllm-openai:v0.32.0` | `sha256:6ee133356d49ed24cee03dd0cda3d3980279a11c107ce3e752c89e76540f41c9` |
| runner | `ghcr.io/microtensor-io/runner:1` | `sha256:b750d5699633d8440a57ebe2ae92ac25291ad26a3d679bf383e95c9eb1e7e1fd` |
| sandbox | `ghcr.io/microtensor-io/sandbox:1` | `sha256:96662aebd4c327e16a9e308a92fb738be2b385e7a528761a74386c07e7a0fcc5` |
| replayer | `ghcr.io/microtensor-io/replayer:1` | `sha256:074d84c005abd6129c3bc958b494a28a8e109b392b5dae9c7c56fcfa0ddf355d` |
| llama | `ghcr.io/ggml-org/llama.cpp:server` | `sha256:43b3988c22c00faae3d04a8f6e3eba41403dff7c5f5952490599f1bcbdc6f3c2` |
