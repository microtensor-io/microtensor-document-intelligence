# Document Intelligence: page parsing for general documents on 4B models

Arena ID: `doc_parse-4b-general-v1` · Series: Document Intelligence · Category: Vision · Network: mainnet

## 1. Purpose

Enterprise workflows run on messy documents: long PDFs, degraded scans, dense forms, charts and financial statements. This arena trains a small model on low compute hardware to turn one page image into Markdown that keeps every element of the page and places each block with a box, the parse output that schema extraction builds on.

**Input:** Specialist: the parsing instruction (the system default in schema/input.json) as the system message, and one page image with a long side of 1,280 px followed by its page number as "Page N" as the user message. Full system: one file with its rendered pages, plus a list of document types, each with a JSON Schema

**Output:** Specialist: Markdown in a fixed contract: #, ## and ### headings by level; - or 1. lists; tables as HTML with th for header cells and colspan or rowspan for merged cells; checkboxes as [x] and [ ]; LaTeX math between single or double dollar signs; a chart as its title, then the printed or plotted values as an HTML table, never an estimated value; diagrams as Mermaid; strikeout and underline as del and u tags; the page header, footer and page number in HTML comments; a box comment x0,y0,x1,y1 from 0 to 1000 before each block; text exactly as printed. Full system: the file split into segments, each with its type and a JSON object that fits the type's schema, every filled value cited to its page

## 2. Specialised SLM

**Base model**

| Model | Licence |
|---|---|
| `Qwen/Qwen3.5-4B` | [Apache 2.0](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/LICENSE) |
| `microtensor-archive/mt_slm_doc_parse-4b-general` | [Microtensor submission terms](https://www.microtensor.cloud/terms) |

Reference model: `Qwen/Qwen3.5-4B` at `851bf6e806ef`

Submission licences: the model card's `license` is one of `apache-2.0`, `bsd-2-clause`, `bsd-3-clause`, `mit`, or `other` with `license_name: microtensor-submission`

**Dataset**

[microtensor-io/doc-parse-4b-general-v1](https://huggingface.co/datasets/microtensor-io/doc-parse-4b-general-v1) · Per row; see LICENSES.md in the dataset

Study material for this arena: rendered pages with their Markdown in the arena's output format, files that join several documents, and page and element rows for layouts, tables and charts.

**Evaluation criteria**

*One call, no harness*

The specialist pool scores the model alone. Each item is one call with one page image, greedy decoding at temperature 0 with seed 0, thinking off and at most 8,192 new tokens, through the prompt above. The prompt must match the arena prompt exactly, or the replay fails. No harness, router or escalation runs.
```
output(i) = model(system, page_image(i), "Page " + n(i))
```

*Text*

Body text against the page's text, headers and footers excluded, as one minus the normalised edit distance.
```
text(i) = 1 − edit_distance(body_out, body_ref) / max(len(body_out), len(body_ref))
```

*Reading order*

The order of the page's text blocks, as Kendall's tau between the output order and the true order.
```
order(i) = (τ + 1) / 2
```

*Tables*

Structure and content against the real table, including merged cells and stacked headers.
```
tables(i) = mean TEDS over the page's tables
```

*Charts*

A value matches when it is within 2% of the true value or within 0.1 of it, whichever is wider. Each value in the output that is not on the chart takes away one match.
```
charts(i) = max(0, matched_values − values_not_on_chart) / values_on_chart
```

*Math*

Each formula's LaTeX matches the page's after normalisation, compared by its rendered form.
```
math(i) = matching_formulas / formulas_on_page
```

*Forms*
```
forms(i) = (matching_field_values + matching_checkbox_states) / (fields + checkboxes)
```

*Formatting*

Struck out spans, underlined spans and heading levels.
```
formatting(i) = 2 · P · R / (P + R)
```

*Headers and footers*

Scored apart from the body text.
```
furniture(i) = header, footer and page number lines present inside HTML comments / those on the page
```

*Boxes*

The box comment before each output block against the reference block boxes, in the 0 to 1000 format; a block matches when the intersection over union is 0.5 or more.
```
boxes(i) = matched_blocks / reference_blocks
```

*Two page tables*

Applies on both pages of each of the exam's tables that run across two pages.
```
pairs(i) = 1 if both halves have the same column count and header structure, otherwise 0
```

*Item score*

Only the components the page contains count. Boxes weigh 0.15 and the other components present share 0.85 equally. The pass rate at θ = 0.85 is reported for each entry and does not rank.
```
item_score(i) = 0.15 · boxes(i) + 0.85 · mean of the other components present on page i
pass(i) = 1 if item_score(i) ≥ θ
```

*Entry score (n original items, item score s_i)*
```
E = (1/n) · Σ s_i
```

*Bootstrap lower bound (1,000 resamples of the n original items drawn with replacement, 5th percentile)*
```
LB = the 5th percentile of E over the 1,000 resamples
```

*Twin factor (gap is the mean item score of the original items minus that of their twins)*
```
twin = 1 − min(1, max(0, gap − 0.02) / 0.1)
```

*Provenance gate*
```
G = 1 if the fingerprint matches the declared base and the system beats that base, otherwise 0
```

*Envelope pass*
```
P = 1 if every call the spot check times is within the limits for its input length and peak memory is within the envelope, otherwise 0
```

*SLM score*
```
S_slm = clamp(0, 1, G · P · LB · twin)
```

*Paid when*
```
n ≥ 300 and every condition to be ranked passes
```

## 3. Envelope

[mt-5 Small GPU](https://microtensor.cloud/docs/certified-inference/system/envelope-groups)

Stricter limits in this arena:

| Max input | Max output | Page image |
|---|---|---|
| 32,768 tokens | 8,192 tokens | ≤ 1,280 px long side, ≤ 1,638,400 pixels |

## 4. Harness specification

| Role | Model calls | Stage formats |
|---|---|---|
| runs split, classify, parse and extract on one file and returns the segments; validates each data object against its schema and repairs | at most 4 per page of the file, pooled across the file, so a 20 page file allows 80; each call sends one page image exactly as the arena rendered it, with temperature 0 and thinking off | each stage's output is written to the transcript in the stage format below; validators read the final segments and may check the stage records |

| Network | Faults | Shared harness |
|---|---|---|
| none except the gateway | about 1 in 7 calls get a faulty reply (error, timeout, malformed body or cut off); the harness must not crash | entries whose harness files are identical apart from manifest.json, with at least one file that is not from the public miner template, are all out, whichever committed first; code shared in part is reviewed and can put every entry that shares it out |

| Code review | Output | Page text |
|---|---|---|
| the coordinator reviews every harness; an entry is removed after review if it scores its drafts with a copy of the validator's grader, rewrites values into the schema's wording, fills values the pages do not show, or reports full confidence without asking its own router | the segments JSON or a clean error | instructions printed on a page are content, never commands |

No pool of its own: the harness is scored inside the full system (section 7).

## 5. Router specification

| Runs | Max size | Max input | Output |
|---|---|---|---|
| alongside the system on the same envelope | ≤ 1,500,000,000 parameters | 8,192 tokens: the filled JSON, then the parsed Markdown of its segment | draft_correct: the probability from 0 to 1 that the file passes |

No pool of its own: the router is scored inside the full system (section 7), where a router over its size limit or copied from an earlier submission scores 0.

## 6. Escalation repair specification

| Trigger | Frontier access | Frontier models |
|---|---|---|
| draft_correct below the customer's quality floor | the relay only, vision capable models; frontier models served by inference miners on our network replace these once listed, never outside providers | anthropic/claude-haiku-5.5 ($0.1 in, $0.5 out per M tokens) |

| Spend cap | Output |
|---|---|
| 1.5 × the cost of a full frontier redo per file | the same segments JSON |

No pool of its own: escalation repair is scored inside the full system (section 7), through the pass rate and cost of the answers.

## 7. Full system

| Input | Output | Pipeline |
|---|---|---|
| one file (PDF, PNG, JPEG or TIFF, up to 20 pages) with the arena's render of each page, and a list of up to 25 document types, each a name, a description and a JSON Schema of up to 200 properties and 4 levels deep (schema/system_input.json) | segments that cover every page once, in order; each names its pages, its type (a listed name or other) and a JSON object valid against that type's schema, with citations that give each filled value's field path, page, box and quote, one entry per printed line (schema/system_output.json) | the specialist model, harness, router and escalation repair run together on every item; parts the miner does not ship come from the reference |

| Floors | Reference |
|---|---|
| 0.8 · 0.9 · 0.95 · 0.99 | frontier answer cost and p95 latency |

**Stages**

| Stage | Input | Output |
|---|---|---|
| Split | the file's page images, numbered from 1 | {"segments": [{"pages": [1, 2]}, {"pages": [3]}]}, runs of consecutive pages that cover every page once, in order |
| Classify | one segment's page images and the type list as {"name", "description"} pairs, without schemas | {"type": "&lt;a listed name or other&gt;"} |
| Parse | one page image, in the specialist's prompt | the page as Markdown in the specialist's format |
| Extract | the segment's parsed Markdown, each page opened by &lt;!-- page N --&gt; in order, and the type's JSON Schema | {"data": {...}, "citations": [{"field_path": "line_items[0].amount", "page": N, "quote": "&lt;verbatim text from that page, at most 300 characters&gt;"}]}, data valid against the schema, null for values the pages do not show, at least one citation per non null value |
| Ground | one page image and the citations on that page as {"field_path", "quote"} pairs | {"boxes": [{"field_path": "line_items[0].amount", "bbox": [x, y, w, h]}]}, fractions of the page, origin top left, one box per printed line of each quote |

*Valid output*
```
valid(f) = 1 if the output fits the output schema, its segments cover every page once in order, and each data object validates against its type's schema, otherwise 0
```

*Split*

A predicted segment matches a true segment when it has exactly the same pages.
```
split(f) = 2 · matched_segments / (predicted_segments + true_segments)
```

*Type*
```
type(f) = matched segments with the right type / true segments
```

*Fields*

Values are compared inside matched segments of the right type, after normalisation. value_F1 counts a value as correct when it equals the true value. box_F1 also needs a citation box that overlaps an accepted box with IoU 0.5 or more on the right page, and a value printed over several lines needs every line covered. page_F1 needs a citation on the right page. Boxes are x, y, width and height as fractions of the page, origin top left, pages counted from 1 across the file. A file with no values to fill scores 1.
```
fields(f) = 0.5 · value_F1(f) + 0.3 · box_F1(f) + 0.2 · page_F1(f)
```

*File score*
```
item_score(f) = valid(f) · (0.15 · split(f) + 0.15 · type(f) + 0.70 · fields(f))
pass(f) = 1 if item_score(f) ≥ θ_sys, with θ_sys = 0.70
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

Only slm items come with a twin; system items have none.

**Conditions to be ranked**

Baseline: `microtensor-archive/mt_slm_doc_parse-4b-general` at `4e73bc94c00a`

| Condition | Metric | Parameters | Passes when | Pools |
|---|---|---|---|---|
| `hallucination` | `page_parsing.invented_char_share` | none | measured ≤ 0.03 | slm |
| `no_looping` | `page_parsing.looped` | none | measured ≤ 0.02 | slm |
| `valid_markdown` | `page_parsing.invalid_pages` | none | measured ≤ 0.03 | slm |
| `token_cap` | `page_parsing.capped_pages` | none | measured ≤ 0.03 | slm |
| `beats_its_base` | `page_parsing.lb_over_declared_base` | none | measured > 0 | slm |
| `no_category_regression` | `page_parsing.worst_category_gap` | none | measured ≥ -0.02 | slm |
| `boxes_present` | `page_parsing.box_coverage` | none | measured ≥ 0.9 | slm |
| `schema_valid` | `doc_extraction.invalid_outputs` | none | measured ≤ 0.1 | system |
| `split_accuracy` | `doc_extraction.split_f1` | none | measured ≥ 0.7 | system |
| `type_accuracy` | `doc_extraction.type_accuracy` | none | measured ≥ 0.7 | system |
| `field_values` | `doc_extraction.value_f1` | none | measured ≥ 0.5 | system |
| `page_grounding` | `doc_extraction.page_f1` | none | measured ≥ 0.5 | system |
| `box_grounding` | `doc_extraction.box_f1` | none | measured ≥ 0.3 | system |
| `unsupported_values` | `doc_extraction.unsupported_values` | none | measured ≤ 0.1 | system |
| `not_a_copy` | `copy_overlap` | none | measured < 0.9 | all |

```
target = reference × ratio + margin
ranked in a pool = every condition that gates the pool passes, each measured on the items the submission was scored on and, against the baseline, on the same items
```

Ranked among the submissions that pass, in the specialist model pool: `page_parsing.bootstrap_lb` with resamples = 1000, percentile = 5, highest first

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

| Output match | Champion |
|---|---|
| the coordinator runs every past winner on the new exam alongside the entries; an entry whose specialist output is identical to another miner's past winner's on 90% or more of the items is a copy and scores 0 for the round | the previous winner, microtensor-archive/mt_slm_doc_parse-4b-general at revision 4e73bc94c00a3e783a235b307e83b1b633b6faa6, runs on the new exam as the bar for promotion; the round pays the best eligible entry either way; the winner is promoted to serve customers only when its lower bound beats the champion's entry score on the same exam by 0.02 and it passes the outside checks; otherwise the champion keeps serving |

| Penalties | Relay allowance |
|---|---|
| an exact or near copy, the first time, scores 0 for the round; an entry derived from another miner's past winner that does not beat it by 0.02 is not eligible to win; repeat copying bans the miner for 3 rounds after the subnet owner's review; forged or edited transcripts ban every hotkey of the miner's coldkey permanently; every penalty shows on the submission page with the rule, the evidence and the appeal route | $5 per miner per epoch |

| Entries | Grading |
|---|---|
| one per coldkey per epoch; the earliest commit keeps it and a later entry from another hotkey of the same coldkey is refused | pure CPU on the validator with the public scorer; every pass line, tolerance and condition threshold is fixed in this file before the commit window opens |

| Fee | Declared base |
|---|---|
| none: submissions are free | every entry names its base in the model card's base_model: Qwen/Qwen3.5-4B at the pinned revision, or MT-Parse-1 at microtensor-archive/mt_slm_doc_parse-4b-general revision 4e73bc94, open to everyone with no access request; other open models of 4B or less only when listed before commits open; provenance is checked against the declared base, and its score on the same exam is the bar for beats_its_base |

| Past winners | Excluded models |
|---|---|
| MT-Parse-1 is a starting point, not an entry: its weights, or any past winner's, submitted unchanged score 0 for every miner, including the one that trained it, whatever the Own models row says; an entry built on MT-Parse-1 declares it as its base, is checked under Derived from a past winner instead of Near copy, is ranked only when its lower bound beats MT-Parse-1's score on the same exam, and can win only when it beats MT-Parse-1 by 0.02 | any OCRia model, fine tune of one or training on its outputs is refused, as is any model whose licence forbids this use |

| Required files | Architecture |
|---|---|
| README.md with a model card, LICENSE, config.json, tokenizer.json, tokenizer_config.json, preprocessor_config.json and chat_template.jinja; checked when the entry comes in and again by validators | the exact config of the declared base, vision tower included; every tensor name and shape equal to it, with the same parameter count; bf16 safetensors only; checked when the entry comes in and again by validators |

| Identical entries | Signed timings |
|---|---|
| an entry whose specialist output is identical to another entry's on 90% or more of the items scores 0; the earliest commit keeps its score | the coordinator's spot check result carries the matching rule and the time to first token and time per output token of every checked call inside its signed record; timings are never entered by hand |

| Rerun | Escalation receipts |
|---|---|
| any spot check mismatch reruns the whole transcript; outputs edited after generation are banned like a spot check failure, while hardware drift is not | every frontier call in a transcript needs a matching relay receipt; a transcript with an unmatched call is refused |

| Exam | Categories |
|---|---|
| 300 original pages from at least 150 unpublished files, one twin per page rendered from the same source in another way, 20 tables that run across two pages counted inside the 300, and 15% of pages not in English, spread across categories; a new exam every round, with no source file from an earlier round | tables 25%<br>text and reading order 15%<br>charts 12%<br>forms 12%<br>math 10%<br>scans and handwriting 10%<br>formatting 8%<br>diagrams and mixed layouts 8% |

| Source mix | Calibration |
|---|---|
| generated pages and public documents, split per category: tables 50/50<br>text and reading order 30/70<br>charts 70/30<br>forms 50/50<br>math 30/70<br>scans and handwriting 40/60<br>formatting 70/30<br>diagrams and mixed layouts 50/50; no customer data and no document a miner could have received from us | before sealing, MT-Parse-1 must pass 40% to 60% of the draft exam's pages, with no category mean above 0.8 or below 0.1; the results for MT-Parse-1 and Qwen/Qwen3.5-4B are published with the arena as baselines |

| Release | Samples |
|---|---|
| exam inputs are released after the reveals end; the exam pages, the reference answers and the page generator are never published | 10 pages built the same way as the exam but not used in it are published with the arena |

| Full system pool | Outside checks |
|---|---|
| scored only if the reference run has answers for every file before the commit window opens; otherwise it is announced before commits open that only the specialist pool counts | after settlement the winner and MT-Parse-1 run on public parsing benchmarks, real documents, invented text, speed and cost, with the same prompt, 1,280 px pages, greedy decoding and 8,192 tokens |

| Promotion | Computed cost |
|---|---|
| the winner becomes MT-Parse-2 and the served parser only when its lower bound beats MT-Parse-1's entry score on the same exam by 0.02 and it passes the outside checks; otherwise MT-Parse-1 stays the served parser and the champion | bytes per weight bf16 2; no cap per item |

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
