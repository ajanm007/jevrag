# JevRAG fresh evidence: paired pilot (pre-run)

**Status: offline preparation only.** No live model, Jev, GPU or paid requests were made. The checked-in manifests freeze **160 unique questions within this experiment**, not a claim that they were unseen by pretrained models or absent from all previous JevRAG experiments. Historical raw records are unavailable, so overlap with older experiments cannot be ruled out. This is a new measurement protocol, not a new performance result. The unrelated causal-receipts 2Wiki experiment remains on hold.

## Question

Does decision-native early stopping plus post-answer abstention reduce *total* inference cost or latency at a useful level of served accuracy, relative to a matched fixed-round pipeline, across generator families and tasks?

| Dataset | Source | Calibration / report | Grid |
|---|---|---:|---|
| 2WikiMultihopQA (dev) | [Ho et al. 2020](https://aclanthology.org/2020.coling-main.580/), [pinned author snapshot](https://huggingface.co/datasets/xanhho/2WikiMultihopQA/tree/612bc5039a457880d9e7d84c3b0a4cf154b70e4f) (Apache-2.0) | 30 / 50 | k=2, cap=12 |
| MuSiQue answerable dev | [Trivedi et al. 2022](https://aclanthology.org/2022.tacl-1.31/), [pinned mirror](https://huggingface.co/datasets/dgslibisey/MuSiQue/tree/c8f4f8c9465fb69d31a8eae894c3fd509c4ca321), [upstream](https://github.com/stonybrooknlp/musique) (CC BY 4.0) | 30 / 50 | k=3, cap=18 |

The normalizers and suite writer are the existing JevRAG code. Eligible questions must have answers and resolvable supporting paragraphs. Exact normalized-text duplicates are removed before proportional stratification by question type (2Wiki) or hop count (MuSiQue), seed 20261231. The two splits are disjoint by canonical ID and normalized text; not guaranteed entity-disjoint or free of semantic near-duplicates. The manifests record supporting-title overlap (2Wiki: 0 shared of 74 calibration and 122 report unique titles; MuSiQue: 5 shared of 77 and 114), not a complete entity-leakage audit. The local pinned input bytes, eligible counts, split IDs and normalized output hashes are recorded in the two manifests. No benchmark text or answer key is committed.

## Arms, model candidates, and freeze

* **Fixed:** three rounds of BM25 with Jev context-selection, same generator, no early stop or answer abstention. (A matched controller baseline, **not plain ungated RAG**.)
* **Gated:** same BM25, context selection, generator prompt and caps, maximum three rounds, default sufficiency threshold explicitly frozen at 0.7 (source `DEFAULT_THRESHOLD` in base commit e713ea5; file SHA in `plan`). Its prior tuning provenance and possible historical overlap are not fully documented. Calibrate only the **post-generation abstention** joint from all 30 gated calibration predictions using the repo's canonical-ID CRC path at alpha 0.3; no report labels influence the rule. Persist the exact decision-space threshold and calibration accepted count/coverage before report; a zero- or full-coverage calibration stops the cell without running any held-out item. Both arms run the calibration questions to measure overhead. A finite pilot cannot establish a realized risk guarantee, nor justify a shift claim. No CRC claim about the adaptive retrieval chain.
* For the next paper-scale experiment, ordinary fixed BM25 with **no Jev selection** and a matched-coverage retrieval-only/logprob gate are necessary additional baselines. This two-arm pilot isolates early-stop/abstention and does not establish superiority over ordinary RAG.
* Suggested two generator families, verified repository revisions (not executed, not a claim of hosted availability): [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28) and [Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3/tree/c170c708c41dac9275d15a8fff4eca08d52bab71). Before a live run, independently freeze the execution backend, precise weights/quantization or provider model snapshot, exact Jev version (not `jev-latest`), decoding (temperature 0, max generated tokens 32 proposed), context recipe, runtime versions, hardware or provider routing, and budget. The adapter must log actual returned model IDs. If the provider cannot pin/attest a model, disclose and do not pass it off as the pinned open-weight version.
* Shared frozen generator prompt, 1,000 characters per passage; all retrieved passages are included (up to 9 at MuSiQue round 3, 9,016 characters including separators). Exceeding that maximum fails before dispatch rather than cutting off later passages. Both arms use the same per-passage truncation, which can still omit support inside a long passage. Each result records exact IDs supplied, received/sent/omitted/truncated counts, supporting paragraphs retrieved, not retrieved and truncated, and per-round exact paragraph IDs. The title and paragraph text are serialized, not supporting IDs or gold labels. A truncated supporting paragraph is a possible information loss, not proof that a particular supporting sentence was cut. Separate cache/config/index for each question-arm; in-arm selection memoization allowed. No cache-hit free ride across arms. Paired order is randomized deterministically per dataset, family and split; calibration completes before report.

## Measurement and decision

Each cell runs 80 questions × 2 arms; two datasets × two families = **640 question-arm executions**, **not 640 provider requests**. One generation per pair on successful runs plus multiple decision calls. The ledger records a logical start before dispatch and finish (success/error, stage, latency, reported model and request ID, input/output tokens, actual billed USD if verified, visible transport attempts). A missing finish indicates interruption. Missing provider billing or token reporting remains null, not zero; Jev's current historical inferred price is *not* an invoice. SDK-internal retries may not be observable; adapter must disable or account for them before an economic claim. No silent retries/fallback. A bounded logical-attempt cap stops before dispatch; the fixture runner stops after any failed pair (including cap), leaves logs, and never presents partial results as a complete comparison. For a paid future run, add a separately approved provider-side monetary cap/credit limit, since logical calls alone are not a hard dollar limit.

Primary outcome per cell: **served-correct per intended question** (gated minus fixed). Secondary diagnostics at the frozen threshold: all-question coverage, served EM, marginal risk (wrong served / intended questions), served-correct and served F1 per intended question (abstention contributes zero), error count, total query wall latency from fresh client/context through answer and check, actual billed USD where **all** attempts are accounted, cost per served correct, stage-wise calls/latency and separated token usage. Report calibration overhead separately; amortization must state the assumed report volume. Paired 2,000-draw question bootstrap (seed 20261231), 95% percentile intervals for differences. With n=50 and roughly 20% discordant pairs, the approximate 95% sampling half-width of a paired difference is ~12 percentage points. This is a direction check, not a noninferiority test; the former 5 pp margin is too narrow to resolve. Do not pool cells or claim significance from a single n=50 cell. No missing rows, duplicates, altered split hashes, incomplete calibration, mismatched calibration SHA, or unmatched call ledger may masquerade as a completed report.

**Preregistered pilot decision proposal (needs Vero review before any live run):**
- Stop before report if calibration is incomplete or all/no-abstain, the model cannot be pinned, or the attempt ledger is not auditable. Missing actual billing precludes a dollar-savings claim; do not use estimated Jev-only prices as total billing.
- For a promising follow-up, require coverage at least 70% and the lower endpoint of the 95% paired bootstrap interval for the served-correct delta above −15 percentage points, plus both lower measured total cost per served correct **and** lower query wall time in at least 3/4 cells. Report the direction of cost and latency separately, including uncertainty. This is a deliberately loose screening floor for whether a larger paper-scale study is worth planning, not a claim of statistical noninferiority. Missing billing prevents an economic go; latency-only findings remain descriptive. A failed/inconclusive condition can be reported honestly. Any threshold changes require a new calibration/report cohort, not retuning on report.
- If costs are not verified, latency/quality observations may still be reported, with billing **unknown**, but no cost claim. If both arms largely saturate candidate pools and later rounds add no evidence, diagnose degeneracy and pre-register a new experiment instead of claiming savings from redundant work.

## Reproduce offline

```bash
python -m pip install -e '.[test]' pyarrow
python scripts/fresh_eval.py plan
python scripts/fresh_eval.py fixture --out /tmp/jevrag-fresh-fixture
pytest tests/test_fresh_eval.py -q
```

`fixture` uses 8 synthetic questions, actual BM25/pipeline code, deterministic stub decisions and synthetic generation, not a model benchmark. It emits call starts/finishes, row outcomes, calibration rule/coverage and the paired summary. No keys, external calls or GPU. `prepare` reads *local* pinned files, rejects a source SHA mismatch, and emits new records/manifest files without overwriting them:

```bash
python scripts/fresh_eval.py prepare --dataset twowiki --raw /path/to/dev.parquet \
  --records /tmp/2wiki-records.jsonl --manifest /tmp/2wiki-manifest.json
python scripts/fresh_eval.py prepare --dataset musique --raw /path/to/musique_ans_v1.0_dev.jsonl \
  --records /tmp/musique-records.jsonl --manifest /tmp/musique-manifest.json
```

Download those files from the pinned source links above, not a mutable branch. Compare generated manifests with the checked-in manifests. `verified_rows()` checks source and records hashes and split IDs. The existing harness is not changed.

### Before live work (separate owner approval)

The runner's `Backend` factory/decision interface and frozen prompt are ready for a reviewed provider adapter; **no live CLI or credentials lookup is exposed**. Bind the exact approved model versions, validate frozen inputs with `verified_rows()`, supply independent backend instances and ledger, persist calibration_file before entering report, preserve failure/usage provenance, record runtime/dependency/code hashes, and run a tiny approved calibration-only smoke to check actual usage and budget. Do not run report items or make paid/GPU calls until Anmol approves the specific spend and Vero reviews the adapter. The fixture demonstrates orchestration, not endpoint compatibility or model capability.
