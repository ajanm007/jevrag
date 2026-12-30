# v0.3 suite results: provenance

These files back the v0.3 rows in the top-level README ("Results at a glance").
They are **generated outputs**, committed so the README's numbers can be
checked without re-running anything paid. The per-question result files they
were generated from are **not** committed: the HotpotQA rows derive from a
private research checkout, and the MuSiQue and 2Wiki rows carry licensed
dataset text. Their identity is recorded below by SHA-256.

## What is here

| file | what it is |
|---|---|
| `suite_tables.md` | `scripts/suite_table.py` over the three result files: per arm and split, n, EM, coverage, both risk readings, AURC, ECE, rounds, Jev dollars |
| `shift_hotpotqa_source.md` | `scripts/shift_test.py` with HotpotQA as the calibration source and MuSiQue and 2Wiki as targets |
| `shift_twowiki_source.md` | the reverse direction: 2Wiki as the source, HotpotQA and MuSiQue as targets |
| `answer_abstain_n300_summary.json` | aggregate metrics of `scripts/eval_answer_abstain_backends.py --n 300` (Jev vs logprob, HotpotQA validation split, first 300 questions in file order); aggregates only, no question text |

## Source result files (not committed)

| file | question/arm rows | SHA-256 |
|---|---|---|
| `hotpotqa_halted_n98.jsonl` | 594 (150 calibrate + 98 report questions) | `6bcb0e0bd11ea712fad50efa08fbf563b83c254bb61a19ed295ff0e31d3df42d` |
| `musique_halted_n111.jsonl` | 633 (150 calibrate + 111 report questions) | `c351f9835609936ab664a7f84a3eb91212362c57bafb3f1788557c875a24da07` |
| `twowiki_n150.jsonl` | 750 (150 calibrate + 150 report questions) | `a22bc524ca8b57ac8e56443ec0812e45340aaebbeb6a44aa7b83f05c25e6b067` |

All three came from `scripts/run_suite.py --with-crc --limit 150` (generator
`openai/gpt-4o-mini` via OpenRouter, CRC alpha 0.3), run on Kaggle in October
2026. The HotpotQA and MuSiQue runs were halted when the generator account ran
out of credit; the runner fails closed, so every row kept is complete, but the
report halves stop at 98 and 111 questions. Their `.trace.json` files predate
the halt (they are checkpoint traces), which is why `suite_tables.md` rebuilds
the CRC threshold from the calibrate rows and says so in its notes column.

## Cost accounting correction

The original v0.3 table is preserved as the historical artifact, not a
corrected invoice or cost comparison. In the original code, the fixed arm
added generator **prompt** tokens to `jev_input_tokens` and then the suite
priced that mixed field at the Jev rate. The gated arm counted only Jev
decision tokens in the same field. Therefore the table's fixed-arm dollar
cells and the previously reported −29% / −2% / +11% deltas are not valid
Jev-only comparisons. They must not be cited as cost evidence. This does not
change the recorded outcomes or counts of retrieval rounds.

No original rows were available for this correction; no values have been
invented or retroactively overwritten. With the exact files (hashes above),
the historical fixed-arm Jev tokens can be recovered from the complete
`selection.rounds[].jev_input_tokens` trace. The difference from the old
mixed field is the recorded generator input usage, when positive. For the
legacy gated arm the Jev field was already separate and the positive
`stage.gen_toks` value records generator input tokens. Legacy rows did not
preserve generator output tokens or provider billing; a zero legacy generator
count may also mean unavailable usage. A complete end-to-end dollar
comparison cannot be reconstructed from the committed aggregates.

The current runner writes `generator_usage` (input/output counts, null for
unknown) separately and labels its dollar cells as **estimated Jev-only USD**
at the stated historical rate. The current table tool can recover old fixed
Jev attribution from its trace, or prints n/a when incomplete. It does not
guess generator rates or total billed cost. New records carry an accounting
schema identifier and cannot silently append to old-schema experiments.
Keep the old JSONL and table unchanged; use a new prefix for fresh runs.

## CRC key parity correction

The original live CRC adapter hashed question text; calibration and offline
shift replay hashed question IDs. At a tied confidence boundary, the same
raw score could therefore pass one rule and fail the other. For the original
two-decimal confidence scores, the direct key-dependent difference is confined
to rows at the raw confidence of the calibrated cutoff, not scores in other
quantized bins (the decision-space threshold includes sub-bin jitter). This
does not bound the downstream impact: a changed stopping decision can alter
subsequent evidence and generated answers. This is distinct from the earlier
rank/value tie inflation bug and the cost accounting issue.

Current source binds the stable question ID locally to both CRC-wrapped
joints for each query; no ID is added to model requests. Offline regressions
exercise held-out synthetic tied scores through shared and per-question
pipeline contexts and compare the outcomes and stopping rounds with the
ID-keyed replay. These are implementation parity tests, not new empirical
validation of CRC or accuracy.

New suite result headers and CRC traces carry `question-id-v1`; the
runner refuses to resume results with a missing/different key scheme even
when their calibration hash is identical. Calibration hashes themselves are
unchanged so old offline readouts remain interpretable.

The committed tables remain historical artifacts. The raw per-question
files listed above were not available for this fix, and no paid experiments
were run. The historical live decision readout can still describe what was
served, but it is not a replay of the corrected live policy; changing
sufficiency stopping could also change evidence and generated answers.
Do not retroactively reinterpret its CRC results as measurements of the
new policy. Generate a fresh result prefix to measure the repaired pipeline.

## Regenerating

With the original source files, the current reporter will regenerate the
risk/round counts and **correctly attribute** recoverable Jev costs; its
new cost columns intentionally differ from the original table.

```bash
python scripts/suite_table.py hotpotqa_halted_n98.jsonl musique_halted_n111.jsonl twowiki_n150.jsonl
python scripts/shift_test.py --source hotpotqa_halted_n98.jsonl \
    --targets musique_halted_n111.jsonl twowiki_n150.jsonl
python scripts/shift_test.py --source twowiki_n150.jsonl \
    --targets hotpotqa_halted_n98.jsonl musique_halted_n111.jsonl
```

See the top-level README for what these numbers do and do not show, and
`docs/suite_records_contract.md` for the file formats.
