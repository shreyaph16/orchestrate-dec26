# Campaign-planning agent

Recommends which ads to fund, where to run them and how to split each client's budget, within the
client's eligibility rules, caps and secondary-metric limit. Unsupported money stays unallocated. An
evaluator reviews every plan for evidence, reasoning and decision.

## How to run (for evaluators)

### 1. Requirements

- Python 3.10 or newer
- `ffmpeg` for sampling video frames. If it is not on the PATH, the copy bundled with the
  `imageio-ffmpeg` package (installed by `requirements.txt`) is used. `ffprobe` is not needed.
- The kickoff `dataset/` folder, unchanged

Place this `code/` folder next to `dataset/`, as in the challenge repository:

```text
<repo root>/
├── dataset/        kickoff inputs (CSVs, SQLite files, media/)
├── code/           this solution
└── output.csv      written by the run
```

The run can start from any working directory. It looks for the kickoff files in `dataset/` next to
the repository, next to `code/` or in the current directory. If the folders are laid out differently,
set `CAMPAIGN_AGENT_DATASET=/path/to/dataset`, and optionally `CAMPAIGN_AGENT_OUTPUT=/path/to/output.csv`.
A missing folder or file stops the run with a message listing where it looked, before anything is
written.

### 2. Install

From the repository root:

```bash
pip install -r code/requirements.txt
```

### 3. Add an API key (Google Gemini or Anthropic)

Set the key in `code/config.py`. Do not commit it.

```python
api_key = "your-key"
provider = "auto"      # or "gemini" / "anthropic" to force the backend
backup_api_key = ""    # optional: a key for the OTHER provider, used when the main one is rate limited
```

Or use environment variables: `CAMPAIGN_AGENT_API_KEY` (with `CAMPAIGN_AGENT_PROVIDER`), or
`GEMINI_API_KEY`, `GOOGLE_API_KEY` or `ANTHROPIC_API_KEY`.

How the backend is chosen (`code/agent/backends/__init__.py`):

| Key | Backend |
|---|---|
| Starts with `AIza` or `AQ.` (Google keys), or comes from `GEMINI_API_KEY` / `GOOGLE_API_KEY` | Gemini |
| Starts with `sk-ant-` | Anthropic |
| Any other format | Checked against Gemini's free model list. If Gemini rejects it, the run stops and asks you to set `provider` |

- A key in `config.api_key` takes priority over every environment variable. An `ANTHROPIC_API_KEY` left
  in your shell is never used in place of a Gemini key.
- A key is sent to Anthropic only if it is an Anthropic key, or if `provider = "anthropic"` is set.
- The first line of every run names the backend, where the key came from and which models were chosen.
- The run then checks the key with one small call before it processes any request. If the key does not
  work, it stops with the provider's error message and writes nothing.
- Gemini models come from `config.MODELS["gemini"]`; models your key cannot access are skipped.
  To pin the main provider's models, set `CAMPAIGN_AGENT_MODEL_SMALL` and `CAMPAIGN_AGENT_MODEL_LARGE`.
- `backup_api_key` (or `CAMPAIGN_AGENT_BACKUP_API_KEY`) is optional. It must be a key for the other
  provider. A second key for the same provider is ignored, because that provider's limits are per
  project, so it adds no capacity.

Without a key the agent still runs end to end. The model steps then use deterministic rules and
templates, and the evaluator marks what it could not verify, such as creative requirements that need
vision.

To check backend selection without a real key, and to run the whole agent through the Gemini backend
with a stand-in client:

```bash
python3 code/tests/test_backends.py
```

To check the handling of 429, 503, quota and timeout errors, with simulated failures on both providers:

```bash
python3 code/tests/test_rate_limits.py
```

To check answer validation, combined calls, checkpoint resume (after Ctrl+C and after a pause), a
missing ffmpeg, missing media files and a missing dataset:

```bash
python3 code/tests/test_resilience.py
```

### 4. Reproduce `output.csv` (the 500 scored requests)

```bash
python3 code/main.py
```

This writes `output.csv` at the repository root, one row per `case_id`, with the exact header from
`dataset/output.csv`. Per-case traces go to `code/traces/scored/traces.jsonl` and run usage to
`code/traces/scored/usage.json`.

| Option | Default | Effect |
|---|---|---|
| `--batch-size N` | 12 | Requests processed and checkpointed together |
| `--workers N` | 4 | Requests prepared in parallel within a batch |
| `--fresh` | off | Ignore the checkpoint and run every request again |
| `--cases a,b` / `--limit N` | all | Run only some requests (the output then has only those rows) |

**Resuming.** Each finished request is saved to `code/traces/<run>/checkpoint.jsonl` as soon as its
batch is done. If a run stops (Ctrl+C, a crash, or a provider that stays rate limited), run the same
command again: finished requests are not run again, and saved model answers are reused. A saved
request is reused only if the request, the agent's code and the mode (with or without a key) are
unchanged. `output.csv` is still written with every row when a run stops early. Requests that were
not finished get a rules-only plan marked provisional, and the next run redoes them.

Exit codes: `0` done; `2` key, dataset or startup problem (nothing written); `3` paused because no
model could answer (output written, provisional rows remain, run again later); `130` interrupted.

### 5. Evaluate the run

```bash
python3 code/evaluation/main.py
```

This writes:

- `code/evaluation/evaluation.md`: one verdict per scored `case_id` (PASS, PARTIAL or FAIL), with the
  checks that failed
- `code/evaluation/usage_report.md`: providers, models, call counts, tokens and estimated cost for the
  run and the evaluator

Add `--no-judge` to skip the model-based claim checker and run only the deterministic checks.

### 6. Optional: check against the worked samples

```bash
python3 code/main.py --input sample
```

```bash
python3 code/evaluation/main.py --run sample
```

This runs the 37 sample requests and compares them with `dataset/sample_output.csv`: allocations,
unallocated budget, decision metrics, evidence citations and comparisons. The report goes to
`code/evaluation/evaluation_sample.md`, and its usage to `code/evaluation/usage_report_sample.md`. To run a few cases only, add `--cases case_01,case_02`.

### Fewer model calls

Model steps are combined, and every answer is checked before it is used:

| Step | Calls |
|---|---|
| Reading requests | One warm-up pass over all distinct request texts, 8 per call |
| Classifying record notes | One warm-up pass over every distinct note the requests can reach, 25 per call |
| Placement requirements | One call per request for all its (ad, requirement) pairs |
| Describing an ad's images or video | One call per media set, saved for every later run |
| Writing plans | 3 plans per call |

Measured on the 37 samples with a stand-in client: 22 model calls for 86 model steps. A full scored
run needs a few hundred calls rather than about 1,400.

**Caching.** Each item's answer is saved on its own (`code/cache/items/`), keyed by the prompt, the
schema and the item, so the same input in another batch, alone, or in a later run makes no call.

**Validation.** Every answer is parsed and checked against its JSON schema before it is used or
saved. Small slips are normalized: code fences, unknown keys, numbers or true/false sent as text, an
enum value in the wrong letter case. An answer that is still wrong is not saved, and the next model
is asked. In a combined answer, items that are missing or invalid are asked again one by one.

**Code does the arithmetic.** Allocations, metrics, caps, secondary-limit checks, test costs and
dates are computed in Python and checked by the validator. Models only read text, look at media and
write prose, and code fills every number in the prose fields.

### Rate limits (429), overload (503) and quotas

Each model tier has an ordered list of models: the main key's models, then the backup key's models.
The run prints both lists at startup, for example:

```text
small models: gemini-3.8-flash → gemini-3-flash-preview → gemini-2.5-flash → gemini-2.5-flash-lite → claude-haiku-5-5
large models: gemini-3.1-pro-preview → gemini-3.8-flash → gemini-2.5-pro → gemini-2.5-flash → claude-opus-5-5
pacing: gemini 10/min per model | waits at most 300s per call before pausing
```

- **Pacing:** each model gets at most 10 requests a minute on Gemini, or 50 on Anthropic. This avoids
  bursts that trigger 429s. After a 429, that model's pace halves until its calls succeed again. Set
  `CAMPAIGN_AGENT_RPM` to change the pace (`0` turns pacing off, for example on a paid key).
- **429 (rate limited):** the model rests for the delay the provider asks for (Google sends one), and
  the next model answers at once. Repeated 429s back off exponentially: 10s, 20s, 40s, up to 2 min.
- **503 or 529 (overloaded), server errors and timeouts:** the model rests for 5s, then 10s, 20s, up
  to 2 min, with jitter, and the next model answers.
- **Quota used up:** the first report rests the model for 15 minutes. A second report drops it for the
  run, so one misread per-minute limit cannot remove a model.
- **When no model can answer:** if every model stays unavailable for longer than 5 minutes
  (`CAMPAIGN_AGENT_MAX_WAIT`), or every model is out, the run **pauses** instead of waiting for hours
  or filling hundreds of steps with rules:
  - finished requests stay in the checkpoint;
  - unfinished requests get provisional rules-only plans, so `output.csv` is complete;
  - the run exits with code 3.
  Run the same command later to continue.
- The lists set the quality floor. Plan writing and ad inspection only use the `large` list, which
  has no lite models.
- If the main key does not work, or every model already reports its quota used up, the run stops at
  startup before writing anything. A backup key that does not work is dropped with a notice.

While it runs, the agent prints a `warm-up:` line for each warm-up pass, and a `progress:` line after
each batch. It prints a `[models]` line when a model rests, switches, runs out of quota or gives an
invalid answer. The final line counts final and provisional plans.

Each case's trace (`code/traces/<run>/traces.jsonl`, field `model_calls`) records whether each step
was answered by a model, a saved answer, or the rules, and why. `usage_report.md` lists failovers per
model, invalid answers and fallbacks per step, summed over resumed sessions. `evaluation.md` counts
the requests that had a fallback.

### Reproducibility, cost and time

- **Caching:** every validated model answer is saved under `code/cache/`: whole calls in `llm/`, single
  items in `items/`, and media descriptions in `vision/`. Rerunning with the cache present is
  deterministic and makes no new paid calls. Delete `code/cache/` to force fresh calls.
- **Determinism:** allocations, metrics, caps and limit checks are computed by code. With the same
  cache, they do not change between runs. Without a cache, wording may vary between model calls, but
  the validator applies the same budget, cap and limit checks to every plan.
- **Time:** without a key a full run takes about a second. With a key, time depends on the provider's
  rate limits.
- **Cost:** `usage_report.md` gives the measured tokens and cost of the run.

### Troubleshooting

| Symptom | Fix |
|---|---|
| `The gemini/anthropic backend rejected the key` | Check the key. If the backend is wrong, set `provider` in `code/config.py` |
| `Could not tell which provider the key … belongs to` | Set `provider = "gemini"` (or `"anthropic"`) in `code/config.py` |
| A Gemini model is not found | It is skipped automatically. To pin one, use `CAMPAIGN_AGENT_MODEL_SMALL` and `CAMPAIGN_AGENT_MODEL_LARGE` |
| Many `[models] … rate limited (429)` lines | Expected on low quotas: the next model answers. Lower `--workers`, add `backup_api_key`, or rerun later to fill in fallback steps |
| `no small/large model can answer (… quota used up)` at startup | Daily quota is spent: wait for the reset, add `backup_api_key` for the other provider, or use a paid key |
| `backup key … ignored` | The backup key must be for the other provider, and a main key must be set |
| `Kickoff dataset not found: …` | Put `dataset/` next to `code/`, or set `CAMPAIGN_AGENT_DATASET` to it. The message lists where it looked |
| Videos not described | Install ffmpeg, or `pip install imageio-ffmpeg`. Without either, video requirement checks are marked unverified |
| `pausing model calls: …` and exit code 3 | The provider stayed unavailable. Run the same command later; finished requests are kept |
| A run was stopped with Ctrl+C | Run the same command again; it resumes from the checkpoint. Add `--fresh` to start over |
| Evaluator says `traces.jsonl` is missing | Run `python3 code/main.py` (or `--input sample`) first |

## How it works

| Step | Module | Who decides |
|---|---|---|
| Retrieve brief, scopes, deliveries, reports, limits, A/B arms, video segments; tag each record visible / pending / after cutoff / not yet effective | `agent/data.py` | code |
| Parse the request: CSV columns as given; question rules (minimum outcomes, shared caps, contribution terms, all-or-nothing bookings, test prices and dates, requested deliverables) | `agent/spec.py` | model (regex fallback) |
| Judge free-text notes once per distinct text: measurement notes, limit versions and terms, A/B assignment contamination | `agent/classify.py` | model (keyword fallback) |
| Primary and secondary metrics per (scope, ad), pooling deliveries, pending/unavailable status | `agent/metrics.py` | code |
| Inspect served creative (images, sampled video frames), check placement requirements, video-segment engagement | `agent/creative.py` | model (vision), cached per media file |
| Allocate: greedy over eligible, limit-passing pairs in objective order, capped by ad limit, scope room, shared cap, capacity and budget; all-or-nothing alternatives projected and compared | `agent/allocator.py` | code |
| Analyze completed A/B arms; cost and timing of a proposed test | `agent/comparisons.py` | code |
| Rationale, findings, test design and creative recommendations from the computed fact sheet | `agent/writer.py` | model (template fallback) |
| Validate schema, budget, caps, eligibility, limit, citations and rationale numbers | `agent/validator.py` | code |

Model outputs are cached by request content under `code/cache/`, so reruns are deterministic and free.
Traces for every case go to `code/traces/<run>/traces.jsonl`.

## Evaluation

`code/evaluation/main.py` reviews each case's trace and output for evidence (right records, cutoff
respected, citations exist), reasoning (metrics recompute, comparisons and tests well formed, cost and
timing when priced, cited creative details) and decision (budget, eligibility, caps, secondary limit).
On the sample run it also measures agreement with the worked plans. With a key, a model judge checks
prose claims against the evidence.
