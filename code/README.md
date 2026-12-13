# Campaign-planning agent

Recommends which ads to fund, where to run them and how to split each client's budget, within the
client's eligibility rules, caps and secondary-metric limit. Unsupported money stays unallocated. An
evaluator reviews every plan for evidence, reasoning and decision.

## How to run (for evaluators)

### 1. Requirements

- Python 3.10 or newer
- `ffmpeg` and `ffprobe` on the PATH (used to sample video frames for creative inspection)
- The kickoff `dataset/` folder, unchanged

Place this `code/` folder next to `dataset/`, as in the challenge repository:

```text
<repo root>/
├── dataset/        kickoff inputs (CSVs, SQLite files, media/)
├── code/           this solution
└── output.csv      written by the run
```

If the folders are laid out differently, set `CAMPAIGN_AGENT_DATASET=/path/to/dataset`, and optionally
`CAMPAIGN_AGENT_OUTPUT=/path/to/output.csv`.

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

### 4. Reproduce `output.csv` (the 500 scored requests)

```bash
python3 code/main.py
```

This writes `output.csv` at the repository root, one row per `case_id`, with the exact header from
`dataset/output.csv`. Per-case traces go to `code/traces/scored/traces.jsonl` and run usage to
`code/traces/scored/usage.json`. Use `--workers N` to set parallel requests (default 4).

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
`code/evaluation/evaluation_sample.md`, and its usage to `code/evaluation/usage_report_sample.md`. To run a few cases only, add `--cases case_01,case_02`. This replaces the previous run's files in `code/traces/<run>/`.

### Rate limits (429), overload (503) and quotas

Each model tier has an ordered list of models: the main key's models, then the backup key's models.
The run prints both lists at startup, for example:

```text
small models: gemini-3.8-flash → gemini-3-flash-preview → gemini-2.5-flash → gemini-2.5-flash-lite → claude-haiku-5-5
large models: gemini-3.1-pro-preview → gemini-3.8-flash → gemini-2.5-pro → gemini-2.5-flash → claude-opus-5-5
```

- Each model has its own rate limits, so the list adds capacity. Calls go to the first model that is
  not resting.
- **429 (rate limited):** that model rests for the delay the provider asks for (Google sends one), and
  the next model answers the call at once.
- **503 or 529 (overloaded), server errors and timeouts:** the model rests for 5 seconds, doubling on
  repeated failures up to 2 minutes, and the next model answers.
- **Daily quota or spend limit used up:** the model is dropped for the rest of the run.
- The agent only waits when every model in the list is resting, and for at most 5 minutes per call
  (`CAMPAIGN_AGENT_MAX_WAIT`, in seconds).
- After that, or when every model is out of quota, only that step (reading the request, classifying
  a note, inspecting an ad, or writing the plan) uses the deterministic rules. The plan itself is still
  computed and validated. A request is never dropped because of a rate limit.
- The lists set the quality floor. Plan writing and ad inspection only use the `large` list, which
  has no lite models.
- If the main key does not work, the run stops before writing anything. It also stops if every model
  is already out of quota at startup. A backup key that does not work is dropped with a notice, and
  the run continues on the main key.

While it runs, the agent prints a `[models]` line when a model rests, switches or runs out of quota.
Every 25 requests it prints a `progress:` line. At the end it says how many requests had a step
answered by the rules. Fallback answers are not saved, so **running the same command again** later
only calls a model for those steps. Every other answer comes from the cache.

Each case's trace (`code/traces/<run>/traces.jsonl`, field `model_calls`) records which model, or the
rules, answered each step. `usage_report.md` lists failovers per model and fallbacks per step, and
`evaluation.md` counts the requests that had a fallback.

On a free Gemini tier, a full run of 500 requests can take hours or hit the daily cap. A backup key
for the other provider, or a paid key, avoids that.

### Reproducibility, cost and time

- **Caching:** every model response is cached under `code/cache/`, keyed by the exact request. Rerunning
  with the cache present is deterministic and makes no new paid calls. Delete `code/cache/` to force
  fresh calls.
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
| `FileNotFoundError` for a `.sqlite` or CSV file | Set `CAMPAIGN_AGENT_DATASET` to the kickoff `dataset/` folder |
| `ffmpeg` not found | Install ffmpeg; it is only needed for video frames when a key is set |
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
