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
- Gemini models are chosen from `config.MODELS["gemini"]`: the first one your key can access is used.
  To pin models, set `CAMPAIGN_AGENT_MODEL_SMALL` and `CAMPAIGN_AGENT_MODEL_LARGE`.

Without a key the agent still runs end to end. The model steps then use deterministic rules and
templates, and the evaluator marks what it could not verify, such as creative requirements that need
vision.

To check backend selection without a real key, and to run the whole agent through the Gemini backend
with a stand-in client:

```bash
python3 code/tests/test_backends.py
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
`code/evaluation/evaluation_sample.md`. To run a few cases only, add `--cases case_01,case_02`. This replaces the previous run's files in `code/traces/<run>/`.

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
| A Gemini model is not found | Pin one your key can use with `CAMPAIGN_AGENT_MODEL_SMALL` and `CAMPAIGN_AGENT_MODEL_LARGE` |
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
