# Campaign-planning agent

Recommends which ads to fund, where, and how much, for each marketing request, within the
client's budget, eligibility, caps and secondary-metric limit. Unsupported money stays unallocated.

## Setup

```bash
pip install -r code/requirements.txt
```

Put an **Anthropic or Google Gemini** API key in `api_key` in `code/config.py` (keep it out of git),
or set `CAMPAIGN_AGENT_API_KEY`. The provider is detected from the key (`sk-ant-…` → Anthropic,
`AIza…` → Gemini); force it with `CAMPAIGN_AGENT_PROVIDER=anthropic|gemini`. Models per provider and tier
are in `config.MODELS`; for Gemini the first listed model the key can access is used. Override a tier with
`CAMPAIGN_AGENT_MODEL_SMALL` / `CAMPAIGN_AGENT_MODEL_LARGE`. A bad key stops the run before any case is processed. Without a key the agent still runs: the model steps fall back to
deterministic rules and templates, and the evaluator flags what could not be checked (for example,
creative requirements that need vision).

## Run

```bash
python3 code/main.py                       # 500 scored requests -> ./output.csv
python3 code/evaluation/main.py            # verdicts -> code/evaluation/evaluation.md, usage_report.md
python3 code/main.py --input sample && python3 code/evaluation/main.py --run sample   # check vs worked plans
```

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
