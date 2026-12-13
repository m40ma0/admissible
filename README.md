# Admissible

Admissible plans campaign budgets from time-bounded marketing evidence. Deterministic code decides which records are admissible, calculates metrics and allocations, checks budget and secondary-metric limits, and renders citations. Claude Code reviews selected cases and writes text; it cannot change code-owned allocations, metrics, or citations.

## Setup

Requirements: Python 3.11 or newer, the challenge files in `dataset/`, and Claude Code signed in for model-assisted runs. The Python implementation uses the standard library; `code/requirements.txt` has no third-party packages.

```sh
python3 --version
claude
# In the Claude prompt, run /login, then return to this repository.
```

The default dataset location is `dataset/`. Set `DATASET_DIR` to use a different location.

## Run the full scored set

From the repository root:

```sh
caffeinate -dims sh -c 'python3 code/main.py --run-id admissible-rerun-haiku --workers 6 --max-agent-cases 40 && python3 code/evaluation/main.py --run-id admissible-rerun-haiku'
```

The planner writes the 500-row result to `output.csv`. Per-case runs and usage are written beneath `code/runs/<run-id>/`; the evaluator writes `code/evaluation/evaluation.md` and `code/evaluation/usage_report.md`. Use a new `--run-id` for another run.

For an offline deterministic run, add `--offline`. For a smaller authenticated check, use `--sample --then-scored 20`; the sample gate runs before the scored prefix. `--max-agent-cases N` caps full-agent sessions (default: all eligible cases), and `--workers N` sets their maximum concurrency.

## Approach

1. Load the CSV and SQLite evidence into indexed read-only tables.
2. Apply each request's `as_of` cutoff and resolve conflicting, superseded, provisional, pending, or excluded records before calculating results.
3. Derive eligible candidates, primary and secondary metrics, budget feasibility, allocation choices, and evidence citations in code.
4. Route cases with request-specific rules, claims, creative cues, tests, or placement requirements to a restricted Claude session. Other cases use a batched text review. Local MCP tools expose case-scoped evidence and deterministic calculations; built-in shell and file-editing tools are disabled.
5. Validate structured output and number grounding. If a Claude call fails or returns rejected text, use source-grounded deterministic wording as fallback.
6. Evaluate the complete output for the contract, case-scoped citations, recomputed receipts, decoy invariance, directional thresholds, and disabled-canon canaries.

## Completed run

Run `admissible-rerun-haiku` produced 500 rows with the required header and zero contract errors. Evaluation checked 4,863/4,863 citations for case scope and recomputed 4,364/4,364 receipts successfully. It found 500/500 case traces and 17 deterministic fallbacks. The run made 108 successful Claude Code calls and no failed calls; usage was 473,792 total tokens with a $9.4263 API-equivalent estimate billed through the signed-in subscription (not a per-call invoice).

Both disabled-canon canaries marked every affected case as a failure: disabling the cutoff affected and caught 240 cases; disabling `lex_superior` affected and caught 93. All 523 tested secondary-margin directional checks flipped as expected, with none flipping at `k−1`. The decoy checks left the plan unchanged in every tested applicable case.

The 37-sample comparison scored allocations, unallocated budgets, candidate sets, and candidate value/status/limit fields at 100%. Creative ad references scored 23/37; comparison IDs/arms and varied/held-fixed fields scored 30/37. Evidence source recall was 96.7% and precision 80.9%.

The scored-only run did not invoke the separate clerk-tag or independent CaseSpec compilation audits, so no model-versus-keyword or CaseSpec agreement rate is claimed for this run.

The reproducible code package is `code.zip`. It includes the evaluator, usage report, and 500 case traces. The root `output.csv`, run logs, caches, and coding transcript are local generated artifacts and are excluded from version control.
