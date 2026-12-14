# CLAUDE.md

Engineering rules for this repository. They apply to every contributor, human or AI agent.

## Project

A benchmark and visualization demo for vector retrieval with FAISS. It measures how index types and their parameters trade recall against search latency, throughput, build time and memory, and it shows the results as charts.

This is a public portfolio project. Every committed file is public.

## Status

There is no application code yet. The first build adds new modules, so it is Tier 3: write a plan and a design note, get human approval, then build.

Open decisions for the plan. Do not settle them silently:

- Python version, package manager and lock file.
- Datasets (public, with a known license and a scripted download).
- Index types and parameter sweeps for the first version.
- Visualization surface: static report, notebook or web app.
- CI jobs (GitHub Actions) and the local gate commands.
- Project license.

## Workflow

- **Classify first.** Tier 0: read-only. Tier 1: 1 or 2 files, no risk. Tier 2: a feature or fix inside existing modules. Tier 3: a new module or package, a breaking change, or more than about 8 files. When unsure, pick the higher tier.
- **Route.** Tier 3: plan, design, human approval, build, review, ship. Tier 1 and 2: build, review, ship, with the goal, the definition of done and the test list in the PR description.
- **Evidence, not confidence.** A claim names the command, the commit and the observed output. Verdicts are VERIFIED, NOT VERIFIED or INCONCLUSIVE. Inconclusive is not a pass.
- **Honest gates.** Never skip or delete a test, loosen an assertion, raise a tolerance, add `# noqa` or `# type: ignore`, or bypass CI to get green, unless a person approves it by name in the PR.
- **Only what the task needs.** No abstraction with one caller. No cleanup outside the code you touch.
- **Root causes.** Reproduce a defect first, then fix the first wrong decision in the code.

## Approval boundaries

- Allowed: read, search, run tests, linters and benchmarks locally, edit files on a feature branch.
- Ask first: commit, push, open or comment on a PR or issue.
- Explicit approval for each action: merge to `main`, force-push or history rewrite, a release, changes to repository settings, secrets or Actions permissions, deleting published results, installing tools, hooks, plugins or MCP servers.

## Benchmark rules

The published numbers are the product. Each one must be reproducible and explained.

- Report recall@k against exact ground truth (brute-force search, for example `IndexFlatL2`) with every latency or throughput number. State the recall definition. A speed number without its recall is not a result.
- Compare index types along parameter sweeps (for example `nprobe`, `efSearch`), not single hand-picked settings. Tune every compared index the same way.
- Time training, adding and searching separately. Report memory separately.
- Fix random seeds. Set and record the thread count.
- Record the environment with each result: CPU model, core count, OS, Python, FAISS and NumPy versions, thread count, dataset, dimension, vector count, query count, k, warm or cold cache.
- Run each case at least 5 times, alternate the cases, and report the median and the range. A gap smaller than the range is "no measurable difference".
- Confirm the timed region did the work: result shapes, no unexpected `-1` ids, the expected query count.
- Name the limiter behind each headline claim. A surprising number is a lead to investigate, not a result.
- Each chart shows the dataset, the hardware and the run-to-run variation. Axes have units.
- One documented command regenerates every published result and chart.

## Tests

- pytest. Test observable behavior: return values, raised errors, files written, CLI output.
- See each new test fail for the right reason before it passes.
- Test retrieval code on small synthetic data with fixed seeds, against brute-force results.
- Never assert on wall-clock time in tests. Speed belongs to the benchmark harness.
- Zero tests collected is a failure. Read the summary line, not only the exit code.

## Public repository hygiene

- No secrets, tokens, personal data, employer or client data, or local machine paths in committed files.
- Datasets come from public sources. Record the source URL and license. Download them by script. Never commit raw datasets, built indexes or large binaries.
- Each new dependency is justified, maintained, license-compatible and pinned in the lock file. Run a vulnerability scan (for example `pip-audit`) when you add one.
- Stage files by name. Never `git add -A` or `git add .`.
- One logical change per commit. `main` changes only through reviewed PRs.

## Commands

None yet. Add the exact local gate commands (lint, format, type check, tests, benchmark) here when the project defines them.
