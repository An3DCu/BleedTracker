# BleedTracker

[![CI](https://github.com/An3DCu/BleedTracker/actions/workflows/ci.yml/badge.svg)](https://github.com/An3DCu/BleedTracker/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Python 3.14](https://img.shields.io/badge/python-3.14-blue)](pyproject.toml)

BleedTracker ranks a client portfolio's pages by how likely each one is to lose search impressions next month. An editor opens the first 50.

![The four forward deployments as a gap chart](reports/figures/figure_1_deployments.png)

June 2026 stayed sealed until the end. On it, my rule put 49 declining pages in its first 50. That's a margin of 24.4 points over a base rate of 73.6%. Fifty random pages would hold about 37 declines.

Afterwards I built a v2 with four fixes, per-day features and new lines for the rule. Rule v2 didn't beat my original rule. Their margins matched in four of five deployments. In February, rule v2 lost 4 points. This is post-hoc. [Notebook 05](notebooks/05_upgrades.ipynb) has the detail.

I started this work in the FlyRank ML internship. Here I rebuilt it as a tested package that reproduces every number.

## The problem

One editor at FlyRank can review about 50 pages a month. On 31 May 2026 I could score 82,570 pages across 24 client sites. Fifty is 0.06% of them. The editor needs a ranked list of the 50 pages most likely to lose more than a fifth of their impressions next month. One row is one page in one month. The label is a drop of more than 20% in the next month's impressions.

## Data

- FlyRank's internship warehouse on Hugging Face, build v20260703, from 27 January 2025 to 30 June 2026.
- The daily fact table holds 78,835,655 rows. All four tables together hold 81,769,613.
- The release is gated. Reading it needs an approved request and a read token.
- No dataset is in this repo.
- The queue CSVs stay on the machine that writes them. Git ignores them.
- Hashed client and page ids only group and split pages. They are never features and never printed.

## Method

- I wrote a rule by hand before any model existed and froze it. Its score is `severity × log1p(impressions) × (1 + underclick) × (1 + 0.5 × reachable)`.
- The rule reads four signals. They are impressions, position, CTR and momentum.
- A random forest with 300 trees and at least 400 pages per leaf learns from five features. The fifth is live days.
- All five are measured inside the feature month.
- The editor's queue takes the rule's top 50. Ten forest picks ride along as a shadow queue.

## Validation

- The split is by client. 18 clients train and 9 are held out. In February and in the sealed month, one held-out client had no page above the floor. Those two are judged on 8 clients.
- Four forward deployments each train on month t and are judged on month t + 1.
- An anchor deployment trains and judges on March. Its two sides are different clients.
- June 2026 stayed sealed. A pre-release gate checked it without labels before it was opened once.
- Two planted leaks show what a leak does. On April to May, AUC goes from 0.716 with the five features to 0.93 with next month's impressions and 1.0 with the label. [Notebook 03](notebooks/03_validation_and_sealed_month.ipynb) shows them.
- `python -m bleedtracker reproduce` checks 384 numbers against my original results in [`reference/original.json`](reference/original.json).

## Architecture

```mermaid
flowchart LR
  A[(Warehouse on Hugging Face)] --> B[Features and labels]
  B --> C[Five deployments of the rule and the forest]
  C --> D[Gates and the 50 + 10 queue]
  C --> E[Alarms and leak checks]
  D --> F[reports/results.json]
  E --> F
  F --> G[Figures and notebooks]
```

```text
src/bleedtracker/   the package with the features, rule, forest, gates, queue, alarms and results
notebooks/          five notebooks that read the results and tell the story
reference/          the original results that reproduce checks against
reports/            results.json, upgrades.json, v2_lines.json and the figures
tests/              unit tests on small hand-built frames and warehouse tests behind a marker
```

## Getting started

### Prerequisites

- Python 3.14 from [python.org](https://www.python.org/downloads/).
- The commands that read the warehouse need an approved request for `FlyRank/internship-warehouse` and a Hugging Face read token.

### Setup

```powershell
git clone https://github.com/An3DCu/BleedTracker.git
cd BleedTracker
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
```

Every command runs the venv's own Python. Nothing needs activating. On macOS or Linux, create the venv with `python3.14 -m venv .venv`. Use `.venv/bin/python` wherever these steps say `.venv\Scripts\python`.

### Configuration

```powershell
Copy-Item .env.example .env
```

| Variable | What it is | Where to get it |
|---|---|---|
| `HF_TOKEN` | A read token for the gated warehouse | huggingface.co under Settings and Access Tokens. The access request has to be approved first. |

### Run

```powershell
.venv\Scripts\python -m bleedtracker reproduce
.venv\Scripts\python -m bleedtracker upgrades
```

`reproduce` rebuilds every result from the warehouse. It checks them against my original results. `upgrades` checks those results first. Then it runs every upgrade. `.venv\Scripts\python -m bleedtracker figures` redraws the figures without a token.

The notebooks need `.venv\Scripts\python -m pip install -e ".[notebooks]"`. Then run `.venv\Scripts\python -m jupyter lab`.

### Tests

```powershell
.venv\Scripts\python -m pytest
.venv\Scripts\python -m pytest -m warehouse
```

The first runs 166 unit tests on small hand-built frames. The second runs 35 tests against the warehouse. It needs the token.

## Key decisions

| Decision | Why | Trade-off |
|---|---|---|
| Split by client | A client's pages share a template, a CMS and a calendar. A split by page would let the forest learn the client. | One held-out client holds most of the sealed pool. |
| A frozen rule against a forest | The rule's weights are round numbers an editor can argue with. The forest checks them. | The forest orders the whole list a little better. |
| Tie-fair precision@K | Thousands of pages tie at the cut. Row order must never pick the queue. | A precision can fall between whole pages. |
| A sealed month behind a gate | June 2026 was opened once. A gate without labels said release first. | Everything built after it is post-hoc. |
| DuckDB on the gated release | It reads only the months and columns a query needs. Nothing is downloaded. | Every rebuild needs a token and a network. |

## Tech stack

| Layer | Tools | Why |
|---|---|---|
| Language | Python 3.14 | One pinned version keeps every rebuild the same. |
| Data | DuckDB reading parquet on Hugging Face | It skips the months and columns a query doesn't touch. |
| Frames | pandas, NumPy | The features and the queue are tables. |
| Model | scikit-learn | It gives the random forest and the split grouped by client. |
| Figures | matplotlib with DejaVu Sans | The bundled font draws the same image on every machine. |
| Notebooks | Jupyter | They read the results and explain them. The logic lives in the package. |
| Tests and lint | pytest, ruff | Tests run on small frames worked out by hand. |
| CI | GitHub Actions | It runs lint and the unit tests on every PR. The gated data stays off GitHub's runners. |

## Results

| Deployment | Rule's margin | Forest's margin | Base rate | Rule's precision@50 |
|---|---|---|---|---|
| 2026-02 to 03 | +68.6 | +58.6 | 19.4% | 0.88 |
| 2026-03 to 04 | +40.6 | +48.6 | 49.4% | 0.90 |
| 2026-04 to 05 | +57.2 | +55.2 | 38.8% | 0.96 |
| 2026-05 to 06, sealed | +24.4 | +26.4 | 73.6% | 0.98 |

The margin is precision@50 minus the month's base rate. It's in points. Every number comes from [`reports/results.json`](reports/results.json). The forest's margin was ahead in two months and behind in two. The 90% bootstrap interval on the gap between them includes zero.

The two margins are built differently. The rule's comes from the editor queue. That queue only takes pages the gates let through. The forest's comes from its top 50 of the whole pool.

Simpler rules set the bar on the sealed month. "Steepest slide first" reached 0.94. "Biggest pages first" reached 0.56. Fifty random pages reached 0.736. "Steepest slide first" held 47 declines against my rule's 49.

## Limitations

- The headline is mostly one client. The largest held-out client holds 90.2% of the sealed pool. With five pages per held-out client, my rule falls from 0.98 to 0.825.
- At a 73.6% base rate, precision@50 can't tell a clean model from a leaked one. AUC still can.
- This is triage. The 50 slots cover 0.25% of the 19,549 declining pages in the sealed held-out pool.
- The release ends in June 2026. No second sealed month could be tested.
- Nothing here is causal. No page was changed to see what happened.

All ten limitations are in [notebook 04](notebooks/04_queue_and_recommendations.ipynb).

## Credits and license

- The data is FlyRank's internship warehouse, used under FlyRank's data use rules. No FlyRank code is reused here.
- The license is MIT. See [`LICENSE`](LICENSE).
