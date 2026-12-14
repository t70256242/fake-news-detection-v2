# Fake-News Detection v2: Fixing the Evaluation, Then Letting the Agents Vote

[![CI](https://github.com/t70256242/fake-news-detection-v2/actions/workflows/ci.yml/badge.svg)](https://github.com/t70256242/fake-news-detection-v2/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E)
![License](https://img.shields.io/badge/license-MIT-green)

Follow-up to my MSc dissertation
([v1 repo](https://github.com/t70256242/fake-news-detection-ml-vs-multi-agent)). v1 found that a
multi-agent system scored **exactly the same** as a TF-IDF + Random Forest baseline (99.79%, 100%
prediction agreement) on the ISOT fake-news dataset. Looking back, I found three reasons that result
couldn't tell us anything, and v2 fixes each of them:

| Problem in v1 | Evidence | Fix in v2 |
|---|---|---|
| The adjudicator always returned the ML agent's label | parity was guaranteed by construction | agents output probabilities; 5 combination strategies that *can* overrule the ML agent |
| Duplicates were split across train and test | **1,878 of 8,980** test articles also appeared in training | remove empty and duplicate texts **before** splitting |
| The dataset leaks its labels through formatting | the rule *"mentions Reuters → real"* scores **99.27%** | strip source cues (datelines, image credits, tweet embeds, URLs...) |

## Headline results

![Before and after](reports/figures/before_after.png)

Test accuracy, mean ± std over 3 seeds (v1: the dissertation's single split):

| Protocol | One-word rule | ML baseline (RF) | Best single model | Multi-agent (stacking) | Multi-agent + linear text model |
|---|---|---|---|---|---|
| `v1`: as in the dissertation | 99.27% | 99.73% | – | – | – |
| `dedup`: duplicates removed | 99.39% | 99.64% | 99.17% | **99.75%** | 99.74% |
| `clean`: duplicates and source cues removed | 45.08%¹ | 97.22% | 98.46% | 98.73% | **99.20%** |

¹ Once "Reuters" is gone, the rule labels everything fake (45% of the test set).

**What changed, and what it means:**

1. **The v1 numbers were mostly shortcut.** On `v1` and `dedup`, one word is almost as good as the
   model. Once source cues are stripped, the baseline drops to **97.2%** (214 errors instead of
   about 24). That is the honest difficulty of this dataset.
2. **On honest data, the agents matter.** A learned combination (stacking) of the four agents
   fixes **146** of the baseline's errors and introduces **30**: about **54% fewer errors**,
   significant in all 3 seeds (McNemar, p < 10⁻¹⁸).
3. **They also beat a stronger single model.** TF-IDF + logistic regression is better than the
   Random Forest after cleaning (98.46%), so beating the RF alone isn't enough. Adding the
   linguistic, statistical and evidence agents on top of that model reaches **99.20%**: it fixes
   **72** of the linear model's errors and introduces **15** (p < 10⁻⁷ in every seed). The
   style and sourcing agents contribute information that no bag-of-words model captures.
4. **How the votes are combined matters more than how many agents there are.** Plain averaging
   **hurts** on every protocol, and majority vote helps only marginally on `clean` (+0.15 pp) while
   hurting elsewhere: the weak agents (78–90% alone) outvote the strong one. Only a combination
   learned on a validation split helps reliably.
5. **When a shortcut makes the task easy, extra agents can't help.** On `v1`, every combination
   either matched the baseline or made it worse. v1's parity was partly this ceiling effect too.

## What each adjudicator changes (clean protocol)

![Fixed vs broken](reports/figures/fixed_vs_broken_clean.png)

| Adjudicator | How it decides | Accuracy | Fixed | Broken | Significant (seeds) |
|---|---|---|---|---|---|
| passthrough | ML agent only (v1 behaviour) | 97.22% | 0 | 0 | – |
| majority | one vote per agent, ties → ML | 97.37% | 45 | 33 | 1/3 |
| soft_vote | mean probability | 96.90% | 136 | 161 | 0/3 (worse) |
| weighted | mean weighted by validation skill | 97.57% | 138 | 111 | 1/3 |
| gated | ML decides unless unsure; then the others | 97.77% | 108 | 65 | 3/3 |
| **stacking** | **logistic regression on agents' log-odds, fitted on validation** | **98.73%** | **146** | **30** | **3/3** |

Stacking is also the only well-calibrated system: expected calibration error **0.004**, against
0.146 for the Random Forest.

## Ablation: which agents earn their place?

![Ablation](reports/figures/ablation_clean.png)

Stacking adjudicator, clean protocol, change in accuracy when one agent is removed:

| Removed | Δ accuracy | Alone |
|---|---|---|
| ML (TF-IDF + RF) | −2.33 pp | 97.22% |
| Linguistic | −0.81 pp | 89.84% |
| Evidence | −0.58 pp | 89.90% |
| Statistical | **−0.00 pp** | 77.43% |

The **statistical agent adds nothing** once the others are present. Its signals (length, vocabulary
richness) are already covered by the linguistic agent, so it's a candidate for removal: the kind of
conclusion v1's design couldn't reach. The linguistic and evidence agents each add real,
non-overlapping information.

What the feature agents learned (standardised weights; positive pushes towards *fake*):

- **Evidence:** clickbait words (+3.0) → fake; quotation marks (−3.0), weekday mentions (−1.8),
  attribution verbs like *said / told* (−1.5) → real
- **Linguistic:** exclamation marks (+2.5), questions (+2.5), uneven sentence lengths (+2.2),
  second-person "you" (+1.4) → fake

## The leakage audit

`python -m fnd2 audit` measures each cue on the raw data (full output: [`reports/audit.md`](reports/audit.md)):

| Cue | Fake | Real |
|---|---|---|
| "(Reuters)" dateline | 0.0% | 98.8% |
| the word "Reuters" | 1.3% | 99.8% |
| image credits ("Featured image via", "Photo by…") | 34.7% | 0.1% |
| @handles | 26.1% | 1.3% |
| tweet embeds | 14.8% | 0.0% |
| URLs | 14.3% | 0.2% |
| apostrophes present (scraping stripped them from fake: "don t") | 9.5% | 48.0% |

Plus 631 empty articles, **99.8% of them labelled fake**, and 5,630 duplicate texts.

**What cleaning can't remove:** after cleaning, a linear model's most predictive words are still
Reuters house style (*said, told reporters, on Tuesday, EDT*) against blog style (*via, watch,
GOP, Hillary*). That's real stylistic signal, but it's tied to *the source*, not to *truth*. Even the
`clean` numbers measure "newswire vs partisan blog" more than "true vs false". They won't transfer to
fake news written in a newswire style. That needs a cross-dataset evaluation (see Next steps).

## Method

```mermaid
flowchart LR
    R[ISOT<br/>Fake.csv + True.csv] --> C{Protocol}
    C -->|v1| S1[80/20 split, seed 42]
    C -->|dedup / clean| P[strip cues → drop empty,<br/>conflicting & duplicate texts]
    P --> S2[stratified 70 / 10 / 20<br/>3 seeds]
    S1 --> A
    S2 --> A
    subgraph A[Agents: each outputs P fake]
      ML[ML: TF-IDF + RF<br/>= v1 baseline]
      LI[Linguistic]
      ST[Statistical]
      EV[Evidence]
    end
    A --> J[Adjudicators<br/>tuned on validation only]
    J --> E[Test: accuracy, macro-F1, AUC, ECE,<br/>McNemar, bootstrap CI, fixed/broken]
```

- **Same baseline as v1:** TF-IDF (1–2-grams, 10,000 features, `min_df=2`) + Random Forest
  (100 trees). My reproduction of the v1 protocol scores 99.73% (v1 reported 99.79%; the small gap
  comes from scikit-learn version differences).
- **Order of operations:** cues are stripped *before* deduplication, because two articles that
  differ only by a credit line become identical after cleaning.
- **No test-set tuning:** agents train on train; adjudicator weights, the gate threshold and the
  stacking model are fitted on validation; the test split is used once.
- **Statistics:** exact McNemar test on the discordant predictions against the baseline, plus a
  paired bootstrap 95% CI for the accuracy difference. Every run is saved under
  [`reports/runs/`](reports/runs/).

## Run it

```bash
pip install -e ".[dev]"
# Download Fake.csv and True.csv (ISOT, e.g. via Kaggle) into data/raw/
python -m fnd2 audit                     # leakage audit         ~2 min
python -m fnd2 run --seeds 0 1 2         # 7 runs, all protocols ~15 min on 2 CPU cores
python -m fnd2 report                    # tables + figures -> reports/
pytest                                   # 29 tests on synthetic data, no download needed
```

The dataset is not included. It belongs to the University of Victoria ISOT lab;
see [its page](https://onlineacademiccommunity.uvic.ca/isot/?p=457).

## Repository layout

```
src/fnd2/
  cleaning.py      cue-stripping rules (each with its reason) + deduplication
  data.py          loading ISOT, the three protocols, leakage-safe splits
  agents.py        ML, linguistic, statistical, evidence agents + linear reference model
  adjudicators.py  passthrough, majority, soft vote, weighted, stacking, gated
  metrics.py       accuracy/F1/AUC/Brier/ECE, McNemar, paired bootstrap
  experiment.py    one protocol × seed: train, combine, compare, ablate
  audit.py         leakage audit
  report.py        tables + figures from saved runs
tests/             29 tests (synthetic data)
reports/           audit, results.md, CSV tables, figures, per-run JSON
```

## Next steps

- **Cross-dataset test:** train on ISOT, test on WELFake or FakeNewsNet. This is the real check of
  whether anything learned here is about truthfulness rather than source style.
- **Topic and time controls:** ISOT's fake and real articles cover different subjects and dates; a
  topic-matched or time-split evaluation would remove another confound.
- **A transformer text agent** (e.g. DistilBERT) in place of TF-IDF, then re-run the ablation: do
  the style and evidence agents still add information to a much stronger text model?
- **A retrieval-based evidence agent** that checks claims against external sources, the step
  from classification towards fact-checking.

## Results in one paragraph (for a CV or interview)

> Re-evaluated my MSc fake-news system and found its 99.8% accuracy was driven by dataset leakage:
> a one-word rule ("mentions Reuters") scored 99.3%, and 21% of test articles also appeared in
> training. After deduplication and source-cue removal, the baseline fell to 97.2%. A multi-agent
> system with a learned (stacking) adjudicator cut errors by 54% (p < 10⁻¹⁸); combined with a
> stronger linear text model it reached 99.2%, beating the best single model in every seed. An
> ablation showed one of the four agents added nothing and could be removed.

## License

Code: MIT. Data: ISOT Fake News Dataset © University of Victoria, used for research and not
redistributed.
