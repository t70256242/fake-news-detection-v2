# Results

Mean ± standard deviation over seeds. `v1` uses the dissertation's single fixed split.

## Before / after

| Protocol   |   Seeds |   Test articles |   Test items also in train | One-word rule acc (%)   | ML baseline acc (%)   | ML baseline errors   | Best adjudicator (4 agents)   | Its accuracy (%)   | Errors fixed / broken   |
|:-----------|--------:|----------------:|---------------------------:|:------------------------|:----------------------|:---------------------|:------------------------------|:-------------------|:------------------------|
| v1         |       1 |            8980 |                       1878 | 99.27                   | 99.73                 | 24.0                 | majority                      | 99.41              | 8 / 37                  |
| dedup      |       3 |            7728 |                          0 | 99.39 ± 0.10            | 99.64 ± 0.08          | 28.0 ± 6.4           | stacking                      | 99.75 ± 0.05       | 14 / 5                  |
| clean      |       3 |            7710 |                          0 | 45.08 ± 0.00            | 97.22 ± 0.02          | 214.3 ± 1.7          | stacking                      | 98.73 ± 0.08       | 146 / 30                |

![Before and after](figures/before_after.png)

## Protocol `clean`

### Adjudicators (combining all four agents)

| Adjudicator   | Accuracy (%)   | Macro-F1 (%)   | Errors      |   Fixed |   Broken | Seeds with p<0.05   | ROC-AUC         | ECE             |
|:--------------|:---------------|:---------------|:------------|--------:|---------:|:--------------------|:----------------|:----------------|
| passthrough   | 97.22 ± 0.02   | 97.19 ± 0.02   | 214.3 ± 1.7 |     0   |      0   | 0/3                 | 0.9959 ± 0.0005 | 0.1463 ± 0.0008 |
| majority      | 97.37 ± 0.08   | 97.34 ± 0.08   | 202.7 ± 6.2 |    44.7 |     33   | 1/3                 | 0.9931 ± 0.0001 | 0.0668 ± 0.0012 |
| soft_vote     | 96.90 ± 0.11   | 96.86 ± 0.11   | 239.0 ± 8.6 |   136.3 |    161   | 0/3                 | 0.9967 ± 0.0002 | 0.1703 ± 0.0007 |
| weighted      | 97.57 ± 0.10   | 97.54 ± 0.10   | 187.3 ± 7.6 |   138   |    111   | 1/3                 | 0.9976 ± 0.0002 | 0.1672 ± 0.0005 |
| stacking      | 98.73 ± 0.08   | 98.72 ± 0.08   | 98.0 ± 6.2  |   146   |     29.7 | 3/3                 | 0.9988 ± 0.0002 | 0.0042 ± 0.0005 |
| gated         | 97.77 ± 0.12   | 97.74 ± 0.12   | 172.0 ± 9.4 |   107.7 |     65.3 | 3/3                 | 0.9958 ± 0.0004 | 0.1434 ± 0.0007 |

### Each agent on its own

| Agent       | Accuracy (%)   | ROC-AUC         |   Fit (s) |   Predict (ms / 1k docs) |
|:------------|:---------------|:----------------|----------:|-------------------------:|
| ml          | 97.22 ± 0.02   | 0.9959 ± 0.0005 |      48   |                      319 |
| linguistic  | 89.84 ± 0.16   | 0.9511 ± 0.0011 |       7.9 |                      294 |
| statistical | 77.43 ± 0.31   | 0.8450 ± 0.0033 |       6.3 |                      235 |
| evidence    | 89.90 ± 0.26   | 0.9622 ± 0.0016 |      12   |                      451 |

### Against a stronger single model (TF-IDF + logistic regression)

| System                            | Accuracy (%)   | Errors      | Compared with    | Fixed / broken   | Seeds with p<0.05   |
|:----------------------------------|:---------------|:------------|:-----------------|:-----------------|:--------------------|
| linear_text (single model)        | 98.46 ± 0.05   | 119.0 ± 3.7 | ML baseline (RF) | 139 / 44         | 3/3                 |
| stacking (4 agents)               | 98.73 ± 0.08   | 98.0 ± 6.2  | linear_text      | 85 / 64          | 1/3                 |
| stacking (4 agents + linear_text) | 99.20 ± 0.04   | 61.3 ± 3.3  | linear_text      | 72 / 15          | 3/3                 |

### Ablation (stacking adjudicator)

| Configuration       | Accuracy (%)   | Δ vs all agents (pp)   | Errors        | vs ML baseline: fixed / broken   |
|:--------------------|:---------------|:-----------------------|:--------------|:---------------------------------|
| all agents          | 98.73 ± 0.08   | -                      | 98.0 ± 6.2    | 146 / 30                         |
| without evidence    | 98.15 ± 0.12   | -0.58 ± 0.09           | 142.3 ± 9.1   | 107 / 35                         |
| without statistical | 98.72 ± 0.10   | -0.00 ± 0.02           | 98.3 ± 7.4    | 146 / 30                         |
| without linguistic  | 97.92 ± 0.11   | -0.81 ± 0.06           | 160.7 ± 8.3   | 91 / 38                          |
| without ml          | 96.40 ± 0.13   | -2.33 ± 0.06           | 277.3 ± 10.2  | 172 / 235                        |
| only ml             | 97.29 ± 0.03   | -1.44 ± 0.05           | 208.7 ± 2.1   | 23 / 17                          |
| only linguistic     | 89.77 ± 0.20   | -8.96 ± 0.26           | 788.7 ± 15.2  | 161 / 735                        |
| only statistical    | 77.40 ± 0.38   | -21.33 ± 0.41          | 1742.7 ± 29.1 | 104 / 1633                       |
| only evidence       | 89.95 ± 0.35   | -8.78 ± 0.31           | 775.0 ± 26.8  | 121 / 681                        |

![Fixed vs broken](figures/fixed_vs_broken_clean.png)
![Ablation](figures/ablation_clean.png)

## Protocol `dedup`

### Adjudicators (combining all four agents)

| Adjudicator   | Accuracy (%)   | Macro-F1 (%)   | Errors      |   Fixed |   Broken | Seeds with p<0.05   | ROC-AUC         | ECE             |
|:--------------|:---------------|:---------------|:------------|--------:|---------:|:--------------------|:----------------|:----------------|
| passthrough   | 99.64 ± 0.08   | 99.63 ± 0.08   | 28.0 ± 6.4  |     0   |      0   | 0/3                 | 0.9998 ± 0.0000 | 0.1000 ± 0.0009 |
| majority      | 99.19 ± 0.09   | 99.18 ± 0.09   | 62.3 ± 6.9  |     7.3 |     41.7 | 3/3                 | 0.9978 ± 0.0004 | 0.0701 ± 0.0008 |
| soft_vote     | 98.23 ± 0.05   | 98.21 ± 0.05   | 137.0 ± 3.6 |    19.7 |    128.7 | 3/3                 | 0.9987 ± 0.0002 | 0.1619 ± 0.0004 |
| weighted      | 98.77 ± 0.02   | 98.75 ± 0.02   | 95.3 ± 1.2  |    18.7 |     86   | 3/3                 | 0.9993 ± 0.0002 | 0.1546 ± 0.0008 |
| stacking      | 99.75 ± 0.05   | 99.75 ± 0.05   | 19.3 ± 3.9  |    14   |      5.3 | 1/3                 | 0.9999 ± 0.0000 | 0.0023 ± 0.0005 |
| gated         | 99.61 ± 0.09   | 99.60 ± 0.09   | 30.3 ± 7.0  |     4.3 |      6.7 | 0/3                 | 0.9997 ± 0.0001 | 0.0992 ± 0.0012 |

### Each agent on its own

| Agent       | Accuracy (%)   | ROC-AUC         |   Fit (s) |   Predict (ms / 1k docs) |
|:------------|:---------------|:----------------|----------:|-------------------------:|
| ml          | 99.64 ± 0.08   | 0.9998 ± 0.0000 |      40.3 |                      322 |
| linguistic  | 90.05 ± 0.20   | 0.9487 ± 0.0028 |       8.4 |                      310 |
| statistical | 79.16 ± 0.23   | 0.8582 ± 0.0013 |       6.5 |                      239 |
| evidence    | 90.16 ± 0.31   | 0.9634 ± 0.0014 |      12.3 |                      457 |

### Against a stronger single model (TF-IDF + logistic regression)

| System                            | Accuracy (%)   | Errors     | Compared with    | Fixed / broken   | Seeds with p<0.05   |
|:----------------------------------|:---------------|:-----------|:-----------------|:-----------------|:--------------------|
| linear_text (single model)        | 99.17 ± 0.08   | 64.0 ± 6.2 | ML baseline (RF) | 11 / 47          | 3/3                 |
| stacking (4 agents)               | 99.75 ± 0.05   | 19.3 ± 3.9 | linear_text      | 53 / 8           | 3/3                 |
| stacking (4 agents + linear_text) | 99.74 ± 0.04   | 20.0 ± 2.9 | linear_text      | 51 / 7           | 3/3                 |

### Ablation (stacking adjudicator)

| Configuration       | Accuracy (%)   | Δ vs all agents (pp)   | Errors        | vs ML baseline: fixed / broken   |
|:--------------------|:---------------|:-----------------------|:--------------|:---------------------------------|
| all agents          | 99.75 ± 0.05   | -                      | 19.3 ± 3.9    | 14 / 5                           |
| without evidence    | 99.70 ± 0.07   | -0.05 ± 0.03           | 23.0 ± 5.7    | 12 / 7                           |
| without statistical | 99.75 ± 0.05   | 0.00 ± 0.02            | 19.0 ± 3.6    | 14 / 5                           |
| without linguistic  | 99.65 ± 0.07   | -0.10 ± 0.02           | 27.3 ± 5.4    | 7 / 7                            |
| without ml          | 96.44 ± 0.11   | -3.31 ± 0.11           | 275.3 ± 8.3   | 22 / 269                         |
| only ml             | 99.65 ± 0.09   | -0.10 ± 0.05           | 27.3 ± 7.3    | 4 / 3                            |
| only linguistic     | 90.06 ± 0.18   | -9.69 ± 0.21           | 768.0 ± 13.6  | 22 / 762                         |
| only statistical    | 79.08 ± 0.26   | -20.67 ± 0.30          | 1616.7 ± 20.0 | 16 / 1605                        |
| only evidence       | 90.16 ± 0.30   | -9.59 ± 0.25           | 760.7 ± 23.0  | 14 / 746                         |

![Fixed vs broken](figures/fixed_vs_broken_dedup.png)
![Ablation](figures/ablation_dedup.png)

## Protocol `v1`

### Adjudicators (combining all four agents)

| Adjudicator   |   Accuracy (%) |   Macro-F1 (%) |   Errors |   Fixed |   Broken | Seeds with p<0.05   |   ROC-AUC |    ECE |
|:--------------|---------------:|---------------:|---------:|--------:|---------:|:--------------------|----------:|-------:|
| passthrough   |          99.73 |          99.73 |       24 |       0 |        0 | 0/1                 |    1      | 0.0815 |
| majority      |          99.41 |          99.41 |       53 |       8 |       37 | 1/1                 |    0.9984 | 0.0793 |
| soft_vote     |          98.47 |          98.47 |      137 |      18 |      131 | 1/1                 |    0.9989 | 0.1749 |

### Each agent on its own

| Agent       |   Accuracy (%) |   ROC-AUC |   Fit (s) |   Predict (ms / 1k docs) |
|:------------|---------------:|----------:|----------:|-------------------------:|
| ml          |          99.73 |    1      |      60.9 |                      360 |
| linguistic  |          88.39 |    0.9265 |      11.1 |                      309 |
| statistical |          77.83 |    0.8564 |       8.5 |                      236 |
| evidence    |          88.76 |    0.9593 |      16.2 |                      452 |

### Against a stronger single model (TF-IDF + logistic regression)

| System                     |   Accuracy (%) |   Errors | Compared with    | Fixed / broken   | Seeds with p<0.05   |
|:---------------------------|---------------:|---------:|:-----------------|:-----------------|:--------------------|
| linear_text (single model) |          99.25 |       67 | ML baseline (RF) | 14 / 57          | 1/1                 |

## What the feature agents learned (clean protocol, first seed)

Standardised logistic-regression weights; positive = pushes towards *fake*.

**linguistic**: `ellipses_per_1k_chars` (-3.55), `exclamations_per_1k_chars` (+2.54), `questions_per_1k_chars` (+2.50), `sentence_words_std` (+2.24), `second_person_per_1k_words` (+1.40)

**statistical**: `log_words` (+2.23), `log_sentences` (-2.18), `mean_word_length` (-1.32), `hapax_ratio_first300` (+1.25), `type_token_ratio_first300` (-1.09)

**evidence**: `clickbait_per_1k` (+3.04), `quote_marks_per_1k_words` (-3.00), `weekday_mentions_per_1k` (-1.75), `attribution_verbs_per_1k` (-1.51), `official_sources_per_1k` (-0.79)
