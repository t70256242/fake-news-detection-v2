# Leakage audit (ISOT)

- 44,898 articles (23,481 fake / 21,417 real)
- 631 empty texts, 99.8% of them labelled fake
- 5,630 duplicate texts (after removing empties)
- **v1 split: 1,878 of the test articles also appear in the training set**
- **One-word rule** ('mentions Reuters' -> real): 99.27% accuracy on the v1 test set, 45.08% after cleaning

## Source cues (share of articles containing each cue)

| Rule | Fake | Real | Why it is removed |
|---|---|---|---|
| `reuters_dateline` | 0.0% | 98.8% | real articles open with a 'CITY (Reuters) -' dateline |
| `reuters_token` | 1.3% | 99.8% | the agency name itself identifies the real class |
| `tweet_embed` | 14.8% | 0.0% | embedded tweets only occur in fake articles |
| `url` | 14.3% | 0.2% | links appear almost only in fake articles |
| `short_link` | 22.6% | 1.0% | bare short links such as bit.ly/... |
| `handle` | 26.1% | 1.3% | twitter handles appear almost only in fake articles |
| `image_credit` | 34.7% | 0.1% | 'Featured image via' / 'Photo by ... Getty Images' only in fake |
| `getty` | 16.8% | 0.0% | photo-agency credits (fake only) |
| `site_branding` | 6.2% | 0.0% | outlet branding (fake only) |
| `read_more` | 10.0% | 0.0% | blog-style footers (fake only) |
| `apostrophes` | 9.5% | 48.0% | scraping stripped apostrophes from most fake text ('don t'); normalise both classes |

## Most label-predictive n-grams, v1 protocol (TF-IDF + logistic regression, accuracy 99.25%)

- **real:** reuters, said, washington reuters, on, said on, reuters the, president donald, edt, washington, on wednesday, on tuesday, republican, on thursday, reuters president, on friday
- **fake:** via, us, read more, this, mr, president trump, com, the us, just, read, gop, image, hillary, featured image, watch

## Most label-predictive n-grams, clean protocol (TF-IDF + logistic regression, accuracy 98.47%)

- **real:** said, on, said on, president donald, on tuesday, on wednesday, on thursday, on friday, republican, on monday, said in, edt, told, in, president barack
- **fake:** via, us, this, president trump, gop, just, the us, mr, watch, is, rep, president obama, that, sen, hillary

## Cleaning example

- before: `WASHINGTON (Reuters) - The head of a conservative Republican faction in the U.S. Congress, who voted this month for a huge expansion of the national debt to pay`
- after: `The head of a conservative Republican faction in the U.S. Congress, who voted this month for a huge expansion of the national debt to pay for tax cuts, called h`
