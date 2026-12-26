# Does market-wide news help rank stocks? Rules fixed before the result

Data: VnExpress business and world headlines by day, 2021-01-01 to 2026-12-25; clean prices. Archive pages have no hour, so news of day D
is used from the open of the next session.

**Signals.** Each headline gets a kind and a sign from fixed word rules (`news_kinds.py`), written before looking at returns. A kind's
score for a day is good minus bad headlines over the last 5 calendar days, less its own average over the 250 days before.

**Expected effects, from the guide** (each group against the average of all groups, after removing its usual sensitivity to the market):

| Kind | Good news should lift |
|---|---|
| trade | industrial parks, seafood and textile |
| domestic rates and liquidity | property, brokers |
| oil price up | oil and gas (up), airlines (down) |
| bonds and inspections (bad only) | property, brokers |

That is 8 pairs. No other pair counts as evidence, whatever it shows.

**Test.** Weekly dates. Correlation between the kind's score and the group's return over the next 5 and 21 sessions, with 95% ranges from
resampling whole quarters. The windows around the 12 events the guide was written from (20 sessions after each) are left out.

**Pass:** the average of the 8 correlations, signed as expected, is above 0 with its whole range above 0, at 5 or at 21 sessions (97.5% ranges, as
there are two tries), on 2021-2025. Then one look at 2026 must have the same sign. If it fails, news gets no weight in the ranking and is
shown as information only.

## Result, 2026-12-26: FAILED on 2021-2025, so 2026 was not looked at

Archive complete: 2,185 days, 2021-01-01 to 2026-12-25, both sections, no day missing. Signals from `news_kinds.py`, not from the LLM.

| Horizon | Weeks | Average of the 8 correlations | 97.5% range |
|---|---:|---:|---|
| 5 sessions | 207 | +0.019 | -0.057 to +0.100 |
| 21 sessions | 205 | -0.017 | -0.094 to +0.069 |

- No weight for news in the ranking; information only.
- Limits: these word rules miss most big stories (they found 5 of 13 in the first judge test), so this says "not shown with this signal", not "news never
  matters". Trade headlines were rare before 2025 (7 to 18 a year), and big events are few, so a small effect could be missed.
