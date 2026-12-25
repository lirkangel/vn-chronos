# Can cleaner data and foreign trading predict which Vietnamese stocks beat the others?

Approved by the owner on 2026-12-25. Rules written before any result. Research only: nothing live changes.

## Why
VN-Chronos failed the chart race. Its training files (6 May 2026) mix stocks with warrants, funds and futures, 543 of 1,501 stocks
do not move on more than half their days, its smallest price step is 0.73%, and it sees closing prices only. Before paying for a
GPU, a small model must show that the better data holds something to learn.

## Data
- Originals in `/root/reports/vn_training_data` stay untouched. New copy: `/root/reports/vn_clean`.
- Stocks (three-letter codes) whose median traded value over 60 sessions ever reached 5 billion VND a day since 2015.
  Prices downloaded again from DNSE up to 2026-12-25, adjusted for dividends and splits. VN-Index from DNSE.
  Eight stocks DNSE no longer lists (such as BCG) come from the original files, so failed companies are not hidden.
- Foreign trading per stock and day from CafeF, 2018 to 2026, for the months in which a stock is in the group below.
- A one-day move beyond 16% breaks the exchange limits, so it is a data error or a special day: features and results that
  cross one are left out and counted.

## Question
At the last session of each week, for the 100 most traded stocks at that time (at least 5 billion VND a day, 250 sessions of
history): which will do better than the group's average over 5 sessions (1 week) and 21 sessions (1 month)?
Buy at the next session's open, sell at the open 5 or 21 sessions later. Foreign trading is used one session late.

## Candidates (settings fixed, no tuning)
| | Price and volume | plus foreign trading |
|---|---|---|
| Ridge on ranks, alpha 100 | A1 | A2 |
| Boosted trees (200 rounds, rate 0.03, 15 leaves, 500 per leaf, seed 0) | B1 | B2 |
| The same trees, 25 to 800 rounds, chosen on the last year before the test year | C1 | C2 |

C1 and C2 were added on 2026-12-25 at the owner's suggestion (more training rounds), before any result existed.

Trees also see the VN-Index trend and volatility. Simple rules to beat: 20-day losers, 12-month winners, calm stocks, stocks
foreigners sold.

## Steps
1. For each year 2021 to 2025: train on everything from 2018 whose result ended before that year, predict that year.
2. Per horizon, pick the candidate, and the simple rule, with the best average weekly rank correlation (IC) over 2021 to 2025.
3. Run only those two on 2026, once, trained on data up to the end of 2025.

## Pass mark, per horizon, on 2026
1. IC above zero, with the whole 95% range above zero (weeks drawn in blocks: 5 weeks for 1 week, 8 weeks for 1 month).
2. IC higher than the simple rule's.
3. Useful for trading only if the top 10, after 0.394% per round trip on the stocks changed, beats the group's average with the
   whole 95% range above zero. Reported apart: 1 and 2 without 3 means "a signal, not a trade".

Passing 1 and 2 leads to a proposal for further training of Chronos-2, which needs the owner's own yes. Failing means no GPU.

## Known limits
- Only stocks listed in May 2026 are known, so companies that disappeared earlier are missing. This flatters every method.
- 2026 is not untouched: Kronos's own ranking and foreign-trading research looked at parts of it. A pass must be confirmed live.
- 2026 has about 50 weeks and 11 separate months, so a small real effect can still fail.

## Result, 2026-12-26: FAILED, so no GPU training
Chosen on 2021-2025 by the rules above: C2 for 1 week (IC 0.025, range 0.002 to 0.043), B1 for 1 month (IC 0.049, range 0.014 to 0.077); the best
simple rule was "calm stocks" both times. The single run on 2026:

| | IC | 95% range | Top 10 against the group, after cost |
|---|---|---|---|
| 1 week, C2 | 0.067 | 0.034 to 0.108 | +0.01% (-0.39% to +0.57%) |
| 1 week, calm stocks | **0.084** | 0.032 to 0.136 | +0.30% (-0.10% to +0.77%) |
| 1 month, B1 | 0.092 | -0.030 to 0.155 | +0.40% (-1.55% to +1.67%) |
| 1 month, calm stocks | **0.146** | 0.065 to 0.210 | +1.83% (+0.65% to +3.07%) |

- 1 week: mark 1 passed, marks 2 and 3 failed. 1 month: all three failed.
- Foreign trading added almost nothing: C2 against C1 at 1 week 0.025 and 0.024; B2 against B1 at 1 month 0.046 and 0.049.
- Calm stocks are not proven either: over 2021-2025 their top 10 earned -0.02% a month after cost (-1.52% to +1.18%), and the IC was negative in 2021
  and 2023. Kronos will score the rule on future days only (trial `calm_rank_1m`).
- The estimates are fragile: restoring 33 missing index days (about 1% of days) moved B1's 1-month IC on 2021-2025 from 0.031 to 0.049.
- 2026 is now used up for this question.
