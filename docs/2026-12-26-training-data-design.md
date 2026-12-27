# Which data is good enough to train on, and how much weight does each kind deserve?

Asked by the owner on 2026-12-26: check every dataset, set criteria, add data per stock, weigh it, and prepare training data for the local LLM.
Written while the extra data was still being collected, before any result. Research only: nothing live changes.

## Criteria: a dataset must pass all of 1 to 5 before it may be used for training
1. **Correct.** Agrees with a second source or with itself. At most 0.5% of rows impossible, and those become missing.
2. **Known at the time.** Every value has the day it became public, or a safe delay is added.
3. **Enough.** A value for at least 80% of the stock-weeks of 2018-2025.
4. **Different between stocks.** On a normal day at least 20 different values among 100 stocks. A number that is the same for all cannot rank stocks.
5. **Alive.** Still updated, so that a trained model could use it.
6. **Useful** (decides its weight, not whether it is kept): see the test below.

## Data, one row per stock and week
The 100 most traded stocks of each week since 2018 (258 stocks in all). Result: the return over the next 21 sessions (1 month), and 5 sessions, against
the average of the group, bought at the next open. Everything as in `2026-12-25-ranking-test-design.md`.

| Kind | Source | Known from | Values (expected effect fixed now) |
|---|---|---|---|
| price | DNSE, adjusted | same evening | the 12 of the ranking test |
| foreign | CafeF | one session late | the 3 of the ranking test |
| results | CafeF, quarterly | 45 days after the quarter ends | profit of 4 quarters / own capital (+); profit against the same quarter a year before / own capital (+) |
| insiders | CafeF | day after publication | shares insiders bought minus sold in 90 days / daily volume (+); plans to sell minus plans to buy in 30 days / daily volume (-) |
| orders | CafeF | one session late | wanted buying minus selling volume, share, 5 and 20 sessions (+); size of an average buy order against a sell order, 20 sessions (+) |
| news | CafeF per stock | articles up to the origin day | articles in 7 days against the stock's own year (no sign expected) |
| own trading of brokers | CafeF | one session late | only from 31 December 2025: fails criterion 3, recorded for later |

CafeF's "total assets" is wrong for HPG (smaller than its own capital), so it is not used.

## Test of usefulness (once, on 2021-2025)
For each kind except price: ridge (alpha 100) on ranks with price alone, and with price plus that kind; trained each year on the years before it. Gain =
difference of the weekly rank correlation (IC), paired by week. **Pass:** gain above 0 with its whole range above 0. Five kinds and two horizons are ten tries,
so the range is 99.5%, not 95%. 2026 has been used once already; it is reported, but decides nothing. A pass leads to a live background trial.

## Weights
- **Rows.** Each week counts the same, whatever the number of stocks. No row appears twice. No extra weight for recent years: that would be one more thing to tune.
- **Kinds of data.** The ridge learns one weight per value for all stocks.
- **Per stock.** 258 separate sets of weights would mostly be noise. So first: do stocks differ more than chance? For each value, compare the spread between
  stocks of its correlation with the result to the spread after shuffling the results in time (blocks of 26 weeks). Only a value whose spread is above 99% of the shuffles gets a weight per
  stock, pulled towards the common weight in proportion to the noise.

## Training file for the local LLM
One JSON line per stock and week: a question in plain words (each value as very low / low / middle / high / very high within the group, and up to 5 headlines of the last
14 days), and the answer `better`, `middle` or `worse`: the third of the group in which the stock ended after 21 sessions.
- Training 2018 to 2024, check 2025, final 2026. Rows whose result reaches into the next part are dropped.
- Headlines: the stock code and years are replaced ("this stock", "last year"). Company names stay, so a model can still recognise some companies.
- No date in the question. A model may remember old news and prices, so only weeks after its training ended can count as evidence.
- Only kinds that pass criteria 1 to 5. The file notes which kinds passed the usefulness test.
- Each line has its weight.

**Training itself needs a GPU, which is not approved.** It makes sense only if a small model shows on this same data that there is something to learn.

## Training and grading the LLM (`vn_chronos/llm_train.py`)
- LoRA adapter, r 16, alpha 32, all linear layers, 4-bit base model, 2 rounds, rate 1e-4, 16 lines at a time. One attempt with these values, no search.
- The loss covers only the answer, multiplied by the weight of the line. Score of a stock = how much more likely the model finds "better" than "worse".
- **Pass:** on the 2025 weeks after the last day the model can have read about, its weekly IC is above that of a ridge trained on the same rows, with the whole
  95% range of the difference above 0. If fewer than 26 such weeks exist, there is no verdict on 2025 and the 2026 file is used instead, once.
- Tested on a tiny random model on the processor. NOT tested: the 4-bit loading on a GPU, and moving the result into Ollama.

## Known limits
- Quarterly results are today's version; later corrections by the company are not visible.
- Companies that left the exchange before May 2026 are mostly missing, which flatters every method.

## State of the existing data (2026-12-26)
- Prices: 7,550 rows had a high below, or a low above, the open or close; repaired from the open and close. Backup `prices.before-2026-12-26-refresh.tgz`.
- Foreign ownership outside 0-100% (518 rows) is treated as missing.
- Hanoi stocks have no trades on 24 and 25 December: they move to HOSE and trade there from 28 December, with a 7% daily limit. Run `clean_data refresh` after that.
- Criteria on real data: price and foreign pass 1 to 5. The other kinds are still being collected.

## Data corrections made before the usefulness test (2026-12-27)

Found by checking the finished download, before any result was seen:

- TCB, HDB and BVB had no company results: one broken old quarter empties CafeF's whole answer. The collector now asks for fewer quarters until it gets one. All 258 stocks have results.
- A quarterly profit of exactly 0 (20 of 10,200 quarters) means "unknown"; the after-tax figure is used instead, otherwise the quarter is missing.
- A quarter with a profit or loss larger than the company's capital is treated as missing.
- The same headline is shown only once in a question.
- Orders: days without figures are missing, not zero. Order volume was below the traded volume on 5 of 148,956 checked days.
- Years in dates written with dots (quý 4.2017) are hidden too. Found after the usefulness test; it touches only the question text, not the numbers in that test.

## Results (2026-12-27, usefulness test run once)

All six kinds pass criteria 1 to 5, for 258 stocks. Gain in weekly IC over price alone, 259 weeks of 2021-2025, with the 99.5% range:

| Kind | 5 sessions | 21 sessions | Pass |
|---|---|---|---|
| orders | +0.021 (0.003 to 0.038) | +0.023 (0.000 to 0.046) | yes, both |
| foreign | +0.000 (-0.007 to 0.007) | -0.003 (-0.012 to 0.007) | no |
| results | -0.001 (-0.005 to 0.002) | -0.005 (-0.012 to 0.001) | no |
| insiders | -0.000 (-0.003 to 0.002) | -0.002 (-0.005 to 0.001) | no |
| news (number of articles) | +0.002 (-0.002 to 0.005) | -0.000 (-0.002 to 0.002) | no |

IC with orders: 0.029 (5 sessions, price alone 0.009) and 0.042 (21 sessions, price alone 0.018).
Weights per stock: none of the 23 values differs between stocks more than chance, so all stocks share one set of weights.

Checks made after the result; they explain it and change nothing:
- Orders are a day old when used and the purchase is at the next open, so nothing is known too early.
- Without stocks stuck at their limit (1.2% of rows): still passes on both horizons. With orders one more day old: passes for 5 sessions, just misses for 21 (-0.0002).
- Gain per year: 5 sessions positive in 4 of 5 years (not 2021); 21 sessions in all 5.
- Most of it comes from the size of an average buy order against an average sell order (simple IC 0.065 on 21 sessions).
- **No profit shown:** ten best stocks minus the group after costs, +0.01% per week (-0.26% to +0.32%) and +0.08% per 21 sessions (-0.76% to +0.96%).
- **2026 does not confirm it:** gain +0.004 and +0.002, ranges across 0. Price alone was unusually good that year (0.066 and 0.112).

Training files: 31,458 lines for training (2018-2024), 4,693 to check (2025), 4,495 final (2026); no repeated line, own stock code never visible, each week the same total weight. 55 training lines still show a year.
