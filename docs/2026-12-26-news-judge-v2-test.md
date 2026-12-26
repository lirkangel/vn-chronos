# Can word rules and the local LLM together tell big market news from small? Rules fixed before the test

Version 1 (LLM alone, qwen3 4B) failed on 2026-12-26: it found 8 of 13 big stories, 11 were needed.

**Version 2** (`vn_chronos/news_judge.py`): a wide word net drops about 93% of headlines; comment and advertising get 0; precise word rules decide
clear stories; the LLM (same model and instructions as version 1) judges the rest; fixed code gives the rating (0-3) and the direction.

**Practice** (proves nothing): the 237 headlines used up by version 1, and 240 from even months, December 2022 to October 2026.

**Test headlines**: odd months only, which nobody has read while building this. Days within 3 days of the events the guide was written from are
left out. Drawn with a fixed seed after the code is frozen (its hash is noted below).
- **A:** 300 random headlines that pass the net. If fewer than 15 are big, 100 more are drawn, before the LLM runs.
- **B:** 400 random headlines that the net drops. They get 0 without the LLM, so only the ratings are needed.

Claude rates A and B from the headline before the LLM answers. Rating 1 is borderline and does not count. How to rate:
- 2 or 3: done or officially proposed, and it reaches one important group or most of the market: a general US tariff, war that stops oil ships, a
  State Bank or many-bank rate change, a large move or long extreme of oil or the dollar, US inflation or a Fed decision, a national tax.
- 1: a routine move, one product, one more round of talks or threats, the street dollar price, domestic petrol.
- 0: comment, advertising, repeats, one company, another country's own affairs.

**Pass marks**, the same as version 1, all needed:
1. A: at most 6% of the unimportant ones are rated 2 or 3.
2. A: at least 85% of the big ones are rated 2 or 3.
3. A: the direction is right on at least 90% of those found.
4. B: none of the 400 is big. (One in 400 would already mean about three in ten big stories are lost, because far more headlines are dropped.)

One run. If it fails, these headlines become practice. If it passes, news still gets no weight until prices agree (`2026-12-26-news-weight-test.md`).

**Weak point:** Claude wrote the rules and rates the headlines, so both share the same view of what matters. The owner's review of the ratings, and the
price test, are the real checks.
