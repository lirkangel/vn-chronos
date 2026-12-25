"""Does market-wide news help rank stocks? Rules: docs/2026-12-26-news-weight-test.md.

    python -m vn_chronos.news_weight_test select NEWS.jsonl   # 2021-2025
    python -m vn_chronos.news_weight_test final NEWS.jsonl    # one look at 2026, only after select has passed
"""

import json
import sys

import numpy as np
import pandas as pd

from vn_chronos.news_kinds import kinds

GROUPS = {
    "banks": "ACB BID CTG HDB MBB SHB SSB STB TCB TPB VCB VIB VPB", "vingroup": "VIC VHM VRE", "property": "KDH NLG DXG PDR DIG NVL",
    "steel": "HPG HSG NKG", "brokers": "SSI VND HCM VCI", "oil_gas": "GAS PLX PVD BSR", "seafood_textile": "VHC ANV MSH TCM",
    "parks": "BCM KBC SZC GVR", "consumer": "MWG PNJ VNM MSN SAB", "airlines": "VJC HVN", "chemicals": "DGC DPM DCM",
    "tech": "FPT CMG", "power": "POW NT2 REE",
}
PAIRS = [("trade", "parks", 1), ("trade", "seafood_textile", 1), ("rates", "property", 1), ("rates", "brokers", 1),
         ("oil", "oil_gas", 1), ("oil", "airlines", -1), ("bonds", "property", 1), ("bonds", "brokers", 1)]
EVENTS = ["2025-04-02", "2026-11-25", "2024-11-05", "2025-06-12", "2026-02-27", "2025-12-11", "2022-10-21", "2025-10-17",
          "2022-10-06", "2026-04-07", "2022-06-10", "2024-08-02"]
HORIZONS = (5, 21)


def news_scores(lines) -> pd.DataFrame:
    """Per calendar day and kind: good minus bad over 5 days, less the average of the 250 days before."""
    rows, days, seen = [], set(), set()
    for x in lines:
        days.add(x["day"])
        for i in x["items"]:
            if (x["day"], i["u"]) not in seen:
                seen.add((x["day"], i["u"]))
                rows += [(x["day"], k, s) for k, s in kinds(i["t"]).items()]
    idx = pd.date_range(min(days), max(days))
    n = pd.DataFrame(rows, columns=["day", "kind", "s"]).groupby(["day", "kind"]).s.sum().unstack()
    n.index = pd.to_datetime(n.index)
    s = n.reindex(index=idx, columns=["trade", "rates", "oil", "bonds"]).fillna(0).rolling(5).sum()
    return s - s.shift(1).rolling(250, min_periods=120).mean()


def group_excess(open_: pd.DataFrame, close: pd.DataFrame, h: int) -> pd.DataFrame:
    """Open of the next session to the open h sessions later, less beta (known on the day) times the average group."""
    member = {g: [c for c in v.split() if c in close] for g, v in GROUPS.items()}
    avg = lambda d: pd.DataFrame({g: d[m].mean(axis=1) for g, m in member.items() if m})
    day = avg(close.ffill(limit=5).pct_change(fill_method=None).clip(-0.07, 0.07))
    mkt = day.mean(axis=1)
    beta = day.rolling(250, min_periods=120).cov(mkt).div(mkt.rolling(250, min_periods=120).var(), axis=0)
    fwd = avg(open_.shift(-1 - h) / open_.shift(-1) - 1)
    return fwd - beta.mul(fwd.mean(axis=1), axis=0)


def evaluate(scores: pd.DataFrame, open_: pd.DataFrame, close: pd.DataFrame, start: str, end: str, draws: int = 2000) -> pd.DataFrame:
    days = close.index
    near = np.zeros(len(days), bool)
    for e in EVENTS:
        i = days.searchsorted(pd.Timestamp(e))
        near[i:i + 21] = True
    weekly = pd.Series(days, days)[~near].loc[start:end].groupby(pd.Grouper(freq="W-FRI")).last().dropna()
    out, rng = [], np.random.default_rng(0)
    for h in HORIZONS:
        y = group_excess(open_, close, h)
        last = days[days <= pd.Timestamp(end)][-1 - h - 1]           # the outcome must end inside the period
        w = pd.DatetimeIndex(weekly[weekly <= last])
        d = pd.DataFrame({i: sign * scores[k].reindex(w) for i, (k, _, sign) in enumerate(PAIRS)})
        r = pd.DataFrame({i: y[g].reindex(w) for i, (_, g, _) in enumerate(PAIRS)})
        keep = d.notna().all(axis=1) & r.notna().all(axis=1)
        d, r = d[keep], r[keep]

        def stat(ix):
            a, b = d.to_numpy()[ix], r.to_numpy()[ix]
            a, b = a - a.mean(0), b - b.mean(0)
            den = np.sqrt((a**2).sum(0) * (b**2).sum(0))
            return np.divide((a * b).sum(0), den, out=np.zeros(len(PAIRS)), where=den > 0)

        q = d.index.to_period("Q")
        parts = [np.flatnonzero(q == u) for u in q.unique()]
        boot = np.array([stat(np.concatenate([parts[j] for j in rng.integers(0, len(parts), len(parts))])).mean() for _ in range(draws)])
        each = stat(np.arange(len(d)))
        out.append({"h": h, "weeks": len(d), "mean_corr": each.mean(), "lo": np.quantile(boot, 0.0125), "hi": np.quantile(boot, 0.9875),
                    "pairs": {f"{k}->{g}": round(float(v), 3) for (k, g, _), v in zip(PAIRS, each)}})
    return pd.DataFrame(out)


def main(command: str, path: str) -> None:
    from vn_chronos.rank_test import load_panel

    p = load_panel()
    scores = news_scores(json.loads(x) for x in open(path))
    print("headlines kept per kind, days with a signal:", (scores.diff().abs() > 0).sum().to_dict())
    r = evaluate(scores, p.open, p.close, "2021-06-01", "2025-12-31")
    passed = bool((r.lo > 0).any())
    for x in r.to_dict("records"):
        print(f"2021-2025 {x['h']:2d} sessions, {x['weeks']} weeks: {x['mean_corr']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}] {x['pairs']}")
    print("PASS on 2021-2025" if passed else "FAIL: no weight for news")
    if command == "final" and passed:
        for x in evaluate(scores, p.open, p.close, "2026-01-01", "2026-12-25").to_dict("records"):
            print(f"2026 {x['h']:2d} sessions, {x['weeks']} weeks: {x['mean_corr']:+.3f} {x['pairs']}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
