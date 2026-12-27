"""Weighted training data per stock and week. Rules: docs/2026-12-26-training-data-design.md

    python -m vn_chronos.training_set criteria     # criteria 1 to 5 for every kind of data
    python -m vn_chronos.training_set usefulness   # criterion 6 and the per-stock question, once
    python -m vn_chronos.training_set build        # table and questions for the kinds that pass 1 to 5
"""

import gzip
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from vn_chronos import rank_test as rt
from vn_chronos.collect_extra import OUT

SET_DIR = os.environ.get("SET_DIR", "/root/reports/vn_training_set")
KNOWN_AFTER = 45
KINDS = {"price": rt.PRICE, "foreign": rt.FOREIGN, "results": ["fi_roe", "fi_growth"], "insiders": ["in_net90", "in_plan30"],
         "orders": ["or_net5", "or_net20", "or_size20"], "news": ["nw_burst"]}
YEARS = rt.YEARS
WORDS = ["very low", "low", "middle", "high", "very high"]
NAMES = {
    "ret5": "price change, 1 week", "ret20": "price change, 1 month", "ret60": "price change, 3 months", "ret120": "price change, 6 months",
    "mom12": "price change over the year before last month", "vol20": "price swings, 1 month", "vol60": "price swings, 3 months",
    "high52": "closeness to the highest price of the year", "turn": "trading this week against the last 3 months", "illiq": "price impact of trading",
    "beta": "sensitivity to the market", "size": "money traded per day", "ff_net5": "foreign net buying, 1 week", "ff_net20": "foreign net buying, 1 month",
    "ff_own20": "change of foreign ownership, 1 month", "fi_roe": "yearly profit on own capital", "fi_growth": "quarterly profit against a year before",
    "in_net90": "net buying by insiders, 3 months", "in_plan30": "insiders' plans to sell, 1 month", "or_net5": "buy orders against sell orders, 1 week",
    "or_net20": "buy orders against sell orders, 1 month", "or_size20": "size of a buy order against a sell order", "nw_burst": "news this week against a normal week",
}


def results(finance: dict[str, list[dict]], days: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    roe, growth = {}, {}
    for code, rows in finance.items():
        if not rows:
            continue
        d = pd.DataFrame(rows)
        d.index = pd.PeriodIndex.from_fields(year=d["year"], quarter=d["quarter"], freq="Q")
        d = d.reindex(columns=["NetIncome", "LNSTTNDN", "TotalOwnerCapital", "VonQui"]).astype(float)
        d = d.reindex(pd.period_range(d.index.min(), d.index.max(), freq="Q"))
        own = d["TotalOwnerCapital"].fillna(d["VonQui"]).where(lambda x: x > 0)
        profit = d["NetIncome"].where(d["NetIncome"] != 0, d["LNSTTNDN"])  # CafeF writes 0 for some unknown profits
        profit = profit.where((profit != 0) & (profit.abs() <= own))
        known = d.index.end_time.normalize() + pd.Timedelta(days=KNOWN_AFTER)
        for out, value in ((roe, profit.rolling(4).sum() / own), (growth, (profit - profit.shift(4)) / own)):
            v = pd.Series(value.to_numpy(), known)
            out[code] = v.reindex(v.index.union(days)).ffill(limit=100).reindex(days)
    return {"fi_roe": pd.DataFrame(roe, days), "fi_growth": pd.DataFrame(growth, days)}


def insider(trades: dict[str, list[dict]], volume: pd.DataFrame) -> dict[str, pd.DataFrame]:
    days, usual = volume.index, volume.rolling(60, min_periods=20).mean()
    net, plan = {}, {}
    for code, rows in trades.items():
        if code not in volume:
            continue
        d = pd.DataFrame([r for r in rows if r.get("published")], columns=["published", "bought", "sold", "plan_buy", "plan_sell"])
        d["day"] = pd.to_datetime(d["published"]) + pd.Timedelta(days=1)
        d = d.set_index("day").drop(columns="published").astype(float).fillna(0).groupby(level=0).sum()
        full = d.reindex(pd.date_range(days[0] - pd.Timedelta(days=100), days[-1])).fillna(0)
        net[code] = (full["bought"] - full["sold"]).rolling(90).sum().reindex(days)
        plan[code] = (full["plan_sell"] - full["plan_buy"]).rolling(30).sum().reindex(days)
    return {"in_net90": pd.DataFrame(net, days) / usual[list(net)].where(lambda x: x > 0).bfill(),
            "in_plan30": pd.DataFrame(plan, days) / usual[list(plan)].where(lambda x: x > 0).bfill()}


def order_flow(orders: dict[str, list[dict]], days: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    out: dict[str, dict] = {"or_net5": {}, "or_net20": {}, "or_size20": {}}
    for code, rows in orders.items():
        if not rows:
            continue
        d = pd.DataFrame(rows).drop_duplicates("day")
        d = d.set_index(pd.to_datetime(d["day"])).drop(columns="day").astype(float).reindex(days).shift(1)
        d = d.where((d > 0).all(axis=1))
        for n, least in ((5, 3), (20, 12)):
            b, s = (d[c].rolling(n, min_periods=least).sum() for c in ("buy_vol", "sell_vol"))
            out[f"or_net{n}"][code] = (b - s) / (b + s)
        r = d.rolling(20, min_periods=12).sum()
        out["or_size20"][code] = (r["buy_vol"] / r["buy_orders"]) / (r["sell_vol"] / r["sell_orders"])
    return {k: pd.DataFrame(v, days) for k, v in out.items()}


def news_burst(news: dict[str, list[dict]], days: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    out = {}
    for code, rows in news.items():
        n = pd.Series(pd.to_datetime([r["at"][:10] for r in rows])).value_counts()
        full = n.reindex(pd.date_range(days[0] - pd.Timedelta(days=400), days[-1])).fillna(0)
        usual = full.rolling(365).sum() / 365 * 7
        out[code] = np.log((full.rolling(7).sum() + 1) / (usual + 1)).where(usual > 0).reindex(days)
    return {"nw_burst": pd.DataFrame(out, days)}


def row_weights(t: pd.DataFrame) -> pd.Series:
    w = 1 / t.groupby("day")["y"].transform("size")
    return w * len(w) / w.sum()


def part_of(day: pd.Series, sessions: pd.DatetimeIndex, h: int) -> pd.Series:
    """Training to 2024, check 2025, final 2026. A result that ends in a later part belongs to none."""
    name = lambda d: "train" if d.year <= 2024 else "check" if d.year == 2025 else "final"
    end = [sessions[i] if (i := sessions.searchsorted(d) + h + 1) < len(sessions) else d for d in day]
    return pd.Series([name(d) if name(d) == name(e) else "gap" for d, e in zip(day, end)], day.index)


def masked(title: str, code: str, year: int = 2024) -> str:
    """A model must not recognise the stock or the year and answer from memory."""
    names = {-1: "last year", 0: "this year", 1: "next year"}

    def when(m: re.Match) -> str:
        gap = int(m[0]) - year
        return names.get(gap, "an earlier year" if gap < 0 else "a later year")

    title = re.sub(rf"(?<!\w){code}(?!\w)", "this stock", title, flags=re.IGNORECASE)
    return re.sub(r"(?<!\d)20[0-3]\d(?!\d|[.,]\d)", when, title)


def questions(t: pd.DataFrame, news: dict[str, list[dict]], cols: list[str]) -> list[dict]:
    third = t.groupby("day")["y"].rank(pct=True, method="first")
    out = []
    for i, r in t.iterrows():
        facts = [f"- {NAMES[c]}: {WORDS[min(4, int((r[c] + 0.5) * 5 - 1e-9))]}" for c in cols if pd.notna(r[c])]
        first, last = str((r["day"] - pd.Timedelta(days=13)).date()), str(r["day"].date())
        seen = sorted((a for a in news.get(r["sym"], []) if first <= a["at"][:10] <= last), key=lambda a: a["at"], reverse=True)
        titles = list(dict.fromkeys(masked((a["t"] or "").strip(), r["sym"], r["day"].year) for a in seen))[:5]
        heads = [f"- {x}" for x in titles] or ["- none"]
        q = "\n".join(["A Vietnamese stock compared with the 100 most traded ones:", *facts, "News of the last two weeks:", *heads,
                       "Over the next month, will it do better, middle or worse than the others?"])
        out.append({"sym": r["sym"], "day": last, "weight": round(float(r["w"]), 4), "question": q,
                    "answer": "worse" if third[i] <= 1 / 3 + 1e-9 else "middle" if third[i] <= 2 / 3 + 1e-9 else "better"})
    return out


def load_extra(kind: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    folder = os.path.join(OUT, kind)
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if name.endswith(".json"):
            with open(os.path.join(folder, name), encoding="utf-8") as f:
                out.setdefault(name[:3], []).extend(json.load(f))
    return out


def raw_features(p: rt.Panel) -> dict[str, pd.DataFrame]:
    days = p.close.index
    f = {k: v for k, v in rt.features(p).items() if k in rt.PRICE + rt.FOREIGN}
    f |= results(load_extra("finance"), days) | insider(load_extra("insiders"), p.volume)
    f |= order_flow(load_extra("orders"), days) | news_burst(load_extra("news"), days)
    return {k: v.reindex(columns=p.close.columns) for k, v in f.items()}


def full_table(p: rt.Panel, h: int, f: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The ranking test's rows and results, with ranks of every kind. A missing value stays missing."""
    t = rt.table(p, h)[["sym", "day", "raw", "y"]]
    for k, v in f.items():
        t[k] = v.stack().reindex(pd.MultiIndex.from_frame(t[["day", "sym"]])).to_numpy()
    return t


def ranks(t: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return t.assign(**{c: t.groupby("day")[c].rank(pct=True) - 0.5 for c in cols})


def criteria(t: pd.DataFrame) -> dict[str, dict]:
    past = t[(t["day"] >= rt.TRAIN_START) & (t["day"].dt.year <= 2025)]
    out = {}
    for kind, cols in KINDS.items():
        have = [c for c in cols if c in past and past[c].notna().any()]
        if len(have) < len(cols):
            out[kind] = {"pass": False, "why": "not collected"}
            continue
        filled = past[cols].notna().mean()
        different = past.groupby("day")[cols].nunique().median()
        last = t.loc[t[cols].notna().all(axis=1), "day"].max()
        ok = {"enough": filled.min() >= 0.8, "different": different.min() >= 20, "alive": last >= t["day"].max() - pd.Timedelta(days=14)}
        out[kind] = {"pass": all(ok.values()), **{k: bool(v) for k, v in ok.items()}, "filled": filled.round(3).to_dict(),
                     "different_values": different.astype(int).to_dict(), "last": str(last.date())}
    return out


def ridge_scores(t: pd.DataFrame, cols: list[str], h: int, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    out = []
    for year in YEARS:
        train, test = rt.split(t, year, h, sessions)
        m = Ridge(alpha=100).fit(train[cols].fillna(0), rt._target(train), sample_weight=row_weights(train))
        out.append(test.assign(score=m.predict(test[cols].fillna(0))))
    return pd.concat(out)


def gain(base: pd.Series, more: pd.Series, block: int, level: float = 0.995, n: int = 20_000) -> dict:
    d = (more - base).dropna().to_numpy()
    rng, k = np.random.default_rng(0), int(np.ceil(len(d) / block))
    idx = (rng.integers(0, len(d), (n, k))[:, :, None] + np.arange(block)).reshape(n, -1)[:, : len(d)] % len(d)
    low, high = np.quantile(d[idx].mean(axis=1), [(1 - level) / 2, (1 + level) / 2])
    return {"gain": round(float(d.mean()), 4), "range": [round(float(low), 4), round(float(high), 4)], "weeks": len(d), "pass": bool(low > 0)}


def stock_spread(t: pd.DataFrame, col: str, block: int = 26, n: int = 200) -> dict:
    """Do stocks differ in how a value works for them, more than chance?"""
    x, y = (t.pivot(index="day", columns="sym", values=c) for c in (col, "y"))
    enough = (x.notna() & y.notna()).sum() >= 100
    x, y = x.loc[:, enough], y.loc[:, enough]

    def spread(yy: pd.DataFrame) -> float:
        return float(x.corrwith(yy).std())

    rng, parts = np.random.default_rng(0), [np.arange(i, min(i + block, len(y))) for i in range(0, len(y), block)]
    chance = []
    for _ in range(n):
        order = np.concatenate([parts[i] for i in rng.permutation(len(parts))])
        chance.append(spread(pd.DataFrame(y.to_numpy()[order], y.index, y.columns)))
    real = spread(y)
    return {"stocks": int(enough.sum()), "spread": round(real, 4), "chance_99": round(float(np.quantile(chance, 0.99)), 4),
            "own_weights": bool(real > np.quantile(chance, 0.99))}


def main(step: str) -> None:
    os.makedirs(SET_DIR, exist_ok=True)
    p = rt.load_panel()
    f = raw_features(p)
    raw = {h: full_table(p, h, f) for h in rt.HORIZONS}
    passed = criteria(raw[21])
    if step == "criteria":
        print(json.dumps(passed, indent=1))
        return
    if any(v.get("why") for v in passed.values()):
        sys.exit("not all kinds are collected yet")
    use = [k for k, v in passed.items() if v["pass"]]
    if step == "usefulness":
        path, sessions, res = os.path.join(SET_DIR, "usefulness.json"), p.close.index, {"criteria": passed, "gain": {}, "stocks_differ": {}}
        for h, block in rt.HORIZONS.items():
            t = ranks(raw[h], [c for k in use for c in KINDS[k]])
            base = rt.weekly_ic(ridge_scores(t, rt.PRICE, h, sessions))
            res["gain"][str(h)] = {"price_ic": round(base.mean(), 4), **{k: gain(base, rt.weekly_ic(ridge_scores(t, rt.PRICE + KINDS[k], h, sessions)), block)
                                                                      for k in use if k != "price"}}
            if h == 21:
                past = t[t["day"].dt.year <= 2025]
                res["stocks_differ"] = {c: stock_spread(past, c) for k in use for c in KINDS[k]}
        rt.save_once(path, res)
        print(json.dumps(res, indent=1))
        return
    cols = [c for k in use for c in KINDS[k]]
    t = ranks(raw[21].dropna(subset=["y"]).reset_index(drop=True), cols)
    t["part"] = part_of(t["day"], p.close.index, 21)
    t = t[(t["day"] >= rt.TRAIN_START) & (t["part"] != "gap")].reset_index(drop=True)
    t["w"] = row_weights(t)
    t.to_csv(os.path.join(SET_DIR, "table.csv.gz"), index=False)
    news = load_extra("news")
    counts = {}
    for part, g in t.groupby("part"):
        lines = questions(g, news, cols)
        counts[part] = {"lines": len(lines), "stocks": g["sym"].nunique(), **pd.Series([x["answer"] for x in lines]).value_counts().to_dict()}
        with gzip.open(os.path.join(SET_DIR, f"{part}.jsonl.gz"), "wt", encoding="utf-8") as out:
            out.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in lines)
    with open(os.path.join(SET_DIR, "usefulness.json")) as done:  # the test comes before the files
        useful = {h: [k for k, v in g.items() if isinstance(v, dict) and v["pass"]] for h, g in json.load(done)["gain"].items()}
    with open(os.path.join(SET_DIR, "about.json"), "w") as out:
        json.dump({"criteria": passed, "kinds": use, "useful": useful, "parts": counts}, out, indent=1, default=int)
    print(json.dumps({"kinds": use, "parts": counts}, indent=1, default=int))


if __name__ == "__main__":
    main(sys.argv[1])
