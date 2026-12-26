"""Ranking test: which stocks beat the group? Rules: docs/2026-12-25-ranking-test-design.md

    python -m vn_chronos.rank_test select     # 2021-2025, picks one candidate and one simple rule per horizon
    python -m vn_chronos.rank_test prices     # the same without foreign trading; an early look, decides nothing
    python -m vn_chronos.rank_test final      # 2026, once
"""

import glob
import json
import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from vn_chronos.clean_data import CLEAN_DIR, MIN_VALUE_BN, TOP, load_prices, valid_own, years_needed

HORIZONS = {5: 5, 21: 8}  # sessions held: weeks per bootstrap block
YEARS = [2021, 2022, 2023, 2024, 2025]
TRAIN_START = "2018-01-01"
JUMP = 0.16
COST = 0.00394
PRICE = ["ret5", "ret20", "ret60", "ret120", "mom12", "vol20", "vol60", "high52", "turn", "illiq", "beta", "size"]
FOREIGN = ["ff_net5", "ff_net20", "ff_own20"]
MARKET = ["mkt_ret20", "mkt_ret60", "mkt_vol20"]
CANDIDATES = {"A1": PRICE, "A2": PRICE + FOREIGN, "B1": PRICE + MARKET, "B2": PRICE + FOREIGN + MARKET,
              "C1": PRICE + MARKET, "C2": PRICE + FOREIGN + MARKET}
ROUNDS = [25, 50, 100, 200, 400, 800]  # C: the number of rounds is chosen on the last year before the test year
RULES = {"losers20": ("ret20", -1), "winners12m": ("mom12", 1), "calm": ("vol60", -1), "foreign_sold": ("ff_net20", -1)}


@dataclass
class Panel:
    open: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame
    index: pd.Series
    net: pd.DataFrame
    own: pd.DataFrame

    def until(self, day) -> "Panel":
        return Panel(*(getattr(self, f).loc[:day] for f in ("open", "close", "volume", "index", "net", "own")))


def _jump(p: Panel) -> pd.DataFrame:
    return p.close.ffill().pct_change(fill_method=None).abs() > JUMP


def features(p: Panel) -> dict[str, pd.DataFrame]:
    c = p.close.ffill(limit=5)
    r = c.pct_change(fill_method=None)
    m = p.index.pct_change(fill_method=None)
    jumped = _jump(p).astype(float)
    value = (p.close * p.volume * 1000).fillna(0)
    turnover = value.rolling(20).mean().where(lambda x: x > 0)
    var = m.rolling(120).var()
    cov = (r.mul(m, axis=0)).rolling(120).mean() - r.rolling(120).mean().mul(m.rolling(120).mean(), axis=0)
    net, own = p.net.shift(1), p.own.shift(1)
    spans = {
        "ret5": (c / c.shift(5) - 1, 5), "ret20": (c / c.shift(20) - 1, 20), "ret60": (c / c.shift(60) - 1, 60),
        "ret120": (c / c.shift(120) - 1, 120), "mom12": (c.shift(20) / c.shift(249) - 1, 249),
        "vol20": (r.rolling(20).std(), 20), "vol60": (r.rolling(60).std(), 60),
        "high52": (c / c.rolling(250).max() - 1, 250), "turn": (value.rolling(5).mean() / value.rolling(60).mean(), 1),
        "illiq": ((r.abs() / value.where(value > 0)).rolling(20, min_periods=10).mean(), 20),
        "beta": (cov.div(var, axis=0), 120), "size": (value.rolling(60).median(), 1),
        "ff_net5": (net.rolling(5, min_periods=3).sum() / turnover.shift(1), 1),
        "ff_net20": (net.rolling(20, min_periods=12).sum() / turnover.shift(1), 1),
        "ff_own20": (own - own.shift(20), 1),
    }
    return {k: f.where(jumped.rolling(n, min_periods=1).sum() == 0) for k, (f, n) in spans.items()}


def forward(p: Panel, h: int) -> pd.DataFrame:
    """Bought at the next open, sold at the open h sessions later (last price if the stock did not trade that day)."""
    entry = p.open.shift(-1)
    exit_ = p.open.fillna(p.close.ffill(limit=10)).shift(-1 - h)
    crossed = _jump(p).astype(float).rolling(h + 1, min_periods=1).sum().shift(-1 - h)
    return (exit_ / entry - 1).where(crossed == 0)


def table(p: Panel, h: int, top: int = TOP, min_value: float = MIN_VALUE_BN) -> pd.DataFrame:
    """One row per stock and week: features as ranks within the group (-0.5 to 0.5) and the result against the group."""
    days = p.close.index
    weekly = pd.Series(days, index=days).groupby(pd.Grouper(freq="W-FRI")).last().dropna()
    value = (p.close * p.volume / 1e6).rolling(60, min_periods=50).median()
    ok = (p.close.notna().cumsum() >= 250) & p.close.notna() & (value >= min_value)
    member = ok & (value.where(ok).rank(axis=1, ascending=False) <= top)
    f, y = features(p), forward(p, h)
    m = p.index.pct_change(fill_method=None)
    market = {"mkt_ret20": p.index / p.index.shift(20) - 1, "mkt_ret60": p.index / p.index.shift(60) - 1,
              "mkt_vol20": m.rolling(20).std()}
    out = []
    for d in weekly:
        syms = member.columns[member.loc[d]]
        if len(syms) < 20:
            continue
        t = pd.DataFrame({k: v.loc[d, syms].rank(pct=True) - 0.5 for k, v in f.items()}).fillna(0.0)
        for k, v in market.items():
            t[k] = v.loc[d]
        t["raw"] = y.loc[d, syms]
        t["y"] = t["raw"] - t["raw"].mean()
        t["day"] = d
        out.append(t.rename_axis("sym").reset_index())
    return pd.concat(out, ignore_index=True)


def split(t: pd.DataFrame, year: int, h: int, sessions: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on weeks whose result was known before the year started."""
    first = sessions.searchsorted(pd.Timestamp(year, 1, 1))
    last_train = sessions[max(0, first - h - 2)]
    train = t[(t["day"] >= TRAIN_START) & (t["day"] <= last_train)].dropna(subset=["y"])
    return train, t[t["day"].dt.year == year]


def _target(train: pd.DataFrame) -> np.ndarray:
    return (train.groupby("day")["y"].rank(pct=True) - 0.5).to_numpy()


def _trees(rounds: int, rows: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(max_iter=rounds, learning_rate=0.03, max_leaf_nodes=15,
                                         min_samples_leaf=min(500, max(20, rows // 20)), early_stopping=False, random_state=0)


def pick_rounds(train: pd.DataFrame, cols: list[str], year: int, h: int, sessions: pd.DatetimeIndex) -> int:
    fit, check = split(train, year - 1, h, sessions)
    model = _trees(max(ROUNDS), len(fit)).fit(fit[cols].to_numpy(), _target(fit))
    ics = {n: weekly_ic(check.assign(score=s)).mean()
           for n, s in enumerate(model.staged_predict(check[cols].to_numpy()), 1) if n in ROUNDS}
    return max(ics, key=ics.get)


def score(t: pd.DataFrame, name: str, year: int, h: int, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    train, test = split(t, year, h, sessions)
    if name in RULES:
        col, sign = RULES[name]
        return test.assign(score=sign * test[col])
    cols = CANDIDATES[name]
    if name[0] == "A":
        model = Ridge(alpha=100)
    else:
        rounds = 200 if name[0] == "B" else pick_rounds(train, cols, year, h, sessions)
        if name[0] == "C":
            print(f"  {h} {name} {year}: {rounds} rounds", flush=True)
        model = _trees(rounds, len(train))
    return test.assign(score=model.fit(train[cols].to_numpy(), _target(train)).predict(test[cols].to_numpy()))


def weekly_ic(t: pd.DataFrame) -> pd.Series:
    d = t.dropna(subset=["y"])
    return d.groupby("day")[["score", "y"]].apply(lambda g: g["score"].corr(g["y"], method="spearman") if len(g) >= 20 else np.nan).dropna()


def walk(t: pd.DataFrame, name: str, h: int, years: list[int], sessions: pd.DatetimeIndex) -> pd.Series:
    return pd.concat([weekly_ic(score(t, name, y, h, sessions)) for y in years])


def top_minus_group(t: pd.DataFrame, n: int = 10, hold_weeks: int = 1) -> pd.Series:
    picks, out = [], {}
    for d, g in t.dropna(subset=["raw"]).groupby("day"):
        best = g.nlargest(n, "score")
        before = picks[-hold_weeks] if len(picks) >= hold_weeks else set()
        changed = len(set(best["sym"]) - before) / len(best)
        out[d] = best["raw"].mean() - g["raw"].mean() - COST * changed
        picks.append(set(best["sym"]))
    return pd.Series(out)


def ci(x: pd.Series, block: int, n: int = 10_000) -> list[float]:
    a, rng = x.to_numpy(), np.random.default_rng(0)
    k = int(np.ceil(len(a) / block))
    starts = rng.integers(0, max(1, len(a) - block + 1), (n, k))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n, -1)[:, : len(a)]
    return [round(float(v), 4) for v in np.quantile(a[np.minimum(idx, len(a) - 1)].mean(axis=1), [0.025, 0.975])]


def save_once(path, data: dict) -> None:
    if os.path.exists(path):
        sys.exit(f"{path} exists: the final test runs once")
    text = json.dumps(data, indent=1, default=lambda v: v.item())
    with open(path, "w") as f:
        f.write(text)


def missing_foreign(need: dict[str, set[int]], folder) -> list[str]:
    return [f"{c}-{y}" for c, ys in sorted(need.items()) for y in sorted(ys) if not os.path.exists(os.path.join(folder, f"{c}-{y}.csv"))]


def load_panel() -> Panel:
    px = load_prices()
    idx = pd.read_csv(os.path.join(CLEAN_DIR, "VNINDEX.csv.gz"), index_col="day", parse_dates=["day"])["close"].loc["2015-01-01":]
    wide = lambda col: pd.DataFrame({c: d[col] for c, d in px.items()}).reindex(idx.index)
    files = glob.glob(os.path.join(CLEAN_DIR, "foreign", "*.csv"))
    if not files:
        empty = pd.DataFrame(np.nan, idx.index, list(px))
        return Panel(wide("open"), wide("close"), wide("volume"), idx, empty, empty)
    ff = pd.concat([pd.read_csv(f, parse_dates=["day"]).assign(sym=os.path.basename(f).split("-")[0]) for f in files])
    ff = ff.drop_duplicates(["day", "sym"])
    ff["own_pct"] = valid_own(ff["own_pct"])
    fl = lambda col: ff.pivot(index="day", columns="sym", values=col).reindex(index=idx.index, columns=list(px)).astype(float)
    return Panel(wide("open"), wide("close"), wide("volume"), idx, fl("net_val"), fl("own_pct"))


def main(step: str) -> None:
    if step != "prices":
        gaps = missing_foreign(years_needed(load_prices()), os.path.join(CLEAN_DIR, "foreign"))
        if gaps:
            sys.exit(f"foreign trading is incomplete: {len(gaps)} stock-years missing, such as {gaps[:3]}")
    p = load_panel()
    sel_path, fin_path = os.path.join(CLEAN_DIR, "select.json"), os.path.join(CLEAN_DIR, "final.json")
    res = {}
    if step == "final" and os.path.exists(fin_path):
        sys.exit(f"{fin_path} exists: the final test runs once")
    chosen = json.load(open(sel_path)) if step == "final" else None
    for h, block in HORIZONS.items():
        t = table(p, h)
        names = [chosen[str(h)]["candidate"], chosen[str(h)]["rule"]] if chosen else [*CANDIDATES, *RULES]
        if step == "prices":
            names = [n for n in names if n[1:] != "2" and n != "foreign_sold"]
        years = [2026] if chosen else YEARS
        r = {}
        for name in names:
            s = pd.concat([score(t, name, y, h, p.close.index) for y in years])
            ic, top = weekly_ic(s), top_minus_group(s, hold_weeks=1 if h == 5 else 4)
            r[name] = {"ic": round(ic.mean(), 4), "ic_range": ci(ic, block), "weeks": len(ic),
                       "by_year": ic.groupby(ic.index.year).mean().round(3).to_dict(),
                       "top10_after_cost": round(top.mean(), 5), "top10_range": ci(top, block)}
            print(h, name, r[name], flush=True)
        res[str(h)] = {"results": r, "rows": len(t), "missing_results": int(t["raw"].isna().sum())}
        if chosen:
            a, b = r[names[0]], r[names[1]]
            res[str(h)]["pass"] = {"ic_above_zero": a["ic_range"][0] > 0, "beats_rule": a["ic"] > b["ic"],
                                   "tradeable": a["top10_range"][0] > 0}
        else:
            res[str(h)]["candidate"] = max((n for n in names if n in CANDIDATES), key=lambda k: r[k]["ic"])
            res[str(h)]["rule"] = max((n for n in names if n in RULES), key=lambda k: r[k]["ic"])
        print(h, {k: v for k, v in res[str(h)].items() if k != "results"}, flush=True)
    if chosen:
        save_once(fin_path, res)
    elif step == "select":
        with open(sel_path, "w") as f:
            json.dump(res, f, indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1])
