"""Clean, current copy of the price data plus foreign trading, for the ranking test. Never writes to the originals.

    python -m vn_chronos.clean_data prices    # DNSE, needs DNSE_API_KEY / DNSE_API_SECRET
    python -m vn_chronos.clean_data index     # after prices: fills days DNSE's index history lacks, from CafeF
    python -m vn_chronos.clean_data foreign   # CafeF, slow on purpose; stops at the first refusal; safe to run again
    python -m vn_chronos.clean_data refresh   # DNSE: downloads again the stocks that stop before the index does
    python -m vn_chronos.clean_data check     # lists faults, exit code 1 if there are any
"""

import glob
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime

import numpy as np
import pandas as pd

RAW_DIR = os.environ.get("RAW_DIR", "/root/reports/vn_training_data")
CLEAN_DIR = os.environ.get("CLEAN_DIR", "/root/reports/vn_clean")
END = os.environ.get("END_DATE", "2026-12-25")
MIN_VALUE_BN = 5.0
TOP = 100
FLOW_START = 2018
FLOW_PAUSE = float(os.environ.get("FLOW_PAUSE", "1.5"))
FLOW_URL = (
    "https://cafef.vn/du-lieu/Ajax/PageNew/DataHistory/GDKhoiNgoai.ashx"
    "?Symbol={}&StartDate={}&EndDate={}&PageIndex={}&PageSize=30"
)

INDEX_URL = (
    "https://cafef.vn/du-lieu/Ajax/PageNew/DataHistory/PriceHistory.ashx"
    "?Symbol=VNINDEX&StartDate={}&EndDate={}&PageIndex={}&PageSize=30"
)


def is_stock(code: str) -> bool:
    """Warrants, funds and futures have longer codes."""
    return re.fullmatch(r"[A-Z][A-Z0-9]{2}", code) is not None


def enclose(d: pd.DataFrame) -> pd.DataFrame:
    """High and low must enclose open and close. A low of 0 is a missing value."""
    d = d.copy()
    d["high"] = d[["open", "high", "low", "close"]].max(axis=1)
    d["low"] = d[["open", "high", "low", "close"]].where(lambda x: x > 0).min(axis=1)
    return d


def clean(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["day"] = pd.to_datetime(d["time"], errors="coerce", format="mixed").dt.normalize()
    for c in ("open", "high", "low", "close", "volume"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["day", "open", "close"]).sort_values("time")
    d = d[(d["close"] > 0) & (d["open"] > 0)].drop_duplicates("day", keep="last")
    return enclose(d.set_index("day")[["open", "high", "low", "close", "volume"]].sort_index())


def daily_value_bn(d: pd.DataFrame) -> pd.Series:
    return (d["close"] * d["volume"] / 1e6).rolling(60, min_periods=50).median()


def candidates() -> list[str]:
    out = []
    for path in sorted(glob.glob(os.path.join(RAW_DIR, "*.csv.gz"))):
        code = os.path.basename(path)[: -len(".csv.gz")]
        if not is_stock(code):
            continue
        d = clean(pd.read_csv(path)).loc["2015-01-01":]
        if len(d) >= 250 and daily_value_bn(d).max() >= MIN_VALUE_BN:
            out.append(code)
    return out


def fetch_index() -> pd.DataFrame:
    import requests

    from vn_chronos import fetch_data as fd

    path = "/price/ohlc"
    query = {"type": "INDEX", "symbol": "VNINDEX", "resolution": "1D", "from": int(pd.Timestamp("2010-01-01").timestamp()),
             "to": int((pd.Timestamp(END) + pd.Timedelta(days=1)).timestamp())}
    headers = fd._dnse_headers(os.environ["DNSE_API_KEY"], os.environ["DNSE_API_SECRET"], path)
    r = requests.get(fd.DNSE_BASE_URL + path, params=query, headers=headers, timeout=30)
    r.raise_for_status()
    j = r.json()
    return pd.DataFrame({"time": pd.to_datetime(j["t"], unit="s"), "open": j["o"], "high": j["h"], "low": j["l"],
                         "close": j["c"], "volume": j["v"]})


def missing_days(index: pd.DataFrame, prices_by_code: dict[str, pd.DataFrame]) -> pd.DatetimeIndex:
    """Days when at least half of the usual number of stocks traded but the index has no row."""
    n = pd.DataFrame({c: d["close"] for c, d in prices_by_code.items()}).loc["2015-01-01":].notna().sum(axis=1)
    traded = n[n >= n.rolling(21, min_periods=1, center=True).median() / 2].index
    return traded.difference(index.index)


def fill_index(index: pd.DataFrame, other: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Adds only the missing days. The sources must agree on a typical shared day; a few 2020 rows differ by up to 1.6%."""
    both = index.index.intersection(other.index)
    if len(both) and (other.loc[both, "close"] / index.loc[both, "close"] - 1).abs().median() > 0.002:
        raise ValueError("the two index sources disagree")
    return pd.concat([index, other.loc[other.index.intersection(days).difference(index.index)]]).sort_index()


def cafef_index(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    rows, page = [], 1
    while True:
        url = INDEX_URL.format(f"{start:%m/%d/%Y}", f"{end:%m/%d/%Y}", page)
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=20) as resp:
            got = (json.load(resp).get("Data") or {}).get("Data") or []
        rows += got
        time.sleep(FLOW_PAUSE)
        if len(got) < 30:
            break
        page += 1
    d = pd.DataFrame([{"day": datetime.strptime(x["Ngay"], "%d/%m/%Y"), "open": x["GiaMoCua"], "high": x["GiaCaoNhat"],
                       "low": x["GiaThapNhat"], "close": x["GiaDongCua"], "volume": x["KhoiLuongKhopLenh"]} for x in rows])
    return d.drop_duplicates("day").set_index("day").sort_index() if len(d) else d


def index() -> None:
    """DNSE's index history has holes (33 days, one of them the 6.7% fall of 28 January 2021). CafeF fills them."""
    path = os.path.join(CLEAN_DIR, "VNINDEX.csv.gz")
    idx = pd.read_csv(path, index_col="day", parse_dates=["day"])
    days = missing_days(idx, load_prices())
    for month in sorted({d.to_period("M") for d in days}):
        extra = cafef_index(month.start_time - pd.Timedelta(days=7), month.end_time + pd.Timedelta(days=7))
        if len(extra):
            idx = fill_index(idx, extra, days)
    idx.to_csv(path + ".tmp", compression="gzip")
    os.replace(path + ".tmp", path)
    print(f"[index] {len(days)} missing, still missing: {[str(d.date()) for d in missing_days(idx, load_prices())]}", flush=True)


def get_prices(code: str, fetch) -> tuple[pd.DataFrame, bool]:
    """DNSE no longer knows delisted stocks. Dropping them would hide the failures, so use the original file."""
    try:
        return clean(fetch(code, "2010-01-01", END)), False
    except RuntimeError as ex:
        if "invalid symbol" not in str(ex):
            raise
        return clean(pd.read_csv(os.path.join(RAW_DIR, f"{code}.csv.gz"))), True


def prices() -> None:
    from vn_chronos import fetch_data as fd

    out = os.path.join(CLEAN_DIR, "prices")
    os.makedirs(out, exist_ok=True)
    clean(fetch_index()).to_csv(os.path.join(CLEAN_DIR, "VNINDEX.csv.gz"))
    codes = candidates()
    print(f"[clean] {len(codes)} regularly traded stocks", flush=True)
    failed, from_original = {}, []
    for i, code in enumerate(codes, 1):
        path = os.path.join(out, f"{code}.csv.gz")
        if os.path.exists(path):
            continue
        for attempt in range(3):
            try:
                d, original = get_prices(code, fd.fetch_ohlcv_dnse)
                d.to_csv(path)
                from_original += [code] if original else []
                failed.pop(code, None)
                break
            except Exception as ex:
                failed[code] = str(ex)[:120]
                time.sleep(65 if "429" in str(ex) else 2)
        if i % 50 == 0:
            print(f"[clean] {i}/{len(codes)}", flush=True)
        time.sleep(0.8)
    with open(os.path.join(CLEAN_DIR, "prices_meta.json"), "w") as f:
        json.dump({"end": END, "stocks": len(codes), "failed": failed, "from_original": from_original, "at": datetime.now().isoformat()}, f, indent=1)
    print(f"[clean] prices done, failed: {failed}, from the original files: {from_original}", flush=True)


def load_prices() -> dict[str, pd.DataFrame]:
    return {
        os.path.basename(p)[: -len(".csv.gz")]: pd.read_csv(p, index_col="day", parse_dates=["day"])
        for p in sorted(glob.glob(os.path.join(CLEAN_DIR, "prices", "*.csv.gz")))
    }


def stale(prices_by_code: dict[str, pd.DataFrame], days: pd.DatetimeIndex) -> list[str]:
    """Stocks that stop before the index does, unless they stopped over 30 days earlier (delisted or suspended)."""
    end = days[-1]
    return [c for c, d in prices_by_code.items() if end - pd.Timedelta(days=30) <= d.index[-1] < end]


def refresh(fetch, pause: float = 0.8) -> dict[str, list[str]]:
    """The whole file is replaced, because dividends change older prices too."""
    days = pd.read_csv(os.path.join(CLEAN_DIR, "VNINDEX.csv.gz"), index_col="day", parse_dates=["day"]).index
    px = load_prices()
    new = {c: enclose(d) for c, d in px.items() if not enclose(d).equals(d)}
    done: dict[str, list[str]] = {"updated": [], "still_behind": []}
    for code in stale(px, days):
        got = clean(fetch(code, "2010-01-01", str(days[-1].date())))
        better = len(got) >= len(px[code]) and got.index[-1] > px[code].index[-1]
        if better:
            new[code] = got
        done["updated" if better else "still_behind"].append(code)
        time.sleep(pause)
    for code, d in new.items():
        path = os.path.join(CLEAN_DIR, "prices", f"{code}.csv.gz")
        d.to_csv(path + ".tmp", compression="gzip")
        os.replace(path + ".tmp", path)
    return done


def active_but_behind(prices_by_code: dict[str, pd.DataFrame], days: pd.DatetimeIndex, halt: int = 3) -> list[str]:
    """Late stocks that traded on nearly every one of 60 sessions and have been gone longer than a short halt."""
    out = []
    for c in stale(prices_by_code, days):
        last = prices_by_code[c].index[-1]
        before = days[days <= last][-60:]
        if (days > last).sum() > halt and before.isin(prices_by_code[c].index).mean() >= 0.9:
            out.append(c)
    return out


def problems(prices_by_code: dict[str, pd.DataFrame], index: pd.DataFrame) -> dict[str, list[str]]:
    found = {
        "index days missing": [str(d.date()) for d in missing_days(index, prices_by_code)],
        "active but behind": active_but_behind(prices_by_code, index.index),
        "high or low impossible": [c for c, d in prices_by_code.items() if not np.allclose(enclose(d), d)],
        "same day twice": [c for c, d in prices_by_code.items() if d.index.has_duplicates],
    }
    return {k: v for k, v in found.items() if v}


def check() -> None:
    index = pd.read_csv(os.path.join(CLEAN_DIR, "VNINDEX.csv.gz"), index_col="day", parse_dates=["day"])
    found = problems(load_prices(), index)
    print(json.dumps(found, indent=1) if found else f"[check] no faults, data up to {index.index[-1].date()}", flush=True)
    sys.exit(1 if found else 0)


def valid_own(own: pd.Series) -> pd.Series:
    """CafeF sometimes gives a foreign ownership below 0% or above 100%."""
    return own.where(own.between(0, 100))


def years_needed(prices_by_code: dict[str, pd.DataFrame]) -> dict[str, set[int]]:
    """Years in which each stock is among the TOP most traded in some week, and the year before if that is early January."""
    value = pd.DataFrame({c: daily_value_bn(d) for c, d in prices_by_code.items()}).sort_index().loc[str(FLOW_START):]
    weekly = value.groupby(pd.Grouper(freq="W-FRI")).last().dropna(how="all")
    member = (weekly.rank(axis=1, ascending=False) <= TOP) & (weekly >= MIN_VALUE_BN)
    out: dict[str, set[int]] = {}
    for code in member.columns[member.any()]:
        days = member.index[member[code]]
        years = set(days.year) | set((days - pd.Timedelta(days=45)).year)
        out[code] = {y for y in years if y >= FLOW_START}
    return out


def year_ranges(years: set[int], end: str) -> list[tuple[str, str]]:
    last = pd.Timestamp(end)
    return [(f"01/01/{y}", min(pd.Timestamp(y, 12, 31), last).strftime("%m/%d/%Y")) for y in sorted(years)]


def flow_page(code: str, start: str, end: str, page: int) -> tuple[list[dict], int]:
    req = urllib.request.Request(FLOW_URL.format(code, start, end, page), headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.load(r).get("Data") or {}
    return data.get("Data") or [], int(data.get("TotalCount") or 0)


def patient_page(code: str, start: str, end: str, page: int) -> tuple[list[dict], int]:
    """If CafeF says "retry after N seconds", wait that long once. A second refusal ends the run: Kronos needs this site."""
    for attempt in (1, 2):
        try:
            return flow_page(code, start, end, page)
        except urllib.error.HTTPError as ex:
            if ex.code not in (403, 429, 503):
                raise
            wait = int(ex.headers.get("Retry-After") or 0)
            if attempt == 2 or ex.code == 403 or not 0 < wait <= 7200:
                sys.exit(f"[foreign] CafeF refused {code} {start} page {page} ({ex.code}): stopped")
            print(f"[foreign] CafeF asks to wait {wait} s ({code} {start} page {page})", flush=True)
            time.sleep(wait + 60)
    raise AssertionError


def kronos_hours(now: pd.Timestamp) -> bool:
    """Kronos reads CafeF at 17:15 and 21:00 VN."""
    return 16 <= now.hour < 22


def foreign() -> None:
    out = os.path.join(CLEAN_DIR, "foreign")
    os.makedirs(out, exist_ok=True)
    todo = [(c, y) for c, ys in years_needed(load_prices()).items() for y in ys]
    todo.sort(key=lambda x: (-x[1], x[0]))
    print(f"[foreign] {len(todo)} stock-years", flush=True)
    errors = 0
    for i, (code, year) in enumerate(todo, 1):
        path = os.path.join(out, f"{code}-{year}.csv")
        if os.path.exists(path):
            continue
        if kronos_hours(pd.Timestamp.now(tz="Asia/Ho_Chi_Minh")):
            sys.exit(f"[foreign] Kronos hours: stopped, {i - 1} of {len(todo)} done; run again after 22:00")
        (start, end), rows, page = year_ranges({year}, END)[0], [], 1
        while True:
            try:
                got, total = patient_page(code, start, end, page)
                errors = 0
            except (OSError, ValueError):
                got, total, errors = [], -1, errors + 1
            if errors >= 5:
                sys.exit(f"[foreign] 5 failures in a row: stopped, {i - 1} of {len(todo)} done")
            time.sleep(FLOW_PAUSE if total >= 0 else 10)
            if total < 0:
                continue
            rows += got
            if not got or len(rows) >= total:
                break
            page += 1
        d = pd.DataFrame([{"day": datetime.strptime(r["Ngay"], "%d/%m/%Y").date(), "net_val": r.get("GTDGRong"),
                           "own_pct": r.get("DangSoHuu")} for r in rows if r.get("Ngay")], columns=["day", "net_val", "own_pct"])
        d.drop_duplicates("day").sort_values("day").to_csv(path + ".tmp", index=False)
        os.replace(path + ".tmp", path)
        if i % 100 == 0:
            print(f"[foreign] {i}/{len(todo)}", flush=True)
    print("[foreign] done", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "refresh":
        from vn_chronos.fetch_data import fetch_ohlcv_dnse

        print(json.dumps(refresh(fetch_ohlcv_dnse)), flush=True)
    else:
        {"prices": prices, "index": index, "foreign": foreign, "check": check}[sys.argv[1]]()
