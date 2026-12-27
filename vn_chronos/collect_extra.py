"""Extra data per stock from CafeF: results, insider trades, brokers' own trading, news and order counts.

    python -m vn_chronos.collect_extra        # slow on purpose, safe to run again, sleeps while Kronos needs the site

Stocks: those that were ever among the 100 most traded since 2018, as in the ranking test.
"""

import json
import os
import re
import time
import urllib.error
import urllib.request

import pandas as pd

from vn_chronos.clean_data import END, kronos_hours, load_prices, years_needed

OUT = os.environ.get("EXTRA_DIR", "/root/reports/vn_extra")
PAUSE = float(os.environ.get("EXTRA_PAUSE", "2"))
NEWS_START = "2018-01-01"
BASE = "https://cafef.vn/du-lieu/Ajax/PageNew/"


class Refused(Exception):
    """The site said no. Stop; Kronos needs it too."""


def fetch(url: str) -> dict:
    waited = False
    for attempt in range(5):
        while kronos_hours(pd.Timestamp.now(tz="Asia/Ho_Chi_Minh")):
            time.sleep(300)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://cafef.vn/"})
            with urllib.request.urlopen(req, timeout=30) as r:
                out = json.loads(r.read().decode("utf-8", "replace"))
            time.sleep(PAUSE)
            return out if isinstance(out, dict) else {}
        except urllib.error.HTTPError as ex:
            if ex.code in (403, 429, 503):
                wait = int(ex.headers.get("Retry-After") or 0)
                if waited or ex.code == 403 or not 0 < wait <= 7200:
                    raise Refused(f"{ex.code} {url}") from ex
                waited = True
                time.sleep(wait + 60)
                continue
            time.sleep(15)
        except (OSError, ValueError):
            time.sleep(15)
    raise RuntimeError(f"no usable answer: {url}")


def _when(value) -> pd.Timestamp | None:
    m = re.search(r"-?\d+", value or "")
    return pd.Timestamp(int(m[0]), unit="ms", tz="UTC").tz_convert("Asia/Ho_Chi_Minh") if m else None


def _day(text: str) -> str:
    return pd.to_datetime(text, format="%d/%m/%Y").strftime("%Y-%m-%d")


def finance(code: str, get) -> list[dict]:
    q = pd.Timestamp(END).to_period("Q") - 1

    def ask(kind: int) -> list[dict]:
        for n in range(60, 0, -4):  # one broken old quarter empties the whole answer, so ask for fewer until it is left out
            j = get(f"{BASE}FinanceReport.ashx?Type={kind}&Symbol={code}&TotalRow={n}&EndDate={q.quarter}-{q.year}&ReportType=Q&Sort=DESC")
            if (j.get("Data") or {}).get("Value"):
                return j["Data"]["Value"]
        return []

    out: dict[tuple[int, int], dict] = {}
    for r in ask(1) + ask(2):
        row = out.setdefault((r["Year"], r["Quater"]), {"year": r["Year"], "quarter": r["Quater"]})
        row.update({v["Code"]: v["Value"] for v in r["Value"]})
    return [out[k] for k in sorted(out)]


def insiders(code: str, get) -> list[dict]:
    j = get(f"{BASE}DataHistory/GDCoDong.ashx?Symbol={code}&StartDate=01/01/2017&EndDate=12/31/2026&PageIndex=1&PageSize=2000")
    keep = {"TransactionMan": "who", "TransactionManPosition": "position", "RelatedMan": "related", "PlanBuyVolume": "plan_buy",
            "PlanSellVolume": "plan_sell", "RealBuyVolume": "bought", "RealSellVolume": "sold", "TyLeSoHuu": "own_pct"}
    out = []
    for r in (j.get("Data") or {}).get("Data") or []:
        at = _when(r.get("PublishedDate"))
        out.append({"published": at.strftime("%Y-%m-%d") if at is not None else None, **{v: r.get(k) for k, v in keep.items()}})
    return out


def own_trading(code: str, get) -> list[dict]:
    j = get(f"{BASE}DataHistory/GDTuDoanh.ashx?Symbol={code}&StartDate=01/01/2018&EndDate=12/31/2026&PageIndex=1&PageSize=5000")
    rows = ((j.get("Data") or {}).get("Data") or {}).get("ListDataTudoanh") or []
    return [{"day": _day(r["Date"]), "buy_val": r["GtMua"], "sell_val": r["GtBan"]} for r in rows]


def news(code: str, get) -> list[dict]:
    out: dict[str, dict] = {}
    for page in range(1, 400):
        rows = get(f"{BASE}News.ashx?Symbol={code.lower()}&NewsType=0&PageIndex={page}&PageSize=30").get("Data") or []
        days = []
        for r in rows:
            at = _when(r.get("DeployDate"))
            if at is None:
                continue
            days.append(at.strftime("%Y-%m-%d"))
            url = (r.get("LinkDetail") or "").split("?")[0]
            if days[-1] >= NEWS_START and url not in out:
                out[url] = {"at": at.isoformat(timespec="minutes"), "t": r.get("Title"), "s": r.get("SubTitle"), "url": url}
        if not days or max(days) < NEWS_START:
            break
    return list(out.values())


def orders(code: str, year: int, get) -> list[dict]:
    out, page = [], 1
    while True:
        d = get(f"{BASE}DataHistory/ThongKeDL.ashx?Symbol={code}&StartDate=01/01/{year}&EndDate=12/31/{year}&PageIndex={page}&PageSize=30").get("Data") or {}
        rows = d.get("Data") or []
        out += [{"day": _day(r["Date"]), "buy_orders": r["SoLenhMua"], "buy_vol": r["KLDatMua"], "sell_orders": r["SoLenhDatBan"],
                 "sell_vol": r["KLDatBan"]} for r in rows]
        if not rows or len(out) >= int(d.get("TotalCount") or 0):
            return out
        page += 1


def run(kind: str, todo: list[tuple[str, tuple]], job, get) -> None:
    folder = os.path.join(OUT, kind)
    os.makedirs(folder, exist_ok=True)
    failed = []
    for i, (name, args) in enumerate(todo, 1):
        path = os.path.join(folder, f"{name}.json")
        if os.path.exists(path):
            continue
        try:
            rows = job(*args, get)
        except RuntimeError as ex:
            failed.append(name)
            print(f"[{kind}] {name}: {ex}", flush=True)
            if len(failed) >= 5:
                raise
            continue
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False)
        os.replace(path + ".tmp", path)
        if i % 50 == 0:
            print(f"[{kind}] {i}/{len(todo)}", flush=True)
    print(f"[{kind}] done, failed: {failed}", flush=True)


def main() -> None:
    need = years_needed(load_prices())
    codes = [(c, (c,)) for c in sorted(need)]
    for kind, job in (("finance", finance), ("insiders", insiders), ("own_trading", own_trading), ("news", news)):
        run(kind, codes, job, fetch)
    years = sorted(((c, y) for c, ys in need.items() for y in ys), key=lambda x: (-x[1], x[0]))
    run("orders", [(f"{c}-{y}", (c, y)) for c, y in years], orders, fetch)


if __name__ == "__main__":
    main()
