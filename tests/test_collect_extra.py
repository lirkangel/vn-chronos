import json

import pandas as pd
import pytest

from vn_chronos import collect_extra as ce


def _news(day, n=2):
    ms = int(pd.Timestamp(day, tz="Asia/Ho_Chi_Minh").timestamp() * 1000)
    return [{"Title": f"t{day}{i}", "SubTitle": "s", "DeployDate": f"/Date({ms})/", "LinkDetail": f"/a-{day}-{i}.chn?utm_source=x"} for i in range(n)]


def test_news_stops_at_the_start_date_and_drops_repeats():
    pages = {1: _news("2026-01-05"), 2: _news("2026-01-05") + _news("2019-03-01"), 3: _news("2017-06-01"), 4: _news("2016-01-01")}
    asked = []

    def get(url):
        p = int(url.split("PageIndex=")[1].split("&")[0])
        asked.append(p)
        return {"Data": pages.get(p, [])}

    rows = ce.news("HPG", get)
    assert asked == [1, 2, 3]
    assert [r["url"] for r in rows] == ["/a-2026-01-05-0.chn", "/a-2026-01-05-1.chn", "/a-2019-03-01-0.chn", "/a-2019-03-01-1.chn"]
    assert rows[0]["at"] == "2026-01-05T00:00+07:00"


def test_orders_read_every_page_and_turn_numbers_and_days_into_plain_values():
    row = {"Date": "24/12/2026", "SoLenhMua": 10, "KLDatMua": 100, "SoLenhDatBan": 5, "KLDatBan": 40}
    get = lambda url: {"Data": {"TotalCount": 31, "Data": [row] * (30 if "PageIndex=1&" in url else 1)}}
    rows = ce.orders("HPG", 2026, get)
    assert len(rows) == 31
    assert rows[0] == {"day": "2026-12-24", "buy_orders": 10, "buy_vol": 100, "sell_orders": 5, "sell_vol": 40}


def test_finance_merges_income_and_balance_by_quarter():
    def get(url):
        code = "NetIncome" if "Type=1" in url else "TotalOwnerCapital"
        return {"Data": {"Value": [{"Year": 2026, "Quater": 3, "Value": [{"Code": code, "Value": 7}]}]}}

    assert ce.finance("HPG", get) == [{"year": 2026, "quarter": 3, "NetIncome": 7, "TotalOwnerCapital": 7}]


def test_run_skips_finished_files_and_a_refusal_ends_it(tmp_path, monkeypatch):
    monkeypatch.setattr(ce, "OUT", str(tmp_path))
    (tmp_path / "finance").mkdir()
    (tmp_path / "finance" / "AAA.json").write_text("[]")
    seen = []

    def job(code, get):
        seen.append(code)
        if code == "CCC":
            raise ce.Refused("429")
        return [{"x": 1}]

    with pytest.raises(ce.Refused):
        ce.run("finance", [(c, (c,)) for c in ("AAA", "BBB", "CCC", "DDD")], job, get=None)
    assert seen == ["BBB", "CCC"]
    assert json.loads((tmp_path / "finance" / "BBB.json").read_text()) == [{"x": 1}]
    assert not (tmp_path / "finance" / "CCC.json").exists()


def test_insider_rows_are_nested_and_keep_the_publication_day():
    ms = int(pd.Timestamp("2026-06-24", tz="Asia/Ho_Chi_Minh").timestamp() * 1000)
    get = lambda url: {"Data": {"TotalCount": 1, "Data": [{"TransactionMan": "A", "PublishedDate": f"/Date({ms})/", "RealSellVolume": 5}]}}
    r = ce.insiders("HPG", get)[0]
    assert (r["published"], r["who"], r["sold"], r["bought"]) == ("2026-06-24", "A", 5, None)
    assert ce.insiders("HPG", lambda url: {"Data": None}) == []


def test_finance_asks_for_fewer_quarters_when_the_oldest_are_broken():
    def get(url):
        n = int(url.split("TotalRow=")[1].split("&")[0])
        if n > 46:  # says 48, but gives nothing at all when the two oldest are included
            return {"Data": {"Count": 48, "Value": []}}
        code = "NetIncome" if "Type=1" in url else "VonQui"
        return {"Data": {"Count": 48, "Value": [{"Year": 2026 - i // 4, "Quater": 4 - i % 4, "Value": [{"Code": code, "Value": 7}]} for i in range(n)]}}

    rows = ce.finance("TCB", get)
    assert len(rows) == 44 and rows[-1] == {"year": 2026, "quarter": 4, "NetIncome": 7, "VonQui": 7}
    assert ce.finance("XXX", lambda url: {"Data": None}) == []
