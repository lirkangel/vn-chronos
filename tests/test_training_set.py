import numpy as np
import pandas as pd

from vn_chronos import training_set as ts

DAYS = pd.bdate_range("2024-01-01", "2025-12-31")


def test_results_are_unknown_until_45_days_after_the_quarter():
    rows = [{"year": y, "quarter": q, "NetIncome": 10.0 * (2 if y == 2025 else 1), "TotalOwnerCapital": 100.0} for y in (2023, 2024, 2025) for q in (1, 2, 3, 4)]
    f = ts.results({"AAA": rows}, DAYS)
    d = f["fi_growth"]["AAA"]
    assert d[pd.Timestamp("2025-05-14")] == 0.0               # first quarter of 2025 ends 31 March
    assert d[pd.Timestamp("2025-05-15")] == 0.1
    assert f["fi_roe"]["AAA"][pd.Timestamp("2025-05-15")] == 0.5


def test_banks_use_their_own_name_for_capital_and_a_missing_quarter_gives_nothing():
    rows = [{"year": 2023, "quarter": q, "NetIncome": 5.0, "VonQui": 50.0} for q in (1, 2, 4)]
    assert ts.results({"VCB": rows}, DAYS)["fi_roe"]["VCB"].isna().all()
    rows.append({"year": 2023, "quarter": 3, "NetIncome": 5.0, "VonQui": 50.0})
    assert ts.results({"VCB": rows}, DAYS)["fi_roe"]["VCB"][pd.Timestamp("2024-03-01")] == 0.4


def test_insider_trades_count_from_the_day_after_publication_for_90_days():
    vol = pd.DataFrame(100.0, DAYS, ["AAA"])
    rows = [{"published": "2024-06-03", "bought": 500, "sold": 0, "plan_buy": 0, "plan_sell": 0}, {"published": None, "bought": 9e9}]
    x = ts.insider(({"AAA": rows}), vol)["in_net90"]["AAA"]
    assert x[pd.Timestamp("2024-06-03")] == 0 and x[pd.Timestamp("2024-06-04")] == 5
    assert x[pd.Timestamp("2024-08-30")] == 5 and x[pd.Timestamp("2024-09-10")] == 0


def test_orders_are_used_one_session_late():
    o = {"AAA": [{"day": str(d.date()), "buy_orders": 10, "buy_vol": 300, "sell_orders": 10, "sell_vol": 100} for d in DAYS[:30]]}
    f = ts.order_flow(o, DAYS)
    assert np.isnan(f["or_net5"]["AAA"].iloc[2]) and f["or_net5"]["AAA"].iloc[5] == 0.5
    assert f["or_size20"]["AAA"].iloc[20] == 3.0


def test_every_week_weighs_the_same():
    t = pd.DataFrame({"day": [1, 1, 1, 1, 2, 2], "y": 0.0})
    w = ts.row_weights(t)
    assert w[:4].sum() == w[4:].sum() and w.mean() == 1


def test_question_has_no_date_or_future_news_and_the_answer_is_the_third_of_the_group():
    t = pd.DataFrame({"sym": [f"S{i}" for i in range(9)], "day": pd.Timestamp("2024-05-10"), "y": np.arange(9.0), "ret20": np.linspace(-0.5, 0.5, 9), "w": 1.0})
    news = {"S8": [{"at": "2024-05-10T08:00+07:00", "t": "Lãi lớn"}, {"at": "2024-05-11T08:00+07:00", "t": "Tương lai"}, {"at": "2024-04-01T08:00+07:00", "t": "Cũ"}]}
    lines = ts.questions(t, news, ["ret20"])
    assert [x["answer"] for x in lines] == ["worse"] * 3 + ["middle"] * 3 + ["better"] * 3
    q = lines[8]["question"]
    assert "Lãi lớn" in q and "Tương lai" not in q and "Cũ" not in q and "2024" not in q and "very high" in q


def test_parts_do_not_share_results():
    sessions = pd.bdate_range("2024-10-01", "2026-06-30")
    part = ts.part_of(pd.Series(pd.to_datetime(["2024-11-15", "2024-12-20", "2025-06-06", "2025-12-19", "2026-03-06"])), sessions, 21)
    assert part.tolist() == ["train", "gap", "check", "gap", "final"]


def test_headlines_hide_the_stock_and_the_year():
    assert ts.masked("HPG: Hòa Phát lãi quý 3/2024, cổ phiếu hpg tăng", "HPG") == "this stock: Hòa Phát lãi quý 3/this year, cổ phiếu this stock tăng"
    assert ts.masked("Kế hoạch 2025 và 12.024 tỷ, THPG", "HPG", 2024) == "Kế hoạch next year và 12.024 tỷ, THPG"
    assert ts.masked("Lãi 2022 so với 2023, mục tiêu 2030", "HPG", 2024) == "Lãi an earlier year so với last year, mục tiêu a later year"


def _year(**last):
    rows = [{"year": 2023, "quarter": q, "NetIncome": 5.0, "LNSTTNDN": 6.0, "TotalOwnerCapital": 50.0} for q in (1, 2, 3, 4)]
    rows[-1].update(last)
    return ts.results({"AAA": rows}, DAYS)["fi_roe"]["AAA"][pd.Timestamp("2024-03-01")]


def test_a_profit_of_zero_falls_back_to_the_after_tax_figure():
    assert _year(NetIncome=0) == (5 + 5 + 5 + 6) / 50
    assert np.isnan(_year(NetIncome=0, LNSTTNDN=0))


def test_a_quarter_with_more_profit_or_loss_than_capital_is_missing():
    assert np.isnan(_year(NetIncome=-60.0))
    assert _year(NetIncome=-40.0) == (5 + 5 + 5 - 40) / 50


def test_a_headline_is_shown_once():
    t = pd.DataFrame({"sym": ["AAA"] * 3, "day": pd.Timestamp("2024-05-10"), "y": [1.0, 2.0, 3.0], "ret20": 0.0, "w": 1.0})
    news = {"AAA": [{"at": f"2024-05-0{i}T08:00+07:00", "t": h} for i, h in ((7, "Lãi lớn"), (8, "Lãi lớn "), (9, "Chia cổ tức"))]}
    assert ts.questions(t, news, ["ret20"])[0]["question"].count("Lãi lớn") == 1


def test_a_year_in_a_date_with_dots_is_hidden_too():
    assert ts.masked("Biến động quý 4.2017, chốt ngày 25.4.2025 (6T.2024)", "HPG", 2024) == "Biến động quý 4.an earlier year, chốt ngày 25.4.next year (6T.this year)"
    assert ts.masked("Lãi 2025,5 tỷ, vốn 1.202.024 và 12.024 tỷ", "HPG", 2024) == "Lãi 2025,5 tỷ, vốn 1.202.024 và 12.024 tỷ"
