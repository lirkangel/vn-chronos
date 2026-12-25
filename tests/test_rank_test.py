import numpy as np
import pandas as pd
import pytest

from vn_chronos import clean_data as cd
from vn_chronos import rank_test as rt


def _panel(n=700, k=30, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2020-01-01", periods=n)
    syms = [f"S{i:02d}" for i in range(k)]
    close = pd.DataFrame(20 * np.exp(np.cumsum(rng.normal(0, 0.015, (n, k)), axis=0)), days, syms)
    open_ = close.shift(1).fillna(20.0) * (1 + rng.normal(0, 0.003, (n, k)))
    vol = pd.DataFrame(rng.uniform(1e6, 2e6, (n, k)), days, syms)
    net = pd.DataFrame(rng.normal(0, 1e9, (n, k)), days, syms)
    index = close.mean(axis=1)
    return rt.Panel(open_, close, vol, index, net, net.cumsum() / 1e12)


def test_only_stock_codes_are_kept():
    codes = ["HPG", "CHPG2518", "41I1G6000", "E1VFVN30", "CII425021", "FUEVFVND", "PC1"]
    assert [c for c in codes if cd.is_stock(c)] == ["HPG", "PC1"]


def test_missing_index_days_are_found_from_the_stocks_and_filled():
    days = pd.bdate_range("2021-01-18", periods=10)
    px = {c: pd.DataFrame({"close": 10.0}, days) for c in ("AAA", "BBB", "CCC")}
    px["CCC"] = pd.concat([px["CCC"], pd.DataFrame({"close": 10.0}, [pd.Timestamp("2021-01-30")])])   # one stock on a Saturday
    full = pd.DataFrame({c: 1000.0 + np.arange(10) for c in ("open", "high", "low", "close", "volume")}, days)
    index = full.drop(days[4:6])
    assert list(cd.missing_days(index, px)) == list(days[4:6])
    assert cd.fill_index(index, full, days[4:6]).equals(full)
    assert cd.fill_index(cd.fill_index(index, full, days[4:6]), full, days[4:6]).equals(full)     # months overlap
    odd = full.copy()
    odd.iloc[0] *= 1.02                                     # one bad row is not another index
    assert len(cd.fill_index(index, odd, days[4:6])) == 10
    with pytest.raises(ValueError, match="disagree"):
        cd.fill_index(index, full * 1.05, days[4:6])       # another index, not the same one with gaps


def test_clean_drops_bad_rows_and_keeps_the_last_copy_of_a_day():
    raw = pd.DataFrame({
        "time": ["2026-01-02 02:00", "2026-01-02 09:00", "2026-01-05", "2026-01-06"],
        "open": [10, 10, 0, 11], "high": 1, "low": 1, "close": [10, 10.5, 0, 11], "volume": [1, 2, 3, 4],
    })
    d = cd.clean(raw)
    assert d.index.strftime("%Y-%m-%d").tolist() == ["2026-01-02", "2026-01-06"]
    assert d["close"].tolist() == [10.5, 11]


def test_delisted_stock_comes_from_the_original_file(tmp_path, monkeypatch):
    monkeypatch.setattr(cd, "RAW_DIR", str(tmp_path))
    pd.DataFrame({"time": ["2026-01-02"], "open": [5], "high": [5], "low": [5], "close": [5], "volume": [9]}).to_csv(
        tmp_path / "BCG.csv.gz", index=False)

    def invalid(*_):
        raise RuntimeError('DNSE HTTP 400: {"message":"invalid symbol"}')

    d, original = cd.get_prices("BCG", invalid)
    assert original and d["close"].tolist() == [5]

    def busy(*_):
        raise RuntimeError("DNSE HTTP 500")

    with pytest.raises(RuntimeError):
        cd.get_prices("BCG", busy)


def test_a_refusal_is_waited_out_once_then_final(monkeypatch):
    waits, calls = [], []
    monkeypatch.setattr(cd.time, "sleep", waits.append)

    def refuse(n):
        def page(*_):
            calls.append(1)
            if len(calls) <= n:
                raise cd.urllib.error.HTTPError("u", 503, "busy", {"Retry-After": "3600"}, None)
            return [{"x": 1}], 1
        return page

    monkeypatch.setattr(cd, "flow_page", refuse(1))
    assert cd.patient_page("ABB", "a", "b", 2) == ([{"x": 1}], 1)
    assert waits == [3660]
    calls.clear()
    monkeypatch.setattr(cd, "flow_page", refuse(2))
    with pytest.raises(SystemExit):
        cd.patient_page("ABB", "a", "b", 2)


def test_collection_keeps_out_of_the_kronos_evening():
    at = lambda h: pd.Timestamp(2026, 12, 26, h, tz="Asia/Ho_Chi_Minh")
    assert [cd.kronos_hours(at(h)) for h in (3, 15, 16, 17, 21, 22)] == [False, False, True, True, True, False]


def test_year_ranges_ask_for_us_style_dates():
    assert cd.year_ranges({2024, 2025}, "2025-12-25") == [("01/01/2024", "12/31/2024"), ("01/01/2025", "12/25/2025")]


@pytest.mark.parametrize("cut", [400, 555])
def test_features_never_use_later_days(cut):
    p = _panel()
    full = rt.features(p)
    past = rt.features(p.until(p.close.index[cut]))
    for name, f in past.items():
        pd.testing.assert_series_equal(f.iloc[-1], full[name].iloc[cut], check_names=False)


def test_foreign_trading_is_one_session_late():
    p = _panel()
    q = rt.Panel(p.open, p.close, p.volume, p.index, p.net.copy(), p.own)
    q.net.iloc[500] = 9e15
    a, b = rt.features(p)["ff_net5"], rt.features(q)["ff_net5"]
    pd.testing.assert_series_equal(a.iloc[500], b.iloc[500])
    assert not a.iloc[501].equals(b.iloc[501])


def test_result_is_next_open_to_open_h_sessions_later():
    p = _panel()
    y = rt.forward(p, 5)
    assert y.iloc[100, 3] == pytest.approx(p.open.iloc[106, 3] / p.open.iloc[101, 3] - 1)
    assert y.iloc[-6:].isna().all().all()


def test_impossible_jump_removes_features_and_results_that_cross_it():
    p = _panel()
    p.close.iloc[300:, 2] *= 0.5
    p.open.iloc[301:, 2] *= 0.5
    y = rt.forward(p, 5)
    assert np.isnan(y.iloc[295, 2]) and np.isfinite(y.iloc[290, 2]) and np.isfinite(y.iloc[300, 2])
    f = rt.features(p)["ret20"]
    assert np.isnan(f.iloc[305, 2]) and np.isfinite(f.iloc[325, 2])


def test_training_rows_end_before_the_test_year():
    p = _panel(900)
    t = rt.table(p, 21, top=20, min_value=0)
    train, test = rt.split(t, 2022, 21, p.close.index)
    pos = p.close.index.get_indexer(train["day"].unique())
    assert p.close.index[pos.max() + 22] < pd.Timestamp("2022-01-01")
    assert set(test["day"].dt.year) == {2022}


def test_noise_gives_no_signal_and_a_planted_one_is_found():
    p = _panel(1000, 40)
    t = rt.table(p, 5, top=40, min_value=0)
    assert abs(rt.walk(t, "A2", 5, [2022, 2023], p.close.index).mean()) < 0.05
    t["y"] = t["ff_net20"] * 0.1 + np.random.default_rng(1).normal(0, 0.02, len(t))
    assert rt.walk(t, "A2", 5, [2022, 2023], p.close.index).mean() > 0.5
    assert rt.walk(t, "B2", 5, [2022, 2023], p.close.index).mean() > 0.5


def test_rounds_are_chosen_from_earlier_years_only():
    p = _panel(1000, 40)
    t = rt.table(p, 5, top=40, min_value=0)
    t["y"] = t["ff_net20"] * 0.1 + np.random.default_rng(1).normal(0, 0.02, len(t))
    before = rt.score(t, "C2", 2023, 5, p.close.index)
    assert rt.weekly_ic(before).mean() > 0.5
    train, _ = rt.split(t, 2023, 5, p.close.index)
    assert rt.pick_rounds(train, rt.CANDIDATES["C2"], 2023, 5, p.close.index) in rt.ROUNDS
    changed = t.copy()
    changed.loc[~changed.index.isin(train.index), "y"] = 9.0
    assert rt.score(changed, "C2", 2023, 5, p.close.index)["score"].tolist() == before["score"].tolist()


def test_top_picks_pay_only_for_changes():
    days = pd.to_datetime(["2026-01-02", "2026-01-09"])
    t = pd.DataFrame({"day": days.repeat(4), "sym": list("abcd") * 2, "raw": [0.04, 0.02, 0, 0] * 2,
                      "score": [4, 3, 2, 1, 4, 1, 3, 2]})
    r = rt.top_minus_group(t, n=2, hold_weeks=1)
    assert r.iloc[0] == pytest.approx(0.03 - 0.015 - 0.00394)
    assert r.iloc[1] == pytest.approx(0.02 - 0.015 - 0.00394 / 2)


def test_final_run_happens_once(tmp_path):
    out = tmp_path / "final.json"
    rt.save_once(out, {"a": np.bool_(True), "b": np.float64(0.5)})
    assert out.read_text().split() == ["{", '"a":', "true,", '"b":', "0.5", "}"]
    with pytest.raises(SystemExit):
        rt.save_once(out, {"a": 2})


def test_choice_needs_the_complete_foreign_data(tmp_path):
    (tmp_path / "HPG-2024.csv").write_text("day,net_val,own_pct\n")
    need = {"HPG": {2024, 2025}}
    assert rt.missing_foreign(need, tmp_path) == ["HPG-2025"]
    (tmp_path / "HPG-2025.csv").write_text("day,net_val,own_pct\n")
    assert rt.missing_foreign(need, tmp_path) == []
