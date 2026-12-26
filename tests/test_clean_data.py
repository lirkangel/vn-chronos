import numpy as np
import pandas as pd

from vn_chronos import clean_data as cd


def _bars(n=60, end="2026-12-25", price=10.0):
    return pd.DataFrame({"open": price, "high": price, "low": price, "close": price, "volume": 1e6}, pd.bdate_range(end=end, periods=n, name="day"))


def test_high_and_low_always_enclose_open_and_close():
    raw = pd.DataFrame({"time": ["2026-12-24", "2026-12-25"], "open": [10, 10], "high": [9.9, 11], "low": [9.5, 0], "close": [10.2, 10.5],
                        "volume": [1, 1]})
    d = cd.clean(raw)
    assert d["high"].tolist() == [10.2, 11]
    assert d["low"].tolist() == [9.5, 10]                    # a low of 0 is a missing value, not a price


def test_only_recently_stopped_stocks_are_stale():
    days = _bars().index
    px = {"NOW": _bars(), "LATE": _bars().iloc[:-2], "DEAD": _bars(end="2026-04-24")}
    assert cd.stale(px, days) == ["LATE"]


def test_refresh_replaces_stale_files_and_keeps_the_old_one_when_nothing_new_comes(tmp_path, monkeypatch):
    monkeypatch.setattr(cd, "CLEAN_DIR", str(tmp_path))
    (tmp_path / "prices").mkdir()
    _bars().to_csv(tmp_path / "VNINDEX.csv.gz")
    for code in ("NEW", "OLD"):
        _bars().iloc[:-2].to_csv(tmp_path / "prices" / f"{code}.csv.gz")
    got = {"NEW": _bars(price=11.0), "OLD": _bars().iloc[:-2].tail(5)}
    done = cd.refresh(lambda code, start, end: got[code].reset_index().rename(columns={"day": "time"}), pause=0)
    px = cd.load_prices()
    assert done == {"updated": ["NEW"], "still_behind": ["OLD"]}
    assert px["NEW"].index[-1] == pd.Timestamp("2026-12-25") and px["NEW"]["close"].iloc[0] == 11.0
    assert len(px["OLD"]) == 58


def test_problems_lists_each_kind_of_fault():
    good = {"AAA": _bars(), "BBB": _bars()}
    index = _bars()
    assert cd.problems(good, index) == {}
    bad = _bars()
    bad.iloc[3, bad.columns.get_loc("high")] = 1.0
    late = _bars().iloc[:-4]
    found = cd.problems({"AAA": bad, "BBB": late, "CCC": _bars()}, index.drop(index.index[10]))
    assert found == {"index days missing": [str(index.index[10].date())], "active but behind": ["BBB"], "high or low impossible": ["AAA"]}


def test_short_halts_and_rarely_traded_stocks_are_not_faults():
    """Hanoi stocks were halted on 24-25 December 2026 for the move to Ho Chi Minh City; some stocks trade once a week."""
    index = _bars(n=80)
    px = {"AAA": _bars(n=80), "HALT": _bars(n=80).iloc[:-2], "RARE": _bars(n=80).iloc[:-6:5]}
    assert cd.problems(px, index) == {}


def test_impossible_foreign_ownership_becomes_missing():
    own = pd.Series([-3.0, 0.0, 49.0, 100.0, 250.0])
    assert cd.valid_own(own).isna().tolist() == [True, False, False, False, True]
    assert np.isfinite(cd.valid_own(own)[2])
