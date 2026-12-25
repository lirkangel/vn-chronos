import pytest

from vn_chronos.news_kinds import kinds


@pytest.mark.parametrize("title,expected", [
    ("Ông Trump hoãn áp thuế 50% cho hàng EU thêm một tháng", {"trade": 1}),
    ("Ông Trump đề xuất áp thêm thuế lên 14 nền kinh tế", {"trade": -1}),
    ("Việt Nam ký hiệp định thương mại tự do với các nước thuộc EFTA", {"trade": 1}),
    ("Ngân hàng Nhà nước tiếp tục tăng trần lãi suất huy động", {"rates": -1}),
    ("'Ông lớn' Agribank giảm mạnh lãi suất tiền gửi", {}),
    ("Agribank giảm lãi suất cho vay", {"rates": 1}),
    ("Giá dầu thế giới vượt 100 USD", {"oil": 1}),
    ("Giá dầu thế giới giảm từ đỉnh 6 tháng", {"oil": -1}),
    ("Thêm một công ty mất khả năng trả lãi trái phiếu", {"bonds": -1}),
    ("Dự án xây phòng khiêu vũ của Tổng thống Mỹ Trump làm lộ cấu trúc bí mật của Nhà Trắng", {}),
    ("Tổng thống Trump trả lời điện thoại của trẻ em Mỹ trong đêm Giáng sinh", {}),
])
def test_real_headlines(title, expected):
    assert kinds(title) == expected


def _world(effect, seed=0, n=1500):
    """Random prices where good trade news lifts industrial parks and textiles over the next sessions, by `effect` a day."""
    import numpy as np
    import pandas as pd

    from vn_chronos import news_weight_test as t

    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2020-06-01", periods=n)
    news = pd.Series(rng.choice([-1, 0, 0, 0, 1], n), days)
    syms = [c for v in t.GROUPS.values() for c in v.split()]
    ret = pd.DataFrame(rng.normal(0, 0.015, (n, len(syms))) + rng.normal(0, 0.01, (n, 1)), days, syms)
    push = news.shift(2).rolling(5).sum().fillna(0) * effect          # known on day D, bought at the open of D+1
    for c in (t.GROUPS["parks"] + " " + t.GROUPS["seafood_textile"]).split():
        ret[c] += push
    close = 20 * (1 + ret).cumprod()
    title = {1: "Mỹ hoãn áp thuế", -1: "Mỹ đề xuất tăng thuế"}
    lines = [{"day": str(d.date()), "items": [{"u": "x", "t": title[v]}] if v else []} for d, v in news.items()]
    return t, t.news_scores(lines), close


def test_a_real_effect_is_found_and_noise_is_not():
    t, s, close = _world(0.004)
    r = t.evaluate(s, close, close, "2021-06-01", "2025-12-31", draws=300)
    assert r.pairs[0]["trade->parks"] > 0.15 and r.pairs[0]["trade->seafood_textile"] > 0.15
    t, s, close = _world(0.0, seed=3)
    r = t.evaluate(s, close, close, "2021-06-01", "2025-12-31", draws=300)
    assert not (r.lo > 0).any()


def test_the_score_does_not_use_later_news_and_the_outcome_starts_the_next_day():
    t, s, close = _world(0.0)
    cut = close.index[900]
    assert t.group_excess(close, close, 5).loc[:cut].iloc[:-6].equals(t.group_excess(close[:cut], close[:cut], 5).iloc[:-6])
    jump = close.copy()
    jump.loc[cut, t.GROUPS["parks"].split()] *= 2                    # a price known only on the day itself
    a, b = t.group_excess(close, close, 5).loc[cut, "parks"], t.group_excess(jump, close, 5).loc[cut, "parks"]
    assert a == b
