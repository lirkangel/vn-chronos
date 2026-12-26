import pytest

from vn_chronos.news_judge import combine, needs_llm, rule, score, wanted

OTHER = {"event": "other", "stage": "happened", "size": "big"}


def rated(title, llm=OTHER):
    r = combine(title, "", llm)
    return r["rating"], r["direction"]


@pytest.mark.parametrize("title, want", [
    ("Ông Trump đề xuất áp thêm thuế lên 14 nền kinh tế", (2, -1)),
    ("Ông Trump ký lệnh áp thuế với Canada, Mexico và Trung Quốc", (3, -1)),
    ("Mỹ áp thuế 25% với nhôm, thép nhập khẩu", (2, -1)),
    ("Loạt ngân hàng tư nhân tăng lãi suất tiết kiệm", (2, -1)),
    ("'Ông lớn' Agribank giảm mạnh lãi suất tiền gửi", (2, 1)),
    ("Trần lãi suất tiết kiệm xuống 4,75%", (2, 1)),
    ("Lãi suất liên ngân hàng tăng lên 13% một năm", (2, -1)),
    ("Giá USD ngân hàng tăng mạnh", (2, -1)),
    ("Giá USD xuống thấp nhất ba tháng", (2, 1)),
    ("Giá dầu Brent lên cao nhất 5 tháng", (2, -1)),
    ("Giá dầu thế giới vượt 100 USD", (2, -1)),
    ("Iran đồng loạt tấn công 4 tàu dầu gần Hormuz", (2, -1)),
    ("Iran lại đóng eo biển Hormuz", (2, -1)),
    ("Ông Trump tuyên bố sắp 'ký thỏa thuận với Iran'", (2, 1)),
    ("Tổng thống Mỹ - Iran ký thỏa thuận hòa bình", (3, 1)),
    ("Lạm phát Mỹ hạ nhiệt", (2, 1)),
    ("Lạm phát Mỹ cao nhất 3 năm", (2, -1)),
    ("Bổ sung gần 50.000 tỷ đồng hỗ trợ thanh khoản ngân hàng cuối năm", (2, 1)),
    ("Thuế VAT với nhiều hàng hóa, dịch vụ trở lại mức 10% từ đầu 2027", (2, -1)),
])
def test_word_rules_decide_clear_stories_without_the_llm(title, want):
    assert wanted(title) and not needs_llm(title)
    assert rated(title) == want


@pytest.mark.parametrize("title", [
    "Dự án xây phòng khiêu vũ của Tổng thống Mỹ Trump làm lộ cấu trúc bí mật của Nhà Trắng",
    "Lính Mỹ bỏ quên súng trường trong nhà vệ sinh",
])
def test_headlines_outside_the_net_count_for_nothing_whatever_the_llm_says(title):
    assert not wanted(title) and not needs_llm(title)
    assert rated(title, {"event": "us_tariff_new", "stage": "happened", "size": "big"}) == (0, 0)


@pytest.mark.parametrize("title", [
    "Vì sao chứng khoán Việt Nam được nâng hạng nhưng vẫn cần đợt rà soát tháng 3/2026?",
    "Eximbank triển khai gói vay tái tài trợ lãi suất từ 5,5% một năm",
    "Toan tính của ông Trump khi áp thuế 100% với chip nhập khẩu",
    "JPMorgan dự báo Fed giảm lãi suất tháng 9",
    "Tổng giám đốc IMF: 'Fed nên giữ nguyên lãi suất đến cuối năm'",
])
def test_comment_and_advertising_count_for_nothing(title):
    assert not needs_llm(title)
    assert rated(title, {"event": "vn_rates_down", "stage": "happened", "size": "big"}) == (0, 0)


def test_the_llm_judges_what_the_rules_do_not_know():
    t = "Thu thuế 0,2% với đất bỏ hoang từ 1/7/2027"
    assert needs_llm(t)
    assert rated(t, {"event": "national_tax_up", "stage": "happened", "size": "big"}) == (2, -1)
    assert rated(t) == (0, 0)


def test_war_words_without_a_deed_are_not_big_news():
    llm = {"event": "oil_war_worse", "stage": "happened", "size": "big"}
    assert rated("Iran cảnh báo eo biển Hormuz sẽ là 'mồ chôn tàu sân bay Mỹ'", llm)[0] < 2
    assert rated("Iran phủ nhận liên quan vụ tàu Hàn Quốc phát nổ ở eo biển Hormuz", llm)[0] < 2


def test_a_missing_llm_answer_is_reported_not_hidden():
    assert combine("Thu thuế 0,2% với đất bỏ hoang từ 1/7/2027", "", None)["rating"] is None
    assert combine("Giá USD ngân hàng tăng mạnh", "", None)["rating"] == 2


def test_score_lowers_plans_and_small_steps_and_drops_talk():
    assert score("us_tariff_new", "planned", "big", "áp thuế")["rating"] == 2
    assert score("usd_up", "happened", "small", "giá usd")["rating"] == 1
    assert score("us_tariff_new", "talk", "big", "áp thuế") == {"rating": 0, "direction": 0, "kind": "none"}
    assert score("us_tariff_new", "happened", "big", "không liên quan")["rating"] == 0


def test_two_opposite_events_in_one_headline_are_left_to_the_llm():
    assert rule("Giá xăng tăng, dầu giảm") is None


@pytest.mark.parametrize("title", [
    "Chứng khoán Việt Nam chưa được nâng hạng",
    "Dịch vụ ngân hàng, bất động sản tiếp tục không được giảm thuế VAT",
    "Mỹ công bố danh sách hàng trăm sản phẩm không bị áp thuế đối ứng",
    "Phố Wall phục hồi sau phiên bán tháo",
    "Doanh nghiệp lo chịu tác động 'rất căng thẳng' khi Mỹ áp thuế Việt Nam",
    "Người Mỹ tự tin hơn về kinh tế sau khi Fed giảm lãi suất",
    "Ông Trump nói vẫn còn cơ hội đạt thỏa thuận với Iran",
    "Ông Trump muốn đạt thỏa thuận với Iran",
    "Ông Trump: Iran còn 48 giờ để mở cửa eo biển Hormuz",
    "Iran nói Mỹ hành động chưa đủ để mở lại eo biển Hormuz",
    "Thông điệp của ông Trump khi ra lệnh phong tỏa Hormuz",
    "'Mỹ hoãn thuế 90 ngày là cơ hội tốt để Việt Nam đàm phán'",
    "Các ngân hàng lớn nhất Trung Quốc đồng loạt giảm lãi suất",
    "Agribank giảm lãi suất cho khách hàng bị ảnh hưởng bởi bão lũ",
    "Thủ tướng: Các ngân hàng phải giảm lãi suất",
    "Việt Nam quan ngại về việc Mỹ áp thuế bổ sung với các nước cung cấp dầu cho Cuba",
    "LDG: 'Các dự án không bị ảnh hưởng vì Chủ tịch HĐQT bị bắt'",
    "Sức ép kinh tế có thể thúc đẩy Iran mở lại Hormuz",
    "Ông Vance: Mỹ - Iran không đạt thỏa thuận sau 21 giờ đàm phán",
    "Iran nêu 6 điều kiện để mở lại eo biển Hormuz",
])
def test_rules_do_not_call_these_big(title):
    found = rule(title)
    assert found is None or score(*found, title)["rating"] < 2


@pytest.mark.parametrize("title, want", [
    ("Giá dầu tăng vọt vì Hamas tấn công Israel", (2, -1)),
    ("Chứng khoán Mỹ lao dốc khi Iran trả đũa Israel", (2, -1)),
    ("Mỹ áp thuế chống bán phá giá sơ bộ 40-88% với tôn mạ Việt Nam", (2, -1)),
    ("Bộ Công Thương: Mỹ áp thuế đối ứng 20% với Việt Nam", (3, -1)),
    ("Mỹ - Iran đạt thỏa thuận về ngừng bắn, mở cửa eo biển Hormuz trong hai tuần", (3, 1)),
    ("Chính quyền ông Trump đề xuất áp thuế bổ sung với 60 nền kinh tế", (2, -1)),
    ("Agribank giảm lãi suất huy động và cho vay 0,5%", (2, 1)),
    ("Chứng khoán Việt Nam được nâng hạng", (3, 1)),
    ("Fed tăng lãi suất lần thứ 8 liên tiếp", (2, -1)),
])
def test_rules_keep_the_event_when_a_reason_follows(title, want):
    assert rated(title) == want


def test_unable_to_pay_is_a_default_not_a_possibility():
    assert rated("Thêm một công ty mất khả năng trả lãi trái phiếu") == (2, -1)


def test_a_us_tariff_on_one_product_is_not_a_general_tariff():
    llm = {"event": "us_tariff_eased", "stage": "happened", "size": "big"}
    assert rated("Mỹ miễn thuế với 300.000 tấn thịt bò xay nhập khẩu để ghìm bão giá", llm)[0] < 2
    assert rated("Mỹ hoãn thuế thêm 90 ngày", llm) == (3, 1)


@pytest.mark.parametrize("title, want", [
    ("Giá dầu thế giới tăng gần 6%, vàng giảm mạnh", (2, -1)),
    ("Giá vàng thế giới tăng mạnh, dầu thô lao dốc", (2, 1)),
    ("Ngân hàng Nhà nước tiếp tục tăng trần lãi suất huy động", (2, -1)),
    ("Iran bác đề xuất ngừng bắn của Mỹ", (2, -1)),
    ("Ông Trump tuyên bố không muốn thỏa thuận ngừng bắn với Iran", (2, -1)),
])
def test_rules_read_each_half_and_refused_ceasefires(title, want):
    assert rated(title) == want


@pytest.mark.parametrize("event, title", [
    ("market_upgrade", "Cổ phiếu NAB lọt rổ MSCI"),
    ("oil_war_worse", "Xuất khẩu dầu Nga thấp nhất từ đầu năm"),
    ("world_stocks_crash", "Vốn hóa Nvidia tăng mạnh nhất lịch sử chứng khoán Mỹ"),
    ("oil_price_up", "Xuất khẩu dầu của Mỹ cao kỷ lục"),
    ("oil_war_worse", "Nhóm dân quân thân Iran quyết tiếp tục tấn công mục tiêu Mỹ"),
    ("epidemic_or_disaster", "Người Việt ở Florida chuẩn bị cho 'tình huống xấu nhất' trước siêu bão Milton"),
    ("oil_war_eases", "'Ác mộng hậu cần' khi eo biển Hormuz mở lại"),
    ("us_tariff_new", "Bộ Công Thương đề xuất phương án ứng phó thuế quan Mỹ"),
    ("us_rates_or_inflation_up", "Giá vàng giảm, chứng khoán Mỹ lập đỉnh mới"),
])
def test_the_llm_cannot_make_these_big(event, title):
    assert combine(title, "", {"event": event, "stage": "happened", "size": "big"})["rating"] < 2


@pytest.mark.parametrize("event, title, want", [
    ("national_tax_up", "Thu thuế 0,2% với đất bỏ hoang từ 1/7/2027", (2, -1)),
    ("bond_default_or_arrest", "Khởi tố ông chủ một tập đoàn bất động sản vì trái phiếu", (2, -1)),
    ("epidemic_or_disaster", "Hà Nội giãn cách xã hội vì Covid-19", (3, -1)),
    ("us_trade_deal", "Thủ tướng: Thuế Mỹ áp với Việt Nam sẽ thấp hơn nhiều mức 35%", (3, 1)),
    ("oil_war_worse", "Iran bắt giữ hai tàu hàng, chặn lối vào Hormuz", (2, -1)),
])
def test_the_llm_can_still_raise_what_the_rules_do_not_cover(event, title, want):
    assert rated(title, {"event": event, "stage": "happened", "size": "big"}) == want
