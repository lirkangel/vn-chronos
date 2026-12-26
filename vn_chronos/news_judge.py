"""How much does a market-wide headline matter for Vietnamese stocks? Word rules and a small local LLM together.

1. A wide word net: headlines outside it have no path to the market and get 0. About 93% stop here.
2. Comment, advice and advertising get 0.
3. Precise word rules decide the clear stories.
4. The LLM picks an event from a list for the rest; fixed code turns the event into a rating (0 to 3) and a direction.
"""

import re

NET = re.compile(
    r"thuế|lãi suất|tín dụng|tín phiếu|thanh khoản|hút ròng|bơm (ròng|thêm|gần|hơn|tiền|hàng)|ngân hàng nhà nước|ngân hàng trung ương"
    r"|\busd\b.*(giá|tỷ giá|tăng|giảm|lên|xuống|vượt|kịch)|giá usd|tỷ giá|đồng bạc xanh|\bfed\b|lạm phát|\bcpi\b|\bpce\b"
    r"|giá dầu|dầu thô|dầu mỏ|dầu khí|opec|hormuz|giá xăng|xuất khẩu dầu|nguồn cung dầu"
    r"|iran.*(ngừng bắn|hòa bình|thỏa thuận|đàm phán|phong tỏa|tấn công|không kích|chiến dịch)"
    r"|(ngừng bắn|hòa bình|thỏa thuận|đàm phán|phong tỏa|tấn công|không kích|chiến dịch).*iran"
    r"|trái phiếu|(khởi tố|bắt|truy tố|tạm giam).*(chủ tịch|giám đốc|tập đoàn|đại gia|tỷ phú)"
    r"|(chủ tịch|giám đốc|tập đoàn|đại gia).*(bị bắt|khởi tố|truy tố|tạm giam)"
    r"|nâng hạng|\bftse\b|\bmsci\b|phố wall|(chứng khoán|cổ phiếu).*(mỹ|châu á|thế giới|toàn cầu|nhật|bán tháo)|bán tháo|vỡ nợ"
    r"|phá sản.*ngân hàng|ngân hàng.*(phá sản|sụp đổ)|covid|đại dịch|dịch bệnh|giãn cách|siêu bão"
    r"|(hiệp định|thỏa thuận).*(thương mại|tự do|mỹ)|thương chiến|chiến tranh thương mại|phòng vệ thương mại|chống bán phá giá"
    r"|room (tín|ngoại)|đầu tư công|luật đất đai|luật chứng khoán|gói (kích cầu|kích thích|hỗ trợ).*tỷ|suy thoái")

NOISE = re.compile(
    r"^'.*'$|^(vì sao|lý do|cách |điều kiện |thông điệp |khoảnh khắc |quá trình |thế lưỡng nan |lời hứa |nguy cơ |chuyên gia|những |điều gì|toan tính|thấy gì|khi |giải pháp|quan điểm|mối nguy|lá bài|áp lực|ngân hàng nào|doanh nghiệp nào)"
    r"|\?$|là gì|ra sao|thế nào|ưu đãi|khuyến mại|thẻ tín dụng|thẻ thanh toán|gói (tín dụng|vay)|tín dụng xanh|dự báo|\bnên\b|cổ phần|ngân hàng nào"
    r"|(lãi|lợi nhuận) trước thuế|ngành thuế|thu thuế từ|(khai|nộp|nợ|gian lận|trốn) thuế|hậu covid|sau đại dịch|hoan nghênh|hoài nghi|\d usd (từ|được|của|vì|sau)")

_UP = r"(tăng|vọt|vượt|lên|cao nhất|leo)"
_DOWN = r"(giảm|hạ|xuống|lao dốc|thấp nhất|về dưới|rơi|mất mốc)"
_US = r"^(.{0,25}: ?)?(chính quyền |chính phủ |tổng thống |quân đội )?(ông |donald )*(mỹ|trump|washington|nhà trắng)\b"
_DEAL = r"(thỏa thuận|ngừng bắn|hòa bình)"
_WIDE = (r"(đối ứng|bổ sung|toàn cầu|các nước|nhiều nước|một số nước|\d+ (nước|quốc gia|nền kinh tế)|mọi|tất cả|việt nam"
         r"|(canada|mexico|trung quốc|eu|nhật|hàn|ấn độ).*(,| và ).*(canada|mexico|trung quốc|eu|nhật|hàn|ấn độ))")
_BANKS = r"(loạt|nhiều|các|đồng loạt).{0,12}ngân hàng|ngân hàng.{0,20}(đồng loạt|đua)|ông lớn|agribank|vietcombank|bidv|vietinbank"
_OIL = r"(giá dầu(?! nga| ăn)|dầu thô|dầu brent|dầu wti)"

RULES = [(e, re.compile(p)) for e, p in [
    # One product that Vietnamese listed companies sell; before the general tariff, which "Việt Nam" would also match
    ("us_tariff_product", rf"{_US}.*(áp|nâng|tăng|đánh).{{0,12}}thuế.*(thép|nhôm|tôn mạ|chống bán phá giá|phòng vệ)"),
    ("us_tariff_new", rf"{_US}.*(áp|nâng|tăng|đánh).{{0,12}}thuế.*{_WIDE}(?! (cung cấp|mua|bán))"),
    ("us_tariff_eased", rf"{_US}.*(hoãn|miễn|giảm|hạ|dỡ|hủy|bỏ|tạm dừng).{{0,15}}thuế.*{_WIDE}"),
    ("us_trade_deal", r"(ký|đạt|hoàn tất|thống nhất).*(hiệp định|thỏa thuận).*(thương mại|thuế).*(việt nam.*mỹ|mỹ.*việt nam|việt - mỹ)"
                      r"|(việt nam.*mỹ|mỹ.*việt nam|việt - mỹ).*(ký|đạt|hoàn tất|thống nhất).*(hiệp định|thỏa thuận).*(thương mại|thuế)"),
    ("oil_war_eases", rf"^(?!.*(bác|vi phạm|nếu|mâu thuẫn|bất đồng|khác biệt|đề nghị|cơ hội|còn|muốn|chưa|không|từ chối|khả năng|thúc đẩy|điều kiện)).*"
                      rf"(iran.*(ký|đạt|đồng ý|nhất trí).*{_DEAL}|(ký|đạt|đồng ý|nhất trí).*{_DEAL}.*iran|iran.*{_DEAL}.*được ký|iran.*mở (lại|cửa).*hormuz)"),
    ("oil_ceasefire_refused", r"(iran|trump|mỹ|tehran).*\b(bác|từ chối|không muốn)\b.*(ngừng bắn|hòa bình)"),
    ("oil_war_worse", r"^(?!.*\b(nga|ukraine|venezuela|nếu|dọa|phủ nhận|cảnh báo|có thể|bác|gọi|mục tiêu|thông điệp|lý do|thảo luận|khả năng)\b).*"
                      r"((đóng|phong tỏa).{0,12}hormuz|(tấn công|nã đạn|bắn|không kích).*(tàu (chở )?dầu|(cơ sở|nhà máy lọc|mỏ|kho|cảng) dầu)"
                      r"|(tàu (chở )?dầu|(cơ sở|nhà máy lọc|mỏ|kho|cảng) dầu).*(bị tấn công|trúng)|dừng khai thác dầu)"),
    ("oil_price_up", rf"{_OIL}.*{_UP}|giá xăng.*{_UP}"),
    ("oil_price_down", rf"{_OIL}.*{_DOWN}|giá xăng.*{_DOWN}"),
    ("us_rates_or_inflation_up", rf"^fed (tiếp tục |lại |lần đầu )?(tăng|nâng) lãi suất|lạm phát (của )?mỹ.*{_UP}"),
    ("us_rates_or_inflation_down", rf"^fed (tiếp tục |lại |lần đầu )?(giảm|hạ|cắt) lãi suất|lạm phát (của )?mỹ.*({_DOWN[1:-1]}|hạ nhiệt)"),
    ("world_stocks_crash", r"(chứng khoán|cổ phiếu|phố wall).*(mỹ|châu á|toàn cầu|thế giới|phố wall).*(lao dốc|bán tháo|giảm mạnh|đỏ lửa|sụp đổ|mất \d)"
                           r"|phố wall.*(lao dốc|bán tháo|giảm mạnh|đỏ lửa|mất \d)"),
    ("vn_rates_up", rf"({_BANKS}).*(tăng|nâng).{{0,12}}lãi suất|(trần|liên ngân hàng|điều hành).{{0,25}}(tăng|nâng|lên)|(tăng|nâng).{{0,6}}trần lãi suất"),
    ("vn_rates_down", rf"({_BANKS}).*(giảm|hạ).{{0,12}}lãi suất|(giảm|hạ).{{0,12}}lãi suất điều hành|(trần lãi suất|liên ngân hàng|điều hành).{{0,25}}(giảm|xuống)"),
    ("usd_up", rf"(giá usd|tỷ giá|đồng bạc xanh).*({_UP[1:-1]}|kịch trần|kỷ lục)"),
    ("usd_down", rf"(giá usd|tỷ giá|đồng bạc xanh).*{_DOWN}"),
    ("money_added", r"(bơm|bổ sung|hỗ trợ).*tỷ.*(thanh khoản|hệ thống|ngân hàng|thị trường)|bơm (ròng|thêm|gần|hơn).*tỷ"),
    ("money_removed", r"hút ròng|hút.*tỷ.*(tín phiếu|khỏi)|phát hành.*tín phiếu"),
    ("bond_default_or_arrest", r"(chậm|mất khả năng|không thể|khất).{0,15}(trả|thanh toán).{0,20}trái phiếu"
                               r"|(bắt|khởi tố).{0,20}(chủ tịch|tổng giám đốc)|(chủ tịch|tổng giám đốc).{0,40}(bị bắt|bị khởi tố)"),
    ("market_upgrade", r"(ftse|msci).*nâng hạng.*việt nam|(chứng khoán )?việt nam.*(được|chính thức).{0,12}nâng hạng"),
    ("national_tax_up", r"thuế (vat|giá trị gia tăng|thu nhập).*(trở lại|tăng lên|tăng từ)"),
    ("national_tax_cut", r"(quốc hội|chính phủ|đồng ý|chốt|tiếp tục).*(giảm|miễn).{0,12}thuế (vat|giá trị gia tăng|thu nhập)"),
]]

_BANK_ALONE = re.compile(r"cho vay|khoản vay|khách hàng|thúc đẩy|tự do|chợ đen")  # one bank's loan offer; the street dollar price
_SAVINGS = re.compile(r"tiền gửi|huy động|tiết kiệm|(loạt|nhiều|các) ngân hàng")
_ABROAD = re.compile(r"trung quốc|nhật|hàn quốc|thái lan|châu âu|ấn độ|\bnga\b")
_PRODUCT = re.compile(r"\btấn\b|thịt|cà phê|dược|thuốc|chip|ôtô|xe tải|phim|đồng nhập|gỗ|nội thất|trái cây|smartphone|rượu")  # a tariff on one product
_NOT = re.compile(r"(chưa|không) (được|bị|phải|còn|áp|giảm|tăng)")
_MAIN = re.compile(r"\s(khi|vì|sau|trước|trong khi|do|nhờ)\s.*")  # what follows is the reason or the background
_DEED = re.compile(r"đóng|chặn|bắt giữ|đánh trúng|bị tấn công|không kích|tập kích|dừng|ngừng|mở lại|ký|đạt")
_PLANNED = re.compile(r"\bsắp\b|\bphải\b|cam kết|nguy cơ|(?<!mất )khả năng|\bsẽ\b|đề xuất|muốn|cân nhắc|có thể|dọa|xem xét|kế hoạch|\btính\b|dự kiến")
_STRONG = re.compile(r"mạnh|vọt|kịch trần|lao dốc|kỷ lục|đỉnh|(cao|thấp) nhất.{0,8}(tháng|năm|lịch sử)|vượt \d+ usd|\d+([.,]\d+)?%")
_GRADED = ("oil_price_", "usd_")       # daily prices: only a large move or a long extreme is big
# War rhetoric: statements about the strait or the talks, with no deed
_RHETORIC = re.compile(r"cảnh báo|phủ nhận|tuyên bố|dọa|chỉ trích|nói|nêu|:|cáo buộc|phản bác|bác bỏ|nếu|kêu gọi|thông điệp|bất đồng|mâu thuẫn|có thể|muốn")

EVENTS = {
    "us_tariff_new": (3, -1, "trade_tariff"), "us_tariff_eased": (3, 1, "trade_tariff"), "us_tariff_other": (1, -1, "trade_tariff"),
    "us_tariff_product": (2, -1, "trade_tariff"), "us_trade_deal": (3, 1, "trade_tariff"), "other_trade_deal": (1, 1, "trade_tariff"),
    "oil_war_worse": (2, -1, "war_oil"), "oil_ceasefire_refused": (2, -1, "war_oil"), "oil_war_eases": (3, 1, "war_oil"), "oil_price_up": (2, -1, "war_oil"), "oil_price_down": (2, 1, "war_oil"),
    "us_rates_or_inflation_up": (2, -1, "us_rates_world"), "us_rates_or_inflation_down": (2, 1, "us_rates_world"),
    "world_stocks_crash": (2, -1, "us_rates_world"), "vn_rates_up": (2, -1, "vn_rates_credit"), "vn_rates_down": (2, 1, "vn_rates_credit"),
    "usd_up": (2, -1, "vn_rates_credit"), "usd_down": (2, 1, "vn_rates_credit"), "money_added": (2, 1, "vn_rates_credit"),
    "money_removed": (2, -1, "vn_rates_credit"), "bond_default_or_arrest": (2, -1, "vn_bonds_inspection"),
    "market_upgrade": (3, 1, "market_upgrade"), "epidemic_or_disaster": (3, -1, "epidemic_disaster"),
    "national_tax_up": (2, -1, "gov_policy"), "national_tax_cut": (2, 1, "gov_policy"), "national_law": (1, 0, "gov_policy"),
}
# The event must be visible in the text: a small model sometimes names one that is not there.
_SEEN = {
    "us_tariff": r"thuế", "us_trade_deal": r"thương mại|thuế|thỏa thuận", "other_trade_deal": r"thương mại|hiệp định",
    "oil_": r"dầu|hormuz|iran|opec|trung đông|xăng", "us_rates": r"fed|lạm phát|lãi suất|usd|pce|cpi", "world_stocks": r"chứng khoán|phố wall|cổ phiếu|bán tháo",
    "vn_rates": r"lãi", "usd_": r"usd|tỷ giá|đô la|bạc xanh", "money_": r"bơm|hút|thanh khoản|tỷ đồng|nghìn tỷ|tín phiếu|hoán đổi",
    "bond_": r"trái phiếu|bắt|khởi tố|truy tố", "market_upgrade": r"nâng hạng|ftse|msci",
    "epidemic": r"dịch bệnh|covid|đại dịch|phong tỏa|giãn cách|bão|lũ|động đất", "national_tax": r"thuế",
}
_ZERO = {"rating": 0, "direction": 0, "kind": "none"}


def wanted(title: str) -> bool:
    return bool(NET.search(title.lower()))


def rule(title: str) -> tuple[str, str, str] | None:
    """(event, stage, size) when the words are clear; None when no rule or two opposite ones apply."""
    t = _MAIN.sub("", title.lower())
    if _NOT.search(t):
        return None
    if ", " in t and "giá xăng" not in t and re.search(r"giá|dầu|chứng khoán|usd", t):  # "oil up, gold down": each half has its own direction
        hits = [e for e, p in RULES if e.startswith((*_GRADED, "world_stocks")) and any(p.search(x) for x in t.split(", "))]
    else:
        hits = []
    hits = hits or [e for e, p in RULES if p.search(t) and not (e.startswith("vn_") and _ABROAD.search(t))]
    if not hits or len({EVENTS[e][1] for e in hits}) > 1:
        return None
    event = hits[0]
    small = event.startswith(_GRADED) and (not _STRONG.search(t) or "xăng" in t)
    small |= event.startswith(("vn_rates", "usd_")) and bool(_BANK_ALONE.search(t)) and not _SAVINGS.search(t)
    return event, "planned" if _PLANNED.search(t) and event != "oil_ceasefire_refused" else "happened", "small" if small else "big"


def needs_llm(title: str) -> bool:
    return wanted(title) and not NOISE.search(title.lower()) and rule(title) is None


def score(event: str, stage: str, size: str, text: str) -> dict:
    r, d, kind = EVENTS.get(event, (0, 0, "none"))
    seen = next((v for k, v in _SEEN.items() if event.startswith(k)), None)
    if stage == "talk" or (seen and not re.search(seen, text.lower())):
        r = 0
    if r and stage == "planned" and event != "money_added":  # a State Bank operation is announced, then done
        r -= 1
    if r and size == "small" and not event.startswith(("oil_war", "bond_")):
        r -= 1
    return {"rating": r, "direction": d, "kind": kind} if r else dict(_ZERO)


def _llm_may_say_big(event: str, main: str) -> bool:
    """In practice the LLM called 14 of 150 unimportant headlines big. So the headline itself must show the deed, and price moves are left to the rules."""
    if event.startswith(("oil_price", "usd_", "world_stocks", "us_rates")):
        return False
    if event.startswith("oil_war"):
        return bool(_DEED.search(main) and re.search(r"hormuz|dầu|iran", main)) and not _RHETORIC.search(main)
    if event.startswith("us_tariff"):
        return bool(re.search(r"(áp|nâng|tăng|đánh|hoãn|miễn|giảm|hạ|dỡ|hủy|bỏ).{0,15}thuế", main) and re.search(_US, main)) and not _PRODUCT.search(main)
    if event == "epidemic_or_disaster":
        return bool(re.search(r"việt nam|cả nước|hà nội|tp hcm|toàn quốc|phong tỏa toàn", main))
    if event == "market_upgrade":
        return "nâng hạng" in main and "việt nam" in main and "có thể" not in main
    return True


def combine(title: str, summary: str, llm: dict | None) -> dict:
    """llm: {"event", "stage", "size"}, or None if it was not asked or failed. A rating of None means "not judged"."""
    t = title.lower()
    if not wanted(title):
        return {**_ZERO, "by": "net"}
    if NOISE.search(t):
        return {**_ZERO, "by": "noise"}
    if found := rule(title):
        return {**score(*found, title), "by": "rule"}
    if llm is None:
        return {"rating": None, "direction": 0, "kind": "none", "by": "missing"}
    out = score(llm["event"], llm["stage"], llm["size"], f"{title} {summary}")
    if out["rating"] > 1 and not _llm_may_say_big(llm["event"], _MAIN.sub("", t)):
        out["rating"] = 1
    return {**out, "by": "llm"}
