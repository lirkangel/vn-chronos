"""Fixed word rules: headline -> (kind, sign for Vietnamese stocks). For the test in docs/2026-12-26-news-weight-test.md.

For oil the sign is the oil price itself: +1 up, -1 down.
"""

import re

_US = r"(mỹ|trump|washington)"
RULES = [
    ("trade", 1, rf"(hoãn|miễn|giảm|hạ|bỏ|dỡ|hủy).{{0,25}}(áp )?thuế.*{_US}|{_US}.*(hoãn|miễn|giảm|hạ|bỏ|dỡ|hủy).{{0,25}}thuế"
                 r"|(ký|đạt|hoàn tất|thống nhất).{0,30}(hiệp định|thỏa thuận).{0,20}(thương mại|thuế)"),
    # "hoãn áp thuế" (delays the tariff) also contains "áp thuế" (imposes it)
    ("trade", -1, rf"^(?!.*(hoãn|miễn|hủy|dỡ|bỏ).{{0,10}}thuế).*{_US}.*(áp|tăng|nâng|dọa|đề xuất|điều tra).{{0,30}}(thuế|chống bán phá giá|phòng vệ)"
                  r"|(bị|đối mặt).{0,20}(áp thuế|thuế đối ứng|điều tra chống)"),
    ("rates", 1, r"(giảm|hạ|cắt).{0,25}lãi suất|lãi suất.{0,25}(giảm|hạ|xuống)|ngân hàng nhà nước.{0,25}bơm|bơm (ròng|thêm|gần|hơn)"
                 r"|(nới|nâng|tăng).{0,12}(room|hạn mức|trần) tín dụng|giá usd.{0,25}(giảm|xuống)"),
    ("rates", -1, r"(tăng|nâng).{0,25}lãi suất|lãi suất.{0,25}(tăng|lên cao|neo cao|vượt)|hút ròng|phát hành tín phiếu|siết.{0,12}tín dụng"
                  r"|(giá usd|tỷ giá).{0,25}(tăng|lên|vượt|kỷ lục|đỉnh)"),
    ("oil", 1, r"(giá dầu|dầu thô|giá xăng).{0,30}(tăng|vọt|vượt|cao nhất|lên)|opec.{0,20}(giảm|cắt) sản lượng"),
    ("oil", -1, r"(giá dầu|dầu thô|giá xăng).{0,30}(giảm|lao dốc|thấp nhất|xuống|rơi)|opec.{0,20}(tăng|nâng) sản lượng"),
    ("bonds", -1, r"(chậm|mất khả năng|không thể|khất).{0,15}(trả|thanh toán).{0,20}trái phiếu|(thanh tra|vi phạm|siết).{0,30}trái phiếu"
                  r"|(bắt|khởi tố|truy tố).{0,30}(chủ tịch|tổng giám đốc|phó chủ tịch)|(chủ tịch|tổng giám đốc).{0,40}(bị bắt|bị khởi tố)"),
]
_NOISE = re.compile(r"gửi tiết kiệm|ưu đãi|khuyến mại|thẻ tín dụng|gói vay|mua nhà|nên |thế nào|ra sao|vì sao|chuyên gia|'.+'")
_RULES = [(k, s, re.compile(p)) for k, s, p in RULES]


def kinds(title: str) -> dict[str, int]:
    """Both signs at once is unclear, so it counts as nothing."""
    t = title.lower()
    if _NOISE.search(t):
        return {}
    out: dict[str, set[int]] = {}
    for k, s, p in _RULES:
        if p.search(t):
            out.setdefault(k, set()).add(s)
    return {k: v.pop() for k, v in out.items() if len(v) == 1}
