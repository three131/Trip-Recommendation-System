import re
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple


# =========================================================
# 1. Supported cities
# =========================================================
CITY_ALIASES = {
    "beijing": "Beijing",
    "北京": "Beijing",
    "peking": "Beijing",

    "shanghai": "Shanghai",
    "上海": "Shanghai",

    "chengdu": "Chengdu",
    "成都": "Chengdu",
    "cheng tu": "Chengdu",
}

DEFAULT_CITY = "Beijing"


# =========================================================
# 2. Interests
# =========================================================
INTEREST_KEYWORDS = {
    "food": [
        "food", "foods", "restaurant", "restaurants", "cuisine", "eat", "eating",
        "street food", "snack", "snacks", "dining", "local food",
        "美食", "吃", "餐厅", "小吃", "川菜", "火锅", "早餐", "午餐", "晚餐"
    ],
    "culture": [
        "culture", "cultural", "history", "historical", "museum", "museums",
        "temple", "temples", "heritage", "old town", "traditional",
        "历史", "文化", "博物馆", "寺庙", "古迹", "古镇", "人文", "遗址"
    ],
    "nature": [
        "nature", "natural", "park", "parks", "garden", "gardens",
        "mountain", "mountains", "lake", "lakes", "river", "rivers",
        "zoo", "botanical", "panda", "outdoor",
        "自然", "公园", "花园", "山", "湖", "河", "动物园", "熊猫", "户外"
    ],
    "shopping": [
        "shopping", "shop", "shops", "mall", "malls", "market", "markets",
        "souvenir", "souvenirs", "buy", "buying", "street market",
        "购物", "商场", "市场", "买东西", "纪念品", "逛街"
    ],
    "photography": [
        "photography", "photo", "photos", "picture", "pictures",
        "instagram", "scenic", "viewpoint", "landmark photos",
        "拍照", "摄影", "出片", "打卡", "风景照"
    ],
}

CITY_DEFAULT_INTEREST = {
    "Beijing": "culture",
    "Shanghai": "shopping",
    "Chengdu": "food",
}


# =========================================================
# 3. Traveler types
# =========================================================
TRAVELER_TYPE_KEYWORDS = {
    "solo": [
        "solo", "alone", "one person", "single traveler",
        "独自", "一个人", "单人"
    ],
    "couple": [
        "couple", "romantic", "for two", "honeymoon",
        "情侣", "两个人", "二人"
    ],
    "family": [
        "family", "kid", "kids", "child", "children",
        "parent", "parents",
        "亲子", "家庭", "儿童", "小孩", "带娃"
    ],
    "friends": [
        "friends", "group of friends", "with friends",
        "朋友", "闺蜜", "兄弟", "同学", "多人"
    ],
}

DEFAULT_TRAVELER_TYPE = "solo"


# =========================================================
# 4. Budget buckets
# 说明：
# - budget_bucket: 保持给 LoRA prompt 的分布风格
# - raw_budget_amount/raw_budget_currency: 给 pipeline/executor 做真实汇率换算
# =========================================================
BUDGET_BUCKETS = ["$300", "$500", "$800", "$1200"]

BUDGET_LEVEL_MAP = {
    "$300": "low",
    "$500": "low",
    "$800": "mid",
    "$1200": "high",
}


# =========================================================
# 5. Constraints
# =========================================================
CONSTRAINT_RULES = [
    {
        "label": "Vegetarian only",
        "keywords": ["vegetarian", "素食", "全素", "veggie"],
        "structured": {"restaurant_tags": ["vegetarian"]},
    },
    {
        "label": "Halal food only",
        "keywords": ["halal", "清真"],
        "structured": {"restaurant_tags": ["halal"]},
    },
    {
        "label": "Avoid long walking",
        "keywords": [
            "avoid long walking", "less walking", "not much walking",
            "short walking", "minimal walking",
            "少走路", "避免长距离步行", "不要走太多", "轻松一点"
        ],
        "structured": {"walking_intensity_max": 2},
    },
    {
        "label": "Public transport only",
        "keywords": [
            "public transport", "metro", "subway", "bus only",
            "train only", "transit only",
            "公共交通", "地铁", "公交", "只坐公共交通"
        ],
        "structured": {"public_transport_score_min": 3, "transport_mode": "transit"},
    },
    {
        "label": "Avoid crowded places",
        "keywords": [
            "avoid crowded", "less crowded", "not crowded", "quiet",
            "off peak", "peaceful",
            "避开拥挤", "不要太挤", "人少", "安静"
        ],
        "structured": {"crowd_level_max": 2},
    },
    {
        "label": "Child-friendly activities",
        "keywords": [
            "child-friendly", "kid-friendly", "kids", "child", "children",
            "family with kids", "亲子", "儿童", "适合小孩", "带孩子"
        ],
        "structured": {"child_friendly": True, "family_friendly": True},
    },
    {
        "label": "Elderly-friendly (slow pace)",
        "keywords": [
            "elderly", "senior", "slow pace", "easy pace", "gentle pace",
            "老人", "长辈", "老年", "慢节奏", "轻松行程"
        ],
        "structured": {"elderly_friendly": True, "walking_intensity_max": 2},
    },
]


class Planner:
    """
    API-aware planner:
    1. 继续产出和训练集兼容的 budget / budget_level
    2. 额外解析 raw_budget_amount / raw_budget_currency / start_date
    3. 为 pipeline 调用 Frankfurter / OpenWeather 做准备
    """

    def parse_user_request(self, user_input: str) -> Dict[str, Any]:
        text = (user_input or "").strip()
        lowered = text.lower()

        city = self._extract_city(text) or DEFAULT_CITY
        days = self._extract_days(text)
        start_date = self._extract_start_date(text)

        raw_budget_amount, raw_budget_currency = self._extract_numeric_budget(text)
        budget_bucket = self._extract_budget_bucket(
            text=text,
            city=city,
            raw_budget_amount=raw_budget_amount,
            raw_budget_currency=raw_budget_currency,
        )
        budget_level = self._budget_to_level(budget_bucket)

        interest = self._extract_primary_interest(lowered, city=city)
        interests = self._extract_interests(lowered, city=city)

        traveler = self._extract_traveler_type(lowered)
        constraints = self._extract_constraints(lowered)

        requirements = self._build_requirements_text(
            traveler=traveler,
            interests=interests,
            constraint_labels=constraints["constraint_labels"],
        )

        return {
            "raw_user_input": user_input,

            "city": city,
            "country": "China",
            "days": days,
            "start_date": start_date,

            # ===== for LoRA prompt style =====
            "budget": budget_bucket,
            "budget_level": budget_level,

            # ===== for later real conversion in pipeline =====
            "raw_budget_amount": raw_budget_amount,
            "raw_budget_currency": raw_budget_currency or "CNY",

            "interest": interest,
            "interests": interests,
            "traveler_type": traveler,

            "constraints": constraints["structured"],
            "constraint_labels": constraints["constraint_labels"],

            "requirements": requirements,
        }

    # =========================================================
    # City
    # =========================================================
    def _extract_city(self, text: str) -> Optional[str]:
        lowered = text.lower()
        for alias, canonical in CITY_ALIASES.items():
            if alias.lower() in lowered:
                return canonical
        return None

    # =========================================================
    # Days
    # =========================================================
    def _extract_days(self, text: str) -> int:
        lowered = text.lower()

        patterns = [
            r"duration\s*\(days\)\s*:\s*(\d+)",
            r"(\d+)\s*days?",
            r"for\s*(\d+)\s*days?",
            r"(\d+)\s*天",
            r"玩\s*(\d+)\s*天",
        ]
        for p in patterns:
            m = re.search(p, lowered)
            if m:
                try:
                    return max(2, min(int(m.group(1)), 5))
                except Exception:
                    pass

        if "weekend" in lowered or "周末" in lowered:
            return 2

        return 3

    # =========================================================
    # Start date
    # =========================================================
    def _extract_start_date(self, text: str) -> str:
        """
        支持：
        - 2026-05-01
        - 2026/05/01
        - next week / tomorrow / this weekend -> 简单兜底
        """
        lowered = text.lower()

        # explicit ISO-like date
        patterns = [
            r"(\d{4})-(\d{2})-(\d{2})",
            r"(\d{4})/(\d{2})/(\d{2})",
        ]
        for p in patterns:
            m = re.search(p, lowered)
            if m:
                y, mo, d = m.group(1), m.group(2), m.group(3)
                return f"{y}-{mo}-{d}"

        today = date.today()

        if "tomorrow" in lowered or "明天" in lowered:
            return (today + timedelta(days=1)).isoformat()

        if "next week" in lowered or "下周" in lowered:
            return (today + timedelta(days=7)).isoformat()

        if "this weekend" in lowered or "周末" in lowered:
            offset = (5 - today.weekday()) % 7
            if offset == 0:
                offset = 1
            return (today + timedelta(days=offset)).isoformat()

        # 默认未来两周内，保持天气 API 可用性
        return (today + timedelta(days=14)).isoformat()

    # =========================================================
    # Budget
    # =========================================================
    def _extract_budget_bucket(
        self,
        text: str,
        city: str,
        raw_budget_amount: Optional[float],
        raw_budget_currency: Optional[str],
    ) -> str:
        lowered = text.lower()

        # 1) already bucket-like
        for bucket in BUDGET_BUCKETS:
            if bucket.lower() in lowered:
                return bucket

        # 2) qualitative expressions
        if any(x in lowered for x in ["cheap", "low budget", "budget trip", "省钱", "便宜", "低预算", "穷游"]):
            return "$300"
        if any(x in lowered for x in ["luxury", "high budget", "premium", "豪华", "高预算"]):
            return "$1200"
        if any(x in lowered for x in ["mid budget", "moderate", "中等预算", "适中", "普通预算"]):
            return "$800"

        # 3) numeric budget -> just map to a coarse bucket for prompt style
        if raw_budget_amount is not None:
            return self._raw_budget_to_bucket(
                amount=raw_budget_amount,
                currency=(raw_budget_currency or "CNY"),
                city=city,
            )

        # 4) fallback
        if city in {"Beijing", "Shanghai"}:
            return "$800"
        return "$500"

    def _extract_numeric_budget(self, text: str) -> Tuple[Optional[float], Optional[str]]:
        """
        优先支持测试集格式：
        - Budget: $300 (SGD)
        - Budget: $300 (CNY)
        - Budget: $300 (USD)

        其次支持：
        - 800 CNY / 800 RMB / 800元
        - 300 USD / 300 EUR / 300 SGD
        - 预算500
        """
        lowered = text.lower()

        # 1) 优先匹配测试集格式：Budget: $300 (SGD)
        m = re.search(r"budget\s*:\s*\$?\s*(\d+(?:\.\d+)?)\s*\((sgd|usd|cny|eur)\)", lowered)
        if m:
            try:
                return float(m.group(1)), m.group(2).upper()
            except Exception:
                pass

        # 2) 常规格式
        patterns = [
            (r"(\d+(?:\.\d+)?)\s*(usd|dollar|dollars)", "USD"),
            (r"(\d+(?:\.\d+)?)\s*(eur|euro|euros)", "EUR"),
            (r"(\d+(?:\.\d+)?)\s*(sgd)", "SGD"),
            (r"(\d+(?:\.\d+)?)\s*(cny|rmb|yuan|人民币|元)", "CNY"),
            (r"budget\s*(\d+(?:\.\d+)?)", "CNY"),
            (r"预算\s*(\d+(?:\.\d+)?)", "CNY"),
            (r"\$\s*(\d+(?:\.\d+)?)", "USD"),
        ]

        for pattern, default_currency in patterns:
            m = re.search(pattern, lowered)
            if m:
                try:
                    amount = float(m.group(1))
                    return amount, default_currency
                except Exception:
                    pass

        return None, None

    def _raw_budget_to_bucket(self, amount: float, currency: str, city: str) -> str:
        """
        这里只做 prompt-style coarse bucket，
        不作为最终真实预算上限。
        真正的预算约束应在 pipeline 里用 Frankfurter 换算成 budget_cny_cap。
        """
        ccy = (currency or "CNY").upper()

        if ccy == "CNY":
            cny = amount
        elif ccy == "USD":
            cny = amount * 7.2
        elif ccy == "EUR":
            cny = amount * 7.8
        elif ccy == "SGD":
            cny = amount * 5.3
        else:
            cny = amount

        if city in {"Beijing", "Shanghai"}:
            if cny <= 400:
                return "$300"
            if cny <= 800:
                return "$500"
            if cny <= 1400:
                return "$800"
            return "$1200"

        if cny <= 300:
            return "$300"
        if cny <= 700:
            return "$500"
        if cny <= 1200:
            return "$800"
        return "$1200"

    def _budget_to_level(self, budget: str) -> str:
        return BUDGET_LEVEL_MAP.get(budget, "mid")

    # =========================================================
    # Interests
    # =========================================================
    def _extract_primary_interest(self, lowered: str, city: str) -> str:
        scores = self._score_interests(lowered)
        if scores:
            return max(scores.items(), key=lambda x: x[1])[0]
        return CITY_DEFAULT_INTEREST.get(city, "culture")

    def _extract_interests(self, lowered: str, city: str) -> List[str]:
        scores = self._score_interests(lowered)

        if not scores:
            default_interest = CITY_DEFAULT_INTEREST.get(city, "culture")
            if default_interest == "culture":
                return ["culture", "food"]
            if default_interest == "shopping":
                return ["shopping", "food"]
            if default_interest == "food":
                return ["food", "culture"]
            return [default_interest]

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        interests = [k for k, v in ranked if v > 0][:2]

        if not interests:
            interests = [CITY_DEFAULT_INTEREST.get(city, "culture")]
        return interests

    def _score_interests(self, lowered: str) -> Dict[str, int]:
        scores: Dict[str, int] = {}
        for interest, keywords in INTEREST_KEYWORDS.items():
            score = 0
            for kw in keywords:
                if kw in lowered:
                    score += 1
            if score > 0:
                scores[interest] = score
        return scores

    # =========================================================
    # Traveler type
    # =========================================================
    def _extract_traveler_type(self, lowered: str) -> str:
        scores: Dict[str, int] = {}
        for traveler_type, keywords in TRAVELER_TYPE_KEYWORDS.items():
            score = 0
            for kw in keywords:
                if kw in lowered:
                    score += 1
            if score > 0:
                scores[traveler_type] = score

        if scores:
            return max(scores.items(), key=lambda x: x[1])[0]
        return DEFAULT_TRAVELER_TYPE

    # =========================================================
    # Constraints
    # =========================================================
    def _extract_constraints(self, lowered: str) -> Dict[str, Any]:
        structured: Dict[str, Any] = {}
        labels: List[str] = []

        for rule in CONSTRAINT_RULES:
            if any(kw in lowered for kw in rule["keywords"]):
                labels.append(rule["label"])

                for k, v in rule["structured"].items():
                    if isinstance(v, list):
                        existing = structured.get(k, [])
                        structured[k] = list(dict.fromkeys(existing + v))
                    else:
                        if k in {"walking_intensity_max", "crowd_level_max"}:
                            old = structured.get(k)
                            structured[k] = v if old is None else min(old, v)
                        elif k == "public_transport_score_min":
                            old = structured.get(k)
                            structured[k] = v if old is None else max(old, v)
                        else:
                            structured[k] = v

        return {
            "structured": structured,
            "constraint_labels": list(dict.fromkeys(labels)),
        }

    # =========================================================
    # Requirements text
    # =========================================================
    def _build_requirements_text(
        self,
        traveler: str,
        interests: List[str],
        constraint_labels: List[str],
    ) -> str:
        interests_text = ", ".join(interests) if interests else "culture"
        constraint_text = "; ".join(constraint_labels) if constraint_labels else "None"

        return (
            f"Traveler type: {traveler}. "
            f"Interests: {interests_text}. "
            f"Constraints: {constraint_text}"
        )