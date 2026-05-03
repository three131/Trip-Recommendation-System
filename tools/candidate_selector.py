from typing import Any, Dict, List, Optional, Sequence


def _safe_int(value: Any) -> Optional[int]:
    try:
        if value is None:
            return None
        return int(value)
    except Exception:
        return None


def _safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        return float(value)
    except Exception:
        return None


class CandidateSelector:
    """
    第一版目标：
    - 从 DB 查询出来的候选里做简单排序
    - 控制类型重复
    - 控制子类重复
    - 给 planner 一个更干净的候选集合
    """

    def score_candidate(
        self,
        poi: Dict[str, Any],
        prefer_low_crowd: bool = False,
        prefer_low_walking: bool = False,
        prefer_high_transit: bool = False,
        budget_sensitive: bool = False,
    ) -> float:
        score = 0.0

        rating = _safe_float(poi.get("rating_avg"))
        reviews = _safe_int(poi.get("review_count")) or 0
        crowd = _safe_int(poi.get("crowd_level"))
        walking = _safe_int(poi.get("walking_intensity"))
        transit = _safe_int(poi.get("public_transport_score"))
        price_level = _safe_int(poi.get("price_level"))

        if rating is not None:
            score += rating * 10.0

        score += min(reviews, 5000) / 250.0

        if prefer_low_crowd and crowd is not None:
            score += (6 - crowd) * 2.0
        elif crowd is not None:
            score += (6 - crowd) * 0.5

        if prefer_low_walking and walking is not None:
            score += (6 - walking) * 2.0
        elif walking is not None:
            score += (6 - walking) * 0.5

        if prefer_high_transit and transit is not None:
            score += transit * 2.0
        elif transit is not None:
            score += transit * 0.5

        if budget_sensitive and price_level is not None:
            score += (6 - price_level) * 1.2

        return round(score, 4)

    def rank_candidates(
        self,
        pois: Sequence[Dict[str, Any]],
        prefer_low_crowd: bool = False,
        prefer_low_walking: bool = False,
        prefer_high_transit: bool = False,
        budget_sensitive: bool = False,
    ) -> List[Dict[str, Any]]:
        ranked = []
        for poi in pois:
            item = dict(poi)
            item["selector_score"] = self.score_candidate(
                item,
                prefer_low_crowd=prefer_low_crowd,
                prefer_low_walking=prefer_low_walking,
                prefer_high_transit=prefer_high_transit,
                budget_sensitive=budget_sensitive,
            )
            ranked.append(item)

        ranked.sort(
            key=lambda x: (
                x["selector_score"],
                _safe_float(x.get("rating_avg")) or 0.0,
                _safe_int(x.get("review_count")) or 0,
            ),
            reverse=True,
        )
        return ranked

    def diversify_candidates(
        self,
        pois: Sequence[Dict[str, Any]],
        limit: int = 10,
        max_same_subcategory: int = 2,
        max_same_poi_type: int = 4,
    ) -> List[Dict[str, Any]]:
        selected: List[Dict[str, Any]] = []
        type_count: Dict[str, int] = {}
        subcat_count: Dict[str, int] = {}

        for poi in pois:
            poi_type = str(poi.get("poi_type") or "").strip().lower()
            subcat = str(poi.get("subcategory") or "").strip().lower()

            if poi_type:
                if type_count.get(poi_type, 0) >= max_same_poi_type:
                    continue

            if subcat:
                if subcat_count.get(subcat, 0) >= max_same_subcategory:
                    continue

            selected.append(dict(poi))
            if poi_type:
                type_count[poi_type] = type_count.get(poi_type, 0) + 1
            if subcat:
                subcat_count[subcat] = subcat_count.get(subcat, 0) + 1

            if len(selected) >= limit:
                break

        return selected

    def select_candidates(
        self,
        pois: Sequence[Dict[str, Any]],
        limit: int = 10,
        prefer_low_crowd: bool = False,
        prefer_low_walking: bool = False,
        prefer_high_transit: bool = False,
        budget_sensitive: bool = False,
        max_same_subcategory: int = 2,
        max_same_poi_type: int = 4,
    ) -> List[Dict[str, Any]]:
        ranked = self.rank_candidates(
            pois,
            prefer_low_crowd=prefer_low_crowd,
            prefer_low_walking=prefer_low_walking,
            prefer_high_transit=prefer_high_transit,
            budget_sensitive=budget_sensitive,
        )
        return self.diversify_candidates(
            ranked,
            limit=limit,
            max_same_subcategory=max_same_subcategory,
            max_same_poi_type=max_same_poi_type,
        )

    def split_for_days(
        self,
        attractions: Sequence[Dict[str, Any]],
        days: int,
        per_day_min: int = 2,
        per_day_max: int = 3,
    ) -> List[List[Dict[str, Any]]]:
        days = max(1, int(days))
        per_day_min = max(1, per_day_min)
        per_day_max = max(per_day_min, per_day_max)

        result: List[List[Dict[str, Any]]] = [[] for _ in range(days)]
        day_idx = 0

        for poi in attractions:
            placed = False
            for _ in range(days):
                if len(result[day_idx]) < per_day_max:
                    result[day_idx].append(dict(poi))
                    placed = True
                    day_idx = (day_idx + 1) % days
                    break
                day_idx = (day_idx + 1) % days
            if not placed:
                break

        return result


if __name__ == "__main__":
    selector = CandidateSelector()
    sample = [
        {"name_en": "A", "poi_type": "museum", "subcategory": "history_museum", "rating_avg": 4.8, "review_count": 500},
        {"name_en": "B", "poi_type": "museum", "subcategory": "history_museum", "rating_avg": 4.7, "review_count": 450},
        {"name_en": "C", "poi_type": "park", "subcategory": "park", "rating_avg": 4.6, "review_count": 300},
    ]
    print(selector.select_candidates(sample, limit=2))