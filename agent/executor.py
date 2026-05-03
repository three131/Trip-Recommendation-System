from typing import Any, Dict, List, Optional

from tools.poi_db_tool import PoiDBTool
from tools.candidate_selector import CandidateSelector
from tools.route_tool import RouteTool


INTEREST_TO_ATTRACTION_TAGS = {
    "food": [
        "market", "cultural_area", "neighborhoods", "flea_street_markets",
        "speciality_gift_shops", "historic_walking_areas"
    ],
    "culture": [
        "historical_site", "museum", "speciality_museums", "religious_site",
        "cultural_area", "ancient_ruins", "art_galleries", "historic_walking_areas"
    ],
    "nature": [
        "park", "garden", "waterfront", "mountains", "zoos", "aquariums",
        "water_parks"
    ],
    "shopping": [
        "mall", "market", "shopping", "speciality_gift_shops",
        "flea_street_markets", "antique_shops", "neighborhoods"
    ],
    "photography": [
        "landmark", "historical_site", "waterfront", "bridges",
        "architecture", "art_galleries", "cultural_area", "neighborhoods",
        "observation_deck"
    ],
}

INTEREST_TO_RESTAURANT_TAGS = {
    "food": ["restaurant", "food", "sichuan", "chinese", "asian", "healthy"],
    "culture": ["restaurant", "chinese", "asian", "beijing_specialties", "shanghai", "sichuan"],
    "nature": ["restaurant", "healthy", "cafe", "asian"],
    "shopping": ["restaurant", "cafe", "fast_food", "bar_pub"],
    "photography": ["restaurant", "cafe", "bar", "wine_bar"],
}

TRAVELER_TO_HOTEL_TAGS = {
    "solo": ["hotel", "wifi", "free_wi_fi", "breakfast"],
    "couple": ["hotel", "breakfast", "free_wi_fi"],
    "family": ["hotel", "kid_friendly", "accessible", "breakfast"],
    "friends": ["hotel", "free_wi_fi", "breakfast"],
}

HALAL_TAGS = {
    "halal", "middle_eastern", "turkish", "lebanese", "arabic", "xinjiang", "mediterranean"
}

VEG_TAGS = {
    "vegetarian", "vegan", "healthy"
}

BAD_RESTAURANT_SUBCATS = {
    "bar", "pub", "wine_bar", "gastropub", "lounge", "nightlife"
}

BAD_RESTAURANT_NAME_WORDS = {
    "lounge", "gift", "cafeteria"
}

BAD_RESTAURANT_DESC_WORDS = {
    "terrible", "awful", "worst", "avoid", "bad service"
}

HIGH_CROWD_NAME_HINTS = {
    "tian'anmen", "tiananmen", "great wall", "juyong", "badaling",
    "summer palace", "798 art zone", "nanluoguxiang",
    "the bund", "wai tan", "tian zi fang", "zhujiajiao"
}

LOW_CROWD_PREFERRED_TAGS = {
    "art_galleries", "speciality_museums", "museum", "garden", "park",
    "architecture", "religious_site", "science_museum"
}

INDOOR_BONUS_VALUES = {"indoor", "mixed"}

AIRPORT_HINTS = {
    "airport", "capital international airport", "hongqiao", "shuangliu",
    "tianfu international"
}

CENTER_HINTS = {
    "forbidden city", "temple of heaven", "wangfujing", "dongcheng",
    "xicheng", "chaoyang", "people's square", "museum", "bund",
    "former french concession", "nanjing", "lujiazui", "jing'an", "huangpu"
}


class Executor:
    """
    最终修补原则：
    1. halal / vegetarian 继续硬过滤
    2. crowd avoid 走 crowd-first，而不是 interest-first
    3. 预算仍然以软排序为主，避免把池子打空
    4. 最终输出尽量稳定使用低 crowd grounded POIs
    """

    def __init__(
        self,
        poi_db_tool: Optional[PoiDBTool] = None,
        candidate_selector: Optional[CandidateSelector] = None,
        route_tool: Optional[RouteTool] = None,
    ) -> None:
        self.poi_db_tool = poi_db_tool or PoiDBTool()
        self.candidate_selector = candidate_selector or CandidateSelector()
        self.route_tool = route_tool or RouteTool()

    def execute_plan(self, plan_spec: Dict[str, Any]) -> Dict[str, Any]:
        city = plan_spec["city"]
        days = int(plan_spec["days"])
        budget_level = plan_spec["budget_level"]
        interests = plan_spec["interests"]
        traveler_type = plan_spec["traveler_type"]
        constraints = plan_spec["constraints"]
        budget_cny_cap = float(plan_spec.get("budget_cny_cap") or 0)

        attraction_tags = self._collect_attraction_tags(interests)
        restaurant_tags = self._collect_restaurant_tags(interests, constraints)
        hotel_tags = self._collect_hotel_tags(traveler_type, constraints)

        # ===== 1. Attraction candidates =====
        attraction_candidates = self._search_attractions_with_fallback(
            city=city,
            days=days,
            budget_level=budget_level,
            tags=attraction_tags,
            constraints=constraints,
        )

        # ===== 2. Restaurant candidates =====
        restaurant_candidates = self._search_restaurants_with_fallback(
            city=city,
            days=days,
            budget_level=budget_level,
            tags=restaurant_tags,
            constraints=constraints,
        )
        restaurant_candidates = [
            x for x in restaurant_candidates
            if self._is_valid_restaurant_candidate(x, constraints)
        ]
        restaurant_candidates = self._rerank_restaurants(
            restaurant_candidates,
            constraints=constraints,
            budget_cny_cap=budget_cny_cap,
            days=days,
        )

        # ===== 3. Hotel candidates =====
        hotel_candidates = self._search_hotels_with_fallback(
            city=city,
            budget_level=budget_level,
            tags=hotel_tags,
            constraints=constraints,
        )
        hotel_candidates = self._rerank_hotels(
            hotel_candidates,
            constraints=constraints,
            budget_cny_cap=budget_cny_cap,
            days=days,
        )

        print("\n[DEBUG] candidate pool sizes:")
        print("  attractions =", len(attraction_candidates))
        print("  restaurants =", len(restaurant_candidates))
        print("  hotels      =", len(hotel_candidates))

        # ===== 4. Final attraction selection =====
        selected_attractions = self._select_attractions_with_constraint_relaxation(
            city=city,
            base_candidates=attraction_candidates,
            constraints=constraints,
            interests=interests,
            days=days,
            budget_level=budget_level,
        )

        # ===== 5. Final restaurant selection =====
        selected_restaurants = self.candidate_selector.select_candidates(
            restaurant_candidates,
            limit=max(days * 2, 4),
            prefer_low_crowd=False,
            prefer_low_walking=False,
            prefer_high_transit=constraints.get("public_transport_score_min") is not None,
            budget_sensitive=(budget_level == "low"),
            max_same_subcategory=3,
            max_same_poi_type=max(days * 2, 4),
        )

        if len(selected_restaurants) < max(days, 2):
            fallback_restaurants = self.poi_db_tool.search_restaurants(
                city=city,
                min_rating=3.8,
                price_level_max=self._budget_to_price_level_max(budget_level),
                limit=max(24, days * 8),
            )
            fallback_restaurants = [
                x for x in fallback_restaurants
                if self._is_valid_restaurant_candidate(x, constraints)
            ]
            fallback_restaurants = self._rerank_restaurants(
                fallback_restaurants,
                constraints=constraints,
                budget_cny_cap=budget_cny_cap,
                days=days,
            )
            selected_restaurants = self.candidate_selector.select_candidates(
                fallback_restaurants,
                limit=max(days * 2, 4),
                prefer_low_crowd=False,
                prefer_low_walking=False,
                prefer_high_transit=constraints.get("public_transport_score_min") is not None,
                budget_sensitive=(budget_level == "low"),
                max_same_subcategory=3,
                max_same_poi_type=max(days * 2, 4),
            )

        # ===== 6. Final hotel selection =====
        selected_hotels = self.candidate_selector.select_candidates(
            hotel_candidates,
            limit=3,
            prefer_low_crowd=False,
            prefer_low_walking=constraints.get("elderly_friendly") is True,
            prefer_high_transit=constraints.get("public_transport_score_min") is not None,
            budget_sensitive=(budget_level == "low"),
            max_same_subcategory=2,
            max_same_poi_type=3,
        )

        # ===== 7. Split by day =====
        daily_attractions = self.candidate_selector.split_for_days(
            selected_attractions,
            days=days,
            per_day_min=2,
            per_day_max=3,
        )

        daily_restaurants = self._split_restaurants_for_days(selected_restaurants, days)

        daily_plan = self._build_daily_plan(
            daily_attractions=daily_attractions,
            daily_restaurants=daily_restaurants,
            transport_mode=constraints.get("transport_mode", "transit"),
        )

        budget_summary = self._estimate_budget_summary(
            daily_plan=daily_plan,
            selected_hotels=selected_hotels,
            days=days,
        )

        return {
            "plan_spec": plan_spec,
            "candidate_pools": {
                "attractions": attraction_candidates,
                "restaurants": restaurant_candidates,
                "hotels": hotel_candidates,
            },
            "selected_attractions": selected_attractions,
            "selected_restaurants": selected_restaurants,
            "selected_hotels": selected_hotels,
            "daily_plan": daily_plan,
            "budget_summary": budget_summary,
        }

    # =========================================================
    # Candidate retrieval
    # =========================================================
    def _search_attractions_with_fallback(
        self,
        city: str,
        days: int,
        budget_level: str,
        tags: List[str],
        constraints: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        limit = max(60, days * 15)

        # crowd-first mode: when avoid crowded exists, do not let interest tags dominate first recall
        if constraints.get("crowd_level_max") is not None:
            candidates = self.poi_db_tool.search_attractions(
                city=city,
                min_rating=3.8,
                crowd_level_max=constraints.get("crowd_level_max"),
                walking_intensity_max=constraints.get("walking_intensity_max"),
                public_transport_score_min=constraints.get("public_transport_score_min"),
                limit=limit,
            )
            if len(candidates) >= max(days * 2, 6):
                return candidates

            candidates = self.poi_db_tool.search_attractions(
                city=city,
                min_rating=3.8,
                crowd_level_max=int(constraints["crowd_level_max"]) + 1,
                limit=limit,
            )
            if len(candidates) >= max(days * 2, 6):
                return candidates

            candidates = self.poi_db_tool.search_attractions(
                city=city,
                min_rating=3.8,
                crowd_level_max=int(constraints["crowd_level_max"]) + 2,
                limit=limit,
            )
            if len(candidates) >= max(days * 2, 6):
                return candidates

        # normal path
        candidates = self.poi_db_tool.search_attractions(
            city=city,
            tags=tags or None,
            min_rating=4.0,
            walking_intensity_max=constraints.get("walking_intensity_max"),
            crowd_level_max=constraints.get("crowd_level_max"),
            public_transport_score_min=constraints.get("public_transport_score_min"),
            limit=limit,
        )
        if len(candidates) >= max(days * 2, 6):
            return candidates

        candidates = self.poi_db_tool.search_attractions(
            city=city,
            tags=tags or None,
            min_rating=3.8,
            limit=limit,
        )
        if len(candidates) >= max(days * 2, 6):
            return candidates

        return self.poi_db_tool.search_attractions(
            city=city,
            min_rating=3.8,
            limit=limit,
        )

    def _search_restaurants_with_fallback(
        self,
        city: str,
        days: int,
        budget_level: str,
        tags: List[str],
        constraints: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        limit = max(30, days * 10)
        price_level_max = self._budget_to_price_level_max(budget_level)

        candidates = self.poi_db_tool.search_restaurants(
            city=city,
            tags=tags or None,
            min_rating=4.0,
            price_level_max=price_level_max,
            limit=limit,
        )
        if len(candidates) >= max(days, 3):
            return candidates

        return self.poi_db_tool.search_restaurants(
            city=city,
            min_rating=3.8,
            price_level_max=price_level_max,
            limit=limit,
        )

    def _search_hotels_with_fallback(
        self,
        city: str,
        budget_level: str,
        tags: List[str],
        constraints: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        price_level_max = self._budget_to_price_level_max(budget_level)

        min_rating = 4.0
        limit = 15
        if city == "Chengdu":
            min_rating = 3.8
            limit = 12

        candidates = self.poi_db_tool.search_hotels(
            city=city,
            tags=tags or None,
            min_rating=min_rating,
            price_level_max=price_level_max,
            family_friendly=constraints.get("family_friendly"),
            child_friendly=constraints.get("child_friendly"),
            limit=limit,
        )
        if len(candidates) >= 3:
            return candidates

        candidates = self.poi_db_tool.search_hotels(
            city=city,
            tags=tags or None,
            min_rating=3.8,
            price_level_max=price_level_max,
            limit=limit,
        )
        if len(candidates) >= 3:
            return candidates

        return self.poi_db_tool.search_hotels(
            city=city,
            min_rating=3.5,
            price_level_max=price_level_max,
            limit=limit,
        )

    # =========================================================
    # Attraction selection
    # =========================================================
    def _select_attractions_with_constraint_relaxation(
        self,
        city: str,
        base_candidates: List[Dict[str, Any]],
        constraints: Dict[str, Any],
        interests: List[str],
        days: int,
        budget_level: str,
    ) -> List[Dict[str, Any]]:
        target_limit = max(days * 3, 6)
        minimum_needed = max(days * 2, 4)

        staged_pools = self._build_relaxed_attraction_pools(
            candidates=base_candidates,
            constraints=constraints,
        )

        for pool in staged_pools:
            reranked = self._rerank_attractions(
                pool,
                constraints=constraints,
                interests=interests,
            )
            selected = self.candidate_selector.select_candidates(
                reranked,
                limit=target_limit,
                prefer_low_crowd=constraints.get("crowd_level_max") is not None,
                prefer_low_walking=(
                    constraints.get("walking_intensity_max") is not None
                    or constraints.get("elderly_friendly") is True
                ),
                prefer_high_transit=constraints.get("public_transport_score_min") is not None,
                budget_sensitive=(budget_level == "low"),
                max_same_subcategory=4,
                max_same_poi_type=max(6, days * 2),
            )
            if len(selected) >= minimum_needed:
                return selected

        fallback_attractions = self.poi_db_tool.search_attractions(
            city=city,
            min_rating=3.8,
            limit=max(80, days * 20),
        )

        staged_fallback_pools = self._build_relaxed_attraction_pools(
            candidates=fallback_attractions,
            constraints=constraints,
        )

        for pool in staged_fallback_pools:
            reranked = self._rerank_attractions(
                pool,
                constraints=constraints,
                interests=interests,
            )
            selected = self.candidate_selector.select_candidates(
                reranked,
                limit=target_limit,
                prefer_low_crowd=constraints.get("crowd_level_max") is not None,
                prefer_low_walking=(
                    constraints.get("walking_intensity_max") is not None
                    or constraints.get("elderly_friendly") is True
                ),
                prefer_high_transit=constraints.get("public_transport_score_min") is not None,
                budget_sensitive=(budget_level == "low"),
                max_same_subcategory=4,
                max_same_poi_type=max(6, days * 2),
            )
            if len(selected) >= minimum_needed:
                return selected

        reranked = self._rerank_attractions(
            fallback_attractions,
            constraints=constraints,
            interests=interests,
        )
        return self.candidate_selector.select_candidates(
            reranked,
            limit=target_limit,
            prefer_low_crowd=constraints.get("crowd_level_max") is not None,
            prefer_low_walking=(
                constraints.get("walking_intensity_max") is not None
                or constraints.get("elderly_friendly") is True
            ),
            prefer_high_transit=constraints.get("public_transport_score_min") is not None,
            budget_sensitive=(budget_level == "low"),
            max_same_subcategory=4,
            max_same_poi_type=max(6, days * 2),
        )

    def _build_relaxed_attraction_pools(
        self,
        candidates: List[Dict[str, Any]],
        constraints: Dict[str, Any],
    ) -> List[List[Dict[str, Any]]]:
        crowd_limit = constraints.get("crowd_level_max")
        walking_limit = constraints.get("walking_intensity_max")
        transit_min = constraints.get("public_transport_score_min")

        if crowd_limit is None and walking_limit is None and transit_min is None:
            return [candidates]

        strict_pool = []
        relax1_pool = []
        relax2_pool = []
        loose_pool = []

        for poi in candidates:
            crowd = self._safe_int(poi.get("crowd_level"))
            walking = self._safe_int(poi.get("walking_intensity"))
            transit = self._safe_int(poi.get("public_transport_score"))

            if not self._is_extremely_bad_for_constraints(poi, constraints):
                loose_pool.append(poi)

            walk_ok_strict = (walking_limit is None) or (walking is not None and walking <= walking_limit)
            walk_ok_relax = (walking_limit is None) or (walking is not None and walking <= walking_limit + 1)

            transit_ok_strict = (transit_min is None) or (transit is not None and transit >= transit_min)
            transit_ok_relax = (transit_min is None) or (transit is not None and transit >= transit_min - 1)

            if crowd_limit is None:
                crowd_ok_strict = True
                crowd_ok_relax1 = True
                crowd_ok_relax2 = True
            else:
                crowd_ok_strict = (crowd is not None and crowd <= crowd_limit)
                crowd_ok_relax1 = (crowd is not None and crowd <= crowd_limit + 1)
                crowd_ok_relax2 = (crowd is not None and crowd <= crowd_limit + 2)

            if crowd_ok_strict and walk_ok_strict and transit_ok_strict:
                strict_pool.append(poi)

            if crowd_ok_relax1 and walk_ok_strict and transit_ok_relax:
                relax1_pool.append(poi)

            if crowd_ok_relax2 and walk_ok_relax and transit_ok_relax:
                relax2_pool.append(poi)

        return [
            self._dedupe_pois(strict_pool),
            self._dedupe_pois(relax1_pool),
            self._dedupe_pois(relax2_pool),
            self._dedupe_pois(loose_pool),
        ]

    def _rerank_attractions(
        self,
        candidates: List[Dict[str, Any]],
        constraints: Dict[str, Any],
        interests: List[str],
    ) -> List[Dict[str, Any]]:
        scored = []
        for poi in candidates:
            score = self._score_attraction_candidate(poi, constraints, interests)
            scored.append((score, poi))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [poi for _, poi in scored]

    def _score_attraction_candidate(
        self,
        poi: Dict[str, Any],
        constraints: Dict[str, Any],
        interests: List[str],
    ) -> float:
        score = 0.0

        name = (poi.get("name_en") or poi.get("name_zh") or "").lower()
        desc = (poi.get("description") or "").lower()
        sub = (poi.get("subcategory") or "").lower()
        indoor_outdoor = str(poi.get("indoor_outdoor") or "").lower()
        tags = {str(x).lower() for x in (poi.get("tags") or [])}

        rating = poi.get("rating_avg")
        try:
            if rating is not None:
                score += float(rating) * 10
        except Exception:
            pass

        interest_bonus_words = set()
        for interest in interests or []:
            interest_bonus_words.update(INTEREST_TO_ATTRACTION_TAGS.get(interest, []))
        if sub in interest_bonus_words:
            score += 8
        if tags.intersection(interest_bonus_words):
            score += 8

        crowd_limit = constraints.get("crowd_level_max")
        crowd = self._safe_int(poi.get("crowd_level"))
        if crowd_limit is not None and crowd is not None:
            crowd_limit = int(crowd_limit)
            if crowd <= crowd_limit:
                score += 28
            elif crowd == crowd_limit + 1:
                score += 10
            elif crowd == crowd_limit + 2:
                score -= 6
            else:
                score -= 20

        # when avoid crowded exists, indoor/mixed becomes a real secondary preference
        if constraints.get("crowd_level_max") is not None:
            if indoor_outdoor in INDOOR_BONUS_VALUES:
                score += 10
            if sub in LOW_CROWD_PREFERRED_TAGS or tags.intersection(LOW_CROWD_PREFERRED_TAGS):
                score += 8

            if any(k in name or k in desc for k in HIGH_CROWD_NAME_HINTS):
                score -= 24

        walk_limit = constraints.get("walking_intensity_max")
        walking = self._safe_int(poi.get("walking_intensity"))
        if walk_limit is not None and walking is not None:
            walk_limit = int(walk_limit)
            if walking <= walk_limit:
                score += 14
            elif walking == walk_limit + 1:
                score += 2
            else:
                score -= 15

        transit_min = constraints.get("public_transport_score_min")
        transit = self._safe_int(poi.get("public_transport_score"))
        if transit_min is not None and transit is not None:
            transit_min = int(transit_min)
            if transit >= transit_min:
                score += 12
            elif transit == transit_min - 1:
                score += 2
            else:
                score -= 10

        if constraints.get("child_friendly") is True:
            if poi.get("child_friendly") in {1, True, "1"}:
                score += 10
            elif poi.get("child_friendly") in {0, False, "0"}:
                score -= 10

        if constraints.get("family_friendly") is True:
            if poi.get("family_friendly") in {1, True, "1"}:
                score += 10
            elif poi.get("family_friendly") in {0, False, "0"}:
                score -= 10

        if constraints.get("elderly_friendly") is True:
            if poi.get("elderly_friendly") in {1, True, "1"}:
                score += 10
            elif poi.get("elderly_friendly") in {0, False, "0"}:
                score -= 10

        return score

    def _is_extremely_bad_for_constraints(
        self,
        poi: Dict[str, Any],
        constraints: Dict[str, Any],
    ) -> bool:
        name = (poi.get("name_en") or poi.get("name_zh") or "").lower()
        desc = (poi.get("description") or "").lower()

        crowd_limit = constraints.get("crowd_level_max")
        walking_limit = constraints.get("walking_intensity_max")

        crowd = self._safe_int(poi.get("crowd_level"))
        walking = self._safe_int(poi.get("walking_intensity"))

        if crowd_limit is not None and int(crowd_limit) <= 2:
            if crowd is not None and crowd >= 5:
                if any(k in name or k in desc for k in HIGH_CROWD_NAME_HINTS):
                    return True

        if walking_limit is not None:
            if walking is not None and walking >= int(walking_limit) + 3:
                return True

        return False

    # =========================================================
    # Restaurant / hotel ranking
    # =========================================================
    def _rerank_restaurants(
        self,
        candidates: List[Dict[str, Any]],
        constraints: Dict[str, Any],
        budget_cny_cap: float,
        days: int,
    ) -> List[Dict[str, Any]]:
        scored = []
        for poi in candidates:
            score = self._score_restaurant_candidate(poi, constraints, budget_cny_cap, days)
            scored.append((score, poi))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [poi for _, poi in scored]

    def _score_restaurant_candidate(
        self,
        poi: Dict[str, Any],
        constraints: Dict[str, Any],
        budget_cny_cap: float,
        days: int,
    ) -> float:
        score = 0.0
        subcategory = (poi.get("subcategory") or "").lower()
        name = (poi.get("name_en") or poi.get("name_zh") or "").lower()
        desc = (poi.get("description") or "").lower()
        tags = {str(x).lower() for x in (poi.get("tags") or [])}

        rating = poi.get("rating_avg")
        try:
            if rating is not None:
                score += float(rating) * 10
        except Exception:
            pass

        wanted_tags = set(constraints.get("restaurant_tags") or [])
        if "halal" in wanted_tags:
            if tags.intersection(HALAL_TAGS) or subcategory in HALAL_TAGS or any(k in name or k in desc for k in HALAL_TAGS):
                score += 30

        if "vegetarian" in wanted_tags or "vegan" in wanted_tags:
            if tags.intersection(VEG_TAGS) or subcategory in VEG_TAGS or any(k in name or k in desc for k in VEG_TAGS):
                score += 30

        if constraints.get("child_friendly") is True:
            if poi.get("child_friendly") in {1, True, "1"}:
                score += 12
            elif poi.get("child_friendly") in {0, False, "0"}:
                score -= 8

        if constraints.get("family_friendly") is True:
            if poi.get("family_friendly") in {1, True, "1"}:
                score += 12
            elif poi.get("family_friendly") in {0, False, "0"}:
                score -= 8

        if constraints.get("elderly_friendly") is True:
            if poi.get("elderly_friendly") in {1, True, "1"}:
                score += 10
            elif poi.get("elderly_friendly") in {0, False, "0"}:
                score -= 8

        est_cost = self._estimate_restaurant_cost(poi)
        if budget_cny_cap > 0:
            restaurant_budget_cap = budget_cny_cap * 0.30
            per_meal_cap = restaurant_budget_cap / max(days * 2, 1)

            if est_cost <= per_meal_cap:
                score += 18
            elif est_cost <= per_meal_cap * 1.4:
                score += 6
            else:
                score -= 18

        if subcategory in BAD_RESTAURANT_SUBCATS:
            score -= 20

        return score

    def _rerank_hotels(
        self,
        candidates: List[Dict[str, Any]],
        constraints: Dict[str, Any],
        budget_cny_cap: float,
        days: int,
    ) -> List[Dict[str, Any]]:
        scored = []
        for poi in candidates:
            score = self._hotel_rank_score(poi, constraints, budget_cny_cap, days)
            scored.append((score, poi))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [poi for _, poi in scored]

    def _hotel_rank_score(
        self,
        poi: Dict[str, Any],
        constraints: Dict[str, Any],
        budget_cny_cap: float,
        days: int,
    ) -> float:
        score = 0.0

        rating = poi.get("rating_avg")
        try:
            if rating is not None:
                score += float(rating) * 10
        except Exception:
            pass

        nightly = poi.get("nightly_price_min") or poi.get("nightly_price_max")
        try:
            nightly = float(nightly) if nightly is not None else None
        except Exception:
            nightly = None

        if budget_cny_cap > 0 and nightly is not None:
            hotel_budget_cap = budget_cny_cap * 0.45
            nightly_cap = hotel_budget_cap / max(days - 1, 1)
            if nightly <= nightly_cap:
                score += 24
            elif nightly <= nightly_cap * 1.25:
                score += 8
            else:
                score -= 18

        address_text = ((poi.get("address") or "") + " " + (poi.get("description") or "")).lower()

        if any(w in address_text for w in AIRPORT_HINTS):
            score -= 14
        if any(w in address_text for w in CENTER_HINTS):
            score += 12

        if poi.get("family_friendly") in {1, True, "1"}:
            score += 5
        if poi.get("child_friendly") in {1, True, "1"}:
            score += 5
        if poi.get("elderly_friendly") in {1, True, "1"}:
            score += 4
        if poi.get("wheelchair_accessible") in {1, True, "1"}:
            score += 4

        if constraints.get("child_friendly") is True and poi.get("child_friendly") in {0, False, "0"}:
            score -= 12
        if constraints.get("family_friendly") is True and poi.get("family_friendly") in {0, False, "0"}:
            score -= 12
        if constraints.get("elderly_friendly") is True and poi.get("elderly_friendly") in {0, False, "0"}:
            score -= 10

        return score

    # =========================================================
    # Restaurant hard filters
    # =========================================================
    def _is_valid_restaurant_candidate(self, poi: Dict[str, Any], constraints: Dict[str, Any]) -> bool:
        name = (poi.get("name_en") or poi.get("name_zh") or "").lower()
        subcategory = (poi.get("subcategory") or "").lower()
        desc = (poi.get("description") or "").lower()
        tags = {str(x).lower() for x in (poi.get("tags") or [])}

        if any(w in desc for w in BAD_RESTAURANT_DESC_WORDS):
            return False
        if subcategory in BAD_RESTAURANT_SUBCATS:
            return False
        if any(w in name for w in BAD_RESTAURANT_NAME_WORDS):
            return False

        wanted_tags = set(constraints.get("restaurant_tags") or [])

        if "halal" in wanted_tags:
            sub = (poi.get("subcategory") or "").lower()
            combined = tags | {sub}
            if not combined.intersection(HALAL_TAGS):
                if not any(k in name or k in desc for k in HALAL_TAGS):
                    return False

        if "vegetarian" in wanted_tags or "vegan" in wanted_tags:
            sub = (poi.get("subcategory") or "").lower()
            combined = tags | {sub}
            if not combined.intersection(VEG_TAGS):
                if not any(k in name or k in desc for k in VEG_TAGS):
                    return False

        return True

    # =========================================================
    # Tag collection
    # =========================================================
    def _collect_attraction_tags(self, interests: List[str]) -> List[str]:
        tag_set = set()
        for interest in interests or []:
            for tag in INTEREST_TO_ATTRACTION_TAGS.get(interest, []):
                tag_set.add(tag)
        return list(tag_set)

    def _collect_restaurant_tags(self, interests: List[str], constraints: Dict[str, Any]) -> List[str]:
        tag_set = set()

        for interest in interests or []:
            for tag in INTEREST_TO_RESTAURANT_TAGS.get(interest, []):
                tag_set.add(tag)

        restaurant_tags = constraints.get("restaurant_tags") or []
        for t in restaurant_tags:
            if t == "vegetarian":
                tag_set.update({"vegetarian", "healthy", "cafe"})
            elif t == "halal":
                tag_set.update({"halal", "middle_eastern", "xinjiang", "restaurant", "mediterranean"})

        return list(tag_set)

    def _collect_hotel_tags(self, traveler_type: str, constraints: Dict[str, Any]) -> List[str]:
        tag_set = set(TRAVELER_TO_HOTEL_TAGS.get(traveler_type, ["hotel"]))

        if constraints.get("family_friendly"):
            tag_set.update({"kid_friendly", "hotel"})
        if constraints.get("child_friendly"):
            tag_set.update({"kid_friendly"})
        if constraints.get("elderly_friendly"):
            tag_set.update({"accessible", "hotel"})
        if constraints.get("public_transport_score_min") is not None:
            tag_set.update({"hotel", "airport_shuttle"})

        return list(tag_set)

    # =========================================================
    # Split / sequencing
    # =========================================================
    def _split_restaurants_for_days(self, selected_restaurants: List[Dict[str, Any]], days: int) -> List[Dict[str, Any]]:
        result: List[Dict[str, Any]] = []
        if not selected_restaurants:
            for _ in range(days):
                result.append({"lunch": None, "dinner": None})
            return result

        n = len(selected_restaurants)
        for i in range(days):
            lunch = selected_restaurants[(i * 2) % n] if n > 0 else None
            dinner = selected_restaurants[(i * 2 + 1) % n] if n > 1 else lunch
            result.append({
                "lunch": lunch,
                "dinner": dinner,
            })
        return result

    def _build_daily_plan(
        self,
        daily_attractions: List[List[Dict[str, Any]]],
        daily_restaurants: List[Dict[str, Optional[Dict[str, Any]]]],
        transport_mode: str = "transit",
    ) -> List[Dict[str, Any]]:
        result: List[Dict[str, Any]] = []

        for i, attractions in enumerate(daily_attractions):
            sequence: List[Dict[str, Any]] = []

            if len(attractions) >= 1:
                sequence.append({"slot_type": "morning_attraction", "poi": attractions[0]})

            if i < len(daily_restaurants) and daily_restaurants[i].get("lunch"):
                sequence.append({"slot_type": "lunch", "poi": daily_restaurants[i]["lunch"]})

            if len(attractions) >= 2:
                sequence.append({"slot_type": "afternoon_attraction", "poi": attractions[1]})

            if len(attractions) >= 3:
                sequence.append({"slot_type": "evening_attraction", "poi": attractions[2]})

            if i < len(daily_restaurants) and daily_restaurants[i].get("dinner"):
                sequence.append({"slot_type": "dinner", "poi": daily_restaurants[i]["dinner"]})

            route_info = self._estimate_route_info(sequence=sequence, transport_mode=transport_mode)

            result.append({
                "day_index": i + 1,
                "sequence": sequence,
                "route_info": route_info,
            })

        return result

    # =========================================================
    # Route / budget
    # =========================================================
    def _estimate_route_info(
        self,
        sequence: List[Dict[str, Any]],
        transport_mode: str = "transit",
    ) -> Dict[str, Any]:
        pois = [item["poi"] for item in sequence if item.get("poi")]
        if len(pois) <= 1:
            return {
                "transport_mode": transport_mode,
                "total_distance_meters": 0.0,
                "total_duration_minutes": 0.0,
                "total_estimated_cost": 0.0,
            }

        try:
            if hasattr(self.route_tool, "estimate_day_route"):
                data = self.route_tool.estimate_day_route(pois, transport_mode=transport_mode)
                if isinstance(data, dict):
                    return {
                        "transport_mode": transport_mode,
                        "total_distance_meters": float(data.get("total_distance_meters") or 0.0),
                        "total_duration_minutes": float(data.get("total_duration_minutes") or 0.0),
                        "total_estimated_cost": float(data.get("total_estimated_cost") or 0.0),
                    }

            if hasattr(self.route_tool, "plan_route"):
                data = self.route_tool.plan_route(pois, transport_mode=transport_mode)
                if isinstance(data, dict):
                    return {
                        "transport_mode": transport_mode,
                        "total_distance_meters": float(data.get("total_distance_meters") or 0.0),
                        "total_duration_minutes": float(data.get("total_duration_minutes") or 0.0),
                        "total_estimated_cost": float(data.get("total_estimated_cost") or 0.0),
                    }
        except Exception:
            pass

        segments = max(len(pois) - 1, 0)
        avg_distance = 5500.0
        avg_duration = 28.0 if transport_mode == "transit" else 20.0
        avg_cost = 6.0 if transport_mode == "transit" else 18.0

        return {
            "transport_mode": transport_mode,
            "total_distance_meters": round(segments * avg_distance, 2),
            "total_duration_minutes": round(segments * avg_duration, 2),
            "total_estimated_cost": round(segments * avg_cost, 2),
        }

    def _estimate_budget_summary(
        self,
        daily_plan: List[Dict[str, Any]],
        selected_hotels: List[Dict[str, Any]],
        days: int,
    ) -> Dict[str, Any]:
        attraction_cost_total = 0.0
        restaurant_cost_total = 0.0
        route_cost_total = 0.0

        for day in daily_plan:
            route_cost_total += float(day["route_info"].get("total_estimated_cost") or 0.0)

            for item in day["sequence"]:
                poi = item["poi"]
                slot_type = item["slot_type"]

                if "attraction" in slot_type:
                    attraction_cost_total += float(
                        poi.get("ticket_price_max") or poi.get("ticket_price_min") or 0.0
                    )
                elif slot_type in {"lunch", "dinner"}:
                    restaurant_cost_total += self._estimate_restaurant_cost(poi)

        hotel_cost_total = 0.0
        chosen_hotel = selected_hotels[0] if selected_hotels else None
        if chosen_hotel:
            nightly = float(
                chosen_hotel.get("nightly_price_min")
                or chosen_hotel.get("nightly_price_max")
                or 0.0
            )
            hotel_cost_total = nightly * max(days - 1, 1)

        total_cost = attraction_cost_total + restaurant_cost_total + route_cost_total + hotel_cost_total
        estimated_daily_cost = total_cost / max(days, 1)

        return {
            "hotel_cost_total": round(hotel_cost_total, 2),
            "attraction_cost_total": round(attraction_cost_total, 2),
            "restaurant_cost_total": round(restaurant_cost_total, 2),
            "route_cost_total": round(route_cost_total, 2),
            "total_cost": round(total_cost, 2),
            "estimated_daily_cost": round(estimated_daily_cost, 2),
        }

    def _estimate_restaurant_cost(self, poi: Dict[str, Any]) -> float:
        for key in ["avg_cost_per_person", "food_avg_cost_per_person"]:
            value = poi.get(key)
            if value is not None:
                try:
                    v = float(value)
                    if v > 0:
                        return v
                except Exception:
                    pass

        price_level = poi.get("price_level")
        if price_level is None:
            return 90.0

        try:
            p = int(price_level)
        except Exception:
            return 90.0

        mapping = {
            1: 40.0,
            2: 80.0,
            3: 130.0,
            4: 220.0,
            5: 350.0,
        }
        return mapping.get(p, 90.0)

    def _budget_to_price_level_max(self, budget_level: str) -> Optional[int]:
        mapping = {
            "low": 2,
            "mid": 3,
            "high": 5,
        }
        return mapping.get(budget_level, 3)

    def _safe_int(self, value: Any) -> Optional[int]:
        try:
            if value is None:
                return None
            return int(value)
        except Exception:
            return None

    def _dedupe_pois(self, pois: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        seen = set()
        result = []
        for poi in pois:
            poi_id = poi.get("id")
            if poi_id in seen:
                continue
            seen.add(poi_id)
            result.append(poi)
        return result