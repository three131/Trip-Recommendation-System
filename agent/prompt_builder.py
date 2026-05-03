from typing import Any, Dict, List, Optional


class PromptBuilder:
    """
    统一输出风格版：
    - 不要 introduction
    - 固定 DAY 模板
    - 固定 FINAL ESTIMATED BUDGET 模板
    - 继续保留 grounded / budget / constraint 信息
    """

    def build_prompt(self, execution_result: Dict[str, Any]) -> str:
        plan_spec = execution_result["plan_spec"]
        daily_plan = execution_result["daily_plan"]
        selected_hotels = execution_result.get("selected_hotels", [])
        budget_summary = execution_result["budget_summary"]
        weather_summary = execution_result.get("weather_summary")

        city = plan_spec["city"]
        country = plan_spec.get("country", "China")
        days = int(plan_spec["days"])
        traveler_type = plan_spec.get("traveler_type", "solo")
        interests = ", ".join(plan_spec.get("interests", [])) or plan_spec.get("interest", "culture")
        constraints_text = self._build_constraints_text(plan_spec.get("constraints", {}))
        display_budget_text = self._plan_budget_text(plan_spec)

        lines: List[str] = []

        # -----------------------------------------------------
        # 1. Task header
        # -----------------------------------------------------
        lines.append("Plan a personalized travel itinerary.")
        lines.append("")
        lines.append(f"Destination: {city}, {country}")
        lines.append(f"Start Date: {plan_spec.get('start_date', '2026-05-01')}")
        lines.append(f"Duration (days): {days}")
        lines.append(f"Budget: {display_budget_text}")
        lines.append(
            f"Requirements: Traveler type: {traveler_type}. "
            f"Interests: {interests}. "
            f"Constraints: {constraints_text}"
        )

        # -----------------------------------------------------
        # 2. Weather
        # -----------------------------------------------------
        if weather_summary:
            lines.append("")
            lines.append("Weather facts:")
            lines.append(weather_summary)

        # -----------------------------------------------------
        # 3. Grounded hotel candidates
        # -----------------------------------------------------
        lines.append("")
        lines.append("Grounded POI facts (use these places, do not invent unsupported places):")

        if selected_hotels:
            lines.append("")
            lines.append("Hotel candidates:")
            for idx, hotel in enumerate(selected_hotels[:3], start=1):
                lines.append(self._format_hotel_line(idx, hotel))

        # -----------------------------------------------------
        # 4. Day-by-day grounded sequence
        # -----------------------------------------------------
        for day in daily_plan:
            lines.append("")
            lines.append(f"Day {day['day_index']} candidate sequence:")

            for idx, item in enumerate(day.get("sequence", []), start=1):
                poi = item.get("poi")
                slot_type = item.get("slot_type", "unknown")
                if poi:
                    lines.append(self._format_poi_line(idx, slot_type, poi))
                else:
                    lines.append(f"{idx}. {slot_type}: No suitable grounded option found")

            route_info = day.get("route_info", {})
            lines.append(
                "Route summary: "
                f"transport mode {route_info.get('transport_mode', 'transit')}; "
                f"total distance {self._safe_num(route_info.get('total_distance_meters'))} meters; "
                f"total duration {self._safe_num(route_info.get('total_duration_minutes'))} minutes; "
                f"total transport cost {self._safe_num(route_info.get('total_estimated_cost'))} CNY."
            )

        # -----------------------------------------------------
        # 5. Grounded budget facts
        # -----------------------------------------------------
        lines.append("")
        lines.append("Estimated budget facts:")
        lines.append(f"Budget cap: {self._safe_money(plan_spec.get('budget_cny_cap'))} CNY")
        lines.append(f"Hotel total: {self._safe_money(budget_summary.get('hotel_cost_total'))} CNY")
        lines.append(f"Attraction total: {self._safe_money(budget_summary.get('attraction_cost_total'))} CNY")
        lines.append(f"Restaurant total: {self._safe_money(budget_summary.get('restaurant_cost_total'))} CNY")
        lines.append(f"Transport total: {self._safe_money(budget_summary.get('route_cost_total'))} CNY")
        lines.append(f"Estimated Total Cost: {self._safe_money(budget_summary.get('total_cost'))} CNY")
        lines.append(f"Estimated Daily Cost: {self._safe_money(budget_summary.get('estimated_daily_cost'))} CNY")

        # -----------------------------------------------------
        # 6. Hard grounding rules
        # -----------------------------------------------------
        lines.append("")
        lines.append("Critical grounding rules:")
        lines.append("1. Use ONLY the grounded hotels, attractions, and restaurants listed above.")
        lines.append("2. Do NOT replace them with other famous places.")
        lines.append("3. Keep the attraction and restaurant order aligned with the candidate sequences as much as possible.")
        lines.append("4. If a grounded option is imperfect, still use the grounded option instead of inventing a new place.")
        lines.append("5. If a slot has no suitable grounded option, write exactly: No suitable grounded option found.")
        lines.append("6. Respect the grounded budget facts. If the estimated total exceeds the budget cap, explicitly say so.")
        lines.append("7. Respect the grounded constraints.")
        lines.append("8. Do NOT write any introduction paragraph before DAY 1.")
        lines.append("9. Start directly with DAY 1.")

        # -----------------------------------------------------
        # 7. Output format lock
        # -----------------------------------------------------
        lines.append("")
        lines.append("Output format requirements:")
        lines.append("Use exactly this structure:")
        lines.append("")
        lines.append("DAY 1")
        lines.append("- Morning: ...")
        lines.append("- Lunch: ...")
        lines.append("- Afternoon: ...")
        lines.append("- Evening: ...")
        lines.append("- Dinner: ...")
        lines.append("- Transport: ...")
        lines.append("")
        lines.append("DAY 2")
        lines.append("- Morning: ...")
        lines.append("- Lunch: ...")
        lines.append("- Afternoon: ...")
        lines.append("- Evening: ...")
        lines.append("- Dinner: ...")
        lines.append("- Transport: ...")
        lines.append("")
        lines.append("Continue this format for all days.")
        lines.append("")
        lines.append("Then end with exactly this section title:")
        lines.append("FINAL ESTIMATED BUDGET")
        lines.append("- Hotel: ... CNY")
        lines.append("- Attractions: ... CNY")
        lines.append("- Restaurants: ... CNY")
        lines.append("- Transport: ... CNY")
        lines.append("- Total: ... CNY")
        lines.append("- Estimated Daily Cost: ... CNY")
        lines.append("- Budget Status: ...")
        lines.append("")
        lines.append("Do not use markdown headings like ### DAY 1.")
        lines.append("Do not use extra commentary before DAY 1.")
        lines.append("Do not invent unsupported places.")
        lines.append("Keep wording concise and itinerary-focused.")

        return "\n".join(lines)

    # =========================================================
    # Helper methods
    # =========================================================
    def _plan_budget_text(self, plan_spec: Dict[str, Any]) -> str:
        raw_amount = plan_spec.get("raw_budget_amount")
        raw_currency = plan_spec.get("raw_budget_currency")

        if raw_amount is not None and raw_currency:
            try:
                return f"{float(raw_amount):.0f} {str(raw_currency).upper()}"
            except Exception:
                pass

        budget_cny_cap = plan_spec.get("budget_cny_cap")
        if budget_cny_cap is not None:
            return f"{self._safe_money(budget_cny_cap)} CNY"

        level = str(plan_spec.get("budget_level", "mid")).lower()
        if level == "low":
            return "400 CNY"
        if level == "mid":
            return "800 CNY"
        if level == "high":
            return "1500 CNY"
        return "800 CNY"

    def _build_constraints_text(self, constraints: Dict[str, Any]) -> str:
        if not constraints:
            return "None"

        readable: List[str] = []

        if constraints.get("elderly_friendly"):
            readable.append("Elderly-friendly (slow pace)")
        if constraints.get("child_friendly"):
            readable.append("Child-friendly activities")
        if constraints.get("family_friendly"):
            readable.append("Family-friendly")
        if constraints.get("walking_intensity_max") is not None:
            readable.append("Avoid long walking")
        if constraints.get("crowd_level_max") is not None:
            readable.append("Avoid crowded places")
        if constraints.get("public_transport_score_min") is not None:
            readable.append("Public transport only")

        if constraints.get("restaurant_tags"):
            for tag in constraints["restaurant_tags"]:
                if tag == "halal":
                    readable.append("Halal food only")
                elif tag == "vegetarian":
                    readable.append("Vegetarian only")
                elif tag == "vegan":
                    readable.append("Vegan food only")
                else:
                    readable.append(f"Restaurant tag: {tag}")

        if not readable:
            return "None"

        # 去重保序
        seen = set()
        result = []
        for x in readable:
            if x not in seen:
                seen.add(x)
                result.append(x)
        return "; ".join(result)

    def _format_hotel_line(self, idx: int, hotel: Dict[str, Any]) -> str:
        name = self._poi_display_name(hotel)
        subcategory = hotel.get("subcategory") or "hotel"
        rating = hotel.get("rating_avg")
        price_min = hotel.get("nightly_price_min")
        price_max = hotel.get("nightly_price_max")
        area = hotel.get("address") or "central area"

        tags = self._extract_tag_like_text(hotel)
        suitability_text = self._extract_suitability_text(hotel)

        parts = [
            f"{idx}. {name}",
            f"type={subcategory}",
            f"area={area}",
        ]

        if rating is not None:
            parts.append(f"rating={self._safe_num(rating)}")

        if price_min is not None or price_max is not None:
            if price_min is not None and price_max is not None:
                try:
                    if float(price_min) != float(price_max):
                        parts.append(f"nightly price={self._safe_money(price_min)}-{self._safe_money(price_max)} CNY")
                    else:
                        parts.append(f"nightly price≈{self._safe_money(price_min)} CNY")
                except Exception:
                    p = price_min if price_min is not None else price_max
                    parts.append(f"nightly price≈{self._safe_money(p)} CNY")
            else:
                p = price_min if price_min is not None else price_max
                parts.append(f"nightly price≈{self._safe_money(p)} CNY")

        if suitability_text:
            parts.append(suitability_text)

        if tags:
            parts.append(f"features={tags}")

        return " - ".join(parts)

    def _format_poi_line(self, idx: int, slot_type: str, poi: Dict[str, Any]) -> str:
        name = self._poi_display_name(poi)
        poi_type = poi.get("poi_type") or "poi"
        subcategory = poi.get("subcategory") or poi_type
        rating = poi.get("rating_avg")
        description = self._shorten_text(poi.get("description"), max_len=140)
        price_text = self._build_price_text(poi, slot_type)
        tag_text = self._extract_tag_like_text(poi)
        suitability_text = self._extract_suitability_text(poi)

        parts = [
            f"{idx}. {slot_type}: {name}",
            f"type={poi_type}",
            f"subcategory={subcategory}",
        ]

        if rating is not None:
            parts.append(f"rating={self._safe_num(rating)}")

        if price_text:
            parts.append(price_text)

        if suitability_text:
            parts.append(suitability_text)

        if tag_text:
            parts.append(f"tags/features={tag_text}")

        if description:
            parts.append(f"desc={description}")

        return " - ".join(parts)

    def _poi_display_name(self, poi: Dict[str, Any]) -> str:
        return poi.get("name_en") or poi.get("name_zh") or poi.get("name") or "Unknown POI"

    def _build_price_text(self, poi: Dict[str, Any], slot_type: str) -> Optional[str]:
        if "attraction" in slot_type:
            p1 = poi.get("ticket_price_min")
            p2 = poi.get("ticket_price_max")
            if p1 is not None or p2 is not None:
                if p1 is not None and p2 is not None:
                    try:
                        if float(p1) != float(p2):
                            return f"ticket={self._safe_money(p1)}-{self._safe_money(p2)} CNY"
                        return f"ticket≈{self._safe_money(p1)} CNY"
                    except Exception:
                        pass
                p = p1 if p1 is not None else p2
                return f"ticket≈{self._safe_money(p)} CNY"

        if slot_type in {"lunch", "dinner"}:
            for key in ["avg_cost_per_person", "food_avg_cost_per_person"]:
                if poi.get(key) is not None:
                    return f"meal≈{self._safe_money(poi.get(key))} CNY/person"
            if poi.get("price_level") is not None:
                return f"price_level={poi.get('price_level')}"

        return None

    def _extract_suitability_text(self, poi: Dict[str, Any]) -> Optional[str]:
        flags: List[str] = []

        if self._is_true(poi.get("family_friendly")):
            flags.append("family-friendly")
        if self._is_true(poi.get("child_friendly")):
            flags.append("child-friendly")
        if self._is_true(poi.get("elderly_friendly")):
            flags.append("elderly-friendly")
        if self._is_true(poi.get("wheelchair_accessible")):
            flags.append("accessible")

        if poi.get("crowd_level") is not None:
            flags.append(f"crowd={poi.get('crowd_level')}")
        if poi.get("walking_intensity") is not None:
            flags.append(f"walking={poi.get('walking_intensity')}")
        if poi.get("public_transport_score") is not None:
            flags.append(f"transit={poi.get('public_transport_score')}")

        if not flags:
            return None
        return ", ".join(flags)

    def _extract_tag_like_text(self, poi: Dict[str, Any]) -> Optional[str]:
        tags = poi.get("tags")
        if isinstance(tags, list) and tags:
            return ", ".join([str(x) for x in tags[:6]])

        candidates: List[str] = []

        subcategory = poi.get("subcategory")
        if subcategory:
            candidates.append(str(subcategory))

        best_visit_time = poi.get("best_visit_time")
        if best_visit_time:
            candidates.append(str(best_visit_time))

        indoor_outdoor = poi.get("indoor_outdoor")
        if indoor_outdoor:
            candidates.append(str(indoor_outdoor))

        if not candidates:
            return None

        return ", ".join(candidates[:4])

    def _shorten_text(self, text: Any, max_len: int = 140) -> Optional[str]:
        if text is None:
            return None
        s = str(text).strip().replace("\n", " ")
        if not s:
            return None
        if len(s) <= max_len:
            return s
        return s[: max_len - 3] + "..."

    def _safe_money(self, value: Any) -> str:
        try:
            return f"{float(value):.2f}"
        except Exception:
            return "0.00"

    def _safe_num(self, value: Any) -> str:
        try:
            num = float(value)
            if num.is_integer():
                return str(int(num))
            return f"{num:.2f}"
        except Exception:
            return "0"

    def _is_true(self, value: Any) -> bool:
        if value is True:
            return True
        return str(value).lower() in {"1", "true", "yes"}