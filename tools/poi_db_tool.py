import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pymysql
from pymysql.cursors import DictCursor


ALLOWED_POI_TYPES = {"attraction", "restaurant", "hotel", "museum", "park", "mall", "landmark"}


class PoiDBTool:
    def __init__(
        self,
        host: str = None,
        port: int = None,
        user: str = None,
        password: str = None,
        database: str = None,
    ) -> None:
        self.host = host or os.getenv("DB_HOST", "127.0.0.1")
        self.port = port or int(os.getenv("DB_PORT", "3306"))
        self.user = user or os.getenv("DB_USER", "root")
        self.password = password or os.getenv("DB_PASSWORD", "root")
        self.database = database or os.getenv("DB_NAME", "travel-agent")

    def get_connection(self):
        return pymysql.connect(
            host=self.host,
            port=self.port,
            user=self.user,
            password=self.password,
            database=self.database,
            charset="utf8mb4",
            cursorclass=DictCursor,
            autocommit=True,
        )

    def _normalize_city(self, city: str) -> str:
        return city.strip()

    def _normalize_poi_types(self, poi_types: Optional[Sequence[str]]) -> List[str]:
        if not poi_types:
            return []
        normalized = []
        for x in poi_types:
            t = str(x).strip().lower()
            if t in ALLOWED_POI_TYPES:
                normalized.append(t)
        return normalized

    def _build_in_clause(self, values: Sequence[Any]) -> str:
        return ", ".join(["%s"] * len(values))

    def get_city_id(self, city_name: str) -> Optional[int]:
        sql = """
        SELECT id
        FROM cities
        WHERE name_en = %s OR name_zh = %s
        LIMIT 1
        """
        with self.get_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute(sql, (city_name, city_name))
                row = cursor.fetchone()
                return int(row["id"]) if row else None

    def get_city_info(self, city_name: str) -> Optional[Dict[str, Any]]:
        sql = """
        SELECT *
        FROM cities
        WHERE name_en = %s OR name_zh = %s
        LIMIT 1
        """
        with self.get_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute(sql, (city_name, city_name))
                return cursor.fetchone()

    def search_pois(
        self,
        city: str,
        poi_types: Optional[Sequence[str]] = None,
        subcategories: Optional[Sequence[str]] = None,
        tags: Optional[Sequence[str]] = None,
        min_rating: Optional[float] = None,
        price_level_max: Optional[int] = None,
        family_friendly: Optional[bool] = None,
        child_friendly: Optional[bool] = None,
        elderly_friendly: Optional[bool] = None,
        walking_intensity_max: Optional[int] = None,
        crowd_level_max: Optional[int] = None,
        public_transport_score_min: Optional[int] = None,
        limit: int = 20,
        include_raw_score: bool = False,
    ) -> List[Dict[str, Any]]:
        city = self._normalize_city(city)
        poi_types = self._normalize_poi_types(poi_types)
        subcategories = [str(x).strip().lower() for x in (subcategories or []) if str(x).strip()]
        tags = [str(x).strip().lower() for x in (tags or []) if str(x).strip()]
        limit = max(1, min(int(limit), 200))

        sql_parts = [
            """
            SELECT
                p.*,
                c.name_en AS city_name_en,
                c.name_zh AS city_name_zh
            FROM pois p
            JOIN cities c ON p.city_id = c.id
            """
        ]
        params: List[Any] = []
        joins: List[str] = []
        wheres: List[str] = [
            "(c.name_en = %s OR c.name_zh = %s)",
            "p.is_active = 1",
        ]
        params.extend([city, city])

        if tags:
            joins.append("JOIN poi_tags pt ON pt.poi_id = p.id")
            wheres.append(f"pt.tag IN ({self._build_in_clause(tags)})")
            params.extend(tags)

        if poi_types:
            wheres.append(f"p.poi_type IN ({self._build_in_clause(poi_types)})")
            params.extend(poi_types)

        if subcategories:
            wheres.append(f"LOWER(p.subcategory) IN ({self._build_in_clause(subcategories)})")
            params.extend(subcategories)

        if min_rating is not None:
            wheres.append("p.rating_avg IS NOT NULL AND p.rating_avg >= %s")
            params.append(min_rating)

        if price_level_max is not None:
            wheres.append("(p.price_level IS NULL OR p.price_level <= %s)")
            params.append(price_level_max)

        if family_friendly is True:
            wheres.append("p.family_friendly = 1")
        if child_friendly is True:
            wheres.append("p.child_friendly = 1")
        if elderly_friendly is True:
            wheres.append("p.elderly_friendly = 1")

        if walking_intensity_max is not None:
            wheres.append("(p.walking_intensity IS NULL OR p.walking_intensity <= %s)")
            params.append(walking_intensity_max)

        if crowd_level_max is not None:
            wheres.append("(p.crowd_level IS NULL OR p.crowd_level <= %s)")
            params.append(crowd_level_max)

        if public_transport_score_min is not None:
            wheres.append("(p.public_transport_score IS NULL OR p.public_transport_score >= %s)")
            params.append(public_transport_score_min)

        sql = "\n".join(sql_parts + joins)
        sql += "\nWHERE " + "\n  AND ".join(wheres)

        if tags:
            sql += "\nGROUP BY p.id"

        sql += """
        ORDER BY
            p.rating_avg DESC,
            p.review_count DESC,
            p.id ASC
        LIMIT %s
        """
        params.append(limit)

        with self.get_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute(sql, params)
                rows = cursor.fetchall()

        if not include_raw_score:
            return rows

        enriched = []
        for row in rows:
            row = dict(row)
            row["tool_score"] = self._compute_tool_score(row)
            enriched.append(row)

        enriched.sort(key=lambda x: x["tool_score"], reverse=True)
        return enriched

    def _compute_tool_score(self, row: Dict[str, Any]) -> float:
        score = 0.0

        rating = row.get("rating_avg")
        reviews = row.get("review_count") or 0
        crowd = row.get("crowd_level")
        walking = row.get("walking_intensity")
        transit = row.get("public_transport_score")

        if rating is not None:
            score += float(rating) * 10.0

        score += min(int(reviews), 5000) / 200.0

        if crowd is not None:
            score += (6 - int(crowd)) * 1.5

        if walking is not None:
            score += (6 - int(walking)) * 1.5

        if transit is not None:
            score += int(transit) * 1.2

        return round(score, 4)

    def search_attractions(
        self,
        city: str,
        tags: Optional[Sequence[str]] = None,
        min_rating: Optional[float] = None,
        family_friendly: Optional[bool] = None,
        child_friendly: Optional[bool] = None,
        elderly_friendly: Optional[bool] = None,
        walking_intensity_max: Optional[int] = None,
        crowd_level_max: Optional[int] = None,
        public_transport_score_min: Optional[int] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        return self.search_pois(
            city=city,
            poi_types=["attraction", "museum", "park", "mall", "landmark"],
            tags=tags,
            min_rating=min_rating,
            family_friendly=family_friendly,
            child_friendly=child_friendly,
            elderly_friendly=elderly_friendly,
            walking_intensity_max=walking_intensity_max,
            crowd_level_max=crowd_level_max,
            public_transport_score_min=public_transport_score_min,
            limit=limit,
            include_raw_score=True,
        )

    def search_restaurants(
        self,
        city: str,
        tags: Optional[Sequence[str]] = None,
        min_rating: Optional[float] = None,
        price_level_max: Optional[int] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        return self.search_pois(
            city=city,
            poi_types=["restaurant"],
            tags=tags,
            min_rating=min_rating,
            price_level_max=price_level_max,
            limit=limit,
            include_raw_score=True,
        )

    def search_hotels(
        self,
        city: str,
        tags: Optional[Sequence[str]] = None,
        min_rating: Optional[float] = None,
        price_level_max: Optional[int] = None,
        family_friendly: Optional[bool] = None,
        child_friendly: Optional[bool] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        return self.search_pois(
            city=city,
            poi_types=["hotel"],
            tags=tags,
            min_rating=min_rating,
            price_level_max=price_level_max,
            family_friendly=family_friendly,
            child_friendly=child_friendly,
            limit=limit,
            include_raw_score=True,
        )

    def get_pois_by_ids(self, poi_ids: Sequence[int]) -> List[Dict[str, Any]]:
        poi_ids = [int(x) for x in poi_ids if x is not None]
        if not poi_ids:
            return []

        sql = f"""
        SELECT p.*, c.name_en AS city_name_en, c.name_zh AS city_name_zh
        FROM pois p
        JOIN cities c ON p.city_id = c.id
        WHERE p.id IN ({self._build_in_clause(poi_ids)})
        ORDER BY p.id ASC
        """

        with self.get_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute(sql, poi_ids)
                return cursor.fetchall()

    def get_tags_for_pois(self, poi_ids: Sequence[int]) -> Dict[int, List[str]]:
        poi_ids = [int(x) for x in poi_ids if x is not None]
        if not poi_ids:
            return {}

        sql = f"""
        SELECT poi_id, tag
        FROM poi_tags
        WHERE poi_id IN ({self._build_in_clause(poi_ids)})
        ORDER BY poi_id, tag
        """

        result: Dict[int, List[str]] = {}
        with self.get_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute(sql, poi_ids)
                rows = cursor.fetchall()

        for row in rows:
            result.setdefault(int(row["poi_id"]), []).append(row["tag"])
        return result

    def get_budget_candidates(
        self,
        city: str,
        budget_level: str,
        poi_types: Optional[Sequence[str]] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        budget_level = str(budget_level).strip().lower()
        if budget_level == "low":
            price_level_max = 2
        elif budget_level == "mid":
            price_level_max = 3
        elif budget_level == "high":
            price_level_max = 5
        else:
            price_level_max = None

        return self.search_pois(
            city=city,
            poi_types=poi_types,
            price_level_max=price_level_max,
            limit=limit,
            include_raw_score=True,
        )

    def get_city_budget_reference(self, city: str) -> Optional[Dict[str, Any]]:
        sql = """
        SELECT
            name_en, name_zh,
            avg_budget_low, avg_budget_mid, avg_budget_high,
            currency_code
        FROM cities
        WHERE name_en = %s OR name_zh = %s
        LIMIT 1
        """
        with self.get_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute(sql, (city, city))
                return cursor.fetchone()


if __name__ == "__main__":
    tool = PoiDBTool()
    rows = tool.search_attractions(
        city="Chengdu",
        tags=["culture", "historical_site"],
        limit=10,
    )
    for r in rows[:5]:
        print(r["id"], r["name_en"], r["poi_type"], r["subcategory"], r.get("tool_score"))