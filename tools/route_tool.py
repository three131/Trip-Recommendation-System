import math
import os
from datetime import date
from typing import Any, Dict, List, Optional, Sequence

import pymysql
from pymysql.cursors import DictCursor


class RouteTool:
    """
    第一版：
    - 不接外部地图 API
    - 用坐标粗估距离
    - 依据 transport_mode 给出 duration / cost
    - 把结果写进 route_cache
    """

    EARTH_RADIUS_KM = 6371.0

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

    def get_poi(self, poi_id: int) -> Optional[Dict[str, Any]]:
        sql = """
        SELECT p.*, c.name_en AS city_name_en
        FROM pois p
        JOIN cities c ON p.city_id = c.id
        WHERE p.id = %s
        LIMIT 1
        """
        with self.get_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute(sql, (poi_id,))
                return cursor.fetchone()

    def haversine_distance_meters(
        self,
        lat1: float,
        lng1: float,
        lat2: float,
        lng2: float,
    ) -> int:
        lat1_rad = math.radians(lat1)
        lng1_rad = math.radians(lng1)
        lat2_rad = math.radians(lat2)
        lng2_rad = math.radians(lng2)

        dlat = lat2_rad - lat1_rad
        dlng = lng2_rad - lng1_rad

        a = math.sin(dlat / 2) ** 2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlng / 2) ** 2
        c = 2 * math.asin(math.sqrt(a))
        km = self.EARTH_RADIUS_KM * c
        return int(round(km * 1000))

    def estimate_route(
        self,
        from_poi_id: int,
        to_poi_id: int,
        transport_mode: str = "transit",
        time_bucket: str = "all_day",
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        transport_mode = transport_mode.strip().lower()
        time_bucket = time_bucket.strip().lower()

        cached = self.get_cached_route(
            from_poi_id=from_poi_id,
            to_poi_id=to_poi_id,
            transport_mode=transport_mode,
            time_bucket=time_bucket,
        ) if use_cache else None

        if cached:
            cached["source_type"] = "cache"
            return cached

        from_poi = self.get_poi(from_poi_id)
        to_poi = self.get_poi(to_poi_id)

        if not from_poi or not to_poi:
            raise ValueError("POI not found.")

        if from_poi["city_id"] != to_poi["city_id"]:
            raise ValueError("First version only supports same-city route estimation.")

        lat1, lng1 = from_poi.get("lat"), from_poi.get("lng")
        lat2, lng2 = to_poi.get("lat"), to_poi.get("lng")

        if lat1 is None or lng1 is None or lat2 is None or lng2 is None:
            result = {
                "city_id": from_poi["city_id"],
                "from_poi_id": from_poi_id,
                "to_poi_id": to_poi_id,
                "transport_mode": transport_mode,
                "time_bucket": time_bucket,
                "distance_meters": None,
                "duration_minutes": None,
                "estimated_cost": None,
                "source": "approx_no_coords",
                "query_date": str(date.today()),
            }
            self.upsert_route_cache(result)
            result["source_type"] = "estimated"
            return result

        distance_meters = self.haversine_distance_meters(
            float(lat1), float(lng1), float(lat2), float(lng2)
        )

        if transport_mode == "walking":
            speed_m_per_min = 70
            duration_minutes = max(1, int(round(distance_meters / speed_m_per_min)))
            estimated_cost = 0.0
        elif transport_mode == "taxi":
            speed_m_per_min = 450
            duration_minutes = max(1, int(round(distance_meters / speed_m_per_min)))
            estimated_cost = round(10 + (distance_meters / 1000.0) * 2.8, 2)
        else:
            # transit default
            speed_m_per_min = 250
            duration_minutes = max(1, int(round(distance_meters / speed_m_per_min))) + 8
            estimated_cost = round(2 + min(distance_meters / 1000.0, 20) * 0.3, 2)

        result = {
            "city_id": from_poi["city_id"],
            "from_poi_id": from_poi_id,
            "to_poi_id": to_poi_id,
            "transport_mode": transport_mode,
            "time_bucket": time_bucket,
            "distance_meters": distance_meters,
            "duration_minutes": duration_minutes,
            "estimated_cost": estimated_cost,
            "source": "approx_haversine",
            "query_date": str(date.today()),
        }

        self.upsert_route_cache(result)
        result["source_type"] = "estimated"
        return result

    def get_cached_route(
        self,
        from_poi_id: int,
        to_poi_id: int,
        transport_mode: str,
        time_bucket: str,
    ) -> Optional[Dict[str, Any]]:
        sql = """
        SELECT *
        FROM route_cache
        WHERE from_poi_id = %s
          AND to_poi_id = %s
          AND transport_mode = %s
          AND time_bucket = %s
        LIMIT 1
        """
        with self.get_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute(sql, (from_poi_id, to_poi_id, transport_mode, time_bucket))
                return cursor.fetchone()

    def upsert_route_cache(self, route: Dict[str, Any]) -> None:
        sql = """
        INSERT INTO route_cache (
            city_id, from_poi_id, to_poi_id,
            transport_mode, time_bucket,
            distance_meters, duration_minutes, estimated_cost,
            source, query_date
        ) VALUES (
            %s, %s, %s,
            %s, %s,
            %s, %s, %s,
            %s, %s
        )
        ON DUPLICATE KEY UPDATE
            distance_meters = VALUES(distance_meters),
            duration_minutes = VALUES(duration_minutes),
            estimated_cost = VALUES(estimated_cost),
            source = VALUES(source),
            query_date = VALUES(query_date),
            updated_at = CURRENT_TIMESTAMP
        """
        params = (
            route["city_id"],
            route["from_poi_id"],
            route["to_poi_id"],
            route["transport_mode"],
            route["time_bucket"],
            route["distance_meters"],
            route["duration_minutes"],
            route["estimated_cost"],
            route["source"],
            route["query_date"],
        )
        with self.get_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute(sql, params)

    def estimate_route_chain(
        self,
        poi_ids: Sequence[int],
        transport_mode: str = "transit",
        time_bucket: str = "all_day",
    ) -> Dict[str, Any]:
        poi_ids = [int(x) for x in poi_ids if x is not None]
        if len(poi_ids) < 2:
            return {
                "segments": [],
                "total_distance_meters": 0,
                "total_duration_minutes": 0,
                "total_estimated_cost": 0.0,
            }

        segments: List[Dict[str, Any]] = []
        total_distance = 0
        total_duration = 0
        total_cost = 0.0

        for i in range(len(poi_ids) - 1):
            seg = self.estimate_route(
                from_poi_id=poi_ids[i],
                to_poi_id=poi_ids[i + 1],
                transport_mode=transport_mode,
                time_bucket=time_bucket,
            )
            segments.append(seg)

            total_distance += seg["distance_meters"] or 0
            total_duration += seg["duration_minutes"] or 0
            total_cost += float(seg["estimated_cost"] or 0.0)

        return {
            "segments": segments,
            "total_distance_meters": total_distance,
            "total_duration_minutes": total_duration,
            "total_estimated_cost": round(total_cost, 2),
        }


if __name__ == "__main__":
    tool = RouteTool()
    print(tool.estimate_route(5023, 5024, transport_mode="transit"))