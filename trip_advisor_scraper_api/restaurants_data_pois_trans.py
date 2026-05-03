import os
import re
import time
import json
import random
import argparse
import logging
from decimal import Decimal, InvalidOperation
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import requests
import pymysql
from pymysql.connections import Connection
from pymysql.cursors import DictCursor
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


API_BASE = "https://tripadvisor-scraper-api.omkar.cloud/tripadvisor"

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "data_cache" / "restaurants"
RAW_CACHE_DIR = CACHE_DIR / "raw"
NORMALIZED_CACHE_DIR = CACHE_DIR / "normalized"

DEFAULT_CITIES = [
    {"name_zh": "北京", "name_en": "Beijing"},
    {"name_zh": "上海", "name_en": "Shanghai"},
    {"name_zh": "成都", "name_en": "Chengdu"},
]

CITY_ENTITY_ID_FALLBACK = {
    "Beijing": 294212,
    "Shanghai": 308272,
    "Chengdu": 297463,
}

WEEKDAY_MAP = {
    "monday": 1,
    "tuesday": 2,
    "wednesday": 3,
    "thursday": 4,
    "friday": 5,
    "saturday": 6,
    "sunday": 7,
}


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Import TripAdvisor restaurant data into MySQL pois tables, with raw/normalized JSON cache."
    )
    parser.add_argument("--api-key", default=os.getenv("TRIPADVISOR_API_KEY"), help="TripAdvisor scraper API key")
    parser.add_argument("--db-host", default=os.getenv("DB_HOST", "127.0.0.1"))
    parser.add_argument("--db-port", type=int, default=int(os.getenv("DB_PORT", "3306")))
    parser.add_argument("--db-user", default=os.getenv("DB_USER", "root"))
    parser.add_argument("--db-password", default=os.getenv("DB_PASSWORD", "root"))
    parser.add_argument("--db-name", default=os.getenv("DB_NAME", "travel_agent"))
    parser.add_argument("--locale", default=os.getenv("TRIPADVISOR_LOCALE", "en-US"))
    parser.add_argument("--pages-per-city", type=int, default=1)
    parser.add_argument("--sleep-seconds", type=float, default=0.8)
    parser.add_argument("--request-timeout", type=int, default=30)
    parser.add_argument("--min-rating", type=int, default=None, help="Optional: 3/4/5")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def require_args(args: argparse.Namespace) -> None:
    missing = []
    if not args.api_key:
        missing.append("TRIPADVISOR_API_KEY / --api-key")
    if not args.db_name:
        missing.append("DB_NAME / --db-name")
    if missing:
        raise ValueError(f"Missing required configuration: {', '.join(missing)}")


def ensure_cache_dirs() -> None:
    RAW_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    NORMALIZED_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def save_json(filepath: Path, data: Any) -> None:
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with filepath.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def city_slug(city_name_en: str) -> str:
    return city_name_en.strip().lower().replace(" ", "_")


def run_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def get_db_connection(args: argparse.Namespace) -> Connection:
    return pymysql.connect(
        host=args.db_host,
        port=args.db_port,
        user=args.db_user,
        password=args.db_password,
        database=args.db_name,
        charset="utf8mb4",
        autocommit=False,
        cursorclass=DictCursor,
    )


def make_session(api_key: str) -> requests.Session:
    session = requests.Session()
    session.headers.update({
        "API-Key": api_key,
        "Accept": "application/json",
        "User-Agent": "travel-agent-importer/1.0",
        "Connection": "close",
    })

    retry = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        raise_on_status=False,
    )

    adapter = HTTPAdapter(
        max_retries=retry,
        pool_connections=5,
        pool_maxsize=5,
    )
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def request_json(
    session: requests.Session,
    url: str,
    params: Dict[str, Any],
    timeout: int,
    max_attempts: int = 5,
) -> Any:
    last_error: Optional[Exception] = None

    for attempt in range(1, max_attempts + 1):
        try:
            logging.debug("GET %s params=%s attempt=%s", url, params, attempt)
            response = session.get(url, params=params, timeout=timeout)

            if 400 <= response.status_code < 500:
                raise RuntimeError(
                    f"Client error {response.status_code} for {url} params={params} body={response.text}"
                )

            response.raise_for_status()
            return response.json()

        except requests.exceptions.SSLError as exc:
            last_error = exc
            sleep_s = min(2 ** attempt, 10) + random.uniform(0, 0.8)
            logging.warning(
                "SSL error on %s attempt %s/%s: %s; retrying in %.2fs",
                url, attempt, max_attempts, exc, sleep_s
            )
            time.sleep(sleep_s)

        except requests.exceptions.RequestException as exc:
            last_error = exc
            sleep_s = min(2 ** attempt, 10) + random.uniform(0, 0.8)
            logging.warning(
                "Request error on %s attempt %s/%s: %s; retrying in %.2fs",
                url, attempt, max_attempts, exc, sleep_s
            )
            time.sleep(sleep_s)

        except json.JSONDecodeError as exc:
            last_error = exc
            logging.warning("JSON decode failed on %s: %s", url, exc)
            break

        except RuntimeError as exc:
            last_error = exc
            raise

    raise RuntimeError(f"Failed to fetch JSON from {url} after {max_attempts} attempts: {last_error}")


def safe_decimal(value: Any) -> Optional[Decimal]:
    if value is None or value == "":
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return None

def normalize_rating(value: Any) -> Optional[Decimal]:
    rating = safe_decimal(value)
    if rating is None:
        return None

    # 超出数据库约束范围的，一律置空，不强行截断
    if rating < Decimal("0") or rating > Decimal("5"):
        return None

    # 保留两位小数，和 DECIMAL(3,2) 匹配
    return rating.quantize(Decimal("0.01"))

def safe_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def text_or_none(value: Any, max_len: Optional[int] = None) -> Optional[str]:
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    if max_len is not None:
        return s[:max_len]
    return s


def normalize_name(name: str) -> str:
    return re.sub(r"\s+", " ", name or "").strip()


def slugify_tag(s: str, max_len: int = 50) -> Optional[str]:
    s = (s or "").strip().lower()
    if not s:
        return None
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    if not s:
        return None
    return s[:max_len]


def normalize_tag(tag: Optional[str]) -> Optional[str]:
    if not tag:
        return None

    tag = tag.strip().lower()
    mapping = {
        "restaurants": "restaurant",

        "bars_pubs": "bar_pub",
        "bars_pub": "bar_pub",
        "bar_pub": "bar_pub",
        "bar": "bar",
        "pub": "pub",
        "gastropub": "gastropub",
        "brew_pub": "brew_pub",
        "wine_bar": "wine_bar",

        "quick_bites": "quick_bite",
        "coffee_tea": "coffee",
        "coffee_and_tea": "coffee",
        "cafe": "cafe",

        "family_friendly": "family",
        "family-friendly": "family",

        "szechuan": "sichuan",
        "beijing_specialty": "beijing_specialties",
        "beijing_specialties": "beijing_specialties",
        "hongkong": "hong_kong",
        "hong_kong": "hong_kong",
    }
    return mapping.get(tag, tag)


def choose_primary_cuisine(cuisines: List[str]) -> Optional[str]:
    normalized = []
    for x in cuisines:
        tag = normalize_tag(slugify_tag(str(x)))
        if tag:
            normalized.append(tag)

    if not normalized:
        return None

    priority = [
        "beijing_specialties",
        "sichuan",
        "hotpot",
        "cantonese",
        "yunnan",
        "taiwanese",
        "hong_kong",
        "shanghai",
        "zhejiang",

        "japanese",
        "japanese_fusion",
        "sushi",
        "korean",
        "thai",
        "indian",
        "nepali",

        "italian",
        "french",
        "mediterranean",
        "spanish",
        "brazilian",
        "latin",
        "south_american",
        "seafood",
        "steakhouse",
        "barbecue",
        "grill",

        "brew_pub",
        "gastropub",
        "bar_pub",
        "wine_bar",
        "bar",
        "pub",

        "dessert",
        "cafe",
        "coffee",

        "international",
        "contemporary",
        "fusion",
        "healthy",
        "european",
        "chinese",
        "asian",
    ]

    for p in priority:
        if p in normalized:
            return p

    return normalized[0]


def parse_price_range_to_level(price_range: Optional[str]) -> Optional[int]:
    if not price_range:
        return None
    s = re.sub(r"\s+", "", price_range.strip())
    mapping = {
        "$": 1,
        "$$": 2,
        "$$$": 4,
        "$$$$": 5,
        "$-$$": 2,
        "$$-$$$": 3,
        "$$$-$$$$": 4,
    }
    return mapping.get(s)


def infer_avg_cost_per_person(price_range: Optional[str]) -> Optional[Decimal]:
    if not price_range:
        return None
    s = re.sub(r"\s+", "", price_range.strip())
    mapping = {
        "$": Decimal("40"),
        "$$": Decimal("90"),
        "$$$": Decimal("180"),
        "$$$$": Decimal("350"),
        "$-$$": Decimal("60"),
        "$$-$$$": Decimal("130"),
        "$$$-$$$$": Decimal("260"),
    }
    return mapping.get(s)


def seed_cities(conn: Connection, cities: List[Dict[str, str]]) -> Dict[str, int]:
    sql = """
    INSERT INTO cities (
        name_zh, name_en, country, timezone, currency_code,
        avg_budget_low, avg_budget_mid, avg_budget_high, description
    ) VALUES (%s, %s, 'China', 'Asia/Shanghai', 'CNY', %s, %s, %s, %s)
    ON DUPLICATE KEY UPDATE
        timezone = VALUES(timezone),
        currency_code = VALUES(currency_code),
        avg_budget_low = VALUES(avg_budget_low),
        avg_budget_mid = VALUES(avg_budget_mid),
        avg_budget_high = VALUES(avg_budget_high),
        description = VALUES(description)
    """

    budget_map = {
        "Beijing": (500, 1000, 1800, "Capital city of China, strong in culture, history, museums and landmarks."),
        "Shanghai": (600, 1200, 2200, "International metropolis in China, strong in shopping, skyline, food and city walks."),
        "Chengdu": (400, 900, 1600, "Major city in western China, known for food, relaxed pace, pandas and local culture."),
    }

    with conn.cursor() as cursor:
        for city in cities:
            low, mid, high, desc = budget_map.get(city["name_en"], (None, None, None, None))
            cursor.execute(sql, (city["name_zh"], city["name_en"], low, mid, high, desc))
        conn.commit()

        city_names = [c["name_en"] for c in cities]
        placeholders = ", ".join(["%s"] * len(city_names))
        select_sql = f"SELECT id, name_en FROM cities WHERE name_en IN ({placeholders})"
        cursor.execute(select_sql, city_names)
        rows = cursor.fetchall()

    city_id_map = {row["name_en"]: int(row["id"]) for row in rows}
    logging.info("Seeded/loaded cities: %s", city_id_map)
    return city_id_map


def search_city_entity_id(
    session: requests.Session,
    city_name_en: str,
    locale: str,
    timeout: int,
) -> Optional[int]:
    url = f"{API_BASE}/restaurants/search"
    payload = request_json(session, url, params={"query": city_name_en, "locale": locale}, timeout=timeout)

    results = payload.get("results") or []
    if not results:
        logging.warning("No restaurant search results for city: %s", city_name_en)
        return None

    normalized_target = city_name_en.strip().lower()
    best = None

    for item in results:
        place_type = str(item.get("place_type", "")).upper()
        name = str(item.get("name", "")).strip().lower()
        if place_type == "CITY" and name == normalized_target:
            best = item
            break

    if best is None:
        for item in results:
            if str(item.get("place_type", "")).upper() == "CITY":
                best = item
                break

    if best is None:
        best = results[0]

    entity_id = safe_int(best.get("tripadvisor_entity_id"))
    logging.info("Resolved restaurant city %s -> entity_id=%s", city_name_en, entity_id)
    return entity_id


def fetch_restaurants_for_city(
    session: requests.Session,
    city_query: Any,
    city_name_en: str,
    locale: str,
    timeout: int,
    pages: int,
    sleep_seconds: float,
    min_rating: Optional[int] = None,
    file_run_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    url = f"{API_BASE}/restaurants/list"
    results: List[Dict[str, Any]] = []
    file_run_id = file_run_id or run_id()

    for page in range(1, pages + 1):
        params = {"query": city_query, "page": page, "locale": locale}
        if min_rating:
            params["min_rating"] = min_rating

        payload = request_json(session, url, params=params, timeout=timeout)

        raw_file = RAW_CACHE_DIR / f"{city_slug(city_name_en)}_page_{page}_{file_run_id}_raw.json"
        save_json(raw_file, payload)

        latest_raw_file = RAW_CACHE_DIR / f"{city_slug(city_name_en)}_page_{page}_raw.json"
        save_json(latest_raw_file, payload)

        page_results = payload.get("results") or []
        if not page_results:
            break

        results.extend(page_results)
        logging.info("Fetched %s restaurants for query=%s page=%s", len(page_results), city_query, page)

        total_pages = safe_int(payload.get("total_pages"))
        if total_pages is not None and page >= total_pages:
            break

        if sleep_seconds > 0:
            time.sleep(sleep_seconds)

    return results


def infer_food_features(restaurant: Dict[str, Any]) -> Dict[str, Any]:
    cuisines = [str(x).strip().lower() for x in (restaurant.get("cuisines") or []) if x]
    review_texts = " ".join(
        str(x.get("snippet_text", "")).lower()
        for x in (restaurant.get("review_snippets") or [])
        if isinstance(x, dict)
    )

    cuisine_type = choose_primary_cuisine(cuisines)
    joined = " ".join(cuisines) + " " + review_texts

    is_halal: Optional[bool] = True if "halal" in joined else None
    has_vegetarian: Optional[bool] = True if ("vegetarian" in joined or "veggie" in joined) else None
    has_vegan: Optional[bool] = True if "vegan" in joined else None

    spicy_level = None
    if any(k in joined for k in ["sichuan", "szechuan", "hotpot", "spicy", "chili", "chilli"]):
        spicy_level = 4

    avg_cost_per_person = infer_avg_cost_per_person(restaurant.get("price_range"))
    reservation_needed: Optional[bool] = True if restaurant.get("has_reservation") is True else None

    return {
        "cuisine_type": cuisine_type,
        "is_halal": is_halal,
        "has_vegetarian": has_vegetarian,
        "has_vegan": has_vegan,
        "spicy_level": spicy_level,
        "avg_cost_per_person": avg_cost_per_person,
        "reservation_needed": reservation_needed,
    }


def extract_tags(restaurant: Dict[str, Any]) -> Set[str]:
    tags: Set[str] = {"food", "restaurant"}

    award = restaurant.get("award") or {}
    award_type = normalize_tag(slugify_tag(str(award.get("award_type", "")).strip().lower()))
    if award_type:
        tags.add(award_type)

    if restaurant.get("has_reservation"):
        tags.add("reservation")
    if restaurant.get("has_delivery"):
        tags.add("delivery")

    price_range = restaurant.get("price_range")
    if price_range:
        level_tag = normalize_tag(slugify_tag(price_range))
        if level_tag:
            tags.add(f"price_{level_tag}")

    for cuisine in restaurant.get("cuisines") or []:
        tag = normalize_tag(slugify_tag(str(cuisine)))
        if tag:
            tags.add(tag)

    for et in restaurant.get("establishment_types") or []:
        if isinstance(et, dict):
            tag = normalize_tag(slugify_tag(str(et.get("name", ""))))
            if tag:
                tags.add(tag)

    primary_cuisine = choose_primary_cuisine([str(x) for x in (restaurant.get("cuisines") or []) if x])
    if primary_cuisine:
        tags.add(primary_cuisine)

    if {"bar", "pub", "brew_pub", "gastropub", "wine_bar"} & tags:
        tags.add("bar_pub")

    return {t for t in tags if t}


def normalize_opening_hours(hours: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], str]:
    rows = []
    quality = "normal"

    if not hours:
        return rows, "missing"

    for day_obj in hours or []:
        day_name = str(day_obj.get("day", "")).strip().lower()
        weekday = WEEKDAY_MAP.get(day_name)
        if not weekday:
            continue

        times = day_obj.get("times") or []
        if not times:
            continue

        slot_no = 1
        for t in times:
            open_t = text_or_none(t.get("open"), 8)
            close_t = text_or_none(t.get("close"), 8)

            if open_t == "00:00":
                quality = "suspicious_midnight_open"

            if open_t and close_t and close_t < open_t:
                quality = "suspicious_cross_day"

            rows.append({
                "weekday": weekday,
                "slot_no": slot_no,
                "open_time": open_t,
                "close_time": close_t,
                "is_closed": False,
                "note": None,
            })
            slot_no += 1

    if not rows:
        quality = "missing"

    return rows, quality


def build_normalized_restaurant_record(city_id: int, restaurant: Dict[str, Any]) -> Dict[str, Any]:
    name = normalize_name(text_or_none(restaurant.get("name"), 200) or "Unknown Restaurant")

    desc_parts = []
    if restaurant.get("rating") is not None:
        desc_parts.append(f"Rating: {restaurant.get('rating')}")
    if restaurant.get("reviews") is not None:
        desc_parts.append(f"Reviews: {restaurant.get('reviews')}")
    if restaurant.get("status_text"):
        desc_parts.append(str(restaurant.get("status_text")))
    if restaurant.get("cuisines"):
        desc_parts.append("Cuisines: " + ", ".join([str(x) for x in restaurant.get("cuisines") or []]))

    review_snippets = restaurant.get("review_snippets") or []
    if review_snippets:
        first_snippet = review_snippets[0].get("snippet_text")
        if first_snippet:
            desc_parts.append("Snippet: " + str(first_snippet))

    description = text_or_none(" | ".join(desc_parts))
    address_obj = restaurant.get("address") or {}
    address = text_or_none(address_obj.get("address"), 500)

    coords = restaurant.get("coordinates") or {}
    lat = safe_decimal(coords.get("latitude"))
    lng = safe_decimal(coords.get("longitude"))

    price_level = parse_price_range_to_level(restaurant.get("price_range"))
    raw_rating = restaurant.get("rating")
    rating_avg = normalize_rating(raw_rating)
    if raw_rating is not None and rating_avg is None:
        logging.warning(
            "Invalid rating ignored for restaurant=%s raw_rating=%s",
            name,
            raw_rating
        )
    review_count = safe_int(restaurant.get("reviews")) or 0

    cuisines = [str(x).strip().lower() for x in (restaurant.get("cuisines") or []) if x]
    subcategory = choose_primary_cuisine(cuisines) or "restaurant"

    avg_visit_minutes = 90
    cuisines_text = " ".join(cuisines)
    if "coffee" in cuisines_text or "cafe" in cuisines_text:
        avg_visit_minutes = 60
    elif "dessert" in cuisines_text:
        avg_visit_minutes = 45

    opening_hours_rows, hours_quality = normalize_opening_hours(restaurant.get("hours") or [])
    food_features = infer_food_features(restaurant)

    status_text = str(restaurant.get("status_text") or "").lower().strip()
    if "open now" in status_text:
        status_bucket = "open_now"
    elif "closed now" in status_text:
        status_bucket = "closed_now"
    elif "opens in" in status_text:
        status_bucket = "opening_soon"
    elif "closes in" in status_text:
        status_bucket = "closing_soon"
    else:
        status_bucket = "unknown"

    poi_record = {
        "city_id": city_id,
        "name_zh": name,
        "name_en": name,
        "poi_type": "restaurant",
        "subcategory": subcategory,
        "description": description,
        "address": address,
        "lat": float(lat) if lat is not None else None,
        "lng": float(lng) if lng is not None else None,
        "avg_visit_minutes": avg_visit_minutes,
        "recommended_stay_nights": None,
        "ticket_price_min": None,
        "ticket_price_max": None,
        "nightly_price_min": None,
        "nightly_price_max": None,
        "price_level": price_level,
        "best_visit_time": "all_day",
        "indoor_outdoor": "mixed",
        "family_friendly": None,
        "elderly_friendly": None,
        "child_friendly": None,
        "wheelchair_accessible": None,
        "crowd_level": None,
        "walking_intensity": None,
        "public_transport_score": None,
        "rating_avg": float(rating_avg) if rating_avg is not None else None,
        "review_count": review_count,
        "source": "tripadvisor_api",
        "source_ref": text_or_none(restaurant.get("tripadvisor_entity_id"), 100),
        "last_verified_at": None,
        "is_active": True,
    }

    return {
        "tripadvisor_entity_id": restaurant.get("tripadvisor_entity_id"),
        "name": name,
        "poi": poi_record,
        "tags": sorted(list(extract_tags(restaurant))),
        "opening_hours": opening_hours_rows,
        "food_features": {
            "cuisine_type": food_features["cuisine_type"],
            "is_halal": food_features["is_halal"],
            "has_vegetarian": food_features["has_vegetarian"],
            "has_vegan": food_features["has_vegan"],
            "spicy_level": food_features["spicy_level"],
            "avg_cost_per_person": float(food_features["avg_cost_per_person"]) if food_features["avg_cost_per_person"] is not None else None,
            "reservation_needed": food_features["reservation_needed"],
        },
        "raw_meta": {
            "price_range": restaurant.get("price_range"),
            "is_open_now": restaurant.get("is_open_now"),
            "status_text": restaurant.get("status_text"),
            "status_bucket": status_bucket,
            "cuisines": restaurant.get("cuisines") or [],
            "establishment_types": restaurant.get("establishment_types") or [],
            "hours_present": bool(restaurant.get("hours")),
            "hours_quality": hours_quality,
        }
    }


def upsert_poi_from_normalized(conn: Connection, normalized_record: Dict[str, Any]) -> int:
    poi = normalized_record["poi"]

    sql = """
    INSERT INTO pois (
        city_id, name_zh, name_en, poi_type, subcategory,
        description, address, lat, lng,
        avg_visit_minutes, recommended_stay_nights,
        ticket_price_min, ticket_price_max,
        nightly_price_min, nightly_price_max,
        price_level, best_visit_time, indoor_outdoor,
        family_friendly, elderly_friendly, child_friendly, wheelchair_accessible,
        crowd_level, walking_intensity, public_transport_score,
        rating_avg, review_count,
        source, source_ref, last_verified_at, is_active
    ) VALUES (
        %s, %s, %s, 'restaurant', %s,
        %s, %s, %s, %s,
        %s, %s,
        %s, %s,
        %s, %s,
        %s, %s, %s,
        %s, %s, %s, %s,
        %s, %s, %s,
        %s, %s,
        %s, %s, %s, %s
    )
    ON DUPLICATE KEY UPDATE
        subcategory = VALUES(subcategory),
        description = VALUES(description),
        address = VALUES(address),
        lat = VALUES(lat),
        lng = VALUES(lng),
        avg_visit_minutes = VALUES(avg_visit_minutes),
        price_level = VALUES(price_level),
        best_visit_time = VALUES(best_visit_time),
        indoor_outdoor = VALUES(indoor_outdoor),
        family_friendly = VALUES(family_friendly),
        elderly_friendly = VALUES(elderly_friendly),
        child_friendly = VALUES(child_friendly),
        wheelchair_accessible = VALUES(wheelchair_accessible),
        crowd_level = VALUES(crowd_level),
        walking_intensity = VALUES(walking_intensity),
        public_transport_score = VALUES(public_transport_score),
        rating_avg = VALUES(rating_avg),
        review_count = VALUES(review_count),
        source = VALUES(source),
        source_ref = VALUES(source_ref),
        last_verified_at = VALUES(last_verified_at),
        is_active = VALUES(is_active),
        updated_at = CURRENT_TIMESTAMP
    """

    select_sql = """
    SELECT id FROM pois
    WHERE city_id = %s AND name_zh = %s AND poi_type = 'restaurant'
    LIMIT 1
    """

    with conn.cursor() as cursor:
        cursor.execute(sql, (
            poi["city_id"], poi["name_zh"], poi["name_en"], poi["subcategory"],
            poi["description"], poi["address"], poi["lat"], poi["lng"],
            poi["avg_visit_minutes"], poi["recommended_stay_nights"],
            poi["ticket_price_min"], poi["ticket_price_max"],
            poi["nightly_price_min"], poi["nightly_price_max"],
            poi["price_level"], poi["best_visit_time"], poi["indoor_outdoor"],
            poi["family_friendly"], poi["elderly_friendly"], poi["child_friendly"], poi["wheelchair_accessible"],
            poi["crowd_level"], poi["walking_intensity"], poi["public_transport_score"],
            poi["rating_avg"], poi["review_count"],
            poi["source"], poi["source_ref"], poi["last_verified_at"], poi["is_active"],
        ))
        cursor.execute(select_sql, (poi["city_id"], poi["name_zh"]))
        row = cursor.fetchone()
        if not row:
            raise RuntimeError(f"Failed to fetch poi id after upsert: city_id={poi['city_id']}, name={poi['name_zh']}")
        return int(row["id"])


def upsert_poi_tags(conn: Connection, poi_id: int, tags: Iterable[str]) -> int:
    clean_tags: List[Tuple[int, str, Decimal]] = []
    for tag in tags:
        t = text_or_none(tag, 50)
        if not t:
            continue
        clean_tags.append((poi_id, t, Decimal("1.00")))

    if not clean_tags:
        return 0

    sql = """
    INSERT INTO poi_tags (poi_id, tag, tag_weight)
    VALUES (%s, %s, %s)
    ON DUPLICATE KEY UPDATE
        tag_weight = VALUES(tag_weight)
    """
    with conn.cursor() as cursor:
        cursor.executemany(sql, clean_tags)
    return len(clean_tags)


def clear_opening_hours(conn: Connection, poi_id: int) -> None:
    with conn.cursor() as cursor:
        cursor.execute("DELETE FROM poi_opening_hours WHERE poi_id = %s", (poi_id,))


def upsert_opening_hours_from_normalized(conn: Connection, poi_id: int, opening_hours: List[Dict[str, Any]]) -> int:
    clear_opening_hours(conn, poi_id)

    if not opening_hours:
        return 0

    rows = [
        (
            poi_id,
            item["weekday"],
            item["slot_no"],
            item["open_time"],
            item["close_time"],
            item["is_closed"],
            item["note"],
        )
        for item in opening_hours
    ]

    sql = """
    INSERT INTO poi_opening_hours (
        poi_id, weekday, slot_no, open_time, close_time, is_closed, note
    ) VALUES (%s, %s, %s, %s, %s, %s, %s)
    ON DUPLICATE KEY UPDATE
        open_time = VALUES(open_time),
        close_time = VALUES(close_time),
        is_closed = VALUES(is_closed),
        note = VALUES(note),
        updated_at = CURRENT_TIMESTAMP
    """
    with conn.cursor() as cursor:
        cursor.executemany(sql, rows)
    return len(rows)


def upsert_food_features_from_normalized(conn: Connection, poi_id: int, food_features: Dict[str, Any]) -> None:
    sql = """
    INSERT INTO poi_food_features (
        poi_id, cuisine_type, is_halal, has_vegetarian, has_vegan,
        spicy_level, avg_cost_per_person, reservation_needed
    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
    ON DUPLICATE KEY UPDATE
        cuisine_type = VALUES(cuisine_type),
        is_halal = VALUES(is_halal),
        has_vegetarian = VALUES(has_vegetarian),
        has_vegan = VALUES(has_vegan),
        spicy_level = VALUES(spicy_level),
        avg_cost_per_person = VALUES(avg_cost_per_person),
        reservation_needed = VALUES(reservation_needed),
        updated_at = CURRENT_TIMESTAMP
    """
    with conn.cursor() as cursor:
        cursor.execute(sql, (
            poi_id,
            food_features["cuisine_type"],
            food_features["is_halal"],
            food_features["has_vegetarian"],
            food_features["has_vegan"],
            food_features["spicy_level"],
            food_features["avg_cost_per_person"],
            food_features["reservation_needed"],
        ))


def process_city(
    conn: Connection,
    session: requests.Session,
    city_id: int,
    city_name_en: str,
    locale: str,
    timeout: int,
    pages_per_city: int,
    sleep_seconds: float,
    min_rating: Optional[int],
    file_run_id: str,
) -> Tuple[int, int, int, int]:
    entity_id = None
    try:
        entity_id = search_city_entity_id(session=session, city_name_en=city_name_en, locale=locale, timeout=timeout)
    except Exception as exc:
        logging.warning("City search failed for %s: %s", city_name_en, exc)

    if entity_id is None:
        entity_id = CITY_ENTITY_ID_FALLBACK.get(city_name_en)
        logging.warning("Using fallback entity_id for %s -> %s", city_name_en, entity_id)

    if entity_id is None:
        logging.warning("Skipping city due to unresolved entity_id: %s", city_name_en)
        return 0, 0, 0, 0

    restaurants = fetch_restaurants_for_city(
        session=session,
        city_query=entity_id,
        city_name_en=city_name_en,
        locale=locale,
        timeout=timeout,
        pages=pages_per_city,
        sleep_seconds=sleep_seconds,
        min_rating=min_rating,
        file_run_id=file_run_id,
    )

    poi_count = 0
    tag_count = 0
    hour_count = 0
    food_count = 0
    normalized_records = []

    for idx, restaurant in enumerate(restaurants, start=1):
        try:
            normalized_record = build_normalized_restaurant_record(city_id=city_id, restaurant=restaurant)
            normalized_records.append(normalized_record)

            poi_id = upsert_poi_from_normalized(conn, normalized_record)
            poi_count += 1

            tag_count += upsert_poi_tags(conn, poi_id, normalized_record["tags"])
            hour_count += upsert_opening_hours_from_normalized(conn, poi_id, normalized_record["opening_hours"])
            upsert_food_features_from_normalized(conn, poi_id, normalized_record["food_features"])
            food_count += 1

            if idx % 20 == 0:
                conn.commit()
                logging.info("Committed partial batch for city=%s at restaurant #%s", city_name_en, idx)

        except Exception as exc:
            conn.rollback()
            restaurant_name = restaurant.get("name")
            logging.exception("Failed importing restaurant for city=%s restaurant=%s: %s", city_name_en, restaurant_name, exc)

    conn.commit()

    normalized_payload = {
        "city_name_en": city_name_en,
        "city_id": city_id,
        "generated_at": datetime.now().isoformat(),
        "count": len(normalized_records),
        "records": normalized_records,
    }

    normalized_file = NORMALIZED_CACHE_DIR / f"{city_slug(city_name_en)}_{file_run_id}_normalized.json"
    save_json(normalized_file, normalized_payload)

    latest_normalized_file = NORMALIZED_CACHE_DIR / f"{city_slug(city_name_en)}_normalized.json"
    save_json(latest_normalized_file, normalized_payload)

    logging.info(
        "Imported city=%s pois=%s tags=%s opening_hours=%s food_features=%s",
        city_name_en, poi_count, tag_count, hour_count, food_count
    )
    return poi_count, tag_count, hour_count, food_count


def main() -> None:
    args = parse_args()
    setup_logging(args.verbose)
    require_args(args)
    ensure_cache_dirs()

    session = make_session(args.api_key)
    conn = get_db_connection(args)
    file_run_id = run_id()

    try:
        city_id_map = seed_cities(conn, DEFAULT_CITIES)

        total_pois = 0
        total_tags = 0
        total_hours = 0
        total_food = 0

        for city in DEFAULT_CITIES:
            city_en = city["name_en"]
            city_id = city_id_map.get(city_en)
            if not city_id:
                logging.warning("City id not found for %s, skip", city_en)
                continue

            try:
                poi_count, tag_count, hour_count, food_count = process_city(
                    conn=conn,
                    session=session,
                    city_id=city_id,
                    city_name_en=city_en,
                    locale=args.locale,
                    timeout=args.request_timeout,
                    pages_per_city=args.pages_per_city,
                    sleep_seconds=args.sleep_seconds,
                    min_rating=args.min_rating,
                    file_run_id=file_run_id,
                )
                total_pois += poi_count
                total_tags += tag_count
                total_hours += hour_count
                total_food += food_count
            except Exception as exc:
                conn.rollback()
                logging.exception("Failed processing city=%s: %s", city_en, exc)

        logging.info(
            "Done. Total imported restaurant pois=%s, tags=%s, opening_hours=%s, food_features=%s",
            total_pois, total_tags, total_hours, total_food
        )

    finally:
        try:
            conn.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()