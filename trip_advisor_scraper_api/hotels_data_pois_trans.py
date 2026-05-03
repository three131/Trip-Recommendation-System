import os
import re
import time
import json
import random
import argparse
import logging
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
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
CACHE_DIR = BASE_DIR / "data_cache" / "hotels"
RAW_CACHE_DIR = CACHE_DIR / "raw"
NORMALIZED_CACHE_DIR = CACHE_DIR / "normalized"

DEFAULT_CITIES = [
    {"name_zh": "北京", "name_en": "Beijing"},
    {"name_zh": "上海", "name_en": "Shanghai"},
    {"name_zh": "成都", "name_en": "Chengdu"},
]


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Import TripAdvisor hotel data into MySQL pois table, with raw/normalized JSON cache."
    )
    parser.add_argument("--api-key", default=os.getenv("TRIPADVISOR_API_KEY"), help="TripAdvisor scraper API key")
    parser.add_argument("--db-host", default=os.getenv("DB_HOST", "127.0.0.1"))
    parser.add_argument("--db-port", type=int, default=int(os.getenv("DB_PORT", "3306")))
    parser.add_argument("--db-user", default=os.getenv("DB_USER", "root"))
    parser.add_argument("--db-password", default=os.getenv("DB_PASSWORD", "root"))
    parser.add_argument("--db-name", default=os.getenv("DB_NAME", "travel-agent"))

    parser.add_argument("--locale", default=os.getenv("TRIPADVISOR_LOCALE", "en-US"))
    parser.add_argument("--currency", default=os.getenv("TRIPADVISOR_CURRENCY", "CNY"))
    parser.add_argument("--pages-per-city", type=int, default=3)
    parser.add_argument("--sleep-seconds", type=float, default=0.8)
    parser.add_argument("--request-timeout", type=int, default=30)

    parser.add_argument("--min-rating", type=int, default=None, help="Optional hotel min rating: 2/3/4/5")
    parser.add_argument("--is-5-star", choices=["true", "false"], default=None)
    parser.add_argument(
        "--awards",
        default=None,
        help="Optional: travelers_choice or travelers_choice_best_of_the_best"
    )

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


def safe_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def safe_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def normalize_money(value: Any) -> Optional[Decimal]:
    amount = safe_decimal(value)
    if amount is None:
        return None
    if amount < Decimal("0"):
        return None
    return amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def normalize_rating(value: Any) -> Optional[Decimal]:
    rating = safe_decimal(value)
    if rating is None:
        return None
    if rating < Decimal("0") or rating > Decimal("5"):
        return None
    return rating.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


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
        "family_friendly": "family",
        "family-friendly": "family",
        "city_view": "city_view",
        "great_view": "great_view",
        "best_seller": "best_seller",
        "breakfast_included": "breakfast_included",
        "travelers_choice": "travelers_choice",
        "travelers_choice_best_of_the_best": "travelers_choice_best_of_the_best",
        "mid_range": "mid_range",
        "art_deco_style": "art_deco",
        "boutique_style": "boutique",
        "quaint": "quaint",
        "quiet": "quiet",
        "value": "value",
        "luxury": "luxury",
        "business": "business",
        "modern": "modern",
        "romantic": "romantic",
        "trendy": "trendy",
        "classic": "classic",
        "residential_neighborhood": "residential_neighborhood",
        "centrally_located": "centrally_located",
    }
    return mapping.get(tag, tag)


def map_hotel_class_to_price_level(
    hotel_class: Any,
    nightly_min: Optional[Decimal],
    nightly_max: Optional[Decimal]
) -> Optional[int]:
    cls = safe_float(hotel_class)
    if cls is not None:
        if cls >= 5:
            return 5
        if cls >= 4:
            return 4
        if cls >= 3:
            return 3
        if cls >= 2:
            return 2
        return 1

    ref_price = nightly_min or nightly_max
    if ref_price is None:
        return None

    try:
        p = float(ref_price)
    except Exception:
        return None

    if p >= 2000:
        return 5
    if p >= 1200:
        return 4
    if p >= 600:
        return 3
    if p >= 250:
        return 2
    return 1


def infer_subcategory(hotel: Dict[str, Any]) -> str:
    style_names = {
        normalize_tag(slugify_tag(str(x.get("name", ""))))
        for x in (hotel.get("hotel_styles") or [])
        if x.get("name")
    }
    style_names = {x for x in style_names if x}

    award_type = normalize_tag(slugify_tag(str((hotel.get("award") or {}).get("award_type", ""))))
    hotel_class = safe_float(hotel.get("hotel_class"))

    if "luxury" in style_names:
        return "luxury_hotel"
    if "business" in style_names:
        return "business_hotel"
    if "boutique" in style_names:
        return "boutique_hotel"
    if "family" in style_names:
        return "family_hotel"
    if "budget" in style_names or "value" in style_names:
        return "budget_hotel"
    if "romantic" in style_names:
        return "romantic_hotel"
    if award_type == "travelers_choice_best_of_the_best":
        return "award_hotel"

    if hotel_class is not None and hotel_class >= 4.5:
        return "luxury_hotel"
    if hotel_class is not None and hotel_class <= 2.5:
        return "budget_hotel"

    return "hotel"


def infer_constraint_flags(hotel: Dict[str, Any]) -> Dict[str, Optional[bool]]:
    style_names = {
        normalize_tag(slugify_tag(str(x.get("name", ""))))
        for x in (hotel.get("hotel_styles") or [])
        if x.get("name")
    }
    style_names = {x for x in style_names if x}

    label_ids = {
        normalize_tag(slugify_tag(str(x.get("id", ""))))
        for x in (hotel.get("labels") or [])
        if x.get("id")
    }
    label_ids = {x for x in label_ids if x}

    family_friendly = True if "family" in style_names else None
    child_friendly = True if "family" in style_names else None

    # 酒店侧不要强行脑补 elderly / wheelchair
    elderly_friendly = None
    wheelchair_accessible = None

    # breakfast included 可以保留为 tag，不直接映射成其他约束
    _ = label_ids
    return {
        "family_friendly": family_friendly,
        "child_friendly": child_friendly,
        "elderly_friendly": elderly_friendly,
        "wheelchair_accessible": wheelchair_accessible,
    }


def build_hotel_description(hotel: Dict[str, Any]) -> Optional[str]:
    parts: List[str] = []

    if hotel.get("description"):
        parts.append(str(hotel.get("description")).strip())

    rating = hotel.get("rating")
    if rating is not None:
        parts.append(f"Rating: {rating}")

    reviews = hotel.get("reviews")
    if reviews is not None:
        parts.append(f"Reviews: {reviews}")

    ranking = hotel.get("ranking") or {}
    if ranking.get("text"):
        parts.append(f"Ranking: {ranking.get('text')}")

    hotel_class = hotel.get("hotel_class")
    if hotel_class is not None:
        parts.append(f"Hotel class: {hotel_class}")

    award = hotel.get("award") or {}
    if award.get("award_name"):
        year = award.get("year")
        if year:
            parts.append(f"Award: {award.get('award_name')} ({year})")
        else:
            parts.append(f"Award: {award.get('award_name')}")

    styles = [str(x.get("name")).strip() for x in (hotel.get("hotel_styles") or []) if x.get("name")]
    if styles:
        parts.append("Styles: " + ", ".join(styles))

    neighborhoods = [str(x.get("name")).strip() for x in (hotel.get("containing_neighborhoods") or []) if x.get("name")]
    if neighborhoods:
        parts.append("Neighborhoods: " + ", ".join(neighborhoods))

    snippet = (hotel.get("review_snippet") or {}).get("snippet_text")
    if snippet:
        parts.append("Snippet: " + str(snippet).strip())

    if not parts:
        return None

    return text_or_none(" | ".join(parts))


def extract_tags(hotel: Dict[str, Any]) -> Set[str]:
    tags: Set[str] = {"hotel"}

    award = hotel.get("award") or {}
    award_type = normalize_tag(slugify_tag(str(award.get("award_type", ""))))
    if award_type:
        tags.add(award_type)

    for style in hotel.get("hotel_styles") or []:
        tag = normalize_tag(slugify_tag(str(style.get("name", ""))))
        if tag:
            tags.add(tag)

    for label in hotel.get("labels") or []:
        for raw in (label.get("id"), label.get("text")):
            tag = normalize_tag(slugify_tag(str(raw or "")))
            if tag:
                tags.add(tag)

    hotel_class = safe_float(hotel.get("hotel_class"))
    if hotel_class is not None:
        if hotel_class >= 4.5:
            tags.add("luxury")
        elif hotel_class >= 4:
            tags.add("upscale")
        elif hotel_class >= 3:
            tags.add("mid_range")
        else:
            tags.add("budget")

    for n in hotel.get("containing_neighborhoods") or []:
        tag = normalize_tag(slugify_tag(str(n.get("name", ""))))
        if tag:
            tags.add(tag)

    return {t for t in tags if t}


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
        "Beijing": (
            500, 1000, 1800,
            "Capital city of China, strong in culture, history, museums and landmarks."
        ),
        "Shanghai": (
            600, 1200, 2200,
            "International metropolis in China, strong in shopping, skyline, food and city walks."
        ),
        "Chengdu": (
            400, 900, 1600,
            "Major city in western China, known for food, relaxed pace, pandas and local culture."
        ),
    }

    with conn.cursor() as cursor:
        for city in cities:
            low, mid, high, desc = budget_map.get(city["name_en"], (None, None, None, None))
            cursor.execute(sql, (
                city["name_zh"],
                city["name_en"],
                low,
                mid,
                high,
                desc,
            ))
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
    url = f"{API_BASE}/hotels/search"
    payload = request_json(
        session,
        url,
        params={"query": city_name_en, "locale": locale},
        timeout=timeout,
    )

    results = payload.get("results") or []
    if not results:
        logging.warning("No hotel search results for city: %s", city_name_en)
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
    logging.info("Resolved hotel city %s -> entity_id=%s", city_name_en, entity_id)
    return entity_id


def fetch_hotels_for_city(
    session: requests.Session,
    city_query: Any,
    city_name_en: str,
    locale: str,
    currency: str,
    timeout: int,
    pages: int,
    sleep_seconds: float,
    min_rating: Optional[int] = None,
    is_5_star: Optional[str] = None,
    awards: Optional[str] = None,
    file_run_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    url = f"{API_BASE}/hotels/list"
    results: List[Dict[str, Any]] = []
    file_run_id = file_run_id or run_id()

    for page in range(1, pages + 1):
        params: Dict[str, Any] = {
            "query": city_query,
            "page": page,
            # "currency": currency,
            # "locale": locale,
        }

        if min_rating:
            params["min_rating"] = min_rating
        if is_5_star:
            params["is_5_star"] = is_5_star
        if awards:
            params["awards"] = awards

        payload = request_json(session, url, params=params, timeout=timeout)

        raw_file = RAW_CACHE_DIR / f"{city_slug(city_name_en)}_page_{page}_{file_run_id}_raw.json"
        save_json(raw_file, payload)

        latest_raw_file = RAW_CACHE_DIR / f"{city_slug(city_name_en)}_page_{page}_raw.json"
        save_json(latest_raw_file, payload)

        page_results = payload.get("results") or []
        if not page_results:
            logging.info("No more hotel results for query=%s at page=%s", city_query, page)
            break

        results.extend(page_results)
        logging.info("Fetched %s hotels for query=%s page=%s", len(page_results), city_query, page)

        total_pages = safe_int(payload.get("total_pages"))
        if total_pages is not None and page >= total_pages:
            break

        if sleep_seconds > 0:
            time.sleep(sleep_seconds)

    return results


def build_normalized_hotel_record(city_id: int, hotel: Dict[str, Any]) -> Dict[str, Any]:
    name = normalize_name(text_or_none(hotel.get("name"), 200) or "Unknown Hotel")
    description = build_hotel_description(hotel)

    address = text_or_none(hotel.get("address"), 500)
    if not address:
        detailed_address = (hotel.get("detailed_address") or {}).get("address")
        address = text_or_none(detailed_address, 500)

    coords = hotel.get("coordinates") or {}
    lat = safe_decimal(coords.get("latitude"))
    lng = safe_decimal(coords.get("longitude"))

    price_range = hotel.get("price_range") or {}
    nightly_min = normalize_money(price_range.get("min"))
    nightly_max = normalize_money(price_range.get("max"))

    if nightly_min is None:
        nightly_min = normalize_money(hotel.get("price"))
    if nightly_max is None:
        nightly_max = normalize_money(hotel.get("price"))

    raw_rating = hotel.get("rating")
    rating_avg = normalize_rating(raw_rating)
    if raw_rating is not None and rating_avg is None:
        logging.warning(
            "Invalid hotel rating ignored for hotel=%s raw_rating=%s",
            name,
            raw_rating
        )

    review_count = safe_int(hotel.get("reviews")) or 0
    hotel_class = hotel.get("hotel_class")

    price_level = map_hotel_class_to_price_level(
        hotel_class=hotel_class,
        nightly_min=nightly_min,
        nightly_max=nightly_max,
    )
    subcategory = infer_subcategory(hotel)
    flags = infer_constraint_flags(hotel)

    poi_record = {
        "city_id": city_id,
        "name_zh": name,
        "name_en": name,
        "poi_type": "hotel",
        "subcategory": subcategory,
        "description": description,
        "address": address,
        "lat": float(lat) if lat is not None else None,
        "lng": float(lng) if lng is not None else None,
        "avg_visit_minutes": None,
        "recommended_stay_nights": 1.0,
        "ticket_price_min": None,
        "ticket_price_max": None,
        "nightly_price_min": float(nightly_min) if nightly_min is not None else None,
        "nightly_price_max": float(nightly_max) if nightly_max is not None else None,
        "price_level": price_level,
        "best_visit_time": "all_day",
        "indoor_outdoor": "indoor",
        "family_friendly": flags["family_friendly"],
        "elderly_friendly": flags["elderly_friendly"],
        "child_friendly": flags["child_friendly"],
        "wheelchair_accessible": flags["wheelchair_accessible"],
        "crowd_level": None,
        "walking_intensity": None,
        "public_transport_score": None,
        "rating_avg": float(rating_avg) if rating_avg is not None else None,
        "review_count": review_count,
        "source": "tripadvisor_api",
        "source_ref": text_or_none(hotel.get("tripadvisor_entity_id"), 100),
        "last_verified_at": None,
        "is_active": True,
    }

    raw_meta = {
        "price": hotel.get("price"),
        "price_range": hotel.get("price_range"),
        "hotel_class": hotel.get("hotel_class"),
        "award": hotel.get("award"),
        "ranking": hotel.get("ranking"),
        "labels": hotel.get("labels") or [],
        "hotel_styles": hotel.get("hotel_styles") or [],
        "neighborhoods": hotel.get("containing_neighborhoods") or [],
        "website": hotel.get("website"),
        "phone": hotel.get("phone"),
        "email": hotel.get("email"),
        "is_ad": hotel.get("is_ad"),
        "on_tripadvisor_business_advantage_plan": hotel.get("on_tripadvisor_business_advantage_plan"),
    }

    return {
        "tripadvisor_entity_id": hotel.get("tripadvisor_entity_id"),
        "name": name,
        "poi": poi_record,
        "tags": sorted(list(extract_tags(hotel))),
        "raw_meta": raw_meta,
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
        %s, %s, %s, 'hotel', %s,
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
        recommended_stay_nights = VALUES(recommended_stay_nights),
        nightly_price_min = VALUES(nightly_price_min),
        nightly_price_max = VALUES(nightly_price_max),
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
    WHERE city_id = %s AND name_zh = %s AND poi_type = 'hotel'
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
            raise RuntimeError(
                f"Failed to fetch poi id after upsert: city_id={poi['city_id']}, name={poi['name_zh']}"
            )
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


def process_city(
    conn: Connection,
    session: requests.Session,
    city_id: int,
    city_name_en: str,
    locale: str,
    currency: str,
    timeout: int,
    pages_per_city: int,
    sleep_seconds: float,
    min_rating: Optional[int],
    is_5_star: Optional[str],
    awards: Optional[str],
    file_run_id: str,
) -> Tuple[int, int]:
    city_query: Any = None
    try:
        city_query = search_city_entity_id(
            session=session,
            city_name_en=city_name_en,
            locale=locale,
            timeout=timeout,
        )
    except Exception as exc:
        logging.warning("Hotel city search failed for %s: %s", city_name_en, exc)

    # hotels/list 支持 city name，所以 search 失败时直接用城市名兜底
    if city_query is None:
        city_query = city_name_en
        logging.warning("Using city name fallback for hotel query: %s", city_name_en)

    hotels = fetch_hotels_for_city(
        session=session,
        city_query=city_query,
        city_name_en=city_name_en,
        locale=locale,
        currency=currency,
        timeout=timeout,
        pages=pages_per_city,
        sleep_seconds=sleep_seconds,
        min_rating=min_rating,
        is_5_star=is_5_star,
        awards=awards,
        file_run_id=file_run_id,
    )

    poi_count = 0
    tag_count = 0
    normalized_records: List[Dict[str, Any]] = []

    for idx, hotel in enumerate(hotels, start=1):
        try:
            normalized_record = build_normalized_hotel_record(city_id=city_id, hotel=hotel)
            normalized_records.append(normalized_record)

            poi_id = upsert_poi_from_normalized(conn, normalized_record)
            poi_count += 1

            tag_count += upsert_poi_tags(conn, poi_id, normalized_record["tags"])

            if idx % 20 == 0:
                conn.commit()
                logging.info("Committed partial batch for city=%s at hotel #%s", city_name_en, idx)

        except Exception as exc:
            conn.rollback()
            hotel_name = hotel.get("name")
            logging.exception(
                "Failed importing hotel for city=%s hotel=%s: %s",
                city_name_en, hotel_name, exc
            )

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
        "Imported city=%s hotel_pois=%s tags=%s",
        city_name_en, poi_count, tag_count
    )
    return poi_count, tag_count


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

        for city in DEFAULT_CITIES:
            city_en = city["name_en"]
            city_id = city_id_map.get(city_en)
            if not city_id:
                logging.warning("City id not found for %s, skip", city_en)
                continue

            try:
                poi_count, tag_count = process_city(
                    conn=conn,
                    session=session,
                    city_id=city_id,
                    city_name_en=city_en,
                    locale=args.locale,
                    currency=args.currency,
                    timeout=args.request_timeout,
                    pages_per_city=args.pages_per_city,
                    sleep_seconds=args.sleep_seconds,
                    min_rating=args.min_rating,
                    is_5_star=args.is_5_star,
                    awards=args.awards,
                    file_run_id=file_run_id,
                )
                total_pois += poi_count
                total_tags += tag_count
            except Exception as exc:
                conn.rollback()
                logging.exception("Failed processing city=%s: %s", city_en, exc)

        logging.info("Done. Total imported hotel pois=%s, tags=%s", total_pois, total_tags)

    finally:
        try:
            conn.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()