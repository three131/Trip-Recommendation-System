import os
import re
import time
import json
import argparse
import logging
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from datetime import datetime, timedelta
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import requests
import pymysql
from pymysql.connections import Connection
from pymysql.cursors import DictCursor
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

SERPAPI_ENDPOINT = "https://serpapi.com/search.json"

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "data_cache" / "hotels_serpapi"
RAW_CACHE_DIR = CACHE_DIR / "raw"
NORMALIZED_CACHE_DIR = CACHE_DIR / "normalized"

DEFAULT_CITIES = [
    {"name_zh": "北京", "name_en": "Beijing"},
    {"name_zh": "上海", "name_en": "Shanghai"},
    {"name_zh": "成都", "name_en": "Chengdu"},
]

DEFAULT_API_KEY_PLACEHOLDER = ""

# -----------------------------
# logging / config
# -----------------------------
def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )


def default_check_in() -> str:
    return (datetime.utcnow().date() + timedelta(days=14)).isoformat()


def default_check_out() -> str:
    return (datetime.utcnow().date() + timedelta(days=15)).isoformat()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Import SerpApi Google Hotels data into MySQL pois table"
    )

    # 🔥 直接写死（你只需要改这里）
    parser.add_argument("--api-key", default="ea173ba7f6cb56e8472d0dba0ad95763866fae43c5a7f6856ce5235471d9e99f")
    parser.add_argument("--db-host", default="127.0.0.1")
    parser.add_argument("--db-port", type=int, default=3306)
    parser.add_argument("--db-user", default="root")
    parser.add_argument("--db-password", default="root")
    parser.add_argument("--db-name", default="travel-agent")

    # SerpApi 参数
    parser.add_argument("--hl", default="en")
    parser.add_argument("--gl", default="us")
    parser.add_argument("--currency", default="CNY")
    parser.add_argument("--check-in-date", default=default_check_in())
    parser.add_argument("--check-out-date", default=default_check_out())
    parser.add_argument("--adults", type=int, default=2)
    parser.add_argument("--children", type=int, default=0)

    # 控制参数

    parser.add_argument("--pages-per-query", type=int, default=5)
    parser.add_argument("--sleep-seconds", type=float, default=0.8)
    parser.add_argument("--request-timeout", type=int, default=40)
    parser.add_argument("--min-rating", type=float, default=None)
    parser.add_argument("--max-properties-per-city", type=int, default=250)
    parser.add_argument("--max-detail-calls-per-city", type=int, default=120)
    parser.add_argument("--max-queries-per-city", type=int, default=4)
    parser.add_argument("--verbose", action="store_true")

    return parser.parse_args()


def require_args(args: argparse.Namespace) -> None:
    if not args.api_key:
        raise ValueError("Missing required configuration: api-key")
    if not args.db_name:
        raise ValueError("Missing required configuration: db-name")
    if args.check_in_date >= args.check_out_date:
        raise ValueError("check-in-date must be earlier than check-out-date")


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


def make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({
        "Accept": "application/json",
        "User-Agent": "travel-agent-serpapi-importer/2.0",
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


# -----------------------------
# helpers
# -----------------------------
def request_json(
    session: requests.Session,
    params: Dict[str, Any],
    timeout: int,
    max_attempts: int = 5,
) -> Any:
    last_error: Optional[Exception] = None

    for attempt in range(1, max_attempts + 1):
        try:
            logging.debug("GET %s params=%s attempt=%s", SERPAPI_ENDPOINT, params, attempt)
            response = session.get(SERPAPI_ENDPOINT, params=params, timeout=timeout)
            if 400 <= response.status_code < 500:
                raise RuntimeError(
                    f"Client error {response.status_code} params={params} body={response.text}"
                )
            response.raise_for_status()
            payload = response.json()
            if payload.get("error"):
                raise RuntimeError(f"SerpApi error: {payload.get('error')}")
            return payload
        except requests.exceptions.RequestException as exc:
            last_error = exc
            sleep_s = min(2 ** attempt, 10)
            logging.warning(
                "Request error attempt %s/%s: %s; retrying in %.2fs",
                attempt, max_attempts, exc, sleep_s
            )
            time.sleep(sleep_s)
        except (json.JSONDecodeError, RuntimeError) as exc:
            last_error = exc
            if attempt >= max_attempts:
                break
            sleep_s = min(2 ** attempt, 10)
            logging.warning(
                "Response error attempt %s/%s: %s; retrying in %.2fs",
                attempt, max_attempts, exc, sleep_s
            )
            time.sleep(sleep_s)

    raise RuntimeError(f"Failed to fetch JSON from SerpApi after {max_attempts} attempts: {last_error}")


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


def canonical_hotel_name(name: str) -> str:
    s = normalize_name(name).lower()
    s = re.sub(r"[()\-_,./]", " ", s)
    s = re.sub(r"\b(the|hotel|hotels|inn|resort|spa|suites|suite|by|at)\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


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
        "free_wifi": "free_wifi",
        "wi_fi": "wifi",
        "wifi": "wifi",
        "internet": "wifi",
        "parking": "parking",
        "free_parking": "free_parking",
        "airport_shuttle": "airport_shuttle",
        "child_friendly": "child_friendly",
        "accessible": "accessible",
        "wheelchair_accessible": "accessible",
        "smoke_free_property": "smoke_free",
        "fitness_centre": "fitness_center",
        "fitness_center": "fitness_center",
        "pet_friendly": "pet_friendly",
        "restaurant": "restaurant",
        "bar": "bar",
        "pools": "pool",
        "pool": "pool",
        "indoor_pool": "pool",
        "outdoor_pool": "pool",
        "spa": "spa",
        "room_service": "room_service",
        "breakfast": "breakfast",
        "breakfast_free": "free_breakfast",
        "business_centre": "business_center",
        "business_center": "business_center",
        "luxury": "luxury",
        "five_star": "five_star",
        "four_star": "four_star",
        "three_star": "three_star",
        "budget": "budget",
        "mid_range": "mid_range",
        "upscale": "upscale",
    }
    return mapping.get(tag, tag)


def estimate_price_range_from_hotel_class_and_rating(
    hotel_class: Any,
    rating: Any,
) -> Tuple[Decimal, Decimal]:
    cls = safe_float(hotel_class)
    rt = safe_float(rating)

    if cls is not None:
        if cls >= 5:
            return Decimal("1200.00"), Decimal("2200.00")
        if cls >= 4:
            return Decimal("700.00"), Decimal("1200.00")
        if cls >= 3:
            return Decimal("350.00"), Decimal("700.00")
        return Decimal("180.00"), Decimal("350.00")

    if rt is not None:
        if rt >= 4.5:
            return Decimal("900.00"), Decimal("1600.00")
        if rt >= 4.0:
            return Decimal("500.00"), Decimal("900.00")
        if rt >= 3.5:
            return Decimal("280.00"), Decimal("500.00")

    return Decimal("250.00"), Decimal("450.00")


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


def infer_subcategory(hotel: Dict[str, Any], detail: Dict[str, Any], nightly_min: Optional[Decimal]) -> str:
    amenities = [str(x).strip().lower() for x in (detail.get("amenities") or hotel.get("amenities") or []) if x]
    hotel_class = detail.get("extracted_hotel_class") or hotel.get("extracted_hotel_class")
    price_level = map_hotel_class_to_price_level(hotel_class, nightly_min, nightly_min)

    if any("child-friendly" in x for x in amenities):
        return "family_hotel"
    if price_level == 5:
        return "luxury_hotel"
    if price_level == 4:
        return "upscale_hotel"
    if price_level == 2:
        return "budget_hotel"
    return "hotel"


def infer_constraint_flags(hotel: Dict[str, Any], detail: Dict[str, Any]) -> Dict[str, Optional[bool]]:
    amenities = [str(x).strip().lower() for x in (detail.get("amenities") or hotel.get("amenities") or []) if x]

    family_friendly = True if any("child-friendly" in x for x in amenities) else None
    child_friendly = True if any("child-friendly" in x for x in amenities) else None
    wheelchair_accessible = True if any("accessible" == x or "accessible" in x for x in amenities) else None
    elderly_friendly = True if wheelchair_accessible else None

    return {
        "family_friendly": family_friendly,
        "child_friendly": child_friendly,
        "elderly_friendly": elderly_friendly,
        "wheelchair_accessible": wheelchair_accessible,
    }


def extract_price_candidates(detail: Dict[str, Any], hotel: Dict[str, Any]) -> Tuple[Optional[Decimal], Optional[Decimal], List[Dict[str, Any]], bool]:
    candidates: List[Decimal] = []
    provider_prices: List[Dict[str, Any]] = []

    rate_objects = []
    if isinstance(detail.get("rate_per_night"), dict):
        rate_objects.append(detail.get("rate_per_night"))
    if isinstance(hotel.get("rate_per_night"), dict):
        rate_objects.append(hotel.get("rate_per_night"))

    for ro in rate_objects:
        val = normalize_money(ro.get("extracted_lowest") or ro.get("lowest"))
        if val is not None:
            candidates.append(val)

    prices = detail.get("prices") or hotel.get("prices") or []
    for item in prices:
        source = text_or_none(item.get("source"), 100)
        rpn = item.get("rate_per_night") or {}
        extracted = normalize_money(rpn.get("extracted_lowest") or rpn.get("lowest"))
        before_tax = normalize_money(rpn.get("extracted_before_taxes_fees") or rpn.get("before_taxes_fees"))
        if extracted is not None:
            candidates.append(extracted)
        provider_prices.append({
            "source": source,
            "rate_per_night": float(extracted) if extracted is not None else None,
            "before_taxes_fees": float(before_tax) if before_tax is not None else None,
        })

    if candidates:
        nightly_min = min(candidates)
        nightly_max = max(candidates)
        return nightly_min, nightly_max, provider_prices, False

    fallback_min, fallback_max = estimate_price_range_from_hotel_class_and_rating(
        hotel_class=detail.get("extracted_hotel_class") or hotel.get("extracted_hotel_class"),
        rating=detail.get("overall_rating") or hotel.get("overall_rating"),
    )
    provider_prices.append({
        "source": "estimated_fallback",
        "rate_per_night": float(fallback_min),
        "before_taxes_fees": None,
    })
    return fallback_min, fallback_max, provider_prices, True


def build_hotel_description(hotel: Dict[str, Any], detail: Dict[str, Any], used_price_fallback: bool) -> Optional[str]:
    parts: List[str] = []

    for source in (detail, hotel):
        desc = text_or_none(source.get("description"))
        if desc and desc not in parts:
            parts.append(desc)

    hotel_class = detail.get("hotel_class") or hotel.get("hotel_class")
    if hotel_class:
        parts.append(f"Hotel class: {hotel_class}")

    overall_rating = detail.get("overall_rating") or hotel.get("overall_rating")
    if overall_rating is not None:
        parts.append(f"Rating: {overall_rating}")

    reviews = detail.get("reviews") or hotel.get("reviews")
    if reviews is not None:
        parts.append(f"Reviews: {reviews}")

    check_in_time = detail.get("check_in_time") or hotel.get("check_in_time")
    if check_in_time:
        parts.append(f"Check-in: {check_in_time}")

    check_out_time = detail.get("check_out_time") or hotel.get("check_out_time")
    if check_out_time:
        parts.append(f"Check-out: {check_out_time}")

    nearby_places = detail.get("nearby_places") or hotel.get("nearby_places") or []
    nearby_names = [text_or_none(x.get("name"), 80) for x in nearby_places if isinstance(x, dict)]
    nearby_names = [x for x in nearby_names if x]
    if nearby_names:
        parts.append("Nearby: " + ", ".join(nearby_names[:5]))

    amenities = detail.get("amenities") or hotel.get("amenities") or []
    amenities = [str(x).strip() for x in amenities if x]
    if amenities:
        parts.append("Amenities: " + ", ".join(amenities[:12]))

    if used_price_fallback:
        parts.append("Price source: estimated fallback")

    return text_or_none(" | ".join(parts))


def extract_tags(hotel: Dict[str, Any], detail: Dict[str, Any]) -> Set[str]:
    tags: Set[str] = {"hotel"}

    hotel_class = detail.get("extracted_hotel_class") or hotel.get("extracted_hotel_class")
    if hotel_class is not None:
        try:
            cls = int(float(hotel_class))
            if cls >= 5:
                tags.update({"luxury", "five_star"})
            elif cls == 4:
                tags.update({"upscale", "four_star"})
            elif cls == 3:
                tags.update({"mid_range", "three_star"})
            else:
                tags.add("budget")
        except Exception:
            pass

    amenities = detail.get("amenities") or hotel.get("amenities") or []
    for amenity in amenities:
        tag = normalize_tag(slugify_tag(str(amenity)))
        if tag:
            tags.add(tag)

    excluded = detail.get("excluded_amenities") or []
    for amenity in excluded:
        tag = normalize_tag(slugify_tag(str(amenity)))
        if tag:
            tags.add("no_" + tag[:47])

    reviews_breakdown = detail.get("reviews_breakdown") or []
    for item in reviews_breakdown:
        tag = normalize_tag(slugify_tag(str(item.get("name", ""))))
        if tag:
            tags.add(tag)

    property_type = text_or_none(hotel.get("type"), 50)
    if property_type:
        tag = normalize_tag(slugify_tag(property_type))
        if tag:
            tags.add(tag)

    clean_tags: Set[str] = set()
    for tag in tags:
        t = normalize_tag(tag)
        if t:
            clean_tags.add(t)
    return clean_tags


# -----------------------------
# DB seed / queries
# -----------------------------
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


def build_city_queries(city_name_en: str) -> List[str]:
    return [
        city_name_en,
        f"hotels in {city_name_en}",
        f"best hotels in {city_name_en}",
        f"{city_name_en} accommodation",
    ]


def build_search_params(
    args: argparse.Namespace,
    query_text: str,
    next_page_token: Optional[str] = None
) -> Dict[str, Any]:
    params: Dict[str, Any] = {
        "engine": "google_hotels",
        "api_key": args.api_key,
        "q": query_text,
        "hl": args.hl,
        "gl": args.gl,
        "currency": args.currency,
        "check_in_date": args.check_in_date,
        "check_out_date": args.check_out_date,
        "adults": args.adults,
        "children": args.children,
    }
    if next_page_token:
        params["next_page_token"] = next_page_token
    return params


def build_detail_params(args: argparse.Namespace, city_name_en: str, property_token: str) -> Dict[str, Any]:
    return {
        "engine": "google_hotels",
        "api_key": args.api_key,
        "q": city_name_en,
        "hl": args.hl,
        "gl": args.gl,
        "currency": args.currency,
        "check_in_date": args.check_in_date,
        "check_out_date": args.check_out_date,
        "adults": args.adults,
        "children": args.children,
        "property_token": property_token,
    }


# -----------------------------
# fetch
# -----------------------------
def fetch_hotels_for_query(
    session: requests.Session,
    args: argparse.Namespace,
    city_name_en: str,
    query_text: str,
    file_run_id: str,
    query_idx: int,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    next_page_token: Optional[str] = None

    for page in range(1, args.pages_per_query + 1):
        params = build_search_params(args=args, query_text=query_text, next_page_token=next_page_token)
        payload = request_json(session, params=params, timeout=args.request_timeout)

        raw_file = RAW_CACHE_DIR / f"{city_slug(city_name_en)}_q{query_idx}_page_{page}_{file_run_id}_raw.json"
        save_json(raw_file, payload)
        latest_raw_file = RAW_CACHE_DIR / f"{city_slug(city_name_en)}_q{query_idx}_page_{page}_raw.json"
        save_json(latest_raw_file, payload)

        page_results = payload.get("properties") or []
        if not page_results:
            logging.info("No more hotel results for city=%s query=%s page=%s", city_name_en, query_text, page)
            break

        for item in page_results:
            item_type = str(item.get("type", "")).lower()
            if item_type and item_type != "hotel":
                continue

            rating = safe_float(item.get("overall_rating"))
            if args.min_rating is not None and rating is not None and rating < args.min_rating:
                continue

            item["_query_text"] = query_text
            results.append(item)

        logging.info(
            "Fetched %s hotel candidates for city=%s query=%s page=%s",
            len(page_results), city_name_en, query_text, page
        )

        next_page_token = ((payload.get("serpapi_pagination") or {}).get("next_page_token") or None)
        if not next_page_token:
            break

        if args.sleep_seconds > 0:
            time.sleep(args.sleep_seconds)

    return results


def dedupe_hotel_candidates(hotels: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    deduped: List[Dict[str, Any]] = []
    seen_tokens: Set[str] = set()
    seen_names: Set[str] = set()

    for item in hotels:
        token = text_or_none(item.get("property_token"), 200)
        name = text_or_none(item.get("name"), 200)
        canonical = canonical_hotel_name(name or "")

        if token and token in seen_tokens:
            continue
        if canonical and canonical in seen_names:
            continue

        if token:
            seen_tokens.add(token)
        if canonical:
            seen_names.add(canonical)

        deduped.append(item)

    return deduped


def fetch_hotels_for_city(
    session: requests.Session,
    args: argparse.Namespace,
    city_name_en: str,
    file_run_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    file_run_id = file_run_id or run_id()
    all_results: List[Dict[str, Any]] = []

    queries = build_city_queries(city_name_en)[:args.max_queries_per_city]

    for query_idx, query_text in enumerate(queries, start=1):
        try:
            query_results = fetch_hotels_for_query(
                session=session,
                args=args,
                city_name_en=city_name_en,
                query_text=query_text,
                file_run_id=file_run_id,
                query_idx=query_idx,
            )
            all_results.extend(query_results)
        except Exception as exc:
            logging.warning("Query fallback failed city=%s query=%s err=%s", city_name_en, query_text, exc)

        deduped_so_far = dedupe_hotel_candidates(all_results)
        if len(deduped_so_far) >= args.max_properties_per_city:
            all_results = deduped_so_far
            break

        if args.sleep_seconds > 0:
            time.sleep(args.sleep_seconds)

    all_results = dedupe_hotel_candidates(all_results)
    return all_results[:args.max_properties_per_city]


def fetch_hotel_detail(
    session: requests.Session,
    args: argparse.Namespace,
    city_name_en: str,
    property_token: str,
    file_run_id: str,
) -> Dict[str, Any]:
    params = build_detail_params(args=args, city_name_en=city_name_en, property_token=property_token)
    payload = request_json(session, params=params, timeout=args.request_timeout)

    token_slug = slugify_tag(property_token, 24) or "token"
    detail_file = RAW_CACHE_DIR / f"{city_slug(city_name_en)}_{token_slug}_{file_run_id}_detail.json"
    save_json(detail_file, payload)

    properties = payload.get("properties") or []
    if properties:
        return properties[0]
    return {}


# -----------------------------
# transform + DB
# -----------------------------
def build_normalized_hotel_record(city_id: int, hotel: Dict[str, Any], detail: Dict[str, Any]) -> Dict[str, Any]:
    name = normalize_name(text_or_none(detail.get("name") or hotel.get("name"), 200) or "Unknown Hotel")

    gps = detail.get("gps_coordinates") or hotel.get("gps_coordinates") or {}
    lat = safe_decimal(gps.get("latitude"))
    lng = safe_decimal(gps.get("longitude"))

    address = None
    nearby_places = detail.get("nearby_places") or hotel.get("nearby_places") or []
    address_parts = []
    for item in nearby_places[:2]:
        n = text_or_none(item.get("name"), 120)
        if n:
            address_parts.append(n)
    if address_parts:
        address = text_or_none(" / ".join(address_parts), 500)

    nightly_min, nightly_max, provider_prices, used_price_fallback = extract_price_candidates(detail=detail, hotel=hotel)

    raw_rating = detail.get("overall_rating") or hotel.get("overall_rating")
    rating_avg = normalize_rating(raw_rating)
    if raw_rating is not None and rating_avg is None:
        logging.warning("Invalid hotel rating ignored for hotel=%s raw_rating=%s", name, raw_rating)

    review_count = safe_int(detail.get("reviews") or hotel.get("reviews")) or 0
    hotel_class = detail.get("extracted_hotel_class") or hotel.get("extracted_hotel_class")

    price_level = map_hotel_class_to_price_level(
        hotel_class=hotel_class,
        nightly_min=nightly_min,
        nightly_max=nightly_max,
    )
    subcategory = infer_subcategory(hotel=hotel, detail=detail, nightly_min=nightly_min)
    flags = infer_constraint_flags(hotel=hotel, detail=detail)
    property_token = text_or_none(detail.get("property_token") or hotel.get("property_token"), 100)

    description = build_hotel_description(
        hotel=hotel,
        detail=detail,
        used_price_fallback=used_price_fallback,
    )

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
        "source": "serpapi_google_hotels",
        "source_ref": property_token,
        "last_verified_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "is_active": True,
    }

    raw_meta = {
        "property_token": property_token,
        "type": hotel.get("type"),
        "hotel_class": detail.get("hotel_class") or hotel.get("hotel_class"),
        "extracted_hotel_class": hotel_class,
        "check_in_time": detail.get("check_in_time") or hotel.get("check_in_time"),
        "check_out_time": detail.get("check_out_time") or hotel.get("check_out_time"),
        "provider_prices": provider_prices,
        "used_price_fallback": used_price_fallback,
        "amenities": detail.get("amenities") or hotel.get("amenities") or [],
        "excluded_amenities": detail.get("excluded_amenities") or [],
        "nearby_places": nearby_places,
        "reviews_breakdown": detail.get("reviews_breakdown") or [],
        "serpapi_property_details_link": hotel.get("serpapi_property_details_link"),
        "serpapi_google_hotels_reviews_link": detail.get("serpapi_google_hotels_reviews_link") or hotel.get("serpapi_google_hotels_reviews_link"),
        "images": detail.get("images") or hotel.get("images") or [],
        "query_text": hotel.get("_query_text"),
    }

    return {
        "property_token": property_token,
        "name": name,
        "canonical_name": canonical_hotel_name(name),
        "poi": poi_record,
        "tags": sorted(list(extract_tags(hotel=hotel, detail=detail))),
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


# -----------------------------
# process
# -----------------------------
def process_city(
    conn: Connection,
    session: requests.Session,
    args: argparse.Namespace,
    city_id: int,
    city_name_en: str,
    file_run_id: str,
) -> Tuple[int, int]:
    hotels = fetch_hotels_for_city(
        session=session,
        args=args,
        city_name_en=city_name_en,
        file_run_id=file_run_id,
    )

    poi_count = 0
    tag_count = 0
    normalized_records: List[Dict[str, Any]] = []

    for idx, hotel in enumerate(hotels[:args.max_detail_calls_per_city], start=1):
        try:
            property_token = text_or_none(hotel.get("property_token"), 200)
            if not property_token:
                logging.warning("Skip hotel without property_token city=%s name=%s", city_name_en, hotel.get("name"))
                continue

            detail = fetch_hotel_detail(
                session=session,
                args=args,
                city_name_en=city_name_en,
                property_token=property_token,
                file_run_id=file_run_id,
            )

            normalized_record = build_normalized_hotel_record(city_id=city_id, hotel=hotel, detail=detail)
            normalized_records.append(normalized_record)

            poi_id = upsert_poi_from_normalized(conn, normalized_record)
            poi_count += 1
            tag_count += upsert_poi_tags(conn, poi_id, normalized_record["tags"])

            if idx % 10 == 0:
                conn.commit()
                logging.info("Committed partial batch for city=%s at hotel #%s", city_name_en, idx)

            if args.sleep_seconds > 0:
                time.sleep(args.sleep_seconds)

        except Exception as exc:
            conn.rollback()
            hotel_name = hotel.get("name")
            logging.exception("Failed importing hotel for city=%s hotel=%s: %s", city_name_en, hotel_name, exc)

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

    logging.info("Imported city=%s hotel_pois=%s tags=%s", city_name_en, poi_count, tag_count)
    return poi_count, tag_count


def main() -> None:
    args = parse_args()
    setup_logging(args.verbose)
    require_args(args)
    ensure_cache_dirs()

    session = make_session()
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
                    args=args,
                    city_id=city_id,
                    city_name_en=city_en,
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
