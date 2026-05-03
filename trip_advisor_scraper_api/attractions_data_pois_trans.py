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
CACHE_DIR = BASE_DIR / "data_cache" / "attractions"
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
        description="Import TripAdvisor attraction data into MySQL pois table, with raw/normalized JSON cache."
    )
    parser.add_argument("--api-key", default=os.getenv("TRIPADVISOR_API_KEY"), help="TripAdvisor scraper API key")
    parser.add_argument("--db-host", default=os.getenv("DB_HOST", "127.0.0.1"))
    parser.add_argument("--db-port", type=int, default=int(os.getenv("DB_PORT", "3306")))
    parser.add_argument("--db-user", default=os.getenv("DB_USER", "root"))
    parser.add_argument("--db-password", default=os.getenv("DB_PASSWORD", "root"))
    parser.add_argument("--db-name", default=os.getenv("DB_NAME", "travel_agent"))

    parser.add_argument("--locale", default=os.getenv("TRIPADVISOR_LOCALE", "en-US"))
    parser.add_argument("--currency", default=os.getenv("TRIPADVISOR_CURRENCY", "CNY"))
    parser.add_argument("--pages-per-city", type=int, default=3)
    parser.add_argument("--sleep-seconds", type=float, default=0.8)
    parser.add_argument("--request-timeout", type=int, default=30)

    parser.add_argument("--min-rating", type=int, default=None, help="Optional attraction min rating: 2/3/4/5")
    parser.add_argument(
        "--good-for",
        default=None,
        help="Optional: good_for_kids, good_for_couples, free_entry, hidden_gems, adventurous ..."
    )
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
        total=1,
        connect=1,
        read=1,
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
    max_attempts: int = 3,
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


def safe_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def safe_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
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
        "points_of_interest_landmarks": "landmark",
        "points_of_interest_&_landmarks": "landmark",
        "sights_landmarks": "landmark",
        "historic_sites": "historical_site",
        "historic_site": "historical_site",
        "parks": "park",
        "gardens": "garden",
        "museums": "museum",
        "art_museums": "art_museum",
        "history_museums": "history_museum",
        "specialty_museums": "specialty_museum",
        "shopping_malls": "mall",
        "shopping": "shopping",
        "architectural_buildings": "architecture",
        "religious_sites": "religious_site",
        "sacred_religious_sites": "religious_site",
        "observation_decks_towers": "observation_deck",
        "lookouts": "observation_deck",
        "nature_parks": "nature",
        "nature_wildlife_areas": "nature",
        "bodies_of_water": "waterfront",
        "free_entry": "free_entry",
        "hidden_gems": "hidden_gems",
        "good_for_kids": "good_for_kids",
        "good_for_couples": "good_for_couples",
        "adventurous": "adventurous",
        "travellers_choice": "travelers_choice",
        "travelers_choice": "travelers_choice",
        "travelers_choice_best_of_the_best": "travelers_choice_best_of_the_best",
    }
    return mapping.get(tag, tag)


def infer_poi_type_and_subcategory(attraction: Dict[str, Any]) -> Tuple[str, str]:
    category_tags = []
    for c in attraction.get("categories") or []:
        tag = normalize_tag(slugify_tag(str(c.get("name", ""))))
        if tag:
            category_tags.append(tag)

    if "museum" in category_tags or "art_museum" in category_tags or "history_museum" in category_tags:
        return "museum", category_tags[0]
    if "park" in category_tags or "garden" in category_tags or "nature" in category_tags:
        return "park", category_tags[0]
    if "mall" in category_tags:
        return "mall", "mall"
    if "landmark" in category_tags or "observation_deck" in category_tags or "architecture" in category_tags:
        return "landmark", category_tags[0]
    if "historical_site" in category_tags or "religious_site" in category_tags:
        return "attraction", category_tags[0]

    if category_tags:
        return "attraction", category_tags[0]

    return "attraction", "attraction"


def infer_visit_minutes(attraction: Dict[str, Any], poi_type: str, subcategory: str) -> int:
    desc = str(attraction.get("description") or "").lower()
    experiences_count = safe_int(((attraction.get("experiences") or {}).get("experiences_count")))

    if poi_type == "park":
        return 180
    if poi_type == "museum":
        return 120
    if subcategory in {"observation_deck", "landmark"}:
        return 90
    if subcategory in {"historical_site", "religious_site"}:
        return 90

    if "843 green acres" in desc or "park" in desc:
        return 180
    if experiences_count is not None and experiences_count >= 50:
        return 150
    return 120


def infer_ticket_prices_and_level(attraction: Dict[str, Any]) -> Tuple[Optional[Decimal], Optional[Decimal], Optional[int]]:
    pricing_text = str(attraction.get("pricing_text") or "").strip().lower()

    if not pricing_text:
        return None, None, None

    if "free" in pricing_text:
        return Decimal("0.00"), Decimal("0.00"), 1

    # 尝试抓数字区间
    nums = re.findall(r"\d+(?:\.\d+)?", pricing_text)
    if nums:
        values = [normalize_money(x) for x in nums]
        values = [v for v in values if v is not None]
        if values:
            pmin = min(values)
            pmax = max(values)

            ref = float(pmax)
            if ref == 0:
                level = 1
            elif ref <= 50:
                level = 1
            elif ref <= 150:
                level = 2
            elif ref <= 300:
                level = 3
            elif ref <= 600:
                level = 4
            else:
                level = 5

            return pmin, pmax, level

    return None, None, None


def infer_constraint_flags(attraction: Dict[str, Any], tags: Set[str], poi_type: str, subcategory: str) -> Dict[str, Optional[Any]]:
    desc = str(attraction.get("description") or "").lower()

    family_friendly = True if "good_for_kids" in tags else None
    child_friendly = True if "good_for_kids" in tags else None
    elderly_friendly = None
    wheelchair_accessible = None

    crowd_level: Optional[int] = None
    walking_intensity: Optional[int] = None
    public_transport_score: Optional[int] = None

    if poi_type == "park":
        walking_intensity = 4
    elif poi_type == "museum":
        walking_intensity = 2
    elif subcategory in {"observation_deck", "landmark"}:
        walking_intensity = 2
    elif subcategory in {"historical_site", "religious_site"}:
        walking_intensity = 3

    if "hidden_gems" in tags:
        crowd_level = 2
    elif "travelers_choice_best_of_the_best" in tags:
        crowd_level = 5
    elif "travelers_choice" in tags:
        crowd_level = 4

    # 暂时不脑补过多 transit，尽量保守
    if poi_type in {"museum", "landmark", "mall"}:
        public_transport_score = 4

    # 景点里若明确 free_entry，可视为更适合大众
    if "free_entry" in tags and family_friendly is None:
        family_friendly = True

    # 适老目前不强行猜
    _ = desc
    return {
        "family_friendly": family_friendly,
        "child_friendly": child_friendly,
        "elderly_friendly": elderly_friendly,
        "wheelchair_accessible": wheelchair_accessible,
        "crowd_level": crowd_level,
        "walking_intensity": walking_intensity,
        "public_transport_score": public_transport_score,
    }


def build_attraction_description(attraction: Dict[str, Any]) -> Optional[str]:
    parts: List[str] = []

    if attraction.get("description"):
        parts.append(str(attraction.get("description")).strip())

    rating = attraction.get("rating")
    if rating is not None:
        parts.append(f"Rating: {rating}")

    reviews = attraction.get("reviews")
    if reviews is not None:
        parts.append(f"Reviews: {reviews}")

    neighborhood = attraction.get("neighborhood")
    if neighborhood:
        parts.append(f"Neighborhood: {neighborhood}")

    categories = [str(x.get("name")).strip() for x in (attraction.get("categories") or []) if x.get("name")]
    if categories:
        parts.append("Categories: " + ", ".join(categories))

    award = attraction.get("award") or {}
    if award.get("award_name"):
        year = award.get("year")
        if year:
            parts.append(f"Award: {award.get('award_name')} ({year})")
        else:
            parts.append(f"Award: {award.get('award_name')}")

    snippet = (attraction.get("review_snippet") or {}).get("snippet_text")
    if snippet:
        parts.append("Snippet: " + str(snippet).strip())

    if not parts:
        return None

    return text_or_none(" | ".join(parts))


def extract_tags(attraction: Dict[str, Any]) -> Set[str]:
    tags: Set[str] = set()

    for c in attraction.get("categories") or []:
        tag = normalize_tag(slugify_tag(str(c.get("name", ""))))
        if tag:
            tags.add(tag)

    award = attraction.get("award") or {}
    award_type = normalize_tag(slugify_tag(str(award.get("award_type", ""))))
    if award_type:
        tags.add(award_type)

    pricing_text = str(attraction.get("pricing_text") or "").strip().lower()
    if pricing_text:
        if "free" in pricing_text:
            tags.add("free_entry")

    if (attraction.get("experiences") or {}).get("experiences_link"):
        tags.add("bookable")
    if safe_int((attraction.get("experiences") or {}).get("experiences_count")):
        tags.add("has_experiences")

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
    url = f"{API_BASE}/attractions/search"
    payload = request_json(
        session,
        url,
        params={"query": city_name_en, "locale": locale},
        timeout=timeout,
    )

    results = payload.get("results") or []
    if not results:
        logging.warning("No attraction search results for city: %s", city_name_en)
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
    logging.info("Resolved attraction city %s -> entity_id=%s", city_name_en, entity_id)
    return entity_id


def fetch_attractions_for_city(
    session: requests.Session,
    city_name_en: str,
    city_entity_id: Optional[int],
    locale: str,
    currency: str,
    timeout: int,
    pages: int,
    sleep_seconds: float,
    min_rating: Optional[int] = None,
    good_for: Optional[str] = None,
    awards: Optional[str] = None,
    file_run_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    url = f"{API_BASE}/attractions/list"
    file_run_id = file_run_id or run_id()

    def fetch_with_query(city_query: Any, query_label: str) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        current_page = 1
        success_pages = 0
        max_pages_limit = pages * 2  # 防止无限循环，最多尝试 pages*2 页

        while success_pages < pages and current_page <= max_pages_limit:
            params: Dict[str, Any] = {
                "query": city_query,
                "page": current_page,
                "currency": currency,
                "locale": locale,
            }

            if min_rating:
                params["min_rating"] = min_rating
            if good_for:
                params["good_for"] = good_for
            if awards:
                params["awards"] = awards

            try:
                payload = request_json(session, url, params=params, timeout=timeout)
            except Exception as e:
                logging.warning(
                    "Failed to fetch page %s for city=%s query=%s: %s. Skipping this page and continuing.",
                    current_page, city_name_en, city_query, e
                )
                current_page += 1
                continue

            # 保存原始数据
            raw_file = RAW_CACHE_DIR / f"{city_slug(city_name_en)}_{query_label}_page_{current_page}_{file_run_id}_raw.json"
            save_json(raw_file, payload)

            latest_raw_file = RAW_CACHE_DIR / f"{city_slug(city_name_en)}_{query_label}_page_{current_page}_raw.json"
            save_json(latest_raw_file, payload)

            page_results = payload.get("results") or []
            if not page_results:
                # 无结果，说明后面没有更多数据了
                logging.info(
                    "No more attraction results for city=%s query=%s at page %s",
                    city_name_en, city_query, current_page
                )
                break

            results.extend(page_results)
            success_pages += 1
            logging.info(
                "Fetched %s attractions for city=%s query=%s page=%s (success pages: %s/%s)",
                len(page_results), city_name_en, city_query, current_page, success_pages, pages
            )

            total_pages = safe_int(payload.get("total_pages"))
            if total_pages is not None and current_page >= total_pages:
                # API 告知已无更多页，即使成功页数不足也停止
                logging.info("Reached total_pages=%s from API, stopping.", total_pages)
                break

            current_page += 1

            if sleep_seconds > 0:
                time.sleep(sleep_seconds)

        return results

    results = fetch_with_query(city_name_en, "cityname")
    if results:
        return results

    if city_entity_id is not None:
        logging.warning(
            "Attraction list by city name returned empty for %s, fallback to entity_id=%s",
            city_name_en, city_entity_id
        )
        results = fetch_with_query(city_entity_id, "entityid")
        if results:
            return results

    return []


def build_normalized_attraction_record(city_id: int, attraction: Dict[str, Any]) -> Dict[str, Any]:
    name = normalize_name(text_or_none(attraction.get("name"), 200) or "Unknown Attraction")
    description = build_attraction_description(attraction)

    neighborhood = text_or_none(attraction.get("neighborhood"), 200)
    address = neighborhood

    # list 接口样例里没有坐标，统一先不脑补
    lat = None
    lng = None

    raw_rating = attraction.get("rating")
    rating_avg = normalize_rating(raw_rating)
    if raw_rating is not None and rating_avg is None:
        logging.warning(
            "Invalid attraction rating ignored for attraction=%s raw_rating=%s",
            name,
            raw_rating
        )

    review_count = safe_int(attraction.get("reviews")) or 0

    poi_type, subcategory = infer_poi_type_and_subcategory(attraction)
    tags = extract_tags(attraction)
    ticket_price_min, ticket_price_max, price_level = infer_ticket_prices_and_level(attraction)
    avg_visit_minutes = infer_visit_minutes(attraction, poi_type, subcategory)
    flags = infer_constraint_flags(attraction, tags, poi_type, subcategory)

    indoor_outdoor = None
    if poi_type == "museum":
        indoor_outdoor = "indoor"
    elif poi_type == "park":
        indoor_outdoor = "outdoor"
    elif subcategory in {"observation_deck", "landmark", "historical_site"}:
        indoor_outdoor = "mixed"

    best_visit_time = "all_day"
    if poi_type == "park":
        best_visit_time = "morning"
    elif poi_type == "museum":
        best_visit_time = "afternoon"

    poi_record = {
        "city_id": city_id,
        "name_zh": name,
        "name_en": name,
        "poi_type": poi_type,
        "subcategory": subcategory,
        "description": description,
        "address": address,
        "lat": lat,
        "lng": lng,
        "avg_visit_minutes": avg_visit_minutes,
        "recommended_stay_nights": None,
        "ticket_price_min": float(ticket_price_min) if ticket_price_min is not None else None,
        "ticket_price_max": float(ticket_price_max) if ticket_price_max is not None else None,
        "nightly_price_min": None,
        "nightly_price_max": None,
        "price_level": price_level,
        "best_visit_time": best_visit_time,
        "indoor_outdoor": indoor_outdoor,
        "family_friendly": flags["family_friendly"],
        "elderly_friendly": flags["elderly_friendly"],
        "child_friendly": flags["child_friendly"],
        "wheelchair_accessible": flags["wheelchair_accessible"],
        "crowd_level": flags["crowd_level"],
        "walking_intensity": flags["walking_intensity"],
        "public_transport_score": flags["public_transport_score"],
        "rating_avg": float(rating_avg) if rating_avg is not None else None,
        "review_count": review_count,
        "source": "tripadvisor_api",
        "source_ref": text_or_none(attraction.get("tripadvisor_entity_id"), 100),
        "last_verified_at": None,
        "is_active": True,
    }

    raw_meta = {
        "pricing_text": attraction.get("pricing_text"),
        "categories": attraction.get("categories") or [],
        "award": attraction.get("award"),
        "neighborhood": attraction.get("neighborhood"),
        "link": attraction.get("link"),
        "commerce": attraction.get("commerce"),
        "experiences": attraction.get("experiences"),
        "featured_image": attraction.get("featured_image"),
    }

    return {
        "tripadvisor_entity_id": attraction.get("tripadvisor_entity_id"),
        "name": name,
        "poi": poi_record,
        "tags": sorted(list(tags)),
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
        %s, %s, %s, %s, %s,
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
        ticket_price_min = VALUES(ticket_price_min),
        ticket_price_max = VALUES(ticket_price_max),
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
    WHERE city_id = %s AND name_zh = %s AND poi_type = %s
    LIMIT 1
    """

    with conn.cursor() as cursor:
        cursor.execute(sql, (
            poi["city_id"], poi["name_zh"], poi["name_en"], poi["poi_type"], poi["subcategory"],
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

        cursor.execute(select_sql, (poi["city_id"], poi["name_zh"], poi["poi_type"]))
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
    good_for: Optional[str],
    awards: Optional[str],
    file_run_id: str,
) -> Tuple[int, int]:
    entity_id = None
    try:
        entity_id = search_city_entity_id(
            session=session,
            city_name_en=city_name_en,
            locale=locale,
            timeout=timeout,
        )
    except Exception as exc:
        logging.warning("Attraction city search failed for %s: %s", city_name_en, exc)

    attractions = fetch_attractions_for_city(
        session=session,
        city_name_en=city_name_en,
        city_entity_id=entity_id,
        locale=locale,
        currency=currency,
        timeout=timeout,
        pages=pages_per_city,
        sleep_seconds=sleep_seconds,
        min_rating=min_rating,
        good_for=good_for,
        awards=awards,
        file_run_id=file_run_id,
    )

    poi_count = 0
    tag_count = 0
    normalized_records: List[Dict[str, Any]] = []

    for idx, attraction in enumerate(attractions, start=1):
        try:
            normalized_record = build_normalized_attraction_record(city_id=city_id, attraction=attraction)
            normalized_records.append(normalized_record)

            poi_id = upsert_poi_from_normalized(conn, normalized_record)
            poi_count += 1

            tag_count += upsert_poi_tags(conn, poi_id, normalized_record["tags"])

            if idx % 20 == 0:
                conn.commit()
                logging.info("Committed partial batch for city=%s at attraction #%s", city_name_en, idx)

        except Exception as exc:
            conn.rollback()
            attraction_name = attraction.get("name")
            logging.exception(
                "Failed importing attraction for city=%s attraction=%s: %s",
                city_name_en, attraction_name, exc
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
        "Imported city=%s attraction_pois=%s tags=%s",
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
                    good_for=args.good_for,
                    awards=args.awards,
                    file_run_id=file_run_id,
                )
                total_pois += poi_count
                total_tags += tag_count
            except Exception as exc:
                conn.rollback()
                logging.exception("Failed processing city=%s: %s", city_en, exc)

        logging.info("Done. Total imported attraction pois=%s, tags=%s", total_pois, total_tags)

    finally:
        try:
            conn.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()