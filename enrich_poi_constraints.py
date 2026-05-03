import argparse
import math
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

import pymysql
from pymysql.cursors import DictCursor


# =========================================================
# 1. Config / constants
# =========================================================

BOOL_FIELDS = [
    "family_friendly",
    "elderly_friendly",
    "child_friendly",
    "wheelchair_accessible",
]

SCORE_FIELDS = [
    "crowd_level",
    "walking_intensity",
    "public_transport_score",
]

TEXT_FIELDS = [
    "indoor_outdoor",
]

OUTDOOR_TAGS = {
    "park", "garden", "waterfront", "mountains", "mountain",
    "zoo", "zoos", "aquarium", "aquariums", "water_parks",
    "beaches", "bodies_of_water", "historic_walking_areas",
}

INDOOR_TAGS = {
    "museum", "speciality_museums", "art_museum", "history_museum",
    "science_museum", "architecture", "art_galleries",
}

MIXED_TAGS = {
    "landmark", "historical_site", "religious_site", "neighborhoods",
    "mall", "shopping", "market", "flea_street_markets",
    "speciality_gift_shops", "ancient_ruins",
}

CHILD_FRIENDLY_TAGS = {
    "park", "garden", "mall", "shopping", "amusement_theme_parks",
    "zoo", "zoos", "aquarium", "aquariums", "water_parks",
    "science_museum", "speciality_museums", "kid_friendly",
}

FAMILY_FRIENDLY_TAGS = {
    "park", "garden", "mall", "shopping", "museum",
    "speciality_museums", "science_museum", "zoo", "aquarium",
    "kid_friendly", "accessible", "pool",
}

ELDERLY_FRIENDLY_BAD_TAGS = {
    "mountains", "mountain", "great_wall", "historic_walking_areas",
    "water_parks", "amusement_theme_parks", "ancient_ruins",
}

WHEELCHAIR_STRONG_YES_TAGS = {
    "accessible", "mall", "museum", "speciality_museums",
    "science_museum", "art_museum", "history_museum",
    "hotel", "upscale", "luxury",
}

WHEELCHAIR_STRONG_NO_TAGS = {
    "mountains", "mountain", "great_wall", "historic_walking_areas",
    "ancient_ruins", "waterfront",
}

HIGH_CROWD_TAGS = {
    "mall", "shopping", "market", "flea_street_markets",
    "neighborhoods", "landmark", "historical_site",
    "amusement_theme_parks",
}

LOW_CROWD_TAGS = {
    "garden", "park", "waterfront", "art_galleries",
    "speciality_museums",
}

HEAVY_WALKING_TAGS = {
    "mountains", "mountain", "great_wall", "historic_walking_areas",
    "ancient_ruins", "waterfront", "park", "garden",
}

LIGHT_WALKING_TAGS = {
    "mall", "museum", "speciality_museums", "art_museum",
    "history_museum", "science_museum",
}

GOOD_TRANSIT_TAGS = {
    "landmark", "museum", "speciality_museums", "art_galleries",
    "mall", "shopping", "market", "restaurant",
}

POOR_TRANSIT_TAGS = {
    "mountains", "mountain", "great_wall", "ancient_ruins",
}

RESTAURANT_BAD_FOR_CHILD = {
    "bar", "pub", "wine_bar", "gastropub", "nightlife", "lounge"
}

RESTAURANT_GOOD_FOR_CHILD = {
    "chinese", "asian", "italian", "pizza", "fast_food", "cafe",
    "barbecue", "sichuan", "shanghai", "beijing_specialties",
    "restaurant"
}

HALAL_CUISINES = {
    "middle_eastern", "turkish", "lebanese", "arabic", "xinjiang",
}

VEG_CUISINES = {
    "vegetarian", "vegan", "healthy",
}

AIRPORT_HINTS = [
    "airport", "international airport", "capital international",
    "hongqiao", "shuangliu", "tianfu international",
]

CENTER_HINTS = [
    "district", "road", "street", "mall", "museum", "park",
    "bund", "concession", "people's square", "nanjing", "hutong",
]

HIGH_CROWD_NAME_HINTS = [
    "tian'anmen", "tiananmen", "the bund", "wai tan", "tian zi fang",
    "summer palace", "great wall", "798 art zone", "nanluoguxiang",
    "zhujiajiao", "yu garden", "yuyuan", "disney",
]

HEAVY_WALK_NAME_HINTS = [
    "great wall", "mount qingcheng", "huanghuacheng", "juyongguan",
    "juyong pass", "mountain",
]

HALAL_NAME_HINTS = [
    "halal", "muslim", "xinjiang", "turkish", "lebanese", "arabic",
]

VEG_NAME_HINTS = [
    "vegetarian", "vegan", "vege", "green", "healthy",
]

ACCESSIBLE_NAME_HINTS = [
    "accessible", "city centre", "city center", "mall", "museum",
]


# =========================================================
# 2. DB helpers
# =========================================================

def get_conn(args) -> pymysql.connections.Connection:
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


def fetch_pois(conn, city_name: Optional[str] = None) -> List[Dict[str, Any]]:
    sql = """
    SELECT
        p.*
    FROM pois p
    """
    params: List[Any] = []

    if city_name:
        sql += """
        JOIN cities c ON c.id = p.city_id
        WHERE c.name_en = %s
        """
        params.append(city_name)

    with conn.cursor() as cursor:
        cursor.execute(sql, params)
        return list(cursor.fetchall())


def fetch_tag_map(conn) -> Dict[int, Set[str]]:
    sql = "SELECT poi_id, tag FROM poi_tags"
    tag_map: Dict[int, Set[str]] = defaultdict(set)

    with conn.cursor() as cursor:
        cursor.execute(sql)
        for row in cursor.fetchall():
            poi_id = int(row["poi_id"])
            tag = normalize_token(row["tag"])
            if tag:
                tag_map[poi_id].add(tag)

    return tag_map


def fetch_food_feature_map(conn) -> Dict[int, Dict[str, Any]]:
    sql = """
    SELECT
        poi_id, cuisine_type, is_halal, has_vegetarian, has_vegan,
        spicy_level, avg_cost_per_person, reservation_needed
    FROM poi_food_features
    """
    result: Dict[int, Dict[str, Any]] = {}

    with conn.cursor() as cursor:
        cursor.execute(sql)
        for row in cursor.fetchall():
            poi_id = int(row["poi_id"])
            result[poi_id] = row

    return result


def upsert_tags(conn, poi_id: int, tags: Set[str]) -> int:
    if not tags:
        return 0

    rows = [(poi_id, tag, 1.0) for tag in sorted(tags)]
    sql = """
    INSERT INTO poi_tags (poi_id, tag, tag_weight)
    VALUES (%s, %s, %s)
    ON DUPLICATE KEY UPDATE
        tag_weight = VALUES(tag_weight)
    """
    with conn.cursor() as cursor:
        cursor.executemany(sql, rows)
    return len(rows)


def update_poi_fields(conn, poi_id: int, updates: Dict[str, Any]) -> None:
    if not updates:
        return

    fields = ", ".join([f"{k} = %s" for k in updates.keys()])
    sql = f"UPDATE pois SET {fields}, updated_at = CURRENT_TIMESTAMP WHERE id = %s"
    params = list(updates.values()) + [poi_id]

    with conn.cursor() as cursor:
        cursor.execute(sql, params)


# =========================================================
# 3. Text / normalize helpers
# =========================================================

def normalize_token(value: Any) -> str:
    if value is None:
        return ""
    s = str(value).strip().lower()
    s = s.replace("&", " and ")
    s = s.replace("-", "_")
    s = re.sub(r"[^a-z0-9_\s]+", " ", s)
    s = re.sub(r"\s+", "_", s).strip("_")
    return s


def lower_text(*values: Any) -> str:
    parts = []
    for v in values:
        if v is None:
            continue
        parts.append(str(v).lower())
    return " ".join(parts)


def clamp_score(v: int) -> int:
    return max(1, min(5, int(v)))


def is_nullish(v: Any) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def bool_to_int(v: bool) -> int:
    return 1 if v else 0


# =========================================================
# 4. Rule-based inference
# =========================================================

def infer_indoor_outdoor(poi: Dict[str, Any], tags: Set[str]) -> str:
    poi_type = normalize_token(poi.get("poi_type"))
    sub = normalize_token(poi.get("subcategory"))
    text = lower_text(poi.get("name_en"), poi.get("description"), poi.get("address"))

    if poi_type == "hotel":
        return "indoor"

    if poi_type == "restaurant":
        return "mixed"

    if poi_type == "museum":
        return "indoor"

    if poi_type == "park":
        return "outdoor"

    if sub in {"mall"} or "mall" in tags:
        return "mixed"

    if sub in OUTDOOR_TAGS or tags.intersection(OUTDOOR_TAGS):
        return "outdoor"

    if sub in INDOOR_TAGS or tags.intersection(INDOOR_TAGS):
        return "indoor"

    if sub in MIXED_TAGS or tags.intersection(MIXED_TAGS):
        return "mixed"

    if any(k in text for k in ["temple", "street", "old town", "ancient town"]):
        return "mixed"

    return "mixed"


def infer_walking_intensity(poi: Dict[str, Any], tags: Set[str]) -> int:
    poi_type = normalize_token(poi.get("poi_type"))
    sub = normalize_token(poi.get("subcategory"))
    name = lower_text(poi.get("name_en"))
    desc = lower_text(poi.get("description"))

    if poi_type in {"hotel", "restaurant"}:
        return 1

    score = 2

    if poi_type == "park":
        score = 3
    if poi_type == "mall":
        score = 2
    if poi_type == "museum":
        score = 2
    if poi_type == "landmark":
        score = 2

    if sub in HEAVY_WALKING_TAGS or tags.intersection(HEAVY_WALKING_TAGS):
        score += 2

    if sub in LIGHT_WALKING_TAGS or tags.intersection(LIGHT_WALKING_TAGS):
        score -= 1

    if any(k in name or k in desc for k in HEAVY_WALK_NAME_HINTS):
        score += 2

    if "walking" in desc or "hike" in desc or "stairs" in desc:
        score += 1

    return clamp_score(score)


def infer_crowd_level(
    poi: Dict[str, Any],
    tags: Set[str],
    review_q25: float,
    review_q75: float,
    review_q90: float,
) -> int:
    poi_type = normalize_token(poi.get("poi_type"))
    sub = normalize_token(poi.get("subcategory"))
    name = lower_text(poi.get("name_en"))
    desc = lower_text(poi.get("description"))

    reviews = poi.get("review_count")
    try:
        reviews = int(reviews) if not is_nullish(reviews) else 0
    except Exception:
        reviews = 0

    score = 3

    if poi_type == "hotel":
        score = 2
    if poi_type == "restaurant":
        score = 3
    if poi_type == "park":
        score = 2
    if poi_type == "mall":
        score = 4
    if poi_type == "landmark":
        score = 4

    if reviews >= review_q25:
        score += 1
    if reviews >= review_q75:
        score += 1
    if reviews >= review_q90:
        score += 1

    if sub in HIGH_CROWD_TAGS or tags.intersection(HIGH_CROWD_TAGS):
        score += 1
    if sub in LOW_CROWD_TAGS or tags.intersection(LOW_CROWD_TAGS):
        score -= 1

    if any(k in name or k in desc for k in HIGH_CROWD_NAME_HINTS):
        score += 1

    return clamp_score(score)


def infer_public_transport_score(poi: Dict[str, Any], tags: Set[str]) -> int:
    poi_type = normalize_token(poi.get("poi_type"))
    sub = normalize_token(poi.get("subcategory"))
    text = lower_text(poi.get("address"), poi.get("description"), poi.get("name_en"))

    score = 3

    if poi_type in {"restaurant", "museum", "landmark", "mall"}:
        score = 4
    elif poi_type == "park":
        score = 3
    elif poi_type == "hotel":
        score = 3

    if sub in GOOD_TRANSIT_TAGS or tags.intersection(GOOD_TRANSIT_TAGS):
        score += 1

    if sub in POOR_TRANSIT_TAGS or tags.intersection(POOR_TRANSIT_TAGS):
        score -= 1

    if any(k in text for k in CENTER_HINTS):
        score += 1

    if any(k in text for k in AIRPORT_HINTS):
        score -= 1

    if "day trip" in text or "miles north" in text or "ancient town" in text:
        score -= 1

    return clamp_score(score)


def infer_family_friendly(
    poi: Dict[str, Any],
    tags: Set[str],
    food_row: Optional[Dict[str, Any]],
    indoor_outdoor: str,
    walking_intensity: int,
) -> bool:
    poi_type = normalize_token(poi.get("poi_type"))
    sub = normalize_token(poi.get("subcategory"))

    if poi_type == "hotel":
        if tags.intersection({"kid_friendly", "pool", "accessible", "breakfast"}):
            return True
        return False

    if poi_type in {"park", "mall", "museum"}:
        return True

    if sub in CHILD_FRIENDLY_TAGS or tags.intersection(FAMILY_FRIENDLY_TAGS):
        return True

    if poi_type == "restaurant":
        if sub in RESTAURANT_BAD_FOR_CHILD:
            return False
        if sub in RESTAURANT_GOOD_FOR_CHILD:
            return True
        if food_row:
            avg_cost = food_row.get("avg_cost_per_person")
            try:
                if not is_nullish(avg_cost) and float(avg_cost) <= 100:
                    return True
            except Exception:
                pass

    if indoor_outdoor == "indoor" and walking_intensity <= 2:
        return True

    return False


def infer_child_friendly(
    poi: Dict[str, Any],
    tags: Set[str],
    food_row: Optional[Dict[str, Any]],
    indoor_outdoor: str,
    walking_intensity: int,
) -> bool:
    poi_type = normalize_token(poi.get("poi_type"))
    sub = normalize_token(poi.get("subcategory"))
    name = lower_text(poi.get("name_en"), poi.get("description"))

    if poi_type == "hotel":
        return bool(tags.intersection({"kid_friendly", "pool"}))

    if poi_type in {"park", "mall"}:
        return True

    if sub in CHILD_FRIENDLY_TAGS or tags.intersection(CHILD_FRIENDLY_TAGS):
        return True

    if any(k in name for k in ["panda", "zoo", "aquarium", "disney", "science"]):
        return True

    if poi_type == "restaurant":
        if sub in RESTAURANT_BAD_FOR_CHILD:
            return False
        if sub in {"pizza", "fast_food", "cafe", "restaurant", "chinese", "asian"}:
            return True
        if food_row:
            avg_cost = food_row.get("avg_cost_per_person")
            try:
                if not is_nullish(avg_cost) and float(avg_cost) <= 80:
                    return True
            except Exception:
                pass

    if indoor_outdoor == "indoor" and walking_intensity <= 2 and poi_type in {"museum", "attraction", "landmark"}:
        return True

    return False


def infer_elderly_friendly(
    poi: Dict[str, Any],
    tags: Set[str],
    indoor_outdoor: str,
    walking_intensity: int,
    transit_score: int,
) -> bool:
    poi_type = normalize_token(poi.get("poi_type"))
    sub = normalize_token(poi.get("subcategory"))
    text = lower_text(poi.get("name_en"), poi.get("description"), poi.get("address"))

    if tags.intersection({"accessible"}):
        return True

    if poi_type == "hotel":
        return True

    if sub in ELDERLY_FRIENDLY_BAD_TAGS or tags.intersection(ELDERLY_FRIENDLY_BAD_TAGS):
        return False

    if any(k in text for k in HEAVY_WALK_NAME_HINTS):
        return False

    if walking_intensity <= 2 and transit_score >= 3:
        return True

    if poi_type in {"museum", "mall", "restaurant"} and indoor_outdoor != "outdoor":
        return True

    return False


def infer_wheelchair_accessible(
    poi: Dict[str, Any],
    tags: Set[str],
    indoor_outdoor: str,
    walking_intensity: int,
) -> bool:
    poi_type = normalize_token(poi.get("poi_type"))
    sub = normalize_token(poi.get("subcategory"))
    text = lower_text(poi.get("name_en"), poi.get("description"), poi.get("address"))

    if tags.intersection(WHEELCHAIR_STRONG_YES_TAGS):
        return True

    if poi_type in {"hotel", "museum", "mall"}:
        return True

    if sub in WHEELCHAIR_STRONG_NO_TAGS or tags.intersection(WHEELCHAIR_STRONG_NO_TAGS):
        return False

    if any(k in text for k in ACCESSIBLE_NAME_HINTS):
        return True

    if indoor_outdoor == "indoor" and walking_intensity <= 2:
        return True

    return False


def derive_extra_tags(
    poi: Dict[str, Any],
    existing_tags: Set[str],
    food_row: Optional[Dict[str, Any]],
    family_friendly: bool,
    child_friendly: bool,
    elderly_friendly: bool,
    wheelchair_accessible: bool,
) -> Set[str]:
    tags_to_add: Set[str] = set()

    poi_type = normalize_token(poi.get("poi_type"))
    sub = normalize_token(poi.get("subcategory"))
    text = lower_text(poi.get("name_en"), poi.get("description"))

    if family_friendly:
        tags_to_add.add("family_friendly")
    if child_friendly:
        tags_to_add.add("kid_friendly")
    if elderly_friendly or wheelchair_accessible:
        tags_to_add.add("accessible")

    if poi_type == "restaurant":
        cuisine = ""
        if food_row:
            cuisine = normalize_token(food_row.get("cuisine_type"))

            if food_row.get("is_halal") == 1:
                tags_to_add.add("halal")
            if food_row.get("has_vegetarian") == 1:
                tags_to_add.add("vegetarian")
                tags_to_add.add("healthy")
            if food_row.get("has_vegan") == 1:
                tags_to_add.add("vegan")
                tags_to_add.add("vegetarian")
                tags_to_add.add("healthy")

        if cuisine in HALAL_CUISINES or sub in HALAL_CUISINES or any(k in text for k in HALAL_NAME_HINTS):
            tags_to_add.add("halal")
            tags_to_add.add("middle_eastern")

        if cuisine in VEG_CUISINES or sub in VEG_CUISINES or any(k in text for k in VEG_NAME_HINTS):
            tags_to_add.add("vegetarian")
            tags_to_add.add("healthy")

    return tags_to_add - existing_tags


# =========================================================
# 5. Main process
# =========================================================

def build_review_quantiles(pois: List[Dict[str, Any]]) -> Tuple[float, float, float]:
    values = []
    for row in pois:
        v = row.get("review_count")
        if not is_nullish(v):
            try:
                values.append(int(v))
            except Exception:
                pass

    if not values:
        return 10.0, 100.0, 1000.0

    values = sorted(values)
    q25 = values[int(len(values) * 0.25)]
    q75 = values[int(len(values) * 0.75)]
    q90 = values[int(len(values) * 0.90)]
    return float(q25), float(q75), float(q90)


def maybe_set(updates: Dict[str, Any], field: str, value: Any, current_value: Any, overwrite: bool) -> None:
    if overwrite or is_nullish(current_value) or current_value == "":
        updates[field] = value


def enrich_one_poi(
    poi: Dict[str, Any],
    tag_map: Dict[int, Set[str]],
    food_map: Dict[int, Dict[str, Any]],
    q25: float,
    q75: float,
    q90: float,
    overwrite: bool = False,
) -> Tuple[Dict[str, Any], Set[str]]:
    poi_id = int(poi["id"])
    tags = set(tag_map.get(poi_id, set()))
    food_row = food_map.get(poi_id)

    updates: Dict[str, Any] = {}

    indoor_outdoor = infer_indoor_outdoor(poi, tags)
    walking_intensity = infer_walking_intensity(poi, tags)
    crowd_level = infer_crowd_level(poi, tags, q25, q75, q90)
    transit_score = infer_public_transport_score(poi, tags)

    family_friendly = infer_family_friendly(
        poi=poi,
        tags=tags,
        food_row=food_row,
        indoor_outdoor=indoor_outdoor,
        walking_intensity=walking_intensity,
    )
    child_friendly = infer_child_friendly(
        poi=poi,
        tags=tags,
        food_row=food_row,
        indoor_outdoor=indoor_outdoor,
        walking_intensity=walking_intensity,
    )
    elderly_friendly = infer_elderly_friendly(
        poi=poi,
        tags=tags,
        indoor_outdoor=indoor_outdoor,
        walking_intensity=walking_intensity,
        transit_score=transit_score,
    )
    wheelchair_accessible = infer_wheelchair_accessible(
        poi=poi,
        tags=tags,
        indoor_outdoor=indoor_outdoor,
        walking_intensity=walking_intensity,
    )

    maybe_set(updates, "indoor_outdoor", indoor_outdoor, poi.get("indoor_outdoor"), overwrite)
    maybe_set(updates, "walking_intensity", walking_intensity, poi.get("walking_intensity"), overwrite)
    maybe_set(updates, "crowd_level", crowd_level, poi.get("crowd_level"), overwrite)
    maybe_set(updates, "public_transport_score", transit_score, poi.get("public_transport_score"), overwrite)

    maybe_set(updates, "family_friendly", bool_to_int(family_friendly), poi.get("family_friendly"), overwrite)
    maybe_set(updates, "child_friendly", bool_to_int(child_friendly), poi.get("child_friendly"), overwrite)
    maybe_set(updates, "elderly_friendly", bool_to_int(elderly_friendly), poi.get("elderly_friendly"), overwrite)
    maybe_set(updates, "wheelchair_accessible", bool_to_int(wheelchair_accessible), poi.get("wheelchair_accessible"), overwrite)

    extra_tags = derive_extra_tags(
        poi=poi,
        existing_tags=tags,
        food_row=food_row,
        family_friendly=family_friendly,
        child_friendly=child_friendly,
        elderly_friendly=elderly_friendly,
        wheelchair_accessible=wheelchair_accessible,
    )

    return updates, extra_tags


def main():
    parser = argparse.ArgumentParser(
        description="Enrich POI constraint fields for current agent pipeline."
    )
    parser.add_argument("--db-host", default="127.0.0.1")
    parser.add_argument("--db-port", type=int, default=3306)
    parser.add_argument("--db-user", default="root")
    parser.add_argument("--db-password", required=True)
    parser.add_argument("--db-name", default="travel-agent")

    parser.add_argument("--city", default=None, help="optional city name_en filter, e.g. Beijing")
    parser.add_argument("--overwrite-derived", action="store_true", help="overwrite non-null existing values")
    parser.add_argument("--commit", action="store_true", help="actually write to DB")
    args = parser.parse_args()

    conn = get_conn(args)

    try:
        pois = fetch_pois(conn, city_name=args.city)
        tag_map = fetch_tag_map(conn)
        food_map = fetch_food_feature_map(conn)

        q25, q75, q90 = build_review_quantiles(pois)

        print(f"Loaded pois={len(pois)} q25={q25} q75={q75} q90={q90}")

        updated_rows = 0
        tag_upserts = 0

        field_counter = defaultdict(int)
        tag_counter = defaultdict(int)

        for idx, poi in enumerate(pois, start=1):
            updates, extra_tags = enrich_one_poi(
                poi=poi,
                tag_map=tag_map,
                food_map=food_map,
                q25=q25,
                q75=q75,
                q90=q90,
                overwrite=args.overwrite_derived,
            )

            if updates:
                updated_rows += 1
                for k in updates.keys():
                    field_counter[k] += 1

            for t in extra_tags:
                tag_counter[t] += 1

            if args.commit:
                if updates:
                    update_poi_fields(conn, int(poi["id"]), updates)
                if extra_tags:
                    tag_upserts += upsert_tags(conn, int(poi["id"]), extra_tags)

            if idx % 200 == 0:
                print(f"Processed {idx}/{len(pois)} pois...")

        if args.commit:
            conn.commit()
            print("\n[COMMIT DONE]")
        else:
            conn.rollback()
            print("\n[DRY RUN ONLY] No changes committed.")

        print("\n=== FIELD UPDATE COUNTS ===")
        for k in sorted(field_counter.keys()):
            print(f"{k}: {field_counter[k]}")

        print("\n=== TAG UPSERT COUNTS ===")
        for k in sorted(tag_counter.keys()):
            print(f"{k}: {tag_counter[k]}")

        print(f"\nrows_with_updates={updated_rows}")
        print(f"tags_to_upsert={sum(tag_counter.values())}")

    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    main()