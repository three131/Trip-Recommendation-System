# cache_store.py
# Very small in-memory cache to avoid repeated API calls in batch mode.

CACHE = {
    "country_info": {},  # key: country_name_lower -> (country_info_text, currency_code)
    "weather": {},       # key: city_lower -> weather_text
    "fx": {}             # key: (home, target) -> exchange_rate_text
}