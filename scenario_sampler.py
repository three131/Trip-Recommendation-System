# scenario_sampler.py
import random
from datetime import date, timedelta

DEFAULT_CITIES = [
    # (country, city)
    ("China", "Chengdu"),
    ("China", "Beijing"),
    ("China", "Shanghai")
]

HOME_CURRENCIES = ["USD", "EUR", "SGD", "CNY"]
INTERESTS = ["food", "culture", "nature", "shopping", "photography"]
TRAVELER_TYPES = ["solo", "couple", "family", "friends"]
CONSTRAINTS = [
    "None",
    "Vegetarian only",
    "Halal food only",
    "Avoid long walking",
    "Public transport only",
    "Avoid crowded places",
    "Child-friendly activities",
    "Elderly-friendly (slow pace)"
]

BUDGETS = ["$300", "$500", "$800", "$1200"]
DAYS = [2, 3, 4, 5]

def _random_start_date():
    # pick a date within the next 60 days (keeps weather plausible)
    today = date.today()
    offset = random.randint(1, 60)
    return (today + timedelta(days=offset)).isoformat()

def sample_scenario(seed=None):
    if seed is not None:
        random.seed(seed)

    country, city = random.choice(DEFAULT_CITIES)
    days = random.choice(DAYS)
    budget = random.choice(BUDGETS)
    home_currency = random.choice(HOME_CURRENCIES)
    interest = random.choice(INTERESTS)
    traveler = random.choice(TRAVELER_TYPES)

    # 70% single constraint, 20% two constraints, 10% none
    roll = random.random()
    if roll < 0.10:
        constraints = ["None"]
    elif roll < 0.80:
        constraints = [random.choice(CONSTRAINTS)]
    else:
        c1 = random.choice(CONSTRAINTS)
        c2 = random.choice([c for c in CONSTRAINTS if c != c1])
        constraints = [c1, c2]

    # clean constraints
    constraints = [c for c in constraints if c and c != "None"]
    requirements = f"Traveler type: {traveler}. Interests: {interest}. "
    if constraints:
        requirements += "Constraints: " + "; ".join(constraints)
    else:
        requirements += "Constraints: None"

    return {
        "country": country,
        "city": city,
        "home_currency": home_currency,
        "days": str(days),                # keep as string (your main.py uses input strings)
        "budget": budget,                 # keep as string
        "start_date": _random_start_date(),
        "requirements": requirements,
        "meta": {
            "interest": interest,
            "traveler": traveler,
            "constraints": constraints
        }
    }