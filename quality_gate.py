import hashlib
import re


def _normalize_text(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def make_hash(s: str) -> str:
    return hashlib.sha256(_normalize_text(s).encode("utf-8")).hexdigest()


def _contains_markdown_noise(text: str) -> bool:
    """
    Reject markdown-heavy base_model.
    """
    if not text:
        return True

    markdown_patterns = [
        r"\*\*",     # bold
        r"```",      # code block
        r"^#",       # markdown header
        r"\|.*\|",   # markdown table
    ]

    for pattern in markdown_patterns:
        if re.search(pattern, text, flags=re.MULTILINE):
            return True
    return False


def _parse_budget_from_input(input_text: str):
    """
    Parse budget from input like:
    Budget: 800 EUR
    Budget: 500 SGD
    Budget: $800 (EUR)   <- old format still partially supported

    Returns:
        (amount: float or None, currency: str or None)
    """
    if not input_text:
        return None, None

    # Preferred new format: Budget: 800 EUR
    m = re.search(r"Budget:\s*([0-9]+(?:\.[0-9]+)?)\s*([A-Z]{3})", input_text)
    if m:
        return float(m.group(1)), m.group(2)

    # Backward-compatible format: Budget: $800 (EUR)
    m = re.search(r"Budget:\s*\$?\s*([0-9]+(?:\.[0-9]+)?)\s*\(([A-Z]{3})\)", input_text)
    if m:
        return float(m.group(1)), m.group(2)

    return None, None


def _parse_total_budget_from_output(output_text: str, target_currency: str = None):
    """
    Try to parse total estimated budget from output.

    Supports examples:
    - TOTAL: CNY 1460
    - Total for 5 Days: 1720 CNY
    - Total in EUR: 215.43 EUR
    - TOTAL: 2,030 CNY
    - Total: $367
    """
    if not output_text:
        return None, None

    text = output_text.replace(",", "")

    patterns = []

    # Prefer target currency if known
    if target_currency:
        patterns.extend([
            rf"TOTAL\s*:\s*{target_currency}\s*([0-9]+(?:\.[0-9]+)?)",
            rf"Total(?: for \d+ Days)?\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*{target_currency}",
            rf"Total in {target_currency}\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*{target_currency}",
        ])

    # Generic patterns
    patterns.extend([
        r"TOTAL\s*:\s*([A-Z]{3})\s*([0-9]+(?:\.[0-9]+)?)",
        r"Total(?: for \d+ Days)?\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*([A-Z]{3})",
        r"Total in ([A-Z]{3})\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*\1",
        r"TOTAL\s*:\s*\$([0-9]+(?:\.[0-9]+)?)",
        r"Total\s*:\s*\$([0-9]+(?:\.[0-9]+)?)",
    ])

    for p in patterns:
        m = re.search(p, text, flags=re.IGNORECASE)
        if not m:
            continue

        if target_currency and len(m.groups()) == 1:
            return float(m.group(1)), target_currency

        if len(m.groups()) == 2:
            g1, g2 = m.group(1), m.group(2)

            # Case: TOTAL: CNY 1460
            if re.fullmatch(r"[A-Z]{3}", g1, flags=re.IGNORECASE):
                return float(g2), g1.upper()

            # Case: Total for 5 Days: 1720 CNY
            if re.fullmatch(r"[A-Z]{3}", g2, flags=re.IGNORECASE):
                return float(g1), g2.upper()

        if len(m.groups()) == 1:
            # Dollar total with unknown exact currency, assume USD
            return float(m.group(1)), "USD"

    return None, None


def _constraint_satisfied(input_text: str, output_text: str):
    """
    Weak keyword-based constraint checking.
    Returns (ok: bool, reason: str)
    """
    if not input_text or not output_text:
        return True, "no_constraint_check"

    input_lower = input_text.lower()
    out = output_text.lower()

    checks = [
        (
            "vegetarian only",
            ["vegetarian", "vegan"],
            "missing_vegetarian_signal"
        ),
        (
            "halal food only",
            ["halal"],
            "missing_halal_signal"
        ),
        (
            "public transport only",
            ["metro", "bus", "subway", "public transport", "train"],
            "missing_public_transport_signal"
        ),
        (
            "avoid crowded places",
            ["less crowded", "quiet", "off-peak", "avoid peak", "peaceful"],
            "missing_avoid_crowded_signal"
        ),
        (
            "child-friendly activities",
            ["family", "kids", "child", "panda", "park"],
            "missing_child_friendly_signal"
        ),
        (
            "elderly-friendly",
            ["slow pace", "relax", "easy", "gentle", "short walk", "minimal walking"],
            "missing_elderly_friendly_signal"
        ),
        (
            "avoid long walking",
            ["taxi", "metro", "bus", "short ride", "minimal walking"],
            "missing_avoid_long_walking_signal"
        ),
    ]

    for trigger, keywords, reason in checks:
        if trigger in input_lower:
            if not any(k in out for k in keywords):
                return False, reason

    return True, "ok"


def is_valid_itinerary(output_text: str, input_text: str = "", strict_budget: bool = False):
    """
    Enhanced quality gate.

    Returns:
        (ok, reason)

    Checks:
    - minimum length
    - must contain DAY 1
    - must contain TOTAL ESTIMATED BUDGET or equivalent
    - reject markdown-heavy noise
    - maximum length
    - optional budget sanity check
    - weak constraint satisfaction
    """
    if not output_text or len(output_text.strip()) < 200:
        return False, "too_short"

    t = output_text.lower()

    if "day 1" not in t and "day1" not in t:
        return False, "missing_day1"

    if "total estimated budget" not in t and "total:" not in t:
        return False, "missing_total_budget"

    if len(output_text) > 6000:
        return False, "too_long"

    if _contains_markdown_noise(output_text):
        return False, "markdown_noise"

    # Weak constraint check
    ok_constraint, reason_constraint = _constraint_satisfied(input_text, output_text)
    if not ok_constraint:
        return False, reason_constraint

    # Budget check
    budget_amount, budget_currency = _parse_budget_from_input(input_text)
    total_amount, total_currency = _parse_total_budget_from_output(output_text, budget_currency)

    if budget_amount is not None and total_amount is not None and budget_currency is not None and total_currency is not None:
        if budget_currency == total_currency:
            # Allow a little tolerance: 10%
            if total_amount > budget_amount * 1.10:
                return False, "budget_exceeded"

    # Optional strict mode: if input had budget but output failed to provide parseable total
    if strict_budget and budget_amount is not None and total_amount is None:
        return False, "budget_not_parseable"

    return True, "ok"


class Deduper:
    """
    Deduplicate by hashing instruction + input + output.
    """
    def __init__(self):
        self.seen = set()

    def is_duplicate(self, instruction: str, input_text: str, output: str) -> bool:
        h = make_hash((instruction or "") + "\n---\n" + (input_text or "") + "\n---\n" + (output or ""))
        if h in self.seen:
            return True
        self.seen.add(h)
        return False