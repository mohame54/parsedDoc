"""How a generated answer is compared with its reference (used by the generation check, the dataset and the RL
reward; no model needed). The rules are described in train/evaluation/gen_eval.py."""
from __future__ import annotations

import difflib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from typing import Any

ID_KEYS = ("name", "id", "field", "key", "field_id", "table_id", "figure_id", "element_id", "row_id", "label")
SHORT_ANSWER_WORDS = 12

# ---- scoring ----------------------------------------------------------------------------------------

def normalise(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def extract_json(text: str, strict: bool = False) -> Any | None:
    """The first JSON value in a model answer, also when it is wrapped in a code fence or has text around it.
    `strict` (the RL reward) accepts only a bare JSON value, with or without a code fence."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except ValueError:
        if strict:
            return None
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = text.find(opener), text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except ValueError:
                continue
    return None


def extract_text(text: str) -> str:
    """The answer without its code fence."""
    return re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())


GAP = object()                 # a hole left in an aligned list where the model produced no matching item


def record_label(item: Any, index: int) -> str:
    """How a list item is named in a path: its name / id when it has one (so order does not matter), else its index."""
    if isinstance(item, dict):
        for id_key in ID_KEYS:
            if isinstance(item.get(id_key), (str, int)) and str(item[id_key]).strip():
                return f"{id_key}={squash(item[id_key]) or normalise(item[id_key])}"
    return str(index)


def record_labels(items: list) -> list[str]:
    """`record_label` of every item of one list, made unique: a second record with the same id is `id=a#2`, a third
    `id=a#3`. Without this, records that share an id had one path and only the last was scored: the others could be
    left out (or be wrong) for free. Use this, not `record_label`, wherever a whole list is walked."""
    seen: Counter = Counter()
    out = []
    for index, item in enumerate(items):
        label = record_label(item, index)
        seen[label] += 1
        out.append(label if seen[label] == 1 else f"{label}#{seen[label]}")
    return out


def flatten_raw(value: Any, prefix: str = "") -> dict[str, Any]:
    """{path: leaf exactly as it was written} (a number stays a number). Same paths as `flatten`."""
    out: dict[str, Any] = {}
    if value is GAP:
        return out
    if isinstance(value, dict):
        for key, item in value.items():
            out.update(flatten_raw(item, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(value, list):
        for label, item in zip(record_labels(value), value):
            out.update(flatten_raw(item, f"{prefix}[{label}]"))
    else:
        out[prefix] = value
    return out


def flatten(value: Any, prefix: str = "") -> dict[str, str]:
    """{path: normalised leaf}. A list of records is keyed by each record's name / id, so order does not matter."""
    return {path: normalise("" if leaf is None else leaf) for path, leaf in flatten_raw(value, prefix).items()}


def json_kind(value: Any) -> str:
    """The JSON type of a leaf: null, boolean, integer, number, string. A bool is not a number, and `2` (integer) is
    not `2.0` (number): the text of the JSON differs, and so does what a program reading it gets."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    return "string" if isinstance(value, str) else "other"


def schema_literals(schema: Any) -> set[str]:
    """Every string a JSON Schema fixes with `enum` or `const` (the allowed words of a Literal field)."""
    found: set[str] = set()
    if isinstance(schema, dict):
        for key, item in schema.items():
            if key == "enum" and isinstance(item, list):
                found.update(v for v in item if isinstance(v, str))
            elif key == "const" and isinstance(item, str):
                found.add(item)
            else:
                found |= schema_literals(item)
    elif isinstance(schema, list):
        for item in schema:
            found |= schema_literals(item)
    return found


def _f1(predicted: set, reference: set) -> float:
    if not predicted and not reference:
        return 1.0
    hits = len(predicted & reference)
    if not hits:
        return 0.0
    precision, recall = hits / len(predicted), hits / len(reference)
    return 2 * precision * recall / (precision + recall)


SOFT_THRESHOLD = 0.85          # a value at least this similar to the reference earns partial credit
TOKEN_THRESHOLD = 0.5          # ... and so does a value that shares at least this much of its words with it

NULLISH = {"", "null", "none", "n/a", "na", "nan", "nil", "-", "--", "\u2014", "\u2013", "undefined"}
TRUE_WORDS, FALSE_WORDS = {"true", "yes", "y", "ja", "oui", "checked", "1"}, {"false", "no", "n", "nein", "non", "unchecked", "0"}

MONTHS = {}
for _index, _names in enumerate([
        "january jan januar janvier janv", "february feb februar fevrier fevr", "march mar marz mars maerz",
        "april apr avril", "may mai", "june jun juni juin", "july jul juli juillet juil",
        "august aug aout", "september sep sept", "october oct oktober octobre okt",
        "november nov", "december dec dezember decembre dez"], start=1):
    for _name in _names.split():
        MONTHS.setdefault(_name, _index)


def fold(text: Any) -> str:
    """Case-, accent- and width-folded text (`Straße` == `STRASSE`, `é` == `e`, full-width digits are digits)."""
    text = unicodedata.normalize("NFKD", str(text)).casefold()
    return "".join(c for c in text if not unicodedata.combining(c))


def squash(text: Any) -> str:
    """Case, accents, spacing and punctuation removed: `S (238969)` and `S(238969)` are the same value."""
    return re.sub(r"[\W_]+", "", fold(text))


def is_null(text: Any) -> bool:
    return normalise(text) in NULLISH


# What may stand around a number and leave it the same number. Anything else (`AB1234`) makes it not a number.
CURRENCY = (r"(?:us\$|ca\$|au\$|nz\$|hk\$|s\$|r\$|[$€£¥₹₩₽¢]|"
            r"(?:usd|eur|gbp|jpy|cny|chf|cad|aud|nzd|hkd|sgd|inr|egp|sar|aed|myr|zar|rm|rs\.?|dm)(?![a-z]))")


def parse_number(text: Any) -> float | None:
    """A number written the way documents write them: `$1,234.50`, `1.234,50 EUR`, `(12)`, `15%`, `7569000.0`.
    Only a sign, parentheses, a percent sign and a known currency may surround the digits."""
    value = parse_decimal(text)
    return None if value is None else float(value)


def parse_decimal(text: Any) -> Decimal | None:
    """`parse_number` as an exact Decimal: every digit kept, so `5551234567` and `5551234569`, or two 20-digit ids
    that differ in the last digit, are different numbers (a float, compared with a tolerance, made them equal)."""
    s = str(text).replace(" ", " ").strip()
    if not s:
        return None
    negative = s.startswith("(") and s.endswith(")")
    if negative:
        s = s[1:-1].strip()
    s = re.sub(r"(?<=\d)[.,]-{1,2}", "", s)                                # `12,-` is a whole amount
    while True:
        before = s
        if s[:1] in ("-", "−"):
            negative, s = True, s[1:]
        elif s[:1] == "+":
            s = s[1:]
        if len(s) > 1 and s[-1] in ("-", "−"):
            negative, s = True, s[:-1]
        s = re.sub(rf"(?i)^\s*{CURRENCY}\s*", "", s)
        s = re.sub(rf"(?i)\s*(?:{CURRENCY}|%)\s*$", "", s).strip()
        if s == before:
            break
    s = s.replace("'", "")
    if re.fullmatch(r"\d{1,3}(?: \d{3})+(?:[.,]\d+)?", s):
        s = s.replace(" ", "")
    if not re.fullmatch(r"\d[\d.,]*|[.,]\d+", s):
        return None
    if "." in s and "," in s:                                              # the later mark is the decimal point
        point = "." if s.rfind(".") > s.rfind(",") else ","
        s = s.replace("," if point == "." else ".", "").replace(point, ".")
    elif "," in s:
        s = s.replace(",", "") if re.fullmatch(r"\d{1,3}(?:,\d{3})+", s) else s.replace(",", ".")
    elif s.count(".") > 1:
        if not re.fullmatch(r"\d{1,3}(?:\.\d{3})+", s):
            return None
        s = s.replace(".", "")
    try:
        value = Decimal(s)
    except (InvalidOperation, ValueError):
        return None
    return -value if negative else value


def _number_readings(text: Any, value: Decimal) -> list[Decimal]:
    """Every number the text can mean: a single mark before exactly three digits (`1.234`) is a decimal point in one
    country and a thousands separator in another, so both count."""
    digits = re.search(r"(?<![\d.,])[1-9]\d{0,2}[.,]\d{3}(?![\d.,])", str(text))
    if not digits:
        return [value]
    whole = Decimal(re.sub(r"[.,]", "", digits[0]))
    sign = -1 if value < 0 else 1
    return [value, sign * whole, sign * whole.scaleb(-3)]


def _numbers_agree(a: list[Decimal], b: list[Decimal]) -> bool:
    """Exactly the same number (`12.50` = `12.5`). No tolerance: the values come from text, not from arithmetic, and a
    relative one let every digit past the ninth differ."""
    return any(x == y for x in a for y in b)


def _year(text: str) -> int:
    year = int(text)
    return year if len(text) == 4 else (2000 + year if year <= 69 else 1900 + year)


def parse_dates(text: Any) -> list[tuple[int | None, int, int]]:
    """Every (year, month, day) a date string can mean (a day/month order that is not clear gives both). A date
    without a year has `None` for it. Empty when the text is not a date."""
    s = fold(text).strip()
    s = re.sub(r"\b(mon|tue|wed|thu|fri|sat|sun|montag|dienstag|mittwoch|donnerstag|freitag|samstag|sonntag)[a-z]*\.?,?\s*", "", s)
    s = re.sub(r"(?<=\d)(st|nd|rd|th|er|e)\b", "", s)
    s = re.sub(r"[,\s]+", " ", s.replace("\u2013", "-")).strip()
    s = re.sub(r"(?<=\d)\s*([/-])\s*(?=\d)", r"\1", s)              # `7/ 9/ 84` as OCR'd forms spell it
    out: list[tuple[int | None, int, int]] = []

    def add(year, month, day):
        if 1 <= month <= 12 and 1 <= day <= 31 and (year is None or 1000 <= year <= 2999):
            out.append((year, month, day))

    if m := re.fullmatch(r"(\d{4})[-/. ](\d{1,2})[-/. ](\d{1,2})(?:[t ]\d{1,2}:\d{2}.*)?", s):
        add(int(m[1]), int(m[2]), int(m[3]))
    elif m := re.fullmatch(r"(\d{1,2})[-/. ](\d{1,2})[-/. ](\d{4}|\d{2})", s):
        add(_year(m[3]), int(m[2]), int(m[1]))                             # day first (the order outside the US)
        add(_year(m[3]), int(m[1]), int(m[2]))
    elif m := re.fullmatch(r"(\d{4})(\d{2})(\d{2})", s):
        add(int(m[1]), int(m[2]), int(m[3]))
    elif m := re.fullmatch(r"(\d{1,2})\.? ?-?([a-z]+)\.?[ -]?(\d{4}|\d{2})", s):
        if m[2] in MONTHS:
            add(_year(m[3]), MONTHS[m[2]], int(m[1]))
    elif m := re.fullmatch(r"([a-z]+)\.? (\d{1,2}) (\d{4}|\d{2})", s):
        if m[1] in MONTHS:
            add(_year(m[3]), MONTHS[m[1]], int(m[2]))
    elif m := re.fullmatch(r"(\d{1,2})[-/.](\d{1,2})", s):                  # no year: `05-05`
        add(None, int(m[2]), int(m[1]))
        add(None, int(m[1]), int(m[2]))
    elif m := re.fullmatch(r"(\d{1,2})\.? ?([a-z]+)\.?", s):
        if m[2] in MONTHS:
            add(None, MONTHS[m[2]], int(m[1]))
    elif m := re.fullmatch(r"([a-z]+)\.? (\d{1,2})", s):
        if m[1] in MONTHS:
            add(None, MONTHS[m[1]], int(m[2]))
    return out


def parse_time(text: Any) -> int | None:
    """Seconds since midnight for `19:30`, `7:30pm`, `1: 45 P. M.`, `19.30 Uhr`; None when it is not a time."""
    s = re.sub(r"\s+", "", fold(text))
    m = re.fullmatch(r"(\d{1,2})[:.h](\d{2})(?:[:.](\d{2}))?(?:([ap])\.?m\.?)?(?:uhr)?", s)
    if not m:
        return None
    hour, minute, second = int(m[1]), int(m[2]), int(m[3] or 0)
    if m[4]:
        if not 1 <= hour <= 12:
            return None
        hour = hour % 12 + (12 if m[4] == "p" else 0)
    return hour * 3600 + minute * 60 + second if hour < 24 and minute < 60 and second < 60 else None


def _dates_agree(a: list, b: list) -> bool:
    for (ya, ma, da) in a:
        for (yb, mb, db) in b:
            if (ma, da) == (mb, db) and (ya is None or yb is None or ya == yb):
                return True
    return False


def _token_f1(a: str, b: str) -> float:
    """F1 over the words of two strings, order ignored: `Private Stock, Carlton` against `Carlton` is 0.67."""
    x, y = Counter(re.findall(r"\w+", fold(a))), Counter(re.findall(r"\w+", fold(b)))
    hits = sum((x & y).values())
    if not hits:
        return 0.0
    precision, recall = hits / sum(x.values()), hits / sum(y.values())
    return 2 * precision * recall / (precision + recall)


_INTEGER = re.compile(r"[-+]?(?:\d+|\d{1,3}(?:,\d{3})+)")
_WITH_FRACTION = re.compile(r"[-+]?(?:\d+|\d{1,3}(?:,\d{3})+)\.(\d+)")


def integer_written_as_float(predicted: str, reference: str) -> bool:
    """The reference is a whole number written as one (`390`) and the answer is the same number written with a
    fraction (`390.0`, `47.00`): the answer has the wrong type, which is a mismatch (it earns the edit similarity of
    the two texts, not full credit). A fraction of exactly 3 digits (`1.234`) is left alone: it may be a thousands
    separator. The other direction (`12.50` expected, `12.5` given) is the same number and still agrees."""
    ref, pred = str(reference).strip(), str(predicted).strip()
    fraction = _WITH_FRACTION.fullmatch(pred)
    if not (_INTEGER.fullmatch(ref) and fraction and len(fraction.group(1)) != 3):
        return False
    x, y = parse_decimal(pred), parse_decimal(ref)
    return x is not None and y is not None and x == y


def value_credit(predicted: str, reference: str, typed: bool = False) -> float:
    """0..1 for one value. 1 when both mean the same thing: the same text up to case, accents, spacing and
    punctuation, the same number (`7,569,000.00` = `7569000`), the same date (`30/06/2017` = `2017-06-30` =
    `June 30, 2017`), the same time (`7:30pm` = `19:30`), the same yes/no, or both empty (`null` = `` = `N/A`).
    With `typed` (the evaluation; the RL reward does not use it), an integer written as a float (`390` expected,
    `390.0` given) is a type mismatch: it earns the edit similarity of the two texts (0.6), not 1.
    Otherwise the character similarity when it is close (>= SOFT_THRESHOLD), or the word overlap when the value has
    several words and enough of them are right; else 0. A read-off error of one character is not a wrong answer,
    a different value is."""
    if predicted == reference:
        return 1.0
    p_null, r_null = is_null(predicted), is_null(reference)
    if p_null or r_null:
        return 1.0 if p_null and r_null else 0.0
    x, y = parse_decimal(predicted), parse_decimal(reference)
    if x is not None and y is not None:                    # before `squash`, which would drop signs and decimal marks
        if typed and integer_written_as_float(predicted, reference):
            return edit_similarity(predicted, reference)
        return 1.0 if _numbers_agree(_number_readings(predicted, x), _number_readings(reference, y)) else 0.0
    a, b = squash(predicted), squash(reference)
    if a and a == b:
        return 1.0
    if not a or not b:                                                     # only symbols (a checkbox): exact compare
        return 1.0 if normalise(predicted) == normalise(reference) else 0.0
    p_date, r_date = parse_dates(predicted), parse_dates(reference)
    if p_date and r_date:
        return 1.0 if _dates_agree(p_date, r_date) else 0.0
    p_time, r_time = parse_time(predicted), parse_time(reference)
    if p_time is not None and r_time is not None:
        return 1.0 if p_time == r_time or (p_time % 60 == 0 or r_time % 60 == 0) and p_time // 60 == r_time // 60 else 0.0
    p_word, r_word = normalise(predicted), normalise(reference)
    if (p_word in TRUE_WORDS | FALSE_WORDS) and (r_word in TRUE_WORDS | FALSE_WORDS):
        return 1.0 if (p_word in TRUE_WORDS) == (r_word in TRUE_WORDS) else 0.0
    if x is not None or y is not None or p_date or r_date:                 # a number / date against something else
        return 0.0
    credit = 0.0
    ratio = difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
    if ratio >= SOFT_THRESHOLD:
        credit = ratio
    if len(re.findall(r"\w+", reference)) > 1 or len(re.findall(r"\w+", predicted)) > 1:
        overlap = _token_f1(predicted, reference)
        if overlap >= TOKEN_THRESHOLD:
            credit = max(credit, overlap)
    return round(credit, 4)


def _match_values(predicted: dict[str, str], reference: dict[str, str]) -> dict[str, str]:
    """A key the model left out where the reference is null is a correct null, not a miss."""
    filled = dict(predicted)
    for path, value in reference.items():
        if path not in filled and is_null(value):
            filled[path] = ""
    return filled


def _strict_key(value: str) -> str:
    number = parse_decimal(value) if value else None
    return f"#{number.normalize()}" if number is not None else ("" if is_null(value) else value)


def soft_f1(predicted: dict[str, str], reference: dict[str, str]) -> float:
    """F1 over the (path, value) pairs where a value counts by its `value_credit` instead of all or nothing."""
    if not predicted and not reference:
        return 1.0
    credit = sum(value_credit(value, reference[path], typed=True) for path, value in predicted.items() if path in reference)
    if not credit:
        return 0.0
    precision, recall = credit / len(predicted), credit / len(reference)
    return 2 * precision * recall / (precision + recall)


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance (insertions, deletions, substitutions), bit-parallel (Hyyro): fast also for answers of
    thousands of characters, where the textbook table would take seconds."""
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    masks: dict[str, int] = {}
    for index, char in enumerate(b):
        masks[char] = masks.get(char, 0) | (1 << index)
    width = len(b)
    full, last = (1 << width) - 1, 1 << (width - 1)
    plus, minus, distance = full, 0, width
    for char in a:
        eq = masks.get(char, 0)
        xv = eq | minus
        xh = ((((eq & plus) + plus) & full) ^ plus) | eq
        ph = (minus | ~(xh | plus)) & full
        mh = plus & xh
        distance += 1 if ph & last else -1 if mh & last else 0
        ph = ((ph << 1) | 1) & full
        mh = (mh << 1) & full
        plus = (mh | ~(xv | ph)) & full
        minus = ph & xv
    return distance


def edit_similarity(prediction: str, reference: str) -> float:
    """1 - edit distance / the longer length, on the text without spaces and case (indentation is not an error): how
    much of the reference is already there. An answer that lacks only the closing `}` is about 0.99; one that stops
    half way, about 0.5. Used for a JSON answer that does not parse, which then still earns what it wrote."""
    a, b = re.sub(r"\s+", "", prediction).casefold(), re.sub(r"\s+", "", reference).casefold()
    longest = max(len(a), len(b))
    return 1.0 if not longest else round(1 - edit_distance(a, b) / longest, 4)


def score_example(prediction: str, reference: str) -> dict[str, Any]:
    """Metrics of one answer. `kind` says how it was judged; `score` is the number to average. For JSON `score` is
    the tolerant `value_f1` (spacing, punctuation and one-character slips forgiven); `strict_f1` is the exact one."""
    ref_json = extract_json(reference) if reference.lstrip()[:1] in "{[" else None
    if ref_json is not None:
        pred_json = extract_json(prediction)
        valid = pred_json is not None
        if not valid:                           # cut off or malformed: no field can be read, so score how much text is right
            similarity = edit_similarity(extract_text(prediction), reference)
            return {"kind": "json", "json_valid": False, "path_f1": 0.0, "value_f1": 0.0, "strict_f1": 0.0, "_answer": None,
                    "hallucination": 0.0, "similarity": similarity, "scored_by": "edit_distance", "score": similarity}
        ref_pairs = flatten(ref_json)
        pred_pairs = _match_values(flatten(align(pred_json, ref_json)), ref_pairs) if valid else {}
        strict = _f1({(k, "!" + v if integer_written_as_float(v, ref_pairs.get(k, "")) else _strict_key(v))
                      for k, v in pred_pairs.items()},
                     {(k, _strict_key(v)) for k, v in ref_pairs.items()})
        value_f1 = soft_f1(pred_pairs, ref_pairs)
        path_f1 = _f1(set(pred_pairs), set(ref_pairs))
        null_paths = [path for path, value in ref_pairs.items() if is_null(value)]
        invented = sum(1 for path in null_paths if not is_null(pred_pairs.get(path, "")))
        return {"kind": "json", "json_valid": valid, "path_f1": round(path_f1, 4), "value_f1": round(value_f1, 4),
                "strict_f1": round(strict, 4), "_answer": pred_json, "hallucination": round(invented / len(null_paths), 4) if null_paths else 0.0,
                "score": round(value_f1, 4)}
    if len(reference.split()) <= SHORT_ANSWER_WORDS:
        strict = normalise(prediction) == normalise(reference)
        credit = 1.0 if strict else value_credit(prediction, reference, typed=True)     # same number / date / time / spelling
        if credit < 1.0 and not integer_written_as_float(prediction, reference):
            credit = 0.0                                                    # short answers are right or wrong ...
        return {"kind": "short", "exact_match": strict, "score": credit}    # ... except an integer written as a float
    ratio = difflib.SequenceMatcher(None, normalise(prediction), normalise(reference), autojunk=False).ratio()
    return {"kind": "text", "similarity": round(ratio, 4), "score": round(ratio, 4)}


def _has_id(items: list) -> bool:
    return any(isinstance(i, dict) and any(isinstance(i.get(k), (str, int)) and str(i[k]).strip() for k in ID_KEYS)
               for i in items)


def align(predicted: Any, reference: Any) -> Any:
    """The prediction with every list that has no ids (line items, table rows) put in the reference's order: each
    predicted item is paired with the reference item it matches best, so `[b, a]` against `[a, b]` is not wrong.
    Items nothing matches go after the reference's, and a reference item nothing matches leaves a hole."""
    return align_with(predicted, reference)[0]


def align_with(predicted: Any, reference: Any, *parallel: Any) -> tuple[Any, tuple]:
    """`align`, and every tree in `parallel` (same shape as `predicted`: the confidences, the reasons) moved the same
    way, so it stays with its item when a list is reordered. A hole gets None in every parallel tree."""
    if isinstance(predicted, dict) and isinstance(reference, dict):
        out: dict = {}
        outs: list[dict] = [{} for _ in parallel]
        for k, v in predicted.items():
            subs = tuple(p.get(k) if isinstance(p, dict) else None for p in parallel)
            value, subs = align_with(v, reference[k], *subs) if k in reference else (v, subs)
            out[k] = value
            for o, sub in zip(outs, subs):
                o[k] = sub
        return out, tuple(outs)
    if not (isinstance(predicted, list) and isinstance(reference, list)) or not reference or _has_id(reference):
        return predicted, parallel

    def at(i: int) -> tuple:
        return tuple(p[i] if isinstance(p, list) and i < len(p) else None for p in parallel)

    scored = []
    for i, p_item in enumerate(predicted):
        p_flat = flatten(align(p_item, reference[min(i, len(reference) - 1)]))
        for j, r_item in enumerate(reference):
            scored.append((soft_f1(p_flat, flatten(r_item)), -abs(i - j), i, j))
    placed: dict[int, tuple] = {}
    used: set[int] = set()
    for credit, _, i, j in sorted(scored, reverse=True):
        if credit > 0 and i not in used and j not in placed:
            placed[j] = align_with(predicted[i], reference[j], *at(i))
            used.add(i)
    leftover = [align_with(item, reference[0], *at(i)) if isinstance(item, (dict, list)) else (item, at(i))
                for i, item in enumerate(predicted) if i not in used]
    # unmatched predicted items fill the reference's holes in order, then go after it
    hole = (GAP, tuple(None for _ in parallel))
    out = [placed.get(j, hole) for j in range(len(reference))]
    for j in range(len(reference)):
        if out[j] is hole and leftover:
            out[j] = leftover.pop(0)
    items = out + leftover
    return [value for value, _ in items], tuple([subs[n] for _, subs in items] for n in range(len(parallel)))


def schema_from_prompt(prompt: str) -> dict | None:
    """The JSON Schema the prompt asks the answer to follow (the object after `JSON Schema:`), if there is one."""
    marker = prompt.find("JSON Schema:")
    start = prompt.find("{", marker) if marker != -1 else -1
    if start == -1:
        return None
    try:
        return json.JSONDecoder().raw_decode(prompt[start:])[0]
    except ValueError:
        return None


def schema_errors(answer: Any, schema: dict | None) -> int | None:
    """How many ways the answer breaks the schema; None when the schema itself cannot be used (not a valid JSON
    Schema, or the validator fails on it), so a broken schema can be told apart from a perfect answer."""
    from jsonschema import Draft202012Validator
    try:
        Draft202012Validator.check_schema(schema)
        return sum(1 for _ in Draft202012Validator(schema).iter_errors(answer))
    except Exception:
        return None


def schema_score(answer: Any, schema: dict | None) -> float:
    """1.0 when the answer validates against the schema (types, required keys, no extra keys), less for every
    violation. A number written as a string, a missing key or an invented one are all violations. A schema the
    validator cannot read scores 1.0 (the answer is not punished for a data bug; `schema_errors` reports it)."""
    if schema is None:
        return 1.0
    errors = schema_errors(answer, schema)
    if errors is None:
        return 1.0
    return 1.0 if not errors else 1.0 / (1.0 + errors)


# ---- reward for RL training -------------------------------------------------------------------------

# reward = PARSES + SCHEMA * (answer follows the prompt's JSON Schema) + CONTENT * (fields right, minus invention).
# Invalid JSON is 0 (a gate, as in the structured-output RL papers); content carries most of the weight.
PARSES, SCHEMA, CONTENT = 0.05, 0.10, 0.85
HALLUCINATION_PENALTY = 0.5    # taken off for every reference-null field the model filled in, scaled by their share
YEAR_RANGE = (1900, 2035)


def suspicious_reference(reference: str) -> bool:
    """True when a reference value cannot be right (a date in year 2094, a month 13): drop such examples from RL
    training, where the policy would be pushed toward the error. Checks only values that parse as a full date."""
    ref_json = extract_json(reference) if reference.lstrip()[:1] in "{[" else None
    if ref_json is None:
        return False
    for value in flatten(ref_json).values():
        for year, _, _ in parse_dates(value)[:1]:
            if year is not None and not YEAR_RANGE[0] <= year <= YEAR_RANGE[1]:
                return True
    return False


def reward(prediction: str, reference: str, prompt: str | None = None) -> float:
    """Scalar in [0, 1] for RL, built for schema extraction. 0 when the answer is not JSON (or cut off); otherwise
    PARSES + SCHEMA * schema compliance (the schema is read from `prompt` when given) + CONTENT * the tolerant
    field score, minus a penalty for inventing values where the reference is null. Lists without ids (line items,
    rows) are matched by content, not position. Not JSON answers (short, OCR text) score as in `score_example`.
    Keep tracking `strict_f1` next to it: if this rises and strict stays flat, the policy is exploiting the tolerance."""
    result = score_example(prediction, reference)
    answer = result.pop("_answer", None)
    if result["kind"] != "json":
        return float(result["score"])
    if not result["json_valid"] or not isinstance(answer, (dict, list)):
        return 0.0
    content = max(0.0, min(1.0, result["value_f1"] - HALLUCINATION_PENALTY * result["hallucination"]))
    compliance = schema_score(answer, schema_from_prompt(prompt) if prompt else None)
    return round(PARSES + SCHEMA * compliance + CONTENT * content, 4)


def rotation_correct(prediction: str, reference: str, tolerance: float = 10.0) -> float | None:
    """1 or 0: is the reported page rotation within `tolerance` degrees? None when the reference asks for none."""
    from ..examples.answer_format import ROTATION_KEYS

    wanted = extract_json(reference)
    key = next((k for k in ROTATION_KEYS if isinstance(wanted, dict) and isinstance(wanted.get(k), (int, float))), None)
    if key is None:
        return None
    answer = extract_json(prediction)
    try:
        off = (float(answer[key]) - wanted[key]) % 360
    except (KeyError, TypeError, ValueError):
        return 0.0
    return float(min(off, 360 - off) <= tolerance)


def summarise(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean score overall and per task, and the share of JSON answers that parse."""
    by_task: dict[str, list[dict]] = defaultdict(list)
    for row in results:
        by_task[row["task"]].append(row)

    def mean(rows: list[dict], key: str) -> float | None:
        values = [r[key] for r in rows if key in r]
        return round(sum(float(v) for v in values) / len(values), 4) if values else None

    out: dict[str, Any] = {"examples": len(results), "score": mean(results, "score"),
                           "json_valid": mean(results, "json_valid"), "per_task": {}}
    turns = [row["rotation"] for row in results if row.get("rotation") is not None]
    if turns:
        out["rotation_accuracy"], out["rotation_examples"] = round(sum(turns) / len(turns), 4), len(turns)
    for task, rows in sorted(by_task.items()):
        out["per_task"][task] = {"n": len(rows), "score": mean(rows, "score"), "json_valid": mean(rows, "json_valid"),
                                 "path_f1": mean(rows, "path_f1"), "strict_f1": mean(rows, "strict_f1"), "hallucination": mean(rows, "hallucination"), "kind": rows[0]["kind"]}
    return out


# ---- generation -------------------------------------------------------------------------------------
