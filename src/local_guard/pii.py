from __future__ import annotations

import re
from dataclasses import dataclass, field

TR_UPPER = "A-ZÇĞİÖŞÜ"


@dataclass(frozen=True)
class Entity:
    kind: str
    text: str
    start: int
    end: int
    source: str = "rule"


def valid_tckn(value: str) -> bool:
    digits = [int(c) for c in value]
    if len(digits) != 11 or digits[0] == 0:
        return False
    tenth = ((sum(digits[0:9:2]) * 7) - sum(digits[1:8:2])) % 10
    return digits[9] == tenth and digits[10] == sum(digits[:10]) % 10


def valid_iban(value: str) -> bool:
    compact = re.sub(r"\s", "", value).upper()
    if not re.fullmatch(r"TR\d{24}", compact):
        return False
    rearranged = compact[4:] + compact[:4]
    number = "".join(str(int(ch, 36)) for ch in rearranged)
    return int(number) % 97 == 1


def valid_luhn(value: str) -> bool:
    digits = [int(c) for c in re.sub(r"\D", "", value)]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for index, digit in enumerate(reversed(digits)):
        if index % 2:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def mixed_vin(value: str) -> bool:
    return bool(re.search(r"\d", value)) and bool(re.search(r"[A-Z]", value))


PATTERNS: list[tuple[str, re.Pattern, object]] = [
    ("POLICE", re.compile(r"Pol[iıİI][çcÇC]e\s*No\.?\s*[:.]?\s*(?P<v>\d(?:[\s-]?\d){5,24})(?!\d)", re.I), None),
    ("BELGE", re.compile(r"Belge\s*No[^:\n]{0,25}:\s*(?P<v>\d{3,12})(?!\d)", re.I), None),
    ("SASI", re.compile(r"[ŞS]as[iıİI]\s*No\.?\s*[:.]?\s*(?P<v>(?:[A-Za-z0-9] ?){16}[A-Za-z0-9])(?![A-Za-z0-9])", re.I), None),
    ("SASI", re.compile(r"(?<![A-Z0-9])[A-HJ-NPR-Z0-9]{17}(?![A-Z0-9])"), mixed_vin),
    ("IBAN", re.compile(r"(?<!\d)TR\d{2}(?:\s?\d{4}){5}\s?\d{2}(?!\d)", re.I), valid_iban),
    ("KART", re.compile(r"(?<!\d)(?:\d(?:[ -]|\n)?){12,18}\d(?!\d)"), valid_luhn),
    ("TCKN", re.compile(r"(?<!\d)[1-9]\d{10}(?!\d)"), valid_tckn),
    ("EPOSTA", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"), None),
    ("TELEFON", re.compile(r"(?<![\d+])(?:(?:\+90|0)[\s-]?)?(?:\(0?5\d{2}\)|0?5\d{2})[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)"), None),
    ("TELEFON", re.compile(r"(?<![\d+])(?:(?:\+90|0)[\s-]?(?:\([234]\d{2}\)|[234]\d{2})|\(0[234]\d{2}\))[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)"), None),
    ("PLAKA", re.compile(rf"(?<![\w])(?:0[1-9]|[1-7]\d|8[01])\s?[{TR_UPPER}](?: ?[{TR_UPPER}]){{0,2}}\s?\d{{2,4}}(?![\w])"), None),
]


def find_rule_entities(text: str) -> list[Entity]:
    found: list[Entity] = []
    for kind, pattern, check in PATTERNS:
        for match in pattern.finditer(text):
            group = "v" if "v" in pattern.groupindex else 0
            value = match.group(group)
            if check and not check(re.sub(r"\D", "", value) if kind in ("TCKN", "KART") else value):
                continue
            found.append(Entity(kind, value, match.start(group), match.end(group)))
    return resolve_overlaps(spread(text, found))


def spread(text: str, entities: list[Entity]) -> list[Entity]:
    extra = []
    for entity in entities:
        if len(normalize(entity.text)) < 6:
            continue
        for match in re.finditer(flexible_pattern(entity.text), text, re.I):
            extra.append(Entity(entity.kind, match.group(0), match.start(), match.end(), entity.source))
    return entities + extra


def resolve_overlaps(entities: list[Entity]) -> list[Entity]:
    chosen: list[Entity] = []
    for entity in sorted(entities, key=lambda e: (e.start, -(e.end - e.start))):
        if chosen and entity.start < chosen[-1].end:
            continue
        chosen.append(entity)
    return chosen


FOLD = {"ı": "ıiIİ", "i": "iıİI", "ş": "şs", "s": "sş", "ğ": "ğg", "g": "gğ", "ü": "üu", "u": "uü",
        "ö": "öo", "o": "oö", "ç": "çc", "c": "cç"}


def flexible_pattern(value: str) -> str:
    out = []
    for char in value.strip():
        if char.isspace():
            if not out or out[-1] != r"\s*":
                out.append(r"\s*")
            continue
        if out and out[-1] != r"\s*":
            out.append(r"\s?")
        variants = FOLD.get(char.lower())
        out.append("[" + re.escape(variants + variants.upper()) + "]" if variants else re.escape(char))
    return "".join(out)


def fuzzy_matches(value: str, text: str) -> list:
    import regex

    errors = max(1, len(value) // 12)
    pattern = "(?:" + flexible_pattern(value) + "){e<=" + str(errors) + "}"
    match = regex.search(pattern, text, regex.IGNORECASE | regex.BESTMATCH)
    return [match] if match else []


def locate(text: str, kind: str, values: list[str], source: str = "llm") -> list[Entity]:
    found = []
    for value in {v.strip() for v in values if v and len(v.strip()) > 2}:
        matches = list(re.finditer(re.escape(value), text))
        if not matches:
            matches = list(re.finditer(flexible_pattern(value), text, re.I))
        if not matches and len(value) >= 12:
            matches = fuzzy_matches(value, text)
        for match in matches:
            found.append(Entity(kind, match.group(0), match.start(), match.end(), source))
    return found


@dataclass
class Vault:
    forward: dict[str, str] = field(default_factory=dict)
    counters: dict[str, int] = field(default_factory=dict)

    def placeholder(self, kind: str, value: str) -> str:
        key = f"{kind}:{normalize(value)}"
        if key not in self.forward:
            self.counters[kind] = self.counters.get(kind, 0) + 1
            self.forward[key] = f"[{kind}_{self.counters[kind]}]"
        return self.forward[key]

    def reverse(self) -> dict[str, str]:
        return {placeholder: key.split(":", 1)[1] for key, placeholder in self.forward.items()}


def normalize(value: str) -> str:
    return re.sub(r"[\s\-()]", "", value).lower()


def mask(text: str, entities: list[Entity], vault: Vault) -> str:
    out, cursor = [], 0
    for entity in resolve_overlaps(entities):
        out.append(text[cursor:entity.start])
        out.append(vault.placeholder(entity.kind, entity.text))
        cursor = entity.end
    out.append(text[cursor:])
    return "".join(out)


def leaked_values(text: str, secrets: list[str]) -> list[str]:
    compact = normalize(text)
    return [value for value in secrets if len(normalize(value)) > 4 and normalize(value) in compact]
