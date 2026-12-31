from __future__ import annotations

from langsmith import traceable

from .llm import chat_json
from .pii import Entity, find_rule_entities, locate, resolve_overlaps, spread

NER_SYSTEM = """Türkçe metinlerde KVKK kapsamındaki kişisel verileri bulan bir asistansın.
Sadece metinde AYNEN geçen ifadeleri döndür, değiştirme, tahmin etme.
Kişi adı: gerçek kişilerin ad soyadı (şirket, kurum, şehir adı değil).
Adres: mahalle / cadde / sokak / numara içeren açık adres.
JSON: {"kisiler": ["..."], "adresler": ["..."]}"""


@traceable(name="llm_pii_detection")
def llm_entities(text: str) -> list[Entity]:
    data = chat_json(text, NER_SYSTEM)
    people = [str(v) for v in data.get("kisiler", []) if isinstance(v, str)]
    addresses = [str(v) for v in data.get("adresler", []) if isinstance(v, str)]
    found = locate(text, "KISI", people) + locate(text, "ADRES", addresses)
    for name in people:
        parts = name.split()
        if len(parts) >= 2:
            found += locate(text, "KISI", [parts[-1]])
    return found


def detect(text: str, use_llm: bool = True) -> list[Entity]:
    entities = find_rule_entities(text)
    if use_llm:
        entities += spread(text, llm_entities(text))
    rules_first = sorted(entities, key=lambda e: (e.source != "rule", e.start))
    chosen: list[Entity] = []
    for entity in rules_first:
        if any(entity.start < other.end and other.start < entity.end for other in chosen):
            continue
        chosen.append(entity)
    return resolve_overlaps(chosen)
