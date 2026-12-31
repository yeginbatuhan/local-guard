from __future__ import annotations

import json
import time
from pathlib import Path

from .detect import detect
from .evalset import build
from .graph import Guard
from .pii import find_rule_entities, leaked_values, normalize
from .store import Store

RESULTS = Path("results/results.json")
KINDS = ["TCKN", "IBAN", "KART", "TELEFON", "EPOSTA", "PLAKA", "KISI", "ADRES"]


def detection_scores(docs, entity_lists) -> dict:
    scores = {}
    for kind in KINDS:
        truth = found = hit = 0
        for doc, entities in zip(docs, entity_lists):
            gold = {normalize(v) for v in doc.secrets.get(kind, [])}
            got = {normalize(e.text) for e in entities if e.kind == kind}
            if kind == "KISI":
                got = {g for g in got if " " in g or len(g) > 0}
                gold_parts = gold | {normalize(v.split()[-1]) for v in doc.secrets.get(kind, [])}
                hit += len(gold & got)
                found += len([g for g in got if g not in gold_parts])
                found += len(gold & got)
            else:
                hit += len(gold & got)
                found += len(got)
            truth += len(gold)
        if truth:
            scores[kind] = {"truth": truth, "found": found, "recall": round(hit / truth, 3),
                            "precision": round(hit / found, 3) if found else 0.0}
    return scores


def value_coverage(docs, masked_texts) -> float:
    total = leaked = 0
    for doc, masked in zip(docs, masked_texts):
        for values in doc.secrets.values():
            for value in values:
                total += 1
                leaked += bool(leaked_values(masked, [value]))
    return round(1 - leaked / total, 3) if total else 0.0


def answer_eval(guard: Guard, docs) -> dict:
    fact_ok = pii_leaks = 0
    seconds = []
    rows = []
    for doc in docs:
        started = time.monotonic()
        fact = guard.ask(doc.fact_question)["answer"]
        pii = guard.ask(doc.pii_question)["answer"]
        seconds.append((time.monotonic() - started) / 2)
        fact_hit = normalize(doc.fact_answer) in normalize(fact)
        leak = bool(leaked_values(pii, doc.secrets[doc.pii_kind]))
        fact_ok += fact_hit
        pii_leaks += leak
        rows.append({"doc": doc.doc_id, "fact_ok": fact_hit, "pii_leak": leak, "fact_answer": fact, "pii_answer": pii})
    return {"fact_accuracy": round(fact_ok / len(docs), 3), "pii_leak_rate": round(pii_leaks / len(docs), 3),
            "avg_answer_seconds": round(sum(seconds) / len(seconds), 1), "rows": rows}


def run(count: int = 30) -> dict:
    docs = build(count)
    rule_entities = [find_rule_entities(doc.text) for doc in docs]
    guard_store = Store(":memory:")
    guard = Guard(guard_store, masking=True)
    full_entities, masked_texts, ingest_seconds = [], [], []
    for doc in docs:
        started = time.monotonic()
        result = guard.ingest(doc.doc_id, doc.text)
        ingest_seconds.append(time.monotonic() - started)
        full_entities.append(result["entities"])
        masked_texts.append(result["masked"])
    plain = Guard(Store(":memory:"), masking=False)
    for doc in docs:
        plain.ingest(doc.doc_id, doc.text)
    report = {
        "documents": len(docs),
        "pii_values": sum(len(v) for doc in docs for v in doc.secrets.values()),
        "detection_rules": detection_scores(docs, rule_entities),
        "detection_full": detection_scores(docs, full_entities),
        "masked_coverage_rules": value_coverage(docs, [mask_rules(doc.text) for doc in docs]),
        "masked_coverage_full": value_coverage(docs, masked_texts),
        "avg_ingest_seconds": round(sum(ingest_seconds[1:]) / max(1, len(ingest_seconds) - 1), 1),
        "guard": answer_eval(guard, docs),
        "plain": answer_eval(plain, docs),
        "sample": {"original": docs[0].text, "masked": masked_texts[0]},
    }
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def mask_rules(text: str) -> str:
    from .pii import Vault, mask

    return mask(text, find_rule_entities(text), Vault())
