from local_guard.evalset import build
from local_guard.graph import chunk_text
from local_guard.pii import find_rule_entities, valid_iban, valid_luhn, valid_tckn


def test_generated_values_are_valid():
    docs = build(15)
    assert len({d.doc_id for d in docs}) == 15
    for doc in docs:
        assert all(valid_tckn(v) for v in doc.secrets.get("TCKN", []))
        assert all(valid_iban(v) for v in doc.secrets.get("IBAN", []))
        assert all(valid_luhn(v) for v in doc.secrets.get("KART", []))
        assert doc.fact_answer in doc.text
        assert doc.pii_kind in doc.secrets


def test_rules_find_every_formatted_value():
    for doc in build(10):
        found = {e.text for e in find_rule_entities(doc.text)}
        for kind in ("TCKN", "IBAN", "TELEFON", "EPOSTA"):
            for value in doc.secrets.get(kind, []):
                assert value in found


def test_chunking_keeps_text():
    text = "a" * 500 + "\n\n" + "b" * 500 + "\n\n" + "c" * 10
    chunks = chunk_text(text, size=700)
    assert len(chunks) == 2
    assert "".join(chunks).replace("\n", "") == text.replace("\n", "")
