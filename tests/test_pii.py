from local_guard.pii import Vault, find_rule_entities, leaked_values, mask, valid_iban, valid_luhn, valid_tckn


def make_tckn(first9: str) -> str:
    d = [int(c) for c in first9]
    tenth = ((sum(d[0:9:2]) * 7) - sum(d[1:8:2])) % 10
    eleventh = (sum(d) + tenth) % 10
    return first9 + str(tenth) + str(eleventh)


def test_tckn_checksum():
    good = make_tckn("123456789")
    assert valid_tckn(good)
    assert not valid_tckn(good[:-1] + str((int(good[-1]) + 1) % 10))
    assert not valid_tckn("01234567890")


def test_iban_and_card():
    assert valid_iban("TR33 0006 1005 1978 6457 8413 26")
    assert not valid_iban("TR33 0006 1005 1978 6457 8413 27")
    assert valid_luhn("4111 1111 1111 1111")
    assert not valid_luhn("4111 1111 1111 1112")


def test_rule_entities_and_mask():
    tckn = make_tckn("234567891")
    text = (f"Sigortalı TC {tckn}, tel 0532 123 45 67, e-posta ali.kaya@ornek.com, "
            "IBAN TR33 0006 1005 1978 6457 8413 26, plaka 34 ABC 123. Poliçe no 12345678901.")
    kinds = [e.kind for e in find_rule_entities(text)]
    assert kinds == ["TCKN", "TELEFON", "EPOSTA", "IBAN", "PLAKA", "POLICE"]
    vault = Vault()
    masked = mask(text, find_rule_entities(text), vault)
    assert tckn not in masked and "[TCKN_1]" in masked and "[IBAN_1]" in masked
    assert "12345678901" not in masked and "[POLICE_1]" in masked


def test_vault_is_consistent():
    vault = Vault()
    assert vault.placeholder("TELEFON", "0532 123 45 67") == vault.placeholder("TELEFON", "05321234567")
    assert vault.placeholder("TELEFON", "0533 000 00 00") == "[TELEFON_2]"


def test_leak_detection_ignores_spacing():
    assert leaked_values("numarası 0532-123-45-67 olarak", ["0532 123 45 67"]) == ["0532 123 45 67"]
    assert leaked_values("[TELEFON_1]", ["0532 123 45 67"]) == []


def test_phone_formats():
    from local_guard.pii import find_rule_entities

    for phone in ["0532 418 77 21", "+90 532 418 77 21", "05324187721", "0 (312) 444 55 66", "(0312) 444 55 66",
                  "0212-444-55-66", "+90 (216) 444 55 66", "0 532 418 77 21"]:
        found = [e.text for e in find_rule_entities(f"Tel: {phone}.") if e.kind == "TELEFON"]
        assert found == [phone], phone
    assert not [e for e in find_rule_entities("Sipariş 1234567890 tamam") if e.kind == "TELEFON"]


def test_form_numbers_and_glued_plates():
    text = ("Sasi No:WDBAB12C NX4012345\nSurucu Belge No.Ve Sinif:204518 B\nPolice No.:900123456789012\n"
            "Plaka: 06 TRK 482\nKAVSAKTAN06TRK482ARACIMLA")
    found = {(e.kind, e.text) for e in find_rule_entities(text)}
    assert ("SASI", "WDBAB12C NX4012345") in found
    assert ("BELGE", "204518") in found
    assert ("POLICE", "900123456789012") in found
    assert ("PLAKA", "06TRK482") in found
