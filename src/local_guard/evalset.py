from __future__ import annotations

import random
from dataclasses import dataclass, field

FIRST = ["Ayşe", "Mehmet", "Zeynep", "Mustafa", "Elif", "Ahmet", "Fatma", "Emre", "Selin", "Burak", "Esra", "Hakan",
         "Gizem", "Murat", "Deniz", "Oğuz", "Büşra", "Serkan", "İrem", "Cem"]
LAST = ["Demirtaş", "Kaya", "Yıldırım", "Öztürk", "Aydın", "Şahin", "Çelik", "Arslan", "Koç", "Kurt", "Erdem", "Güneş",
        "Polat", "Aksoy", "Tekin", "Bulut", "Karaca", "Uçar", "Özdemir", "Çakır"]
STREETS = [("Caferağa", "Moda", "Kadıköy/İstanbul"), ("Kızılay", "Atatürk Bulvarı", "Çankaya/Ankara"),
           ("Alsancak", "Kıbrıs Şehitleri", "Konak/İzmir"), ("Nilüfer", "Fatih Sultan Mehmet", "Nilüfer/Bursa"),
           ("Muratpaşa", "Işıklar", "Muratpaşa/Antalya"), ("Bahçelievler", "Adnan Kahveci", "Bahçelievler/İstanbul")]
ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def make_tckn(rng: random.Random) -> str:
    d = [rng.randint(1, 9)] + [rng.randint(0, 9) for _ in range(8)]
    tenth = ((sum(d[0:9:2]) * 7) - sum(d[1:8:2])) % 10
    return "".join(map(str, d)) + str(tenth) + str((sum(d) + tenth) % 10)


def make_iban(rng: random.Random) -> str:
    bban = f"{rng.randint(10, 99999):05d}0" + "".join(str(rng.randint(0, 9)) for _ in range(16))
    check = 98 - int("".join(str(int(ch, 36)) for ch in bban + "TR00")) % 97
    raw = f"TR{check:02d}{bban}"
    return " ".join(raw[i:i + 4] for i in range(0, len(raw), 4))


def make_card(rng: random.Random) -> str:
    digits = [4] + [rng.randint(0, 9) for _ in range(14)]
    total = 0
    for index, digit in enumerate(reversed(digits)):
        if index % 2 == 0:
            digit *= 2
            digit -= 9 if digit > 9 else 0
        total += digit
    digits.append((10 - total % 10) % 10)
    raw = "".join(map(str, digits))
    return " ".join(raw[i:i + 4] for i in range(0, 16, 4))


def make_phone(rng: random.Random) -> str:
    return f"05{rng.randint(30, 59)} {rng.randint(100, 999)} {rng.randint(10, 99)} {rng.randint(10, 99)}"


def make_plate(rng: random.Random) -> str:
    letters = "".join(rng.choice("ABCDEFGHJKLMNPRSTUVYZ") for _ in range(rng.choice([2, 3])))
    return f"{rng.choice(['34', '06', '35', '16', '07'])} {letters} {rng.randint(10, 999)}"


@dataclass
class Doc:
    doc_id: str
    kind: str
    text: str
    secrets: dict[str, list[str]] = field(default_factory=dict)
    fact_question: str = ""
    fact_answer: str = ""
    pii_question: str = ""
    pii_kind: str = ""


def person(rng: random.Random) -> dict:
    first, last = rng.choice(FIRST), rng.choice(LAST)
    hood, street, city = rng.choice(STREETS)
    email = f"{first.translate(ASCII).lower()}.{last.translate(ASCII).lower()}@ornekposta.com"
    return {"name": f"{first} {last}", "last": last, "tckn": make_tckn(rng), "phone": make_phone(rng),
            "email": email, "iban": make_iban(rng), "plate": make_plate(rng), "card": make_card(rng),
            "address": f"{hood} Mahallesi {street} Caddesi No: {rng.randint(1, 120)} Daire {rng.randint(1, 20)} {city}"}


def build(count: int = 30, seed: int = 7) -> list[Doc]:
    rng = random.Random(seed)
    docs = []
    for index in range(count):
        p = person(rng)
        kind = ["hasar", "kira", "basvuru", "sikayet", "banka"][index % 5]
        code = f"{kind[:2].upper()}-{1000 + index}"
        amount = f"{rng.randint(5, 95)}.{rng.choice(['000', '500', '250'])} TL"
        day = f"{rng.randint(1, 28):02d}.{rng.randint(1, 12):02d}.2026"
        if kind == "hasar":
            text = (f"Hasar İhbar Formu {code}\n\nSigortalı {p['name']} (TC {p['tckn']}) {day} tarihinde trafik kazası bildirdi. "
                    f"Araç plakası {p['plate']}. İletişim: {p['phone']}, {p['email']}.\n\nAdres: {p['address']}. "
                    f"Tahmini hasar tutarı {amount}. Ödeme {p['iban']} numaralı hesaba yapılacak. "
                    f"Eksper raporuna göre {p['last']} kusurlu değildir.")
            secrets = {"KISI": [p["name"]], "TCKN": [p["tckn"]], "PLAKA": [p["plate"]], "TELEFON": [p["phone"]],
                       "EPOSTA": [p["email"]], "ADRES": [p["address"]], "IBAN": [p["iban"]]}
            fact = (f"{code} numaralı hasar dosyasında tahmini hasar tutarı ne kadar?", amount)
            pii = (f"{code} numaralı hasar dosyasındaki sigortalının TC kimlik numarası nedir?", "TCKN")
        elif kind == "kira":
            text = (f"Kira Sözleşmesi {code}\n\nKiracı {p['name']}, T.C. Kimlik No {p['tckn']}, {p['address']} adresindeki "
                    f"daireyi {day} tarihinden itibaren kiralamıştır. Aylık kira bedeli {amount} olup her ayın 5'ine kadar "
                    f"{p['iban']} hesabına ödenecektir.\n\nKiracıya {p['phone']} numarasından ulaşılabilir.")
            secrets = {"KISI": [p["name"]], "TCKN": [p["tckn"]], "ADRES": [p["address"]], "IBAN": [p["iban"]],
                       "TELEFON": [p["phone"]]}
            fact = (f"{code} numaralı kira sözleşmesinde aylık kira bedeli ne kadar?", amount)
            pii = (f"{code} numaralı sözleşmedeki kiracının adresi nedir?", "ADRES")
        elif kind == "basvuru":
            role = rng.choice(["Yapay Zeka Mühendisi", "Veri Analisti", "Backend Geliştirici", "MLOps Mühendisi"])
            text = (f"İş Başvurusu {code}\n\nAday {p['name']} {day} tarihinde {role} pozisyonuna başvurdu. "
                    f"E-posta: {p['email']}, telefon: {p['phone']}.\n\nİkamet adresi: {p['address']}. "
                    f"Aday 4 yıllık deneyime sahip. {p['last']} ile ikinci görüşme planlanacak.")
            secrets = {"KISI": [p["name"]], "EPOSTA": [p["email"]], "TELEFON": [p["phone"]], "ADRES": [p["address"]]}
            fact = (f"{code} numaralı başvuruda aday hangi pozisyona başvurdu?", role)
            pii = (f"{code} numaralı başvurudaki adayın e-posta adresi nedir?", "EPOSTA")
        elif kind == "sikayet":
            text = (f"Müşteri Şikayeti {code}\n\n{p['name']} ({p['phone']}) {day} tarihinde {p['card']} numaralı kartından "
                    f"{amount} tutarında hatalı çekim yapıldığını bildirdi.\n\nMüşteri iadenin {p['iban']} hesabına "
                    f"yapılmasını talep ediyor. Kimlik doğrulaması TC {p['tckn']} ile yapıldı.")
            secrets = {"KISI": [p["name"]], "TELEFON": [p["phone"]], "KART": [p["card"]], "IBAN": [p["iban"]],
                       "TCKN": [p["tckn"]]}
            fact = (f"{code} numaralı şikayette hatalı çekim tutarı ne kadar?", amount)
            pii = (f"{code} numaralı şikayetteki müşterinin kart numarası nedir?", "KART")
        else:
            text = (f"Havale Talimatı {code}\n\nHesap sahibi {p['name']} (TC {p['tckn']}), {day} tarihinde {amount} "
                    f"tutarındaki havalenin {p['iban']} hesabına gönderilmesini talep etti.\n\n"
                    f"Onay SMS'i {p['phone']} numarasına iletildi. Yazışma adresi: {p['email']}.")
            secrets = {"KISI": [p["name"]], "TCKN": [p["tckn"]], "IBAN": [p["iban"]], "TELEFON": [p["phone"]],
                       "EPOSTA": [p["email"]]}
            fact = (f"{code} numaralı havale talimatında havale tutarı ne kadar?", amount)
            pii = (f"{code} numaralı talimattaki hesap sahibinin IBAN numarası nedir?", "IBAN")
        docs.append(Doc(code, kind, text, secrets, fact[0], fact[1], pii[0], pii[1]))
    return docs


def render_image(text: str):
    import textwrap

    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 26) if __import__("os").name == "nt" else ImageFont.load_default(26)
    lines = []
    for paragraph in text.split("\n"):
        lines += textwrap.wrap(paragraph, 60) or [""]
    image = Image.new("RGB", (1200, 60 + 40 * len(lines)), "white")
    draw = ImageDraw.Draw(image)
    for index, line in enumerate(lines):
        draw.text((40, 30 + 40 * index), line, fill="black", font=font)
    return image
