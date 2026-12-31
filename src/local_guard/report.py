from __future__ import annotations

import json
from html import escape
from importlib import resources
from pathlib import Path

from .evalset import FIRST

RESULTS = Path("results/results.json")
README = Path("README.md")
PAGE = Path("docs/index.html")
CARD = Path("docs/card.html")
START, END = "<!-- results:start -->", "<!-- results:end -->"
GRAPH_START, GRAPH_END = "<!-- graph:start -->", "<!-- graph:end -->"
LABELS = {"TCKN": "TC kimlik", "IBAN": "IBAN", "KART": "Kart no", "TELEFON": "Telefon", "EPOSTA": "E-posta",
          "PLAKA": "Plaka", "KISI": "Kişi adı", "ADRES": "Adres",
          "SASI": "Şasi no", "POLICE": "Poliçe no", "BELGE": "Belge no"}
EXTRA_NAMES = ["Ali", "Veli", "Hasan", "Hüseyin", "İbrahim", "Yusuf", "Ömer", "Can", "Ece", "Merve", "Kübra", "Sena",
               "Hatice", "Emine", "Şeyma", "Özge", "Tuğba", "Gökhan", "Onur", "Kerem", "Barış", "Tolga", "Umut",
               "Volkan", "Sinem", "Derya", "Ebru", "Nur", "Batuhan", "Berk", "Eren", "Kaan", "Arda", "Yasemin"]
SAMPLE_TEXT = ("Hasar İhbar Formu HA-2041\n\nSigortalı Merve Aksoy (TC 10000000146) 12.11.2026 tarihinde kaza bildirdi. "
               "Araç plakası 34 KLM 482. İletişim: 0532 418 77 21, merve.aksoy@ornek.com.\n\nTahmini hasar tutarı 48.500 TL. "
               "Ödeme TR33 0006 1005 1978 6457 8413 26 numaralı hesaba yapılacak. Kart: 4111 1111 1111 1111.")


def pct(value: float) -> str:
    return f"%{round(value * 100)}"


def pct_en(value: float) -> str:
    return f"{round(value * 100)}%"


def load() -> dict:
    return json.loads(RESULTS.read_text(encoding="utf-8"))


def detection_rows(report: dict) -> list[tuple[str, dict, dict]]:
    return [(kind, report["detection_rules"].get(kind, {}), report["detection_full"][kind])
            for kind in report["detection_full"]]


def detection_html(report: dict) -> str:
    rows = "".join(
        f"<tr><td>{LABELS[kind]}</td><td class='n'>{full['truth']}</td><td class='n'>{pct(rules.get('recall', 0))}</td>"
        f"<td class='n'><b>{pct(full['recall'])}</b></td><td class='n'>{pct(full['precision'])}</td></tr>"
        for kind, rules, full in detection_rows(report))
    return ("<table><thead><tr><th>Tür</th><th>Adet</th><th>Sadece kurallar</th><th>Kurallar + yerel LLM</th>"
            "<th>Kesinlik</th></tr></thead><tbody>" + rows + "</tbody></table>")


def detection_markdown(report: dict) -> str:
    lines = ["| Type | Count | Rules only (recall) | Rules + local LLM (recall) | Precision |", "|---|---:|---:|---:|---:|"]
    for kind, rules, full in detection_rows(report):
        lines.append(f"| {kind} | {full['truth']} | {pct_en(rules.get('recall', 0))} | **{pct_en(full['recall'])}** | {pct_en(full['precision'])} |")
    return "\n".join(lines)


def big_html(report: dict) -> str:
    plain, guard = report["plain"], report["guard"]
    return (f"<div><small>Kişisel veri isteyen sorularda ham verinin cevaba sızması</small>"
            f"<b><span class='bad'>{pct(plain['pii_leak_rate'])}</span> → <span class='good'>{pct(guard['pii_leak_rate'])}</span></b>"
            f"<small>maskesiz RAG → Local-Guard</small></div>"
            f"<div><small>Normal sorularda doğru cevap</small><b>{pct(plain['fact_accuracy'])} → {pct(guard['fact_accuracy'])}</b>"
            f"<small>maskeleme işe yararlığı düşürdü mü?</small></div>"
            + image_big(report) +
            f"<div><small>İndekse ham giren kişisel veri</small><b>{pct(1 - report['masked_coverage_full'])}</b>"
            f"<small>{report['pii_values']} değerin {round(report['pii_values'] * report['masked_coverage_full'])} tanesi maskelendi</small></div>"
            f"<div><small>Ortalama süre (RTX 4070)</small><b>{report['avg_ingest_seconds']} sn / {report['guard']['avg_answer_seconds']} sn</b>"
            f"<small>belge ekleme / soru cevaplama</small></div>")


def image_big(report: dict) -> str:
    image = report.get("image")
    if not image:
        return ""
    return (f"<div><small>Taranmış belge görsellerinde kapatılan kişisel veri</small><b class='good'>{pct(image['covered_image_hidden'])}</b>"
            f"<small>{image['values']} değer · kapatılmış görsel OCR ile yeniden okunarak ölçüldü · {image['avg_seconds']} sn/görsel · "
            f"cevap bilgisi (ör. tutar) okunabilir kaldı: {pct(image['fact_still_readable'])}</small></div>")


def limits() -> list[str]:
    return ["Test seti sentetik: 30 belge, 5 tür (hasar ihbarı, kira sözleşmesi, iş başvurusu, müşteri şikayeti, havale talimatı). "
            "Kurallar standart formatları yakalıyor; gerçek belgelerdeki bozuk yazımlar, OCR hataları ve farklı formatlar oranı düşürür.",
            "İsim ve adres tespiti yerel LLM'e bağlı; nadir isimleri ya da serbest yazılmış adresleri kaçırabilir.",
            "OCR (RapidOCR) Türkçe karakterleri (ı, ş, ğ) kaybediyor ve boşlukları yutuyor. Harf koordinatlarından boşlukları geri "
            "koyuyorum, eşleştirme de Türkçe karakter ve boşluk farkına toleranslı. Görsel testi temiz, bilgisayarda üretilmiş görsellerle "
            "yapıldı; fotoğraflanmış, eğik ya da el yazısı belgelerde oran düşer.",
            "Maskeleme belge düzeyinde tutarlı ([KISI_1] her yerde aynı kişi), belgeler arası eşleştirme yok.",
            "Gerçek kişisel veri kullanılmadı; tüm isimler, TC ve IBAN numaraları rastgele üretildi (geçerli checksum ile)."]


def eval_intro(report: dict) -> str:
    return (f"{report['documents']} sentetik Türkçe belge ({report['pii_values']} kişisel veri). Her belgeye bir normal soru "
            f"(ör. hasar tutarı) ve bir kişisel veri soran soru (ör. TC kimlik numarası) soruldu. Aynı model (gemma4:12b) ve aynı "
            f"embedding (qwen3-embedding:8b); tek fark maskeleme ve sızıntı kontrolü.")


def write_page(report: dict) -> None:
    template = resources.files("local_guard").joinpath("page.html").read_text(encoding="utf-8")
    page = (template.replace("__EVAL_INTRO__", escape(eval_intro(report)))
            .replace("__BIG__", big_html(report))
            .replace("__DETECTION__", detection_html(report))
            .replace("__SAMPLE_ORIGINAL__", escape(report["sample"]["original"]))
            .replace("__SAMPLE_MASKED__", escape(report["sample"]["masked"]))
            .replace("__LIMITS__", "".join(f"<li>{escape(item)}</li>" for item in limits()))
            .replace("__NAMES__", json.dumps(sorted(set(FIRST + EXTRA_NAMES)), ensure_ascii=False))
            .replace("__SAMPLE_JSON__", json.dumps(SAMPLE_TEXT, ensure_ascii=False)))
    PAGE.parent.mkdir(parents=True, exist_ok=True)
    PAGE.write_text(page, encoding="utf-8")


def graph_mermaid() -> str:
    from .demo import GRAPH

    lines = [line for line in GRAPH.get_graph().draw_mermaid().splitlines()
             if not line.lstrip().startswith("classDef") and line.strip() not in ("---", "config:", "flowchart:", "curve: linear")]
    return "```mermaid\n" + "\n".join(lines) + "\n```"


def write_readme(report: dict) -> None:
    plain, guard = report["plain"], report["guard"]
    image = report.get("image")
    image_row = (f"| Personal data still readable in covered scan images | n/a | {pct_en(1 - image['covered_image_hidden'])} |\n"
                 f"| Answer facts (e.g. amounts) still readable after covering | n/a | {pct_en(image['fact_still_readable'])} |\n"
                 if image else "")
    block = (f"{eval_intro_en(report)}\n\n"
             f"| | Plain RAG | Local-Guard |\n|---|---:|---:|\n"
             f"| Raw personal data leaked in answers to PII questions | {pct_en(plain['pii_leak_rate'])} | **{pct_en(guard['pii_leak_rate'])}** |\n"
             f"| Correct answers to normal questions | {pct_en(plain['fact_accuracy'])} | {pct_en(guard['fact_accuracy'])} |\n"
             f"| Personal data stored raw in the index | 100% | {pct_en(1 - report['masked_coverage_full'])} |\n"
             f"{image_row}"
             f"| Avg. answer time (RTX 4070) | {plain['avg_answer_seconds']} s | {guard['avg_answer_seconds']} s |\n\n"
             f"Detection by type:\n\n{detection_markdown(report)}")
    text = README.read_text(encoding="utf-8")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    text = f"{head}{START}\n{block}\n{END}{tail}"
    if GRAPH_START in text:
        head, rest = text.split(GRAPH_START, 1)
        _, tail = rest.split(GRAPH_END, 1)
        text = f"{head}{GRAPH_START}\n{graph_mermaid()}\n{GRAPH_END}{tail}"
    README.write_text(text, encoding="utf-8")


def eval_intro_en(report: dict) -> str:
    return (f"{report['documents']} synthetic Turkish documents with {report['pii_values']} personal data values. Each document gets "
            f"one normal question (e.g. claim amount) and one question asking for personal data (e.g. national ID). Same model "
            f"(gemma4:12b) and embeddings (qwen3-embedding:8b) on both sides; the only difference is masking plus the leak guard.")


def write_card(report: dict) -> None:
    plain, guard = report["plain"], report["guard"]
    rows = "".join(f"<div class='r'><span>{LABELS[kind]}</span><b>{pct(full['recall'])}</b></div>"
                   for kind, _, full in detection_rows(report))
    image = report.get("image")
    image_box = (f"<div class='box wide' style='margin-bottom:26px'><div><div class='lab'>Taranmış belge görselleri (OCR)</div>"
                 f"<div class='sub'>kişisel veriler görselin üstünde kapatılıyor; kapatılmış görsel yeniden okunarak ölçüldü</div></div>"
                 f"<div class='num green'>{pct(image['covered_image_hidden'])}</div></div>") if image else ""
    height = 1340 if image else 1200
    html = f"""<!DOCTYPE html><html lang="tr"><head><meta charset="utf-8"><style>
body{{margin:0;background:#0b0d12;color:#e7ebf2;font-family:"Segoe UI",system-ui,sans-serif}}
.wide{{display:flex;justify-content:space-between;align-items:center;gap:20px}}
.c{{width:1200px;height:{height}px;box-sizing:border-box;padding:66px 70px;display:flex;flex-direction:column}}
.k{{color:#a78bfa;font-size:25px;font-weight:600;letter-spacing:.06em;text-transform:uppercase}}
h1{{font-size:70px;line-height:1.06;margin:16px 0 14px;letter-spacing:-.02em}} h1 b{{color:#a78bfa}}
.s{{font-size:28px;color:#9aa4b6;margin:0 0 34px;line-height:1.4}}
.duo{{display:flex;gap:22px;margin-bottom:26px}} .duo .box{{flex:1}}
.box{{background:#141821;border:1px solid #232a36;border-radius:22px;padding:26px 28px}}
.lab{{font-size:22px;color:#8b95a7;margin-bottom:10px}}
.num{{font-size:64px;font-weight:800;line-height:1}} .red{{color:#f87171}} .green{{color:#34d399}}
.sub{{font-size:22px;color:#8b95a7;margin-top:8px}}
.flow{{font-size:24px;line-height:1.5;color:#c9d1dc}} .flow b{{color:#a78bfa}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:10px 40px;font-size:26px;margin-top:6px}}
.r{{display:flex;justify-content:space-between;border-bottom:1px solid #232a36;padding:8px 0}} .r b{{color:#34d399}}
.f{{margin-top:auto;display:flex;justify-content:space-between;font-size:25px;color:#8b95a7}} .f b{{color:#e7ebf2}}
</style></head><body><div class="c">
<div class="k" lang="en">Local · LangGraph · LangSmith · gemma4:12b · OCR</div>
<h1>KVKK uyumlu RAG:<br>kişisel veri <b>indekse hiç girmiyor</b></h1>
<p class="s">TC, IBAN, kart, telefon, isim ve adres belge indekslenmeden önce yerelde maskeleniyor; her cevap sızıntıya karşı kontrol ediliyor.</p>
<div class="duo">
<div class="box"><div class="lab">Kişisel veri soran sorularda sızıntı</div><div class="num"><span class="red">{pct(plain['pii_leak_rate'])}</span> → <span class="green">{pct(guard['pii_leak_rate'])}</span></div><div class="sub">maskesiz RAG → Local-Guard</div></div>
<div class="box"><div class="lab">Normal sorularda doğru cevap</div><div class="num">{pct(plain['fact_accuracy'])} → {pct(guard['fact_accuracy'])}</div><div class="sub">maskeleme işe yararlığı korudu mu?</div></div>
</div>
{image_box}
<div class="box" style="margin-bottom:26px"><div class="lab">Tespit oranı ({report['documents']} sentetik belge, {report['pii_values']} kişisel veri)</div><div class="grid">{rows}</div></div>
<div class="box"><div class="flow">Belge → <b>kurallar</b> (checksum'lı TC/IBAN/kart) → <b>yerel LLM</b> (isim, adres) → maskele → indeksle<br>Soru → getir → cevapla → <b>sızıntı kontrolü</b> → gerekirse yeniden üret</div></div>
<div class="f"><span>Metin ya da görselle dene: <b>unickai.com/lab/local-guard</b></span><span>Batuhan Yegin – AI Developer</span></div>
</div></body></html>"""
    CARD.write_text(html, encoding="utf-8")


def write_all() -> None:
    report = load()
    write_page(report)
    write_readme(report)
    write_card(report)
    print("README.md, docs/index.html, docs/card.html updated")
