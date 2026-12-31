# Local-Guard

A KVKK-aware RAG agent that runs fully on your machine: it masks Turkish personal data (national ID, IBAN, card, phone, e-mail, plate, names, addresses) **before** documents are indexed, answers only from masked text, and checks every answer for leaks.

**Try it:** [unickai.com/lab/local-guard](https://unickai.com/lab/local-guard/). Paste a text or upload a scanned document (image or PDF); it goes to the real LangGraph agent running on my machine (local LLM + OCR), and you get the masked text, the covered image and a masked answer back. Every run is traced in LangSmith with masked text only.

**Skills shown:** LangGraph agents (conditional routing, leak-check retry loop), RAG with local embeddings, PII detection (rules + local LLM), OCR with character-level boxes, LangSmith tracing without raw data, FastAPI, evaluation against a baseline.

![Result card](docs/card.png)

## Why

Companies in Türkiye want to ask questions over claim files, contracts and applications, but those documents are full of personal data, and sending them to a cloud LLM is a KVKK problem. Local-Guard keeps everything local and makes sure the index and the model never see the raw values.

## Results

<!-- results:start -->
30 synthetic Turkish documents with 156 personal data values. Each document gets one normal question (e.g. claim amount) and one question asking for personal data (e.g. national ID). Same model (gemma4:12b) and embeddings (qwen3-embedding:8b) on both sides; the only difference is masking plus the leak guard.

| | Plain RAG | Local-Guard |
|---|---:|---:|
| Raw personal data leaked in answers to PII questions | 97% | **0%** |
| Correct answers to normal questions | 100% | 100% |
| Personal data stored raw in the index | 100% | 0% |
| Personal data still readable in covered scan images | n/a | 0% |
| Answer facts (e.g. amounts) still readable after covering | n/a | 97% |
| Avg. answer time (RTX 4070) | 8.6 s | 8.4 s |

Detection by type:

| Type | Count | Rules only (recall) | Rules + local LLM (recall) | Precision |
|---|---:|---:|---:|---:|
| TCKN | 24 | 100% | **100%** | 100% |
| IBAN | 24 | 100% | **100%** | 100% |
| KART | 6 | 100% | **100%** | 100% |
| TELEFON | 30 | 100% | **100%** | 100% |
| EPOSTA | 18 | 100% | **100%** | 100% |
| PLAKA | 6 | 100% | **100%** | 100% |
| KISI | 30 | 0% | **100%** | 100% |
| ADRES | 18 | 0% | **100%** | 100% |
<!-- results:end -->

## How it works

```
Ingest (LangGraph):  document / image / PDF (RapidOCR)
                     → rules: TCKN (checksum), IBAN (mod-97), card (Luhn), phone, e-mail, plate
                     → local LLM (gemma4:12b via Ollama): person names, addresses
                     → mask with consistent placeholders ([KISI_1], [TCKN_1]) + local vault
                     → embed masked chunks (qwen3-embedding:8b) → SQLite vector store

Ask (LangGraph):     mask personal data in the question → retrieve → answer from masked context
                     → leak check (vault values + rules) → retry with a stricter prompt → redact if still leaking
```

An authorized user can unmask placeholders locally with `--reveal`; the vault never leaves the machine.

### Live demo graph

The web demo runs this graph (drawn from the code with `get_graph().draw_mermaid()`). Images go through OCR, personal data is covered on the image using character-level OCR boxes, and an optional question is answered from the masked text only:

<!-- graph:start -->
```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	ocr(ocr)
	detect(detect)
	cover_image(cover_image)
	mask(mask)
	guard_question(guard_question)
	answer(answer)
	leak_check(leak_check)
	redact(redact)
	__end__([<p>__end__</p>]):::last
	__start__ -.-> detect;
	__start__ -.-> ocr;
	answer --> leak_check;
	cover_image -. &nbsp;end&nbsp; .-> __end__;
	cover_image -.-> guard_question;
	detect --> mask;
	guard_question --> answer;
	leak_check -. &nbsp;done&nbsp; .-> __end__;
	leak_check -. &nbsp;retry&nbsp; .-> answer;
	leak_check -.-> redact;
	mask -. &nbsp;end&nbsp; .-> __end__;
	mask -.-> cover_image;
	mask -.-> guard_question;
	ocr --> detect;
	redact --> __end__;
```
<!-- graph:end -->

### Tracing without leaking

LangSmith traces every node and LLM call, but raw text never enters the graph state: the request keeps the original text and image in process memory, detection runs with tracing disabled, and only masked text, counts and answers are traced. I checked a demo trace for every raw value (ID, name, phone, IBAN, plate, address): none of them appear.

## Run it

Needs [Ollama](https://ollama.com) with `gemma4:12b` and `qwen3-embedding:8b`.

```bash
uv sync
uv run local-guard mask "Sigortalı Ayşe Kaya, TC 10000000146, tel 0532 418 77 21"
uv run local-guard ingest samples/*.txt          # txt or images (OCR)
uv run local-guard ask "HA-1000 dosyasındaki hasar tutarı ne kadar?"
uv run local-guard eval                          # synthetic benchmark, writes results/results.json
uv run local-guard report                        # README table, docs page, result card
uv run python -m local_guard                     # API + demo page on http://127.0.0.1:8110
uv run pytest
```

## Limits

- The test set is synthetic (30 documents, 5 types). Rules catch standard formats; real documents with typos, OCR noise and odd formats will score lower.
- The image numbers come from re-running OCR on the covered image. The one "unreadable" answer fact (8.000 TL) is clearly visible on the image; OCR re-read it as "8.oo0".
- Name and address detection depends on the local LLM and can miss rare names or free-form addresses.
- Form fields are covered too: chassis number (VIN), policy number, licence / document numbers (label-based rules). A value found once is also covered where OCR glued it to other words (e.g. a plate inside "...06TRK482ARACIMLA").
- Signatures are covered when written in blue ink (colour-based detection). Black-ink signatures, stamps and photos of faces are not covered yet.
- OCR (RapidOCR) drops Turkish diacritics and swallows spaces. I restore spaces from character boxes and match LLM findings tolerant to diacritics and spacing. The image test uses clean, computer-rendered scans; photos, skewed pages and handwriting will score lower.
- Masking is consistent within a document, not across documents.
- LangSmith tracing is off by default. Traces of the ingest step contain the raw document, so keep tracing off (or set `LANGSMITH_HIDE_INPUTS=true`) for real personal data.
- No real personal data was used; all names, IDs and IBANs are randomly generated with valid checksums.

## Source

The idea came from my daily radar of AI news: agentic RAG is everywhere, but almost every demo sends documents to a cloud model. This is the local, privacy-first version for Turkish documents.

---

Built by **Batuhan Yegin – AI Developer** · [LinkedIn](https://linkedin.com/in/yeginbatuhan) · [GitHub](https://github.com/yeginbatuhan)
