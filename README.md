# Local-Guard

A KVKK-aware RAG agent that runs fully on your machine: it masks Turkish personal data (national ID, IBAN, card, phone, e-mail, plate, names, addresses) **before** documents are indexed, answers only from masked text, and checks every answer for leaks.

**Try it in the browser:** [unickai.com/lab/local-guard](https://unickai.com/lab/local-guard/) · backup: [GitHub Pages](https://yeginbatuhan.github.io/local-guard/)

**Skills shown:** LangGraph agents (conditional retry loop), RAG with local embeddings, PII detection (rules + local LLM), OCR, FastAPI, evaluation against a baseline.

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
| Avg. answer time (RTX 4070) | 8.7 s | 8.6 s |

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
Ingest (LangGraph):  document / image (RapidOCR)
                     → rules: TCKN (checksum), IBAN (mod-97), card (Luhn), phone, e-mail, plate
                     → local LLM (gemma4:12b via Ollama): person names, addresses
                     → mask with consistent placeholders ([KISI_1], [TCKN_1]) + local vault
                     → embed masked chunks (qwen3-embedding:8b) → SQLite vector store

Ask (LangGraph):     mask personal data in the question → retrieve → answer from masked context
                     → leak check (vault values + rules) → retry with a stricter prompt → redact if still leaking
```

An authorized user can unmask placeholders locally with `--reveal`; the vault never leaves the machine.

## Run it

Needs [Ollama](https://ollama.com) with `gemma4:12b` and `qwen3-embedding:8b`.

```bash
uv sync
uv run local-guard mask "Sigortalı Ayşe Kaya, TC 10000000146, tel 0532 418 77 21"
uv run local-guard ingest samples/*.txt          # txt or images (OCR)
uv run local-guard ask "HA-1000 dosyasındaki hasar tutarı ne kadar?"
uv run local-guard eval                          # synthetic benchmark, writes results/results.json
uv run local-guard report                        # README table, docs page, result card
uv run uvicorn local_guard.api:app               # POST /mask, /documents, /ask
uv run pytest
```

## Limits

- The test set is synthetic (30 documents, 5 types). Rules catch standard formats; real documents with typos, OCR noise and odd formats will score lower.
- Name and address detection depends on the local LLM and can miss rare names or free-form addresses.
- OCR (RapidOCR default model) drops Turkish diacritics and some spaces. On the scanned sample (`samples/HA-1000-scan.png`) the ID, phone, IBAN, plate and e-mail were still caught; name detection can suffer.
- Masking is consistent within a document, not across documents.
- LangSmith tracing is off by default. Traces of the ingest step contain the raw document, so keep tracing off (or set `LANGSMITH_HIDE_INPUTS=true`) for real personal data.
- No real personal data was used; all names, IDs and IBANs are randomly generated with valid checksums.

## Source

The idea came from my daily radar of AI news: agentic RAG is everywhere, but almost every demo sends documents to a cloud model. This is the local, privacy-first version for Turkish documents.

---

Built by **Batuhan Yegin – AI Developer** · [LinkedIn](https://linkedin.com/in/yeginbatuhan) · [GitHub](https://github.com/yeginbatuhan)
