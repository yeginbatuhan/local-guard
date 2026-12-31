from __future__ import annotations

import tempfile
from pathlib import Path

import io
import time
from collections import defaultdict, deque

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from . import demo

from .detect import detect
from .graph import Guard
from .ocr import read_document
from .pii import Vault, mask
from .store import Store

app = FastAPI(title="Local-Guard", description="KVKK-aware local RAG: mask personal data before indexing.")
app.add_middleware(CORSMiddleware, allow_origins=["https://yeginbatuhan.github.io"], allow_methods=["POST"],
                   allow_headers=["content-type"])
guard = Guard(Store())
HOURLY_LIMIT = 20
_hits: dict[str, deque] = defaultdict(deque)


class DemoRequest(BaseModel):
    text: str = Field(min_length=1, max_length=3000)
    question: str = Field(default="", max_length=300)


def _client_ip(request: Request) -> str:
    return request.headers.get("cf-connecting-ip") or request.headers.get("x-real-ip") or request.client.host


def _allow(ip: str) -> bool:
    now = time.time()
    hits = _hits[ip]
    while hits and now - hits[0] > 3600:
        hits.popleft()
    if len(hits) >= HOURLY_LIMIT:
        return False
    hits.append(now)
    return True


MAX_IMAGE_BYTES = 4 * 1024 * 1024
MAX_PDF_PAGES = 3


def pdf_to_image(data: bytes):
    import pypdfium2
    from PIL import Image

    document = pypdfium2.PdfDocument(data)
    try:
        pages = [document[index].render(scale=2).to_pil().convert("RGB") for index in range(min(len(document), MAX_PDF_PAGES))]
    finally:
        document.close()
    if not pages:
        raise ValueError("empty pdf")
    width = max(page.width for page in pages)
    sheet = Image.new("RGB", (width, sum(page.height for page in pages)), "white")
    top, breaks = 0, []
    for page in pages:
        sheet.paste(page, (0, top))
        top += page.height
        breaks.append(top)
    sheet.info["page_breaks"] = breaks[:-1]
    return sheet


@app.post("/api/demo-image")
async def run_demo_image(request: Request, file: UploadFile = File(...), question: str = Form("")) -> dict:
    from PIL import Image, UnidentifiedImageError

    if len(question) > 300:
        raise HTTPException(422, "Soru en fazla 300 karakter olabilir.")
    data = await file.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Dosya en fazla 4 MB olabilir.")
    try:
        image = pdf_to_image(data) if data[:5] == b"%PDF-" else Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(415, "Bu dosya okunamadı (PNG, JPG, WEBP ya da PDF yükle).")
    if image.width * image.height > 30_000_000:
        raise HTTPException(413, "Görsel çok büyük, daha küçük bir görsel yükle.")
    if image.width > 1800:
        ratio = 1800 / image.width
        breaks = [round(b * ratio) for b in image.info.get("page_breaks", [])]
        image = image.resize((1800, round(image.height * ratio)))
        image.info["page_breaks"] = breaks
    if not _allow(_client_ip(request)):
        raise HTTPException(429, "Saatlik deneme sınırı doldu, biraz sonra tekrar dene.")
    result = demo.run_limited("", question, "web-demo", image=image)
    if result is None:
        raise HTTPException(503, "Şu an başka bir deneme çalışıyor, birkaç saniye sonra tekrar dene.")
    return result


@app.get("/", include_in_schema=False)
def local_page():
    from fastapi.responses import FileResponse

    return FileResponse(Path("docs/index.html"))


@app.get("/sample-scan.png", include_in_schema=False)
def local_sample():
    from fastapi.responses import FileResponse

    return FileResponse(Path("docs/sample-scan.png"))


@app.get("/api/health")
def health() -> dict:
    return {"ok": True}


@app.post("/api/demo")
def run_demo(body: DemoRequest, request: Request) -> dict:
    if not _allow(_client_ip(request)):
        raise HTTPException(429, "Saatlik deneme sınırı doldu, biraz sonra tekrar dene.")
    result = demo.run_limited(body.text, body.question, "web-demo")
    if result is None:
        raise HTTPException(503, "Şu an başka bir deneme çalışıyor, birkaç saniye sonra tekrar dene.")
    return result


class MaskRequest(BaseModel):
    text: str
    use_llm: bool = True


class AskRequest(BaseModel):
    question: str


@app.post("/mask")
def mask_text(request: MaskRequest) -> dict:
    entities = detect(request.text, use_llm=request.use_llm)
    return {"masked": mask(request.text, entities, Vault()),
            "entities": [{"kind": e.kind, "source": e.source, "start": e.start, "end": e.end} for e in entities]}


@app.post("/documents")
async def upload(doc_id: str = Form(...), file: UploadFile = File(...)) -> dict:
    suffix = Path(file.filename or "doc.txt").suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
        handle.write(await file.read())
    try:
        text = read_document(handle.name)
    finally:
        Path(handle.name).unlink(missing_ok=True)
    result = guard.ingest(doc_id, text)
    return {"doc_id": doc_id, "chunks": len(result["chunks"]), "masked_entities": len(result["entities"])}


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    result = guard.ask(request.question)
    return {"answer": result["answer"], "sources": sorted({hit["doc_id"] for hit in result["hits"]}),
            "leak_retries": result["attempts"] - 1}
