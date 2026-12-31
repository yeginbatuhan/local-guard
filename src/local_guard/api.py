from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from pydantic import BaseModel

from .detect import detect
from .graph import Guard
from .ocr import read_document
from .pii import Vault, mask
from .store import Store

app = FastAPI(title="Local-Guard", description="KVKK-aware local RAG: mask personal data before indexing.")
guard = Guard(Store())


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
