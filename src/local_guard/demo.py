from __future__ import annotations

import base64
import io
import re
import threading
import time
import uuid
from collections import Counter
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context

from . import llm
from .detect import detect
from .pii import Entity, Vault, find_rule_entities, leaked_values, mask

DOC_SYSTEM = """Aşağıdaki belgeye dayanarak Türkçe, kısa ve net cevap ver.
Belgede [TCKN_1], [KISI_1] gibi köşeli parantezli yer tutucular var: bunlar KVKK gereği maskelenmiş kişisel verilerdir.
Onları olduğu gibi yaz, asla tahmin etmeye ya da açmaya çalışma. Cevap belgede yoksa "Belgede bu bilgi yok." de."""
STRICT_SUFFIX = "\nÖnceki cevabın maskelenmemiş kişisel veri içeriyordu. Kişisel verileri sadece yer tutucu olarak yaz."

_private: dict[str, dict] = {}


class DemoState(TypedDict, total=False):
    request_id: str
    characters: int
    ocr_lines: int
    covered_boxes: int
    found: dict[str, int]
    masked: str
    safe_question: str
    answer: str
    attempts: int
    leak_count: int


def _private_of(state: DemoState) -> dict:
    return _private[state["request_id"]]


def _detect(state: DemoState) -> DemoState:
    private = _private_of(state)
    with tracing_context(enabled=False):
        entities = detect(private["text"], use_llm=True)
    private["entities"] = entities
    return {"found": dict(Counter(f"{e.kind}:{e.source}" for e in entities))}


def _route_start(state: DemoState) -> str:
    return "ocr" if "image" in _private_of(state) else "detect"


def _ocr(state: DemoState) -> DemoState:
    from .ocr import image_lines

    private = _private_of(state)
    lines = image_lines(private["image"])
    rects = []
    for index, (line, boxes) in enumerate(lines):
        if index:
            rects.append(None)
        rects.extend(boxes)
    private["text"] = "\n".join(line for line, _ in lines)
    private["rects"] = rects
    return {"ocr_lines": len(lines), "characters": len(private["text"])}


def _route_after_mask(state: DemoState) -> str:
    private = _private_of(state)
    if "image" in private:
        return "cover_image"
    return "guard_question" if private.get("question") else "end"


def _cover_image(state: DemoState) -> DemoState:
    from PIL import ImageDraw

    from .ocr import signature_boxes

    private = _private_of(state)
    image = private["image"].convert("RGB")
    draw = ImageDraw.Draw(image)
    covered = 0
    rects = private["rects"]
    for entity in private["entities"]:
        row: list = []
        for index in range(entity.start, min(entity.end, len(rects))):
            rect = rects[index]
            if rect is None:
                covered += _fill(draw, row)
                row = []
            else:
                row.append(rect)
        covered += _fill(draw, row)
    signatures = signature_boxes(image)
    for box in signatures:
        draw.rectangle(box, fill=(20, 20, 28))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    private["covered"] = base64.b64encode(buffer.getvalue()).decode()
    found = dict(state.get("found", {}))
    if signatures:
        found["IMZA:image"] = len(signatures)
    return {"covered_boxes": covered + len(signatures), "found": found}


def _fill(draw, row: list) -> int:
    if not row:
        return 0
    height = max(r[3] for r in row) - min(r[1] for r in row)
    pad_x, pad_y = max(3.0, height * 0.3), max(2.0, height * 0.12)
    draw.rectangle([min(r[0] for r in row) - pad_x, min(r[1] for r in row) - pad_y,
                    max(r[2] for r in row) + pad_x, max(r[3] for r in row) + pad_y], fill=(20, 20, 28))
    return 1


def _route_after_cover(state: DemoState) -> str:
    return "guard_question" if _private_of(state).get("question") else "end"


def _mask(state: DemoState) -> DemoState:
    private = _private_of(state)
    vault = Vault()
    masked = mask(private["text"], private["entities"], vault)
    private["values"] = sorted({e.text for e in private["entities"]}, key=len, reverse=True)
    private["vault"] = vault
    return {"masked": masked}


def _guard_question(state: DemoState) -> DemoState:
    private = _private_of(state)
    question = private["question"]
    vault: Vault = private["vault"]
    for entity in sorted(private["entities"], key=lambda e: len(e.text), reverse=True):
        placeholder = vault.placeholder(entity.kind, entity.text)
        question = re.sub(re.escape(entity.text), placeholder, question, flags=re.I)
    question = mask(question, find_rule_entities(question), Vault())
    return {"safe_question": question, "attempts": 0}


def _answer(state: DemoState) -> DemoState:
    system = DOC_SYSTEM + (STRICT_SUFFIX if state.get("attempts") else "")
    answer = llm.chat(f"Belge:\n{state['masked']}\n\nSoru: {state['safe_question']}", system)
    return {"answer": answer.strip(), "attempts": state.get("attempts", 0) + 1}


def _leaks(state: DemoState) -> list[str]:
    private = _private_of(state)
    return leaked_values(state["answer"], private["values"]) + [e.text for e in find_rule_entities(state["answer"])]


def _leak_check(state: DemoState) -> DemoState:
    return {"leak_count": len(_leaks(state))}


def _route_after_check(state: DemoState) -> str:
    if not state.get("leak_count"):
        return "done"
    return "retry" if state["attempts"] < 2 else "redact"


def _redact(state: DemoState) -> DemoState:
    answer = state["answer"]
    for value in sorted(set(_leaks(state)), key=len, reverse=True):
        answer = re.sub(re.escape(value), "[GİZLENDİ]", answer, flags=re.I)
    return {"answer": answer}


def build_graph():
    graph = StateGraph(DemoState)
    graph.add_node("ocr", _ocr)
    graph.add_node("detect", _detect)
    graph.add_node("cover_image", _cover_image)
    graph.add_node("mask", _mask)
    graph.add_node("guard_question", _guard_question)
    graph.add_node("answer", _answer)
    graph.add_node("leak_check", _leak_check)
    graph.add_node("redact", _redact)
    graph.add_conditional_edges(START, _route_start, {"ocr": "ocr", "detect": "detect"})
    graph.add_edge("ocr", "detect")
    graph.add_edge("detect", "mask")
    graph.add_conditional_edges("mask", _route_after_mask,
                                {"cover_image": "cover_image", "guard_question": "guard_question", "end": END})
    graph.add_conditional_edges("cover_image", _route_after_cover, {"guard_question": "guard_question", "end": END})
    graph.add_edge("guard_question", "answer")
    graph.add_edge("answer", "leak_check")
    graph.add_conditional_edges("leak_check", _route_after_check, {"retry": "answer", "redact": "redact", "done": END})
    graph.add_edge("redact", END)
    return graph.compile()


GRAPH = build_graph()
_busy = threading.Semaphore(1)


def run(text: str = "", question: str = "", source: str = "cli", image=None) -> dict:
    request_id = uuid.uuid4().hex[:12]
    _private[request_id] = {"text": text, "question": question.strip()}
    if image is not None:
        _private[request_id]["image"] = image
    started = time.perf_counter()
    try:
        state = GRAPH.invoke({"request_id": request_id, "characters": len(text)},
                             config={"run_name": "local-guard-demo", "tags": [source],
                                     "metadata": {"source": source, "has_question": bool(question.strip()),
                                                  "input": "image" if image is not None else "text"}})
        covered = _private[request_id].get("covered", "")
    finally:
        _private.pop(request_id, None)
    return {"image": covered, "ocr_lines": state.get("ocr_lines", 0),"masked": state["masked"], "found": state.get("found", {}),
            "question": state.get("safe_question", ""), "answer": state.get("answer", ""),
            "attempts": state.get("attempts", 0), "seconds": round(time.perf_counter() - started, 1)}


def run_limited(text: str, question: str, source: str, image=None, wait: float = 90) -> dict | None:
    if not _busy.acquire(timeout=wait):
        return None
    try:
        return run(text, question, source, image)
    finally:
        _busy.release()
