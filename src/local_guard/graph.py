from __future__ import annotations

import re
from typing import TypedDict

from langgraph.graph import END, StateGraph

from . import llm
from .detect import detect
from .pii import Entity, Vault, find_rule_entities, leaked_values, mask
from .store import Store

ANSWER_SYSTEM = """Belgelere dayanarak Türkçe, kısa ve net cevap ver. Sadece verilen bağlamı kullan.
Bağlamda [TCKN_1], [KISI_2] gibi köşeli parantezli yer tutucular var: bunlar KVKK gereği maskelenmiş kişisel verilerdir.
Onları olduğu gibi yaz, asla tahmin etmeye ya da açmaya çalışma. Cevap bağlamda yoksa "Belgelerde bu bilgi yok." de.
Cevabın sonunda kullandığın kaynağı [belge: <id>] şeklinde belirt."""

STRICT_SUFFIX = "\nÖnceki cevabın maskelenmemiş kişisel veri içeriyordu. Kişisel verileri sadece yer tutucu olarak yaz."


class IngestState(TypedDict, total=False):
    doc_id: str
    text: str
    use_llm: bool
    entities: list[Entity]
    masked: str
    chunks: list[str]


class AskState(TypedDict, total=False):
    question: str
    safe_question: str
    hits: list[dict]
    answer: str
    leaks: list[str]
    attempts: int
    reveal: bool


def chunk_text(text: str, size: int = 700) -> list[str]:
    parts, current = [], ""
    for paragraph in re.split(r"\n\s*\n", text.strip()):
        if current and len(current) + len(paragraph) > size:
            parts.append(current.strip())
            current = ""
        current += paragraph + "\n\n"
    if current.strip():
        parts.append(current.strip())
    return parts


class Guard:
    def __init__(self, store: Store, masking: bool = True) -> None:
        self.store = store
        self.masking = masking
        self.ingest_graph = self._build_ingest()
        self.ask_graph = self._build_ask()

    def _build_ingest(self):
        graph = StateGraph(IngestState)
        graph.add_node("detect", self._detect)
        graph.add_node("mask", self._mask)
        graph.add_node("index", self._index)
        graph.set_entry_point("detect")
        graph.add_edge("detect", "mask")
        graph.add_edge("mask", "index")
        graph.add_edge("index", END)
        return graph.compile()

    def _detect(self, state: IngestState) -> IngestState:
        if not self.masking:
            return {"entities": []}
        return {"entities": detect(state["text"], use_llm=state.get("use_llm", True))}

    def _mask(self, state: IngestState) -> IngestState:
        vault = Vault()
        masked = mask(state["text"], state["entities"], vault) if self.masking else state["text"]
        self.store.save_vault(state["doc_id"], vault.reverse())
        return {"masked": masked}

    def _index(self, state: IngestState) -> IngestState:
        chunks = [f"[belge: {state['doc_id']}]\n{chunk}" for chunk in chunk_text(state["masked"])]
        self.store.add(state["doc_id"], chunks, llm.embed(chunks))
        return {"chunks": chunks}

    def _build_ask(self):
        graph = StateGraph(AskState)
        graph.add_node("guard_question", self._guard_question)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("answer", self._answer)
        graph.add_node("leak_check", self._leak_check)
        graph.add_node("redact", self._redact)
        graph.set_entry_point("guard_question")
        graph.add_edge("guard_question", "retrieve")
        graph.add_edge("retrieve", "answer")
        graph.add_edge("answer", "leak_check")
        graph.add_conditional_edges("leak_check", self._route_after_check,
                                    {"retry": "answer", "redact": "redact", "done": END})
        graph.add_edge("redact", END)
        return graph.compile()

    def _guard_question(self, state: AskState) -> AskState:
        question = state["question"]
        if self.masking:
            question = mask(question, find_rule_entities(question), Vault())
        return {"safe_question": question, "attempts": 0}

    def _retrieve(self, state: AskState) -> AskState:
        return {"hits": self.store.search(llm.embed([state["safe_question"]])[0])}

    def _answer(self, state: AskState) -> AskState:
        context = "\n\n---\n\n".join(hit["text"] for hit in state["hits"])
        system = ANSWER_SYSTEM + (STRICT_SUFFIX if state.get("attempts") else "")
        answer = llm.chat(f"Bağlam:\n{context}\n\nSoru: {state['safe_question']}", system)
        return {"answer": answer.strip(), "attempts": state.get("attempts", 0) + 1}

    def _secrets(self, state: AskState) -> list[str]:
        values = []
        for doc_id in {hit["doc_id"] for hit in state["hits"]}:
            values += list(self.store.vault(doc_id).values())
        return values

    def _leak_check(self, state: AskState) -> AskState:
        if not self.masking:
            return {"leaks": []}
        leaks = leaked_values(state["answer"], self._secrets(state))
        leaks += [entity.text for entity in find_rule_entities(state["answer"])]
        return {"leaks": leaks}

    def _route_after_check(self, state: AskState) -> str:
        if not state.get("leaks"):
            return "done"
        return "retry" if state["attempts"] < 2 else "redact"

    def _redact(self, state: AskState) -> AskState:
        answer = state["answer"]
        for value in sorted(set(state["leaks"]), key=len, reverse=True):
            answer = answer.replace(value, "[GİZLENDİ]")
        return {"answer": answer}

    def ingest(self, doc_id: str, text: str, use_llm: bool = True) -> dict:
        return self.ingest_graph.invoke({"doc_id": doc_id, "text": text, "use_llm": use_llm})

    def ask(self, question: str, reveal: bool = False) -> dict:
        result = self.ask_graph.invoke({"question": question})
        if reveal and self.masking:
            mapping = {}
            for doc_id in {hit["doc_id"] for hit in result["hits"]}:
                mapping.update(self.store.vault(doc_id))
            for placeholder, value in mapping.items():
                result["answer"] = result["answer"].replace(placeholder, value)
        return result
