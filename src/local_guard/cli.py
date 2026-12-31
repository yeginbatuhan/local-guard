from __future__ import annotations

import argparse
import json
from pathlib import Path

from .detect import detect
from .ocr import read_document
from .pii import Vault, mask


def cmd_mask(args: argparse.Namespace) -> None:
    text = read_document(args.file) if args.file else args.text
    entities = detect(text, use_llm=not args.rules_only)
    print(mask(text, entities, Vault()))


def cmd_ingest(args: argparse.Namespace) -> None:
    from .graph import Guard
    from .store import Store

    guard = Guard(Store())
    for path in args.files:
        result = guard.ingest(Path(path).stem, read_document(path))
        print(f"{path}: {len(result['entities'])} kişisel veri maskelendi, {len(result['chunks'])} parça indekslendi")


def cmd_ask(args: argparse.Namespace) -> None:
    from .graph import Guard
    from .store import Store

    result = Guard(Store()).ask(args.question, reveal=args.reveal)
    print(result["answer"])


def cmd_eval(args: argparse.Namespace) -> None:
    from .evaluate import run

    report = run(args.count)
    print(json.dumps({k: v for k, v in report.items() if k not in ("guard", "plain", "sample")}, ensure_ascii=False, indent=2))
    for name in ("plain", "guard"):
        part = report[name]
        print(f"{name:6} fact={part['fact_accuracy']:.0%} pii_leak={part['pii_leak_rate']:.0%} {part['avg_answer_seconds']}s")


def cmd_report(_: argparse.Namespace) -> None:
    from .report import write_all

    write_all()


def main() -> None:
    parser = argparse.ArgumentParser(prog="local-guard", description="KVKK-aware local RAG")
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("mask", help="mask personal data in a text or file")
    m.add_argument("text", nargs="?", default="")
    m.add_argument("--file")
    m.add_argument("--rules-only", action="store_true")
    m.set_defaults(func=cmd_mask)
    i = sub.add_parser("ingest", help="mask and index documents (txt or image)")
    i.add_argument("files", nargs="+")
    i.set_defaults(func=cmd_ingest)
    a = sub.add_parser("ask", help="ask a question over indexed documents")
    a.add_argument("question")
    a.add_argument("--reveal", action="store_true", help="unmask placeholders locally for an authorized user")
    a.set_defaults(func=cmd_ask)
    e = sub.add_parser("eval", help="run the synthetic benchmark")
    e.add_argument("--count", type=int, default=30)
    e.set_defaults(func=cmd_eval)
    sub.add_parser("report", help="write README table, docs page and card").set_defaults(func=cmd_report)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
