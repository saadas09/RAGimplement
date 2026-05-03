from __future__ import annotations

import sys
from pathlib import Path

from rag_engine import RAGEngine


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python implement.py <path-to-document>")
        print("Supported: .txt, .pdf, .docx (and basic text-like files)")
        return 2

    path = Path(sys.argv[1]).expanduser().resolve()
    if not path.exists() or not path.is_file():
        print(f"File not found: {path}")
        return 2

    engine = RAGEngine()
    data = path.read_bytes()
    text = engine.extract_text_from_bytes(filename=path.name, content_type=None, data=data)
    engine.ingest_text(text=text, document_name=path.name)

    print(f"Loaded: {path.name}")
    print("Ask a question (type 'exit' to quit)")

    while True:
        q = input("> ").strip()
        if not q:
            continue
        if q.lower() == "exit":
            break

        result = engine.ask(q)
        print("\n--- ANSWER ---")
        print(result.answer)
        print("\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())