from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path

import chromadb
from groq import Groq
from sentence_transformers import SentenceTransformer

from groq_env import get_groq_api_key, get_groq_model


@dataclass
class AskResult:
    answer: str
    context: str
    sources: list[str]


class RAGEngine:
    """A minimal RAG engine over the active uploaded document set."""

    def __init__(
        self,
        *,
        chroma_path: str | Path = "chroma_db",
        collection_name: str = "rag_document",
        n_results: int = 3,
        embedding_model: str = "all-MiniLM-L6-v2",
        max_chunk_chars: int = 1200,
        chunk_overlap_chars: int = 150,
    ) -> None:
        self.chroma_path = Path(chroma_path)
        self.collection_name = collection_name
        self.n_results = n_results
        self.max_chunk_chars = max_chunk_chars
        self.chunk_overlap_chars = chunk_overlap_chars

        self.chroma_path.mkdir(parents=True, exist_ok=True)
        self._state_path = self.chroma_path / f"{collection_name}.state.json"

        self.model = SentenceTransformer(embedding_model)
        self.client = chromadb.PersistentClient(path=str(self.chroma_path))
        self.collection = self._get_or_create_collection()

        state = self._read_state()
        stored_names = state.get("document_names") or []
        if isinstance(stored_names, str):
            stored_names = [stored_names]
        self.active_document_names: list[str] = [n for n in stored_names if n]
        self.active_document_name: str | None = self._format_active_name(self.active_document_names)
        self.active_document_sha1: str | None = state.get("document_sha1")

        script_dir = Path(__file__).resolve().parent
        dotenv_path = script_dir / ".env"
        self.groq_client = Groq(api_key=get_groq_api_key(dotenv_path=str(dotenv_path)))

    def _read_state(self) -> dict:
        try:
            return json.loads(self._state_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except Exception:
            return {}

    def _write_state(self, state: dict) -> None:
        self._state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    def _get_or_create_collection(self):
        try:
            return self.client.get_collection(name=self.collection_name)
        except Exception:
            return self.client.create_collection(name=self.collection_name)

    @staticmethod
    def _clean_text(text: str) -> str:
        text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
        text = text.replace("\u00a0", " ")
        return text.strip()

    @staticmethod
    def _format_active_name(names: list[str]) -> str | None:
        if not names:
            return None
        if len(names) == 1:
            return names[0]
        return f"{len(names)} documents"

    def _chunk_text(self, text: str) -> list[str]:
        text = self._clean_text(text)
        if not text:
            return []

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
        if not paragraphs:
            paragraphs = [text]

        chunks: list[str] = []
        buf = ""

        def flush_buf() -> None:
            nonlocal buf
            if buf.strip():
                chunks.append(buf.strip())
            buf = ""

        for para in paragraphs:
            if not buf:
                candidate = para
            else:
                candidate = f"{buf}\n\n{para}"

            if len(candidate) <= self.max_chunk_chars:
                buf = candidate
                continue

            flush_buf()

            if len(para) <= self.max_chunk_chars:
                buf = para
                continue

            start = 0
            step = max(1, self.max_chunk_chars - self.chunk_overlap_chars)
            while start < len(para):
                end = min(len(para), start + self.max_chunk_chars)
                piece = para[start:end].strip()
                if piece:
                    chunks.append(piece)
                if end >= len(para):
                    break
                start += step

        flush_buf()
        return chunks

    def _rebuild_collection(self, *, documents: list[tuple[str, str]], document_sha1: str) -> None:
        try:
            self.client.delete_collection(name=self.collection_name)
        except Exception:
            pass

        self.collection = self.client.create_collection(name=self.collection_name)

        all_chunks: list[str] = []
        all_metadatas: list[dict] = []
        all_ids: list[str] = []

        for doc_index, (document_name, text) in enumerate(documents):
            chunks = self._chunk_text(text)
            if not chunks:
                raise ValueError(f"No text could be extracted from '{document_name}'")

            for chunk_index, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                all_metadatas.append({"source": document_name, "chunk": chunk_index, "doc_index": doc_index})
                all_ids.append(f"doc_{doc_index}_chunk_{chunk_index}")

        embeddings = self.model.encode(all_chunks)

        self.collection.add(
            documents=all_chunks,
            embeddings=embeddings.tolist(),
            metadatas=all_metadatas,
            ids=all_ids,
        )

        self.active_document_names = [name for name, _ in documents]
        self.active_document_name = self._format_active_name(self.active_document_names)
        self.active_document_sha1 = document_sha1
        self._write_state(
            {
                "document_sha1": document_sha1,
                "document_name": self.active_document_name,
                "document_names": self.active_document_names,
                "chunks": len(all_chunks),
            }
        )

    def has_document(self) -> bool:
        try:
            return (self.collection.count() or 0) > 0
        except Exception:
            return False

    def ingest_text(self, *, text: str, document_name: str) -> None:
        text = self._clean_text(text)
        if not text:
            raise ValueError("Uploaded document is empty")

        self.ingest_documents(documents=[(document_name, text)])

    def ingest_documents(self, *, documents: list[tuple[str, str]]) -> None:
        cleaned: list[tuple[str, str]] = []
        for name, text in documents:
            clean_name = (name or "document").strip() or "document"
            clean_text = self._clean_text(text)
            if not clean_text:
                raise ValueError(f"Uploaded document '{clean_name}' is empty")
            cleaned.append((clean_name, clean_text))

        if not cleaned:
            raise ValueError("No documents were provided")

        fingerprint = "\n\n".join([f"{name}\0{text}" for name, text in cleaned])
        document_sha1 = hashlib.sha1(fingerprint.encode("utf-8")).hexdigest()
        state = self._read_state()
        if state.get("document_sha1") == document_sha1 and self.has_document():
            stored_names = state.get("document_names") or state.get("document_name") or []
            if isinstance(stored_names, str):
                stored_names = [stored_names]
            self.active_document_names = [n for n in stored_names if n]
            self.active_document_name = self._format_active_name(self.active_document_names) or "documents"
            self.active_document_sha1 = document_sha1
            return

        self._rebuild_collection(documents=cleaned, document_sha1=document_sha1)

    @staticmethod
    def extract_text_from_bytes(*, filename: str, content_type: str | None, data: bytes) -> str:
        ext = Path(filename).suffix.lower()
        ctype = (content_type or "").lower()

        if ext in {".txt", ".md", ".csv", ".json", ".xml", ".py", ".log"} or ctype.startswith("text/"):
            return data.decode("utf-8", errors="replace")

        if ext in {".html", ".htm"}:
            raw = data.decode("utf-8", errors="replace")
            raw = re.sub(r"<script[\s\S]*?</script>", " ", raw, flags=re.IGNORECASE)
            raw = re.sub(r"<style[\s\S]*?</style>", " ", raw, flags=re.IGNORECASE)
            raw = re.sub(r"<[^>]+>", " ", raw)
            return re.sub(r"\s+", " ", raw)

        if ext == ".pdf" or ctype == "application/pdf":
            try:
                from pypdf import PdfReader
            except Exception as e:
                raise ValueError("PDF support is not installed (missing pypdf)") from e

            reader = PdfReader(io.BytesIO(data))
            parts: list[str] = []
            for page in reader.pages:
                try:
                    parts.append(page.extract_text() or "")
                except Exception:
                    parts.append("")
            return "\n\n".join([p for p in parts if p.strip()])

        if ext == ".docx" or ctype in {
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        }:
            try:
                from docx import Document
            except Exception as e:
                raise ValueError("DOCX support is not installed (missing python-docx)") from e

            doc = Document(io.BytesIO(data))
            paras = [p.text for p in doc.paragraphs if (p.text or "").strip()]
            return "\n\n".join(paras)

        # Fallback: try to decode as UTF-8 text.
        decoded = data.decode("utf-8", errors="replace")
        decoded = decoded.strip()
        if len(decoded) < 20:
            raise ValueError("Unsupported document type. Please upload txt, pdf, or docx.")
        return decoded

    def ask(self, question: str) -> AskResult:
        question = (question or "").strip()
        if not question:
            raise ValueError("Question cannot be empty")

        if not self.has_document():
            raise ValueError("No document uploaded yet")

        query_embedding = self.model.encode([question])
        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=self.n_results,
        )

        retrieved_docs = results.get("documents", [[]])[0] or []
        context = "\n".join(retrieved_docs)

        prompt = f"""
You are an AI assistant answering questions based ONLY on the provided context.

Context:
{context}

Question:
{question}

Instructions:
- Answer ONLY using the context above
- If the answer is not in the context, say: \"I don't know based on the provided document\"
- Be clear and concise

Answer:
"""

        groq_model = get_groq_model()
        try:
            response = self.groq_client.chat.completions.create(
                model=groq_model,
                messages=[{"role": "user", "content": prompt}],
            )
        except Exception as e:
            msg = str(e)
            if "decommissioned" in msg or ("model" in msg and "supported" in msg):
                raise RuntimeError(
                    f"Groq model '{groq_model}' is not available. Set GROQ_MODEL to a supported model name."
                ) from e
            raise

        answer = (response.choices[0].message.content or "").strip()
        return AskResult(answer=answer, context=context, sources=retrieved_docs)


# Back-compat name (older code referenced PolicyRAG)
PolicyRAG = RAGEngine
