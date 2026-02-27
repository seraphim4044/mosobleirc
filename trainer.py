"""Модуль подготовки и обновления индекса знаний для self-learning бота."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import faiss
import numpy as np

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - зависит от установленного стека
    OpenAI = None

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover - зависит от установленного стека
    SentenceTransformer = None


@dataclass
class TrainerConfig:
    knowledge_path: Path = Path("knowledge.json")
    index_path: Path = Path("index.faiss")
    provider: str = "local"  # auto | openai | local
    openai_embedding_model: str = "text-embedding-3-small"
    local_embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class EmbeddingProvider:
    """Провайдер эмбеддингов с поддержкой OpenAI и локальной модели."""

    def __init__(self, provider: str, openai_model: str, local_model: str) -> None:
        self._provider_mode = provider
        self._openai_model = openai_model
        self._local_model_name = local_model

        self._openai_client = None
        self._local_model = None
        self._resolved_provider = self._resolve_provider()

    @property
    def resolved_provider(self) -> str:
        return self._resolved_provider

    def _resolve_provider(self) -> str:
        if self._provider_mode == "openai":
            return "openai"
        if self._provider_mode == "local":
            return "local"

        has_openai_key = bool(os.getenv("OPENAI_API_KEY"))
        return "openai" if has_openai_key else "local"

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        if self._resolved_provider == "openai":
            return self._embed_openai(texts)
        return self._embed_local(texts)

    def _embed_openai(self, texts: Sequence[str]) -> np.ndarray:
        if OpenAI is None:
            raise RuntimeError("Провайдер openai выбран, но пакет openai не установлен.")

        if self._openai_client is None:
            self._openai_client = OpenAI()

        response = self._openai_client.embeddings.create(
            model=self._openai_model,
            input=list(texts),
        )
        vectors = np.array([item.embedding for item in response.data], dtype=np.float32)
        return _l2_normalize(vectors)

    def _embed_local(self, texts: Sequence[str]) -> np.ndarray:
        if SentenceTransformer is None:
            raise RuntimeError(
                "Локальный провайдер выбран, но пакет sentence-transformers не установлен."
            )

        if self._local_model is None:
            self._local_model = SentenceTransformer(self._local_model_name)

        vectors = self._local_model.encode(
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.astype(np.float32)


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def load_knowledge(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("knowledge.json должен содержать JSON-массив записей.")
    return data


def save_knowledge(path: Path, knowledge: List[Dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(knowledge, f, ensure_ascii=False, indent=2)


def build_faiss_index(vectors: np.ndarray) -> faiss.IndexFlatIP:
    if vectors.ndim != 2:
        raise ValueError("Матрица эмбеддингов должна быть двумерной.")
    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    if vectors.shape[0] > 0:
        index.add(vectors)
    return index


def rebuild_index(config: TrainerConfig) -> int:
    """Полная пересборка индекса по knowledge.json. Возвращает количество записей."""
    knowledge = load_knowledge(config.knowledge_path)

    if not knowledge:
        if config.index_path.exists():
            config.index_path.unlink()
        return 0

    questions = [item["question"] for item in knowledge]
    embedder = EmbeddingProvider(
        provider=config.provider,
        openai_model=config.openai_embedding_model,
        local_model=config.local_embedding_model,
    )
    vectors = embedder.embed_texts(questions)
    index = build_faiss_index(vectors)
    faiss.write_index(index, str(config.index_path))
    return len(knowledge)


def append_knowledge_entry(
    config: TrainerConfig,
    question: str,
    answer: str,
) -> Dict[str, str]:
    """Добавляет новую запись в knowledge.json и перестраивает индекс."""
    knowledge = load_knowledge(config.knowledge_path)
    next_id = (max((int(item.get("id", 0)) for item in knowledge), default=0) + 1)

    entry = {"id": next_id, "question": question.strip(), "answer": answer.strip()}
    knowledge.append(entry)
    save_knowledge(config.knowledge_path, knowledge)

    rebuild_index(config)
    return entry


if __name__ == "__main__":
    cfg = TrainerConfig()
    total = rebuild_index(cfg)
    print(f"Индекс пересобран. Записей: {total}")
