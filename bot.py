"""Консольное ядро self-learning бота с семантическим поиском по базе знаний."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import faiss

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None

from trainer import EmbeddingProvider, TrainerConfig, append_knowledge_entry, load_knowledge, rebuild_index


@dataclass
class BotConfig:
    knowledge_path: Path = Path("knowledge.json")
    pending_path: Path = Path("pending.json")
    index_path: Path = Path("index.faiss")
    similarity_threshold: float = 0.8
    memory_size: int = 5
    embedding_provider: str = "local"  # local | openai | auto
    embedding_model_openai: str = "text-embedding-3-small"
    embedding_model_local: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    generation_model: str = "gpt-4o-mini"
    use_generation: bool = False


class KnowledgeBot:
    def __init__(self, config: BotConfig) -> None:
        self.config = config
        self.memory: Deque[Dict[str, str]] = deque(maxlen=config.memory_size)
        self.trainer_config = TrainerConfig(
            knowledge_path=config.knowledge_path,
            index_path=config.index_path,
            provider=config.embedding_provider,
            openai_embedding_model=config.embedding_model_openai,
            local_embedding_model=config.embedding_model_local,
        )
        self.embedder = EmbeddingProvider(
            provider=config.embedding_provider,
            openai_model=config.embedding_model_openai,
            local_model=config.embedding_model_local,
        )
        self.openai_client = OpenAI() if OpenAI is not None else None

        self.knowledge: List[Dict[str, str]] = []
        self.index: Optional[faiss.IndexFlatIP] = None
        self.load_state()

    def load_state(self) -> None:
        self._ensure_files()
        self.knowledge = load_knowledge(self.config.knowledge_path)
        if not self.config.index_path.exists() and self.knowledge:
            rebuild_index(self.trainer_config)
        self.index = faiss.read_index(str(self.config.index_path)) if self.config.index_path.exists() else None

    def _ensure_files(self) -> None:
        if not self.config.knowledge_path.exists():
            self.config.knowledge_path.write_text("[]", encoding="utf-8")
        if not self.config.pending_path.exists():
            self.config.pending_path.write_text("[]", encoding="utf-8")

    def handle_question(self, question: str) -> Tuple[str, float, Optional[Dict[str, str]]]:
        self.memory.append({"role": "user", "text": question})

        if not self.knowledge or self.index is None or self.index.ntotal == 0:
            self._append_pending(question)
            return "Я не знаю ответа.", 0.0, None

        query_vector = self.embedder.embed_texts([question])
        scores, ids = self.index.search(query_vector, k=1)
        similarity = float(scores[0][0])
        idx = int(ids[0][0])

        if idx < 0 or similarity < self.config.similarity_threshold:
            self._append_pending(question)
            answer = "Я не знаю ответа. Вопрос добавлен в очередь на проверку."
            self.memory.append({"role": "assistant", "text": answer})
            return answer, similarity, None

        entry = self.knowledge[idx]
        answer = self._generate_answer(question, entry["answer"])
        self.memory.append({"role": "assistant", "text": answer})
        return answer, similarity, entry

    def _generate_answer(self, question: str, kb_answer: str) -> str:
        if not self.config.use_generation or self.openai_client is None:
            return kb_answer
        try:
            completion = self.openai_client.chat.completions.create(
                model=self.config.generation_model,
                messages=[
                    {
                        "role": "system",
                        "content": "Ты русскоязычный ассистент. Отвечай только по базе знаний.",
                    },
                    {
                        "role": "user",
                        "content": f"Вопрос: {question}\nОтвет из KB: {kb_answer}\nСформулируй короткий ответ.",
                    },
                ],
                temperature=0.2,
            )
            return completion.choices[0].message.content.strip()
        except Exception:
            return kb_answer

    def _append_pending(self, question: str) -> None:
        pending = self.list_pending()
        if question not in pending:
            pending.append(question)
            self._save_pending(pending)

    def list_pending(self) -> List[str]:
        with self.config.pending_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return [str(item) for item in data] if isinstance(data, list) else []

    def _save_pending(self, pending: List[str]) -> None:
        with self.config.pending_path.open("w", encoding="utf-8") as f:
            json.dump(pending, f, ensure_ascii=False, indent=2)

    def add_answer_for_question(self, question: str, answer: str) -> Dict[str, str]:
        entry = append_knowledge_entry(self.trainer_config, question, answer)
        pending = [item for item in self.list_pending() if item != question]
        self._save_pending(pending)
        self.load_state()
        return entry


def main() -> None:
    bot = KnowledgeBot(BotConfig())
    print("Бот запущен. Введите вопрос (или 'exit').")
    while True:
        user_input = input("\nВы: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "выход"}:
            print("Бот: До свидания!")
            break
        answer, similarity, _ = bot.handle_question(user_input)
        print(f"Бот: {answer}")
        print(f"(confidence: {similarity:.3f})")


if __name__ == "__main__":
    main()
