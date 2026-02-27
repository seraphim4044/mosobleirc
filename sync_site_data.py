"""Массовая синхронизация базы знаний из сайта-парсера."""

from __future__ import annotations

from typing import Dict, List, Set, Tuple

from parsers.suvk_parser import parse_site
from trainer import TrainerConfig, load_knowledge, rebuild_index, save_knowledge


def merge_entries(existing: List[Dict[str, str]], incoming: List[Dict[str, str]]) -> List[Dict[str, str]]:
    seen: Set[Tuple[str, str]] = {
        (item.get("question", "").strip().lower(), item.get("answer", "").strip().lower())
        for item in existing
    }
    next_id = max((int(item.get("id", 0)) for item in existing), default=0)

    for entry in incoming:
        q = entry.get("question", "").strip()
        a = entry.get("answer", "").strip()
        if not q or not a:
            continue
        key = (q.lower(), a.lower())
        if key in seen:
            continue
        next_id += 1
        existing.append({"id": next_id, "question": q, "answer": a})
        seen.add(key)

    return existing


def sync_from_site() -> int:
    cfg = TrainerConfig()
    existing = load_knowledge(cfg.knowledge_path)
    incoming = parse_site()
    merged = merge_entries(existing, incoming)
    save_knowledge(cfg.knowledge_path, merged)
    rebuild_index(cfg)
    return len(incoming)


if __name__ == "__main__":
    total = sync_from_site()
    print(f"Синхронизация завершена. Импортировано элементов: {total}")
