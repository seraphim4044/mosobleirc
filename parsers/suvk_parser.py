"""Парсер-заготовка для https://suvk-cdn.mosenergosbyt.ru.

Цель: массово загружать FAQ/инструкции и конвертировать их в entries для knowledge.json.
"""

from __future__ import annotations

from typing import Dict, List



DEFAULT_SOURCE_URL = "https://suvk-cdn.mosenergosbyt.ru"


def fetch_page(url: str = DEFAULT_SOURCE_URL, timeout_s: int = 20) -> str:
    import requests

    response = requests.get(url, timeout=timeout_s)
    response.raise_for_status()
    return response.text


def extract_qa_pairs(html: str) -> List[Dict[str, str]]:
    """Эвристический extractor: берет заголовки + ближайшие текстовые блоки.

    При необходимости можно заменить на более точные CSS/XPath правила конкретного сайта.
    """
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    result: List[Dict[str, str]] = []

    headings = soup.select("h1, h2, h3, .faq-question, [data-faq-question]")
    seen = set()

    for h in headings:
        question = h.get_text(" ", strip=True)
        if len(question) < 8:
            continue
        sibling = h.find_next(["p", "div", "li"])
        if sibling is None:
            continue
        answer = sibling.get_text(" ", strip=True)
        key = (question, answer)
        if len(answer) < 12 or key in seen:
            continue
        seen.add(key)
        result.append({"question": question, "answer": answer})

    return result


def parse_site(url: str = DEFAULT_SOURCE_URL) -> List[Dict[str, str]]:
    html = fetch_page(url)
    return extract_qa_pairs(html)
