"""Coleta de evidências na web (DuckDuckGo via `ddgs`) — tratadas como DADO NÃO CONFIÁVEL."""
from __future__ import annotations

import re

try:
    from ddgs import DDGS
except ImportError:  # app continua funcionando sem busca web
    DDGS = None

_MAX_BODY = 400


def _clean(text: str) -> str:
    """Remove '<' e '>' (evita fechar/forjar as tags do prompt) e espaços repetidos."""
    text = re.sub(r"[<>]", " ", text or "")
    return re.sub(r"\s+", " ", text).strip()


def collect_evidence(situation: str, per_query: int = 5, limit: int = 8) -> list[dict]:
    """Roda 2 consultas (a situação e 'tendências/riscos') e devolve fontes sem duplicatas."""
    if DDGS is None:
        return []
    base = situation.strip()[:200]
    queries = [base, f"{base[:150]} tendências previsões riscos"]
    seen: set[str] = set()
    sources: list[dict] = []
    for q in queries:
        try:
            results = DDGS().text(q, region="br-pt", max_results=per_query)
        except Exception:
            continue  # falha de rede/limite: segue com o que tiver
        for r in results or []:
            url = r.get("href", "")
            if not url or url in seen:
                continue
            seen.add(url)
            sources.append(
                {"title": _clean(r.get("title", ""))[:150], "url": url,
                 "snippet": _clean(r.get("body", ""))[:_MAX_BODY]}
            )
    return sources[:limit]


def format_evidence(sources: list[dict]) -> str:
    """Formata as fontes em tags <fonte>. O LLM é instruído a tratá-las como dados."""
    if not sources:
        return "(sem evidências externas disponíveis)"
    return "\n".join(
        f'<fonte id="{i}" url="{s["url"]}">{s["title"]} — {s["snippet"]}</fonte>'
        for i, s in enumerate(sources, 1)
    )
