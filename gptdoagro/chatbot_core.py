"""Núcleo testável do chatbot do GPTdoagro.

As funções de montagem de prompt e de validação da resposta foram extraídas do
notebook para um módulo próprio, sem dependência de rede nem da API da Groq, de
modo que possam ser importadas e testadas de forma isolada.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass
class PromptTemplates:
    system: str
    instructions: str
    response_format: str
    persona: str


class ShortTermMemory:
    """Guarda as últimas trocas da conversa, descartando as mais antigas."""

    def __init__(self, max_turns: int = 5) -> None:
        if max_turns < 1:
            raise ValueError("max_turns deve ser pelo menos 1")
        self.max_turns = max_turns
        self.turns: List[Tuple[str, str]] = []

    def add(self, user: str, assistant: str) -> None:
        self.turns.append((user, assistant))
        if len(self.turns) > self.max_turns:
            self.turns.pop(0)

    def format(self) -> str:
        return "\n".join(
            f"Usuário: {u}\nAssistente: {a}" for u, a in self.turns
        )


def build_prompt(
    user_query: str,
    templates: PromptTemplates,
    domain_kb: List[Dict[str, str]],
    memory: ShortTermMemory,
) -> Tuple[str, str]:
    """Monta o par (system, user) enviado ao modelo."""
    kb_text = "\n".join(f"[{d['id']}] {d['text']}" for d in domain_kb)
    mem = memory.format()

    system = f"{templates.system}\n{templates.persona}\n{templates.instructions}"

    user = (
        f"DOMAIN_KB:\n{kb_text}\n\n"
        f"MEMORIA:\n{mem}\n\n"
        f"PERGUNTA:\n{user_query}\n\n"
        f"FORMATO_RESPOSTA:\n{templates.response_format}"
    )
    return system, user


def validate_response(text: str) -> Dict[str, object]:
    """Extrai e valida o JSON da resposta; devolve um erro estruturado se falhar."""
    try:
        match = re.search(r"\{.*\}", text or "", re.DOTALL)
        if match is None:
            raise ValueError("Nenhum JSON encontrado na resposta")
        data = json.loads(match.group())

        for key in ("answer", "sources", "confidence"):
            if key not in data:
                raise ValueError(f"Campo ausente: {key}")

        return data
    except Exception as e:  # noqa: BLE001 - devolve erro estruturado
        return {
            "answer": "Erro de validação",
            "sources": [],
            "confidence": "unknown",
            "notes": str(e),
        }
