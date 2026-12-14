"""LLM falso para testar a orquestração sem Ollama."""
import json

from llm.client import ConfigLLM, LLMClient


class LLMFalso(LLMClient):
    """Responde texto fixo e, para JSON, devolve as respostas da fila em ordem."""

    def __init__(self, respostas_json=None, voto_padrao="1"):
        super().__init__(ConfigLLM(seed=42))
        self.respostas_json = list(respostas_json or [])
        self.voto_padrao = voto_padrao
        self.chamadas = 0

    def _chamar(self, system, prompt, formato_json=False, tentativa=0):
        self.chamadas += 1
        if not formato_json:
            return f'"Fala {self.chamadas}"'
        if self.respostas_json:
            return self.respostas_json.pop(0)
        return json.dumps({"intencao_voto": self.voto_padrao, "confianca": 0.8,
                           "justificativa": "Gostei da proposta."})
