import json

import pytest

from llm.client import _normalizar_campos
from tests.fakes import LLMFalso

CAMPOS = ["intencao_voto", "confianca", "justificativa"]


def test_normaliza_sinonimos_dos_campos():
    data = _normalizar_campos({"voto": "1", "certeza": 0.5, "motivo": "x"}, CAMPOS)
    assert data["intencao_voto"] == "1"
    assert data["confianca"] == 0.5
    assert data["justificativa"] == "x"


def test_nao_sobrescreve_campo_que_ja_existe():
    data = _normalizar_campos({"intencao_voto": "2", "voto": "1"}, ["intencao_voto"])
    assert data["intencao_voto"] == "2"


def test_rejeita_resposta_que_nao_e_objeto():
    with pytest.raises(ValueError):
        _normalizar_campos(["1", "2"], CAMPOS)


def test_gerar_json_tenta_de_novo_ate_vir_valido():
    llm = LLMFalso(respostas_json=[
        "isso não é json",
        json.dumps({"intencao_voto": "1"}),  # campos faltando
        json.dumps({"voto": "2", "confianca": 0.4, "justificativa": "ok"}),
    ])
    data = llm.gerar_json("sys", "prompt", CAMPOS)
    assert data["intencao_voto"] == "2"
    assert llm.chamadas == 3


def test_gerar_json_desiste_depois_do_limite():
    llm = LLMFalso(respostas_json=["{}"] * 10)
    with pytest.raises(ValueError, match="JSON inválido"):
        llm.gerar_json("sys", "prompt", CAMPOS)
    assert llm.chamadas == llm.config.max_tentativas_json
