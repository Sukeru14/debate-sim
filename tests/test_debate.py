import sqlite3
from pathlib import Path

import pytest

from debate.agentes import AgenteEleitor
from debate.candidatos import TIPOS
from debate.orquestrador import OrquestradorDebate
from schemas import INDECISO, carregar_eleitores_json, salvar_eleitores_json
from storage.db import Storage
from tests.fakes import LLMFalso

LOTE = Path(__file__).resolve().parent.parent / "personas" / "lote_final.json"


@pytest.fixture
def eleitores():
    return carregar_eleitores_json(str(LOTE))[:3]


def test_lote_do_tcc_carrega_e_volta_igual(eleitores, tmp_path):
    destino = tmp_path / "lote.json"
    salvar_eleitores_json(eleitores, str(destino))
    assert carregar_eleitores_json(str(destino)) == eleitores


def test_lote_do_tcc_tem_50_eleitores_com_tracos_entre_0_e_1():
    todos = carregar_eleitores_json(str(LOTE))
    assert len(todos) == 50
    for p in todos:
        tracos = list(vars(p.big_five).values()) + list(vars(p.fundamentos_morais).values())
        assert all(0 <= t <= 1 for t in tracos)


@pytest.mark.parametrize("resposta, esperado", [
    ({"intencao_voto": "Candidato 1", "confianca": 0.7, "justificativa": " a "}, ("emocional", 0.7)),
    ({"intencao_voto": "2", "confianca": 85, "justificativa": "b"}, ("logico", 0.85)),
    ({"intencao_voto": "Indeciso", "confianca": 0.1, "justificativa": "c"}, (INDECISO, 0.1)),
])
def test_eleitor_converte_rotulo_no_tipo_de_candidato(eleitores, resposta, esperado):
    eleitor = AgenteEleitor(eleitores[0], {"1": "emocional", "2": "logico"}, LLMFalso())
    data = eleitor._validar(resposta)
    assert (data["intencao_voto"], data["confianca"]) == esperado


@pytest.mark.parametrize("resposta", [
    {"intencao_voto": "1 ou 2", "confianca": 0.5, "justificativa": ""},
    {"intencao_voto": "1", "confianca": 150, "justificativa": ""},
])
def test_eleitor_rejeita_resposta_ambigua_ou_fora_da_escala(eleitores, resposta):
    eleitor = AgenteEleitor(eleitores[0], {"1": "emocional", "2": "logico"}, LLMFalso())
    with pytest.raises(ValueError):
        eleitor._validar(resposta)


def test_debate_completo_com_llm_falso(eleitores, tmp_path):
    db = tmp_path / "teste.db"
    storage = Storage(str(db))
    orq = OrquestradorDebate("run_teste", TIPOS["emocional"], TIPOS["logico"], eleitores,
                             LLMFalso(voto_padrao="2"), storage, max_workers=2)
    orq.rodar(n_rodadas=2)
    storage.close()

    conn = sqlite3.connect(db)
    falas = conn.execute("SELECT rodada, ordem, orador, tipo_fala FROM falas ORDER BY rodada, ordem").fetchall()
    respostas = conn.execute("SELECT rodada, intencao_voto FROM respostas").fetchall()

    # 1 pergunta + 4 falas por rodada
    assert len(falas) == 10
    # quem abre alterna: rodada 1 abre o Candidato 1, rodada 2 abre o Candidato 2
    assert falas[1][2] == "Candidato 1"
    assert falas[6][2] == "Candidato 2"
    # rodada 0 (todos indecisos) + 2 rodadas avaliadas
    assert len(respostas) == 3 * len(eleitores)
    assert {v for r, v in respostas if r == 0} == {INDECISO}
    assert {v for r, v in respostas if r > 0} == {"logico"}
