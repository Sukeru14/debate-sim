# Simulação de debate eleitoral com agentes LLM

![testes](https://github.com/Sukeru14/debate-sim/actions/workflows/tests.yml/badge.svg)

*Multi-agent LLM simulation of a Brazilian TV election debate. Two candidate agents (emotional, logical or credibility-based rhetoric) debate under a moderator while 50 synthetic voters, built from real census microdata (IBGE PNAD Contínua) plus Big Five and Moral Foundations traits, update their vote intention every round. Runs locally on Llama 3.1 8B through Ollama; results are stored in SQLite and analysed with pandas, statsmodels and scikit-learn. Undergraduate thesis (Computer Science, UFRRJ, 2026).*

Dois candidatos debatem, um mediador faz as perguntas e N eleitores
simulados assistem e atualizam a intenção de voto a cada rodada. Os
eleitores combinam perfil sociodemográfico real (PNAD Contínua/IBGE),
Big Five e Fundamentos Morais.

```mermaid
flowchart LR
    PNAD[(PNAD Contínua)] --> G[gerar_personas.py]
    G --> P[50 eleitores<br/>perfil + Big Five + MFT]
    M[Mediador] --> C1[Candidato 1]
    M --> C2[Candidato 2]
    C1 <--> C2
    C1 --> E[Eleitores avaliam<br/>em paralelo]
    C2 --> E
    P --> E
    E --> DB[(SQLite)]
    DB --> A[analysis/<br/>RQ1 a RQ4]
```

## Pré-requisitos

1. Python 3.10+
2. [Ollama](https://ollama.com) rodando (`ollama serve`) com o modelo: `ollama pull llama3.1:8b` (o padrão do código é `llama3.1:latest`, que no Ollama aponta para a mesma versão 8B)
3. `pip install -r requirements.txt`

## Pipeline

### 1. Gerar os eleitores

```bash
python gerar_personas.py --n 50 --arquivo storage/PNADC_012026.txt --out personas/lote_final.json
```

- O perfil (idade, gênero, UF/região, raça/cor, urbano/rural) é sorteado do
  arquivo bruto da PNAD Contínua (FTP do IBGE), com peso amostral.
  Escolaridade e renda vêm de distribuições aproximadas (ver
  docstring de `persona/gerador_estatistico_pnadc_bruto.py`).
- Big Five e Fundamentos Morais são **sorteados** de forma independente
  (normal truncada em [0, 1]), não gerados pelo LLM. O LLM só escreve a
  narrativa da persona.

O JSON gerado é legível e pode ser editado à mão. O lote usado no TCC
(50 eleitores, seed 42) está em `personas/lote_final.json`.

### 2. Rodar o experimento

```bash
python main.py --personas personas/lote_final.json --rodadas 5 --contrabalancear --repeticoes 2
```

Roda os 3 confrontos com o **mesmo** lote de eleitores e salva tudo em
`storage/experimento.db`. Opções principais:

| Opção | Efeito |
|---|---|
| `--confrontos emocional:logico ...` | roda só os confrontos indicados |
| `--contrabalancear` | repete cada confronto com os rótulos 1/2 invertidos |
| `--repeticoes N` | N repetições por confronto (seed muda a cada uma) |
| `--seed`, `--temperatura`, `--modelo` | configuração do LLM |
| `--max-rodadas-historico N` | rodadas anteriores enviadas como contexto (0 = todas) |

### 3. Analisar os resultados

```bash
# análise completa (validação + RQ1 a RQ4 -> CSVs, PNGs e resumo.md)
python -m analysis.relatorio --db storage/experimento.db
```

Gera tabelas `.csv`, figuras `.png` e `resumo.md` em `analysis/resultados/<nome_do_banco>/`.

### 4. Testes

```bash
pip install pytest
pytest -q tests
```

Os testes usam um LLM falso, então não precisam do Ollama: cobrem a validação do JSON dos eleitores, as novas tentativas do cliente, a leitura do lote de personas e um debate completo de 2 rodadas gravado no SQLite. Rodam no GitHub Actions a cada push.

## Perguntas de Pesquisa (RQs) do TCC

- **RQ1 (Eficácia persuasiva dos estilos retóricos):** Qual modo de persuasão (*pathos*, *logos* ou *ethos*) apresenta maior eficácia de captação e retenção de votos em confrontos diretos sob controle estrito de plataforma e biografia?
- **RQ2 (Alinhamento psicológico e moral):** Como os traços de personalidade (Big Five) e os fundamentos morais (MFT) modulam a suscetibilidade e a afinidade dos eleitores simulados a cada estilo de argumentação?
- **RQ3 (Evolução da convicção e volatilidade):** De que maneira o avanço das rodadas temáticas afeta a estabilidade da intenção de voto e a evolução do grau de confiança reportado pelos eleitores?
- **RQ4 (Previsibilidade e robustez da modelagem):** As características sociodemográficas e psicométricas das personas são preditivas da escolha final e da propensão à mudança de voto? Os resultados da simulação mostram-se consistentes frente a variações estocásticas do LLM e ao contrabalanceamento de ordem e rótulo dos candidatos?

## Desenho experimental

### Tipos de candidato (`debate/candidatos.py`)

Baseados nos três modos de persuasão da *Retórica* de Aristóteles:

| Tipo | Modo | Como convence | Evita |
|---|---|---|---|
| `emocional` | pathos | histórias de pessoas comuns, empatia, esperança/indignação | números, currículo |
| `logico` | logos | diagnóstico → proposta → resultado, números e metas | apelos emocionais, currículo |
| `credibilidade` | ethos | trajetória, integridade, compromissos cumpridos | estatísticas, dramatização |

**Controle:** os três têm a mesma trajetória e a mesma plataforma, com
propostas neutras para cada tema. Só muda a forma de argumentar. Os
eleitores veem apenas "Candidato 1" e "Candidato 2", e o tipo fica
registrado só no banco.

### Estrutura de cada rodada

```
mediador pergunta (tema fixo) -> abertura do 1º -> abertura do 2º
  -> réplica do 1º -> tréplica do 2º -> eleitores avaliam (em paralelo)
```

- Quem abre alterna a cada rodada, inspirando-se nos debates
  televisionados brasileiros (Lei nº 9.504/1997) e neutralizando a
  vantagem do primeiro orador.
- Todos os eleitores começam indecisos (rodada 0, gravada sem chamar o LLM).
- O eleitor recebe o debate recente e a própria intenção/confiança da
  rodada anterior, e devolve `intencao_voto`, `confianca` e `justificativa`.
  O voto é validado e gravado como o id do tipo escolhido.

### Banco (`storage/db.py`)

| Tabela | Conteúdo |
|---|---|
| `runs` | uma linha por confronto/repetição: tipos, modelo, seed, temperatura |
| `eleitores` | persona de cada eleitor em cada execução |
| `falas` | pergunta do mediador e falas dos candidatos (com tipo e ordem) |
| `respostas` | intenção de voto de cada eleitor por rodada |

O mesmo `eleitor_id` aparece em várias execuções: sempre cruzar por
`(run_id, eleitor_id)`.

## Estrutura

```
gerar_personas.py          etapa 1: gera o lote de eleitores
main.py                    etapa 2: roda os confrontos
schemas.py                 dataclasses e I/O do JSON de personas
llm/client.py              cliente Ollama (texto e JSON validado)
debate/candidatos.py       tipos de candidato, trajetória e plataforma
debate/agentes.py          mediador, candidato, eleitor (prompts)
debate/orquestrador.py     loop de rodadas
persona/                   perfil (PNAD bruta) e traços subjetivos
storage/db.py              SQLite
analysis/                  validação e análise das 4 RQs (relatorio.py, rq1..rq4)
personas/lote_final.json   lote de 50 eleitores usado no TCC
tests/                     testes com LLM falso (sem Ollama)
```

## Limitações conhecidas

1. Escolaridade e renda são sorteadas de forma independente do resto do
   perfil.
2. Os traços subjetivos são independentes entre si e do perfil
   demográfico.
3. O candidato `logico` usa números estimados pelo próprio modelo, e não
   dados reais.
4. Modelos ~8B podem ser pouco sensíveis a nuances de persona.
5. Mesmo com seed fixa, avaliar eleitores em paralelo pode tornar a saída
   do Ollama não determinística. Para reprodutibilidade estrita, usar
   `--workers 1`.
6. `mudou_de_posicao` na rodada 1 marca a primeira decisão (indeciso → X),
   não uma mudança de opinião.
