"""
Carregamento do banco e utilitários compartilhados pelas análises das RQs.

Unidades de análise usadas em todo o pacote:

    unidade  = (run_id, eleitor_id): a trajetória de UM eleitor em UMA execução
    eleitor  = eleitor_id: a MESMA persona aparece em todas as execuções
               (o lote é reaproveitado), então observações do mesmo eleitor
               não são independentes. Toda inferência usa erros-padrão ou
               bootstrap agrupados (cluster) por eleitor_id.

Convenção dos confrontos: cada par não ordenado de estilos vira
"estilo_a x estilo_b" com estilo_a < estilo_b em ordem alfabética, e
`votou_a` é 1 (votou em estilo_a), 0 (votou em estilo_b) ou NaN (indeciso).
"""

from pathlib import Path
import json
import sqlite3
import warnings

import matplotlib

matplotlib.use("Agg")  # só salva arquivos, não abre janelas
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

from debate.candidatos import TIPOS  # noqa: E402
from persona.gerador_estatistico_pnadc_bruto import (  # noqa: E402
    DISTRIBUICAO_ESCOLARIDADE, DISTRIBUICAO_RENDA_FAIXA,
)
from schemas import INDECISO  # noqa: E402


ESTILOS = list(TIPOS)
MODO = {t.id: t.modo_persuasao for t in TIPOS.values()}

BIG_FIVE = ["abertura", "conscienciosidade", "extroversao", "amabilidade", "neuroticismo"]
MORAIS = ["cuidado_dano", "justica_reciprocidade", "lealdade_grupo", "autoridade_respeito", "pureza_santidade"]
TRACOS = BIG_FIVE + MORAIS

ESCOLARIDADE_ORDEM = {e: i for i, e in enumerate(DISTRIBUICAO_ESCOLARIDADE)}
RENDA_ORDEM = {r: i for i, r in enumerate(DISTRIBUICAO_RENDA_FAIXA)}

SEMENTE = 12345  # bootstrap / validação cruzada


def rotulo(estilo: str) -> str:
    return f"{estilo} ({MODO.get(estilo, '?')})"


# ---------------------------------------------------------------------------
# Carregamento
# ---------------------------------------------------------------------------

def carregar(db_path: str) -> dict[str, pd.DataFrame]:
    if not Path(db_path).exists():
        raise FileNotFoundError(f"banco não encontrado: {db_path}")
    with sqlite3.connect(db_path) as conn:
        t = {nome: pd.read_sql(f"SELECT * FROM {nome}", conn)
             for nome in ("runs", "eleitores", "falas", "respostas")}
    if t["runs"].empty or t["respostas"].empty:
        raise ValueError(f"o banco {db_path} não tem execuções/respostas")

    brutos = t["eleitores"].reset_index(drop=True)
    t["eleitores"] = pd.concat(
        [brutos[["run_id", "eleitor_id", "narrativa"]]]
        + [pd.json_normalize(brutos[c].map(json.loads).tolist())
           for c in ("perfil_json", "big_five_json", "fundamentos_morais_json")],
        axis=1,
    )
    t["respostas"]["mudou_de_posicao"] = t["respostas"]["mudou_de_posicao"].astype(bool)

    runs = t["runs"]
    pares = [sorted(p) for p in zip(runs["tipo_candidato_1"], runs["tipo_candidato_2"])]
    runs["estilo_a"] = [p[0] for p in pares]
    runs["estilo_b"] = [p[1] for p in pares]
    runs["confronto"] = runs["estilo_a"] + " x " + runs["estilo_b"]
    runs["orientacao"] = runs["tipo_candidato_1"] + ":" + runs["tipo_candidato_2"]
    # repetição = posição da seed entre as execuções da mesma orientação
    runs["repeticao"] = runs.groupby("orientacao")["seed"].rank(method="dense").astype(int)
    return t


def painel(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Uma linha por (execução, eleitor, rodada), com confronto, perfil e traços."""
    cols_run = ["run_id", "tipo_candidato_1", "tipo_candidato_2", "estilo_a", "estilo_b",
                "confronto", "orientacao", "repeticao", "seed", "n_rodadas"]
    p = (t["respostas"]
         .merge(t["runs"][cols_run], on="run_id")
         .merge(t["eleitores"], on=["run_id", "eleitor_id"]))
    v = p["intencao_voto"]
    p["decidido"] = v != INDECISO
    p["voto_rotulo"] = np.select([v == p["tipo_candidato_1"], v == p["tipo_candidato_2"]],
                                 ["1", "2"], default=INDECISO)
    p["votou_a"] = np.select([v == p["estilo_a"], v == p["estilo_b"]], [1.0, 0.0], default=np.nan)
    p["unidade"] = p["run_id"] + "|" + p["eleitor_id"]
    return p


def trajetorias(p: pd.DataFrame) -> pd.DataFrame:
    """Rodadas >= 1 ordenadas, com o voto anterior e `mudou` calculado a partir
    dos dados (a 1ª resposta de cada unidade nunca conta como mudança, ao
    contrário de `mudou_de_posicao`, que marca indeciso -> X na rodada 1)."""
    d = p[p["rodada"] >= 1].sort_values(["unidade", "rodada"]).copy()
    g = d.groupby("unidade")
    d["voto_anterior"] = g["intencao_voto"].shift()
    d["confianca_anterior"] = g["confianca"].shift()
    d["mudou"] = d["voto_anterior"].notna() & (d["intencao_voto"] != d["voto_anterior"])
    return d


def finais(p: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por unidade (execução, eleitor): voto na última rodada
    respondida + métricas de volatilidade da trajetória."""
    d = trajetorias(p)
    g = d.groupby("unidade")
    metricas = pd.DataFrame({
        "n_mudancas": g["mudou"].sum().astype(int),
        "n_respostas": g.size(),
        "primeira_rodada": g["rodada"].min(),
        "confianca_media": g["confianca"].mean(),
    })
    ultima_mudanca = d[d["mudou"]].groupby("unidade")["rodada"].max()
    metricas["rodada_estabilizacao"] = ultima_mudanca.reindex(metricas.index).fillna(metricas["primeira_rodada"])
    metricas["mudou_alguma_vez"] = metricas["n_mudancas"] > 0

    ult = d.loc[g["rodada"].idxmax()].set_index("unidade")
    ult = ult.rename(columns={"rodada": "rodada_final", "confianca": "confianca_final"})
    return ult.join(metricas).reset_index()


# ---------------------------------------------------------------------------
# Matriz de atributos para modelos
# ---------------------------------------------------------------------------

def features(df: pd.DataFrame, conjuntos: tuple[str, ...], interacoes: bool = False) -> pd.DataFrame:
    """
    conjuntos: qualquer combinação de "tracos", "demografia", "confronto".
    interacoes=True acrescenta traço x confronto (para modelos lineares
    captarem que o efeito de um traço depende de quais estilos se enfrentam).
    """
    partes = []
    if "tracos" in conjuntos:
        partes.append(df[TRACOS].astype(float))
    if "demografia" in conjuntos:
        demo = pd.DataFrame({
            "idade": df["idade"].astype(float),
            "escolaridade_ord": df["escolaridade"].map(ESCOLARIDADE_ORDEM).astype(float),
            "renda_ord": df["renda_faixa"].map(RENDA_ORDEM).astype(float),
            "feminino": (df["genero"] == "feminino").astype(float),
            "rural": (df["situacao_domicilio"] == "rural").astype(float),
        }, index=df.index)
        cat = pd.get_dummies(df[["regiao", "raca_cor"]], drop_first=True, dtype=float)
        partes += [demo.fillna(demo.median()), cat]
    conf = None
    if "confronto" in conjuntos and df["confronto"].nunique() > 1:
        conf = pd.get_dummies(df["confronto"], prefix="conf", drop_first=True, dtype=float)
        partes.append(conf)
    if interacoes and conf is not None and "tracos" in conjuntos:
        for c in conf.columns:
            partes.append(df[TRACOS].astype(float).mul(conf[c], axis=0).add_suffix(f"__x__{c}"))
    if not partes:
        return pd.DataFrame(index=df.index)
    X = pd.concat(partes, axis=1)
    return X.loc[:, X.std() > 0]  # remove colunas constantes


def padronizar(X: pd.DataFrame) -> pd.DataFrame:
    return (X - X.mean()) / X.std(ddof=0)


# ---------------------------------------------------------------------------
# Estatística
# ---------------------------------------------------------------------------

def ic_proporcao_cluster(k: np.ndarray, n: np.ndarray, B: int = 2000, alfa: float = 0.05,
                         semente: int = SEMENTE) -> tuple[float, float]:
    """IC por bootstrap de clusters para sum(k)/sum(n) (k, n por cluster)."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    if len(k) < 2 or n.sum() == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(semente)
    idx = rng.integers(0, len(k), size=(B, len(k)))
    with np.errstate(invalid="ignore", divide="ignore"):
        est = k[idx].sum(1) / n[idx].sum(1)
    est = est[~np.isnan(est)]
    return tuple(np.quantile(est, [alfa / 2, 1 - alfa / 2]))


def ajustar_cluster(modelo: str, y: pd.Series, X: pd.DataFrame, grupos: pd.Series):
    """Logit / Poisson / OLS com erro-padrão robusto agrupado por `grupos`.
    Devolve None (com aviso) se o modelo não convergir ou houver separação."""
    Xc = sm.add_constant(X, has_constant="add")
    familia = {"logit": lambda: sm.Logit(y, Xc),
               "poisson": lambda: sm.GLM(y, Xc, family=sm.families.Poisson()),
               "ols": lambda: sm.OLS(y, Xc)}[modelo]
    codigos = pd.factorize(grupos)[0]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kw = {"disp": 0} if modelo == "logit" else {}
            res = familia().fit(cov_type="cluster", cov_kwds={"groups": codigos}, **kw)
        coefs_pred = res.params.drop("const", errors="ignore").abs()
        if (not np.all(np.isfinite(res.bse))
                or (modelo != "ols" and ((res.bse > 10).any() or (coefs_pred > 10).any()))):
            raise ValueError("separação quase perfeita / amostra pequena")
        return res
    except Exception as e:  # noqa: BLE001
        print(f"    [aviso] modelo {modelo} não ajustado: {e}")
        return None


def tabela_coeficientes(res, exponenciar: bool, nome_efeito: str) -> pd.DataFrame:
    ic = res.conf_int()
    tab = pd.DataFrame({"coef": res.params, "ep_cluster": res.bse, "z": res.tvalues,
                        "p": res.pvalues, "ic_inf": ic[0], "ic_sup": ic[1]})
    if exponenciar:
        tab[nome_efeito] = np.exp(tab["coef"])
        tab[f"{nome_efeito}_ic_inf"] = np.exp(tab["ic_inf"])
        tab[f"{nome_efeito}_ic_sup"] = np.exp(tab["ic_sup"])
    return tab.drop(index="const", errors="ignore")


def fdr(p: pd.Series) -> pd.Series:
    """Correção de Benjamini-Hochberg (ignora NaN)."""
    out = pd.Series(np.nan, index=p.index)
    ok = p.notna()
    if ok.any():
        out[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return out


def fleiss_kappa(contagens: np.ndarray) -> float:
    """contagens: (sujeitos x categorias), cada linha soma o nº de avaliadores."""
    contagens = np.asarray(contagens, float)
    n = contagens.sum(1)
    contagens, n = contagens[n > 1], n[n > 1]
    if len(n) == 0:
        return np.nan
    p_j = contagens.sum(0) / n.sum()
    P_i = ((contagens ** 2).sum(1) - n) / (n * (n - 1))
    P_e = (p_j ** 2).sum()
    return np.nan if np.isclose(P_e, 1) else (P_i.mean() - P_e) / (1 - P_e)


# ---------------------------------------------------------------------------
# Saída
# ---------------------------------------------------------------------------

class Saida:
    """Salva tabelas (CSV no padrão do Excel em português: `;` e vírgula
    decimal) e figuras numa pasta, e guarda tudo para o resumo em Markdown."""

    def __init__(self, pasta: str):
        self.pasta = Path(pasta)
        self.pasta.mkdir(parents=True, exist_ok=True)
        self.secoes: list[tuple[str, str, object]] = []  # (tipo, titulo, conteudo)

    def titulo(self, texto: str):
        print(f"\n{'=' * 78}\n{texto}\n{'=' * 78}")
        self.secoes.append(("h2", texto, None))

    def nota(self, texto: str):
        print(f"  {texto}")
        self.secoes.append(("nota", texto, None))

    def tabela(self, df: pd.DataFrame, nome: str, titulo: str, index: bool = True):
        df.to_csv(self.pasta / f"{nome}.csv", sep=";", decimal=",", index=index, encoding="utf-8-sig")
        with pd.option_context("display.width", 200, "display.max_columns", 30,
                               "display.float_format", "{:.3f}".format):
            texto = df.to_string(index=index)
        print(f"\n-- {titulo}  [{nome}.csv]\n{texto}")
        self.secoes.append(("tabela", f"{titulo} (`{nome}.csv`)", texto))

    def figura(self, fig, nome: str, titulo: str):
        fig.tight_layout()
        fig.savefig(self.pasta / f"{nome}.png", dpi=220, bbox_inches="tight")
        plt.close(fig)
        print(f"  [figura] {nome}.png")
        self.secoes.append(("figura", titulo, f"{nome}.png"))

    def escrever_markdown(self, cabecalho: str):
        linhas = [f"# {cabecalho}", ""]
        for tipo, titulo, conteudo in self.secoes:
            if tipo == "h2":
                linhas += [f"## {titulo}", ""]
            elif tipo == "nota":
                linhas += [f"- {titulo}"]
            elif tipo == "tabela":
                linhas += ["", f"**{titulo}**", "", "```", conteudo, "```", ""]
            elif tipo == "figura":
                linhas += ["", f"![{titulo}]({conteudo})", ""]
        caminho = self.pasta / "resumo.md"
        caminho.write_text("\n".join(linhas), encoding="utf-8")
        return caminho

