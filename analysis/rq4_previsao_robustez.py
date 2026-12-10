"""
RQ4 -- Previsibilidade e robustez.

(a) PREVISIBILIDADE: as características dos eleitores predizem a escolha
    final e a propensão a mudar de voto?
    Validação cruzada agrupada por eleitor (GroupKFold: o mesmo eleitor
    nunca está no treino e no teste ao mesmo tempo, senão o modelo
    "decoraria" a persona). Compara conjuntos de atributos contra uma
    linha de base que só conhece o confronto:
        base (confronto) | demografia | traços | completo
    com regressão logística (L2; traços x confronto como interações) e
    random forest. Métrica: AUC das previsões fora da amostra, com IC 95%
    por bootstrap de eleitores. Teste de permutação para o modelo
    logístico completo: embaralha QUAL persona pertence a cada eleitor
    (preserva a dependência entre execuções) e recalcula a AUC.
    Importância por permutação (random forest) nos dados de teste.

    Alvos:  escolha  = votou no estilo A (decididos na rodada final)
            mudanca  = mudou de voto ao menos uma vez a partir da rodada 2

(b) ROBUSTEZ:
    - variação entre repetições (seeds) da mesma orientação;
    - consistência individual: o mesmo eleitor escolhe o mesmo estilo em
      todas as execuções do confronto? (kappa de Fleiss; execuções como
      "avaliadores");
    - viés de rótulo/posição: % de votos no "Candidato 1" (esperado 50%)
      e efeito de inverter os rótulos (--contrabalancear).
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analysis.comum import (SEMENTE, Saida, ajustar_cluster, features, fleiss_kappa, ic_proporcao_cluster,
                            rotulo)
from schemas import INDECISO


REPETICOES_CV = 5  # GroupKFold repetido 5x (25 folds) para estabilizar a AUC

CONJUNTOS = {
    "base (só confronto)": ("confronto",),
    "demografia": ("demografia", "confronto"),
    "tracos": ("tracos", "confronto"),
    "completo": ("tracos", "demografia", "confronto"),
}


# ---------------------------------------------------------------------------
# (a) Previsibilidade
# ---------------------------------------------------------------------------

def _modelos():
    return {
        "logistica": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
        "random_forest": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1,
                                                        random_state=SEMENTE),
    }


def _cv_auc(fabrica, X: pd.DataFrame, y: np.ndarray, grupos: np.ndarray, n_splits: int,
            repeticoes: int = 1) -> tuple[list[float], list[float]]:
    """AUC e acurácia balanceada em cada fold de teste (GroupKFold repetido,
    sorteando os grupos de novo a cada repetição). Fold sem atributos ou cujo
    treino tem uma só classe prevê a taxa de base (AUC = 0,5)."""
    aucs, accs = [], []
    for rep in range(repeticoes):
        cv = GroupKFold(n_splits, shuffle=True, random_state=SEMENTE + rep)
        for tr, te in cv.split(X, y, grupos):
            if len(np.unique(y[te])) < 2:
                continue
            if X.shape[1] == 0 or len(np.unique(y[tr])) < 2:
                prob = np.full(len(te), y[tr].mean())
            else:
                prob = fabrica().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
            aucs.append(roc_auc_score(y[te], prob))
            accs.append(balanced_accuracy_score(y[te], prob >= y[tr].mean()))
    return aucs, accs


def _permutar_personas(df: pd.DataFrame, rng) -> pd.DataFrame:
    """Reatribui aleatoriamente as personas (traços + perfil) entre os eleitores."""
    ids = df["eleitor_id"].unique()
    mapa = dict(zip(ids, rng.permutation(ids)))
    cols_persona = [c for c in df.columns if c in _COLS_PERSONA]
    personas = df.drop_duplicates("eleitor_id").set_index("eleitor_id")[cols_persona]
    novo = df.copy()
    novo[cols_persona] = personas.loc[df["eleitor_id"].map(mapa)].to_numpy()
    return novo


_COLS_PERSONA = {"idade", "genero", "regiao", "uf", "raca_cor", "escolaridade", "renda_faixa",
                 "situacao_domicilio", "abertura", "conscienciosidade", "extroversao", "amabilidade",
                 "neuroticismo", "cuidado_dano", "justica_reciprocidade", "lealdade_grupo",
                 "autoridade_respeito", "pureza_santidade"}


def previsibilidade(df: pd.DataFrame, alvo: str, n_perm: int, s: Saida) -> pd.DataFrame | None:
    y = df[alvo].astype(int).to_numpy()
    grupos = df["eleitor_id"].to_numpy()
    n_splits = min(5, len(np.unique(grupos)))
    if len(np.unique(y)) < 2 or n_splits < 2:
        s.nota(f"[{alvo}] sem variação no alvo ou poucos eleitores; previsão não avaliada.")
        return None

    linhas = []
    for nome_conj, conj in CONJUNTOS.items():
        for nome_mod, fabrica in _modelos().items():
            X = features(df, conj, interacoes=(nome_mod == "logistica"))
            aucs, accs = _cv_auc(fabrica, X, y, grupos, n_splits, repeticoes=REPETICOES_CV)
            linhas.append({"alvo": alvo, "atributos": nome_conj, "modelo": nome_mod, "n_atributos": X.shape[1],
                           "auc": np.mean(aucs), "auc_dp_folds": np.std(aucs, ddof=1), "n_folds": len(aucs),
                           "acuracia_balanceada": np.mean(accs)})
    tab = pd.DataFrame(linhas)

    base = tab.loc[tab["atributos"] == "base (só confronto)", "auc"].max()
    tab["ganho_auc_vs_base"] = tab["auc"] - base

    # teste de permutação (logística completa; 1 repetição do CV por permutação)
    if n_perm > 0:
        rng = np.random.default_rng(SEMENTE)
        fab = _modelos()["logistica"]
        X = features(df, CONJUNTOS["completo"], interacoes=True)
        obs = np.mean(_cv_auc(fab, X, y, grupos, n_splits)[0])
        nulos = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(n_perm):
                Xp = features(_permutar_personas(df, rng), CONJUNTOS["completo"], interacoes=True)
                nulos.append(np.mean(_cv_auc(fab, Xp, y, grupos, n_splits)[0]))
        p_perm = (1 + np.sum(np.array(nulos) >= obs)) / (1 + n_perm)
        tab.loc[(tab["atributos"] == "completo") & (tab["modelo"] == "logistica"), "p_permutacao"] = p_perm
    return tab


def importancia(df: pd.DataFrame, alvo: str) -> pd.DataFrame:
    y = df[alvo].astype(int).to_numpy()
    grupos = df["eleitor_id"].to_numpy()
    X = features(df, CONJUNTOS["completo"])
    n_splits = min(5, len(np.unique(grupos)))
    imps = []
    for tr, te in GroupKFold(n_splits).split(X, y, grupos):
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        m = _modelos()["random_forest"]().fit(X.iloc[tr], y[tr])
        r = permutation_importance(m, X.iloc[te], y[te], scoring="roc_auc", n_repeats=10,
                                   random_state=SEMENTE, n_jobs=-1)
        imps.append(r.importances_mean)
    if not imps:
        return pd.DataFrame()
    imps = np.array(imps)
    return (pd.DataFrame({"atributo": X.columns, "queda_auc_media": imps.mean(0), "dp_entre_folds": imps.std(0)})
            .sort_values("queda_auc_media", ascending=False).reset_index(drop=True))


def figura_auc(tab: pd.DataFrame, s: Saida, nome: str, titulo: str):
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    conjuntos = list(CONJUNTOS)
    x = np.arange(len(conjuntos))
    nomes_mod = {"logistica": "Regressão Logística (L2)", "random_forest": "Random Forest"}
    for k, (mod, cor) in enumerate((("logistica", "#4c72b0"), ("random_forest", "#55a868"))):
        d = tab[tab["modelo"] == mod].set_index("atributos").reindex(conjuntos)
        ep = d["auc_dp_folds"] / np.sqrt(d["n_folds"].clip(lower=1))
        ax.bar(x + (k - 0.5) * 0.36, d["auc"], 0.36, color=cor, label=nomes_mod.get(mod, mod),
               yerr=1.96 * ep, capsize=4, error_kw={"elinewidth": 1.3})
    ax.axhline(0.5, color="#333333", ls="--", lw=1.1)
    ax.set_xticks(x, conjuntos, rotation=6, fontsize=10.5)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.set_ylim(0.4, 0.96)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.set_ylabel("AUC fora da amostra (média ± 1,96 EP)", fontsize=10.5)
    ax.set_title(titulo, fontsize=11.5, fontweight="bold")
    ax.legend(fontsize=10, loc="upper right", framealpha=0.92)
    fig.tight_layout()
    s.figura(fig, nome, titulo)


# ---------------------------------------------------------------------------
# (b) Robustez
# ---------------------------------------------------------------------------

def variacao_entre_seeds(fin: pd.DataFrame) -> pd.DataFrame:
    dec = fin[fin["votou_a"].notna()]
    por_run = dec.groupby(["confronto", "orientacao", "repeticao", "run_id"])["votou_a"].mean().mul(100)
    por_run = por_run.rename("pct_a").reset_index()
    tab = por_run.groupby(["confronto", "orientacao"])["pct_a"].agg(
        repeticoes="size", media="mean", dp="std", minimo="min", maximo="max")
    vence = por_run.assign(vence_a=por_run["pct_a"] > 50).groupby(["confronto", "orientacao"])["vence_a"]
    tab["mesmo_vencedor_em_todas"] = vence.agg(lambda v: v.all() or (~v).all())
    return tab


def consistencia_individual(fin: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    for conf, g in fin.groupby("confronto"):
        estado = np.where(g["votou_a"] == 1, "a", np.where(g["votou_a"] == 0, "b", INDECISO))
        cont = pd.crosstab(g["eleitor_id"], estado)
        if g["run_id"].nunique() < 2:
            continue
        n = cont.sum(1)
        linhas.append({
            "confronto": conf, "execucoes": g["run_id"].nunique(), "eleitores": len(cont),
            "concordancia_modal_media": (cont.max(1) / n).mean(),
            "pct_eleitores_unanimes": 100 * (cont.max(1) == n).mean(),
            "kappa_fleiss": fleiss_kappa(cont.to_numpy()),
        })
    return pd.DataFrame(linhas).set_index("confronto") if linhas else pd.DataFrame()


def vies_rotulo(fin: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    dec = fin[fin["votou_a"].notna()].copy()
    dec["votou_1"] = (dec["voto_rotulo"] == "1").astype(float)

    por_el = dec.groupby("eleitor_id")["votou_1"].agg(["sum", "count"])
    ic = ic_proporcao_cluster(por_el["sum"], por_el["count"])
    res = ajustar_cluster("logit", dec["votou_1"], pd.DataFrame(index=dec.index), dec["eleitor_id"])
    geral = pd.DataFrame([{"votos_decididos": len(dec), "pct_candidato_1": 100 * dec["votou_1"].mean(),
                           "ic95_inf": 100 * ic[0], "ic95_sup": 100 * ic[1],
                           "p_vs_50pct": res.pvalues["const"] if res is not None else np.nan}])

    linhas = []
    for conf, g in dec.groupby("confronto"):
        g = g.assign(a_eh_1=(g["tipo_candidato_1"] == g["estilo_a"]).astype(float))
        if g["a_eh_1"].nunique() < 2:
            continue
        res = ajustar_cluster("logit", g["votou_a"], g[["a_eh_1"]], g["eleitor_id"])
        p1, p2 = g.loc[g["a_eh_1"] == 1, "votou_a"].mean(), g.loc[g["a_eh_1"] == 0, "votou_a"].mean()
        linhas.append({"confronto": conf, "pct_a_quando_a_eh_cand1": 100 * p1, "pct_a_quando_a_eh_cand2": 100 * p2,
                       "diferenca_pp": 100 * (p1 - p2),
                       "odds_ratio_rotulo": np.exp(res.params["a_eh_1"]) if res is not None else np.nan,
                       "p": res.pvalues["a_eh_1"] if res is not None else np.nan,
                       "vencedor_igual_nas_2_orientacoes": (p1 > 0.5) == (p2 > 0.5)})
    return geral, (pd.DataFrame(linhas).set_index("confronto") if linhas else pd.DataFrame())


def figura_execucoes(fin: pd.DataFrame, s: Saida):
    dec = fin[fin["votou_a"].notna()]
    por_run = dec.groupby(["confronto", "orientacao", "run_id", "estilo_a"])["votou_a"].mean().mul(100).reset_index()
    confrontos = sorted(por_run["confronto"].unique())
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    rng = np.random.default_rng(SEMENTE)
    for i, conf in enumerate(confrontos):
        g = por_run[por_run["confronto"] == conf]
        for orient, cor in zip(sorted(g["orientacao"].unique()), ("#4c72b0", "#c44e52")):
            h = g[g["orientacao"] == orient]
            eh_a = orient.split(":")[0] == h["estilo_a"].iat[0]
            rot_legenda = "Candidato 1 = estilo A" if eh_a else "Candidato 1 = estilo B"
            ax.scatter(h["votou_a"], i + rng.uniform(-0.12, 0.12, len(h)), color=cor, s=65, alpha=0.88,
                       edgecolors="black", linewidths=0.5, label=rot_legenda)
    ax.axvline(50, color="#333333", ls="--", lw=1.2)
    ax.set_yticks(range(len(confrontos)), [f"% {c.split(' x ')[0]}\n({c})" for c in confrontos], fontsize=10.5)
    ax.tick_params(axis="x", labelsize=10.5)
    ax.set_xlim(-3, 103)
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    ax.set_xlabel("% dos votos decididos no estilo A, por execução", fontsize=11)
    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), fontsize=9.5, loc="upper left", framealpha=0.92)
    fig.tight_layout()
    s.figura(fig, "rq4_execucoes", "Resultado de cada execução por orientação de rótulo")


# ---------------------------------------------------------------------------

def rodar(t, p: pd.DataFrame, fin: pd.DataFrame, s: Saida, n_perm: int = 200) -> dict:
    s.titulo("RQ4 (a) -- Previsibilidade: as características do eleitor predizem o voto?")
    out = {}
    alvos = {
        "escolha": fin[fin["votou_a"].notna()].assign(escolha=lambda d: d["votou_a"].astype(int)),
        "mudanca": fin.assign(mudanca=fin["mudou_alguma_vez"].astype(int)),
    }
    for alvo, df in alvos.items():
        df = df.reset_index(drop=True)
        tab = previsibilidade(df, alvo, n_perm, s)
        if tab is None:
            continue
        s.tabela(tab.round(4), f"rq4_previsao_{alvo}", f"Previsão de '{alvo}' (AUC fora da amostra)", index=False)
        melhor = tab.sort_values("auc", ascending=False).iloc[0]
        s.nota(f"[{alvo}] melhor: {melhor['atributos']} / {melhor['modelo']} -- AUC {melhor['auc']:.3f} "
               f"(ganho de {melhor['ganho_auc_vs_base']:+.3f} sobre a linha de base).")
        if "p_permutacao" in tab:
            s.nota(f"[{alvo}] teste de permutação (logística completa): p = {tab['p_permutacao'].dropna().iat[0]:.4f}")
        figura_auc(tab, s, f"rq4_auc_{alvo}", f"Previsibilidade de '{alvo}' por conjunto de atributos")
        imp = importancia(df, alvo)
        if not imp.empty:
            s.tabela(imp.head(15).round(4), f"rq4_importancia_{alvo}",
                     f"Importância por permutação (random forest, '{alvo}'; top 15)", index=False)
        out[alvo] = tab

    s.titulo("RQ4 (b) -- Robustez: seeds, consistência individual e viés de rótulo")
    seeds = variacao_entre_seeds(fin)
    if (seeds["repeticoes"] > 1).any():
        s.tabela(seeds, "rq4_variacao_seeds", "Variação do resultado entre repetições (seeds), por orientação")
    else:
        s.nota("Só 1 repetição por orientação: rode com --repeticoes >= 2 para medir a variação entre seeds.")

    cons = consistencia_individual(fin)
    if not cons.empty:
        s.tabela(cons, "rq4_consistencia_individual",
                 "Consistência do voto de cada eleitor entre execuções do mesmo confronto")

    geral, por_conf = vies_rotulo(fin)
    s.tabela(geral, "rq4_vies_rotulo_geral", "Viés de rótulo: % dos votos decididos no 'Candidato 1'", index=False)
    if not por_conf.empty:
        s.tabela(por_conf, "rq4_vies_rotulo_confronto", "Efeito de inverter os rótulos 1/2 (--contrabalancear)")
        s.nota("Obs.: o Candidato 1 abre as rodadas ímpares (inclusive a última, se n_rodadas for ímpar); "
               "o efeito de rótulo inclui esse efeito de ordem.")
    else:
        s.nota("Sem execuções contrabalanceadas: rode com --contrabalancear para separar estilo de rótulo.")

    figura_execucoes(fin, s)
    out.update({"seeds": seeds, "consistencia": cons, "rotulo_geral": geral, "rotulo_confronto": por_conf})
    return out

