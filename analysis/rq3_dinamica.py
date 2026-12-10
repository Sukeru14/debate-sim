"""
RQ3 -- Evolução da convicção e volatilidade.

Como o avanço das rodadas afeta a estabilidade do voto e a confiança
reportada?

Saídas:
- por rodada (geral e por confronto): % indecisos, confiança média,
  % que mudou de voto em relação à rodada anterior;
- tipos de transição entre rodadas consecutivas;
- modelos (EP agrupado por eleitor):
    1. confianca ~ rodada + confronto                  (OLS; inclinação por rodada)
    2. mudou ~ rodada + confronto, rodadas >= 2        (logit; OR < 1 = estabilização)
    3. mudou ~ confianca_anterior + rodada + confronto (logit; a convicção protege?)
    4. indeciso ~ rodada + confronto                   (logit)
- curva acumulada de "voto já definitivo" (rodada de estabilização).

A rodada 0 (todos indecisos, sem LLM) entra só nas figuras.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.comum import Saida, ajustar_cluster, features, tabela_coeficientes, trajetorias
from schemas import INDECISO

CONF_ANT = "confianca_anterior_por_0.1"


def metricas_por_rodada(d: pd.DataFrame, por: list[str]) -> pd.DataFrame:
    g = d.groupby(por + ["rodada"])
    tab = pd.DataFrame({
        "n": g.size(),
        "pct_indecisos": 100 * g["decidido"].apply(lambda x: 1 - x.mean()),
        "confianca_media": g["confianca"].mean(),
        "confianca_dp": g["confianca"].std(),
    })
    com_anterior = d[d["voto_anterior"].notna()].groupby(por + ["rodada"])["mudou"].mean()
    tab["pct_mudou"] = 100 * com_anterior
    return tab


def transicoes(d: pd.DataFrame) -> pd.DataFrame:
    x = d[d["voto_anterior"].notna()].copy()
    ant_ind, atu_ind = x["voto_anterior"] == INDECISO, x["intencao_voto"] == INDECISO
    x["transicao"] = np.select(
        [~x["mudou"] & ~atu_ind, ~x["mudou"] & atu_ind, ant_ind & ~atu_ind, ~ant_ind & atu_ind],
        ["manteve o candidato", "continuou indeciso", "indeciso -> decidido", "decidido -> indeciso"],
        default="trocou de candidato",
    )
    tab = pd.crosstab(x["rodada"], x["transicao"], normalize="index") * 100
    return tab.rename_axis(index="rodada (vs anterior)", columns=None)


def modelos(d: pd.DataFrame) -> pd.DataFrame:
    conf = features(d, ("confronto",))
    especs = []
    especs.append(("1_confianca~rodada", "ols", d["confianca"].astype(float),
                   d[["rodada"]].astype(float).join(conf), d["eleitor_id"], False))
    m = d[d["voto_anterior"].notna()].copy()
    if m["mudou"].nunique() > 1:
        cm = conf.loc[m.index]
        m[CONF_ANT] = 10 * m["confianca_anterior"]  # efeito por +0,1 de confiança
        especs.append(("2_mudou~rodada", "logit", m["mudou"].astype(float),
                       m[["rodada"]].astype(float).join(cm), m["eleitor_id"], True))
        especs.append(("3_mudou~confianca_anterior", "logit", m["mudou"].astype(float),
                       m[[CONF_ANT, "rodada"]].astype(float).join(cm), m["eleitor_id"], True))
    ind = (~d["decidido"]).astype(float)
    if ind.nunique() > 1:
        especs.append(("4_indeciso~rodada", "logit", ind, d[["rodada"]].astype(float).join(conf),
                       d["eleitor_id"], True))

    tabelas = []
    for nome, tipo, y, X, grupos, expo in especs:
        res = ajustar_cluster(tipo, y, X, grupos)
        if res is None:
            continue
        tab = tabela_coeficientes(res, exponenciar=expo, nome_efeito="odds_ratio")
        tab = tab.loc[[c for c in tab.index if not c.startswith("conf_")]]
        tab.insert(0, "modelo", nome)
        tab.insert(1, "n_obs", int(res.nobs))
        tabelas.append(tab.rename_axis("termo").reset_index())
    return pd.concat(tabelas, ignore_index=True) if tabelas else pd.DataFrame()


def figura_dinamica(p: pd.DataFrame, d: pd.DataFrame, s: Saida):
    todos = p.copy()
    todos["mudou"] = np.nan
    todos.loc[d.index, "mudou"] = d["mudou"].astype(float).where(d["voto_anterior"].notna())
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.8))
    for conf, g in todos.groupby("confronto"):
        r = g.groupby("rodada")
        axes[0].plot(r["decidido"].mean().index, 100 * (1 - r["decidido"].mean()),
                     marker="o", lw=2.0, markersize=6, label=conf)
        c = g[g["rodada"] >= 1].groupby("rodada")["confianca"]
        axes[1].errorbar(c.mean().index, c.mean(), yerr=1.96 * c.sem(),
                         marker="o", lw=2.0, markersize=6, capsize=4, label=conf)
        mu = g.groupby("rodada")["mudou"].mean().dropna()
        axes[2].plot(mu.index, 100 * mu, marker="o", lw=2.0, markersize=6, label=conf)
    for ax, tit, ylab, ticks in zip(
        axes,
        ["(a) Taxa de eleitores indecisos por rodada",
         "(b) Confiança média declarada (IC 95%)",
         "(c) Taxa de mudança de voto em relação à rodada anterior"],
        ["% dos eleitores", "Confiança (0 a 1)", "% dos eleitores"],
        [[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5], [2, 3, 4, 5]],
    ):
        ax.set_title(tit, fontsize=11.5, fontweight="bold")
        ax.set_ylabel(ylab, fontsize=10.5)
        ax.set_xticks(ticks)
        ax.tick_params(axis="both", labelsize=10)
        ax.grid(alpha=0.25, linestyle="--")
    axes[-1].set_xlabel("Rodada do debate", fontsize=11)
    axes[0].legend(fontsize=9.5, loc="upper right", framealpha=0.92)
    fig.tight_layout()
    s.figura(fig, "rq3_dinamica_rodadas", "Indecisão, confiança e volatilidade por rodada")


def figura_estabilizacao(fin: pd.DataFrame, s: Saida):
    n_rod = int(fin["rodada_final"].max())
    rodadas = np.arange(1, n_rod + 1)
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    for conf, g in fin.groupby("confronto"):
        ax.plot(rodadas, [100 * (g["rodada_estabilizacao"] <= r).mean() for r in rodadas],
                marker="o", lw=2.2, markersize=6.5, label=conf)
    ax.set_xlabel("Rodada do debate", fontsize=11)
    ax.set_ylabel("% com o voto final já definido", fontsize=11)
    ax.set_xticks(rodadas)
    ax.tick_params(axis="both", labelsize=10.5)
    ax.set_ylim(-2, 104)
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(fontsize=10, loc="upper left", framealpha=0.92)
    ax.set_title("Curva acumulada de estabilização do voto", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    s.figura(fig, "rq3_estabilizacao", "Curva acumulada de estabilização do voto")


def rodar(t, p: pd.DataFrame, fin: pd.DataFrame, s: Saida) -> dict:
    s.titulo("RQ3 -- Evolução da convicção e volatilidade ao longo das rodadas")
    d = trajetorias(p)

    geral = metricas_por_rodada(d.assign(todos="todos"), ["todos"]).droplevel(0)
    s.tabela(geral, "rq3_por_rodada_geral", "Métricas por rodada (todas as execuções)")
    s.tabela(metricas_por_rodada(d, ["confronto"]), "rq3_por_rodada_confronto", "Métricas por rodada e confronto")
    s.tabela(transicoes(d), "rq3_transicoes", "Transições entre rodadas consecutivas (% das respostas)")

    resumo = fin.groupby("confronto").agg(
        n=("unidade", "size"), mudancas_media=("n_mudancas", "mean"),
        pct_mudou_alguma_vez=("mudou_alguma_vez", "mean"), rodada_estabilizacao_media=("rodada_estabilizacao", "mean"),
        confianca_final_media=("confianca_final", "mean"))
    resumo["pct_mudou_alguma_vez"] *= 100
    s.tabela(resumo, "rq3_volatilidade_confronto", "Volatilidade por eleitor-execução")

    mod = modelos(d)
    if not mod.empty:
        s.tabela(mod.round(4), "rq3_modelos", "Modelos de tendência por rodada (EP agrupado por eleitor)", index=False)
        for _, r in mod[mod["termo"].isin(["rodada", CONF_ANT])].iterrows():
            ef = f"OR = {r['odds_ratio']:.3f}" if pd.notna(r.get("odds_ratio")) else f"coef = {r['coef']:.4f}"
            s.nota(f"{r['modelo']} / {r['termo']}: {ef} (p = {r['p']:.4f})")

    figura_dinamica(p, d, s)
    figura_estabilizacao(fin, s)
    return {"por_rodada": geral, "modelos": mod}
