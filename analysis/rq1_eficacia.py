"""
RQ1 -- Eficácia persuasiva dos estilos retóricos.

Qual modo de persuasão (pathos, logos, ethos) capta mais votos em
confrontos diretos, com plataforma e trajetória idênticas?

Saídas:
- resultado de cada execução (votos na rodada final);
- por confronto (todas as execuções juntas, incluindo as duas orientações
  de rótulo): fatia de votos do estilo A entre os decididos, IC 95% por
  bootstrap de eleitores e dois testes contra 50%:
    * logit só com intercepto e EP agrupado por eleitor;
    * Wilcoxon sobre a proporção de votos em A de cada eleitor
      (o eleitor é a unidade independente);
- ranking geral por modelo de Bradley-Terry (força relativa dos estilos a
  partir de todos os votos pareados);
- curvas de intenção de voto por rodada.

Indecisos na rodada final ficam fora da fatia (reportados à parte).
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from analysis.comum import ESTILOS, Saida, ajustar_cluster, fdr, ic_proporcao_cluster, rotulo
from schemas import INDECISO


def resultado_por_execucao(fin: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    for run_id, g in fin.groupby("run_id"):
        t1, t2 = g["tipo_candidato_1"].iat[0], g["tipo_candidato_2"].iat[0]
        v1, v2 = (g["intencao_voto"] == t1).sum(), (g["intencao_voto"] == t2).sum()
        linhas.append({
            "run_id": run_id, "confronto": g["confronto"].iat[0], "candidato_1": t1, "candidato_2": t2,
            "repeticao": g["repeticao"].iat[0], "seed": g["seed"].iat[0],
            "votos_1": v1, "votos_2": v2, "indecisos": (g["intencao_voto"] == INDECISO).sum(),
            "pct_1_entre_decididos": 100 * v1 / (v1 + v2) if v1 + v2 else np.nan,
            "vencedor": t1 if v1 > v2 else t2 if v2 > v1 else "empate",
        })
    return pd.DataFrame(linhas).sort_values(["confronto", "candidato_1", "repeticao"]).set_index("run_id")


def eficacia_por_confronto(fin: pd.DataFrame, por_exec: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    for conf, g in fin.groupby("confronto"):
        a, b = g["estilo_a"].iat[0], g["estilo_b"].iat[0]
        dec = g[g["votou_a"].notna()]
        por_el = dec.groupby("eleitor_id")["votou_a"].agg(["sum", "count"])
        ic = ic_proporcao_cluster(por_el["sum"], por_el["count"])

        res = ajustar_cluster("logit", dec["votou_a"], pd.DataFrame(index=dec.index), dec["eleitor_id"])
        p_logit = res.pvalues["const"] if res is not None else np.nan

        prop_el = por_el["sum"] / por_el["count"]
        try:
            p_wil = stats.wilcoxon(prop_el - 0.5).pvalue
        except ValueError:  # todos exatamente em 0,5
            p_wil = np.nan

        ex = por_exec[por_exec["confronto"] == conf]
        share = dec["votou_a"].mean() if len(dec) else np.nan
        linhas.append({
            "confronto": conf, "estilo_a": a, "estilo_b": b,
            "execucoes": len(ex), "eleitores": g["eleitor_id"].nunique(),
            "votos_a": int(dec["votou_a"].sum()), "votos_b": int((1 - dec["votou_a"]).sum()),
            "pct_indecisos_final": 100 * g["votou_a"].isna().mean(),
            "pct_a": 100 * share, "ic95_inf": 100 * ic[0], "ic95_sup": 100 * ic[1],
            "vantagem_a_pp": 100 * (share - 0.5),
            "p_logit_cluster": p_logit, "p_wilcoxon_eleitor": p_wil,
            "execucoes_vencidas_a": int((ex["vencedor"] == a).sum()),
            "execucoes_vencidas_b": int((ex["vencedor"] == b).sum()),
            "vencedor": a if share > 0.5 else b if share < 0.5 else "empate",
        })
    tab = pd.DataFrame(linhas).set_index("confronto")
    tab["p_logit_cluster_fdr"] = fdr(tab["p_logit_cluster"])
    return tab


def bradley_terry(fin: pd.DataFrame, iteracoes: int = 1000) -> pd.DataFrame:
    """Força de cada estilo (MM de Hunter, 2004), normalizada para somar 1.
    P(i vence j) = forca_i / (forca_i + forca_j)."""
    dec = fin[fin["votou_a"].notna()]
    est = [e for e in ESTILOS if e in set(dec["estilo_a"]) | set(dec["estilo_b"])]
    idx = {e: i for i, e in enumerate(est)}
    W = np.zeros((len(est), len(est)))  # W[i, j] = votos em i contra j
    for _, r in dec.iterrows():
        venc, perd = (r["estilo_a"], r["estilo_b"]) if r["votou_a"] == 1 else (r["estilo_b"], r["estilo_a"])
        W[idx[venc], idx[perd]] += 1
    N = W + W.T
    forca = np.ones(len(est))
    for _ in range(iteracoes):
        denom = np.array([sum(N[i, j] / (forca[i] + forca[j]) for j in range(len(est)) if j != i)
                          for i in range(len(est))])
        nova = np.where(denom > 0, W.sum(1) / np.where(denom > 0, denom, 1), forca)
        nova = np.maximum(nova, 1e-12)
        nova /= nova.sum()
        if np.allclose(nova, forca, atol=1e-10):
            break
        forca = nova
    tab = pd.DataFrame({"estilo": [rotulo(e) for e in est], "forca_bt": forca,
                        "votos_recebidos": W.sum(1).astype(int), "votos_disputados": N.sum(1).astype(int)})
    tab["pct_votos_nos_seus_confrontos"] = 100 * tab["votos_recebidos"] / tab["votos_disputados"]
    return tab.sort_values("forca_bt", ascending=False).reset_index(drop=True).rename_axis("posicao")


def figura_eficacia(tab: pd.DataFrame, s: Saida):
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    y = np.arange(len(tab))
    ax.barh(y, tab["pct_a"], height=0.58, color="#4c72b0", label="Estilo A (esquerda)")
    ax.barh(y, 100 - tab["pct_a"], left=tab["pct_a"], height=0.58, color="#dd8452", label="Estilo B (direita)")
    ax.errorbar(tab["pct_a"], y, xerr=[tab["pct_a"] - tab["ic95_inf"], tab["ic95_sup"] - tab["pct_a"]],
                fmt="none", ecolor="black", elinewidth=1.4, capsize=5)
    ax.axvline(50, color="#333333", ls="--", lw=1.2)
    ax.set_yticks(y, [f"{rotulo(a)}\n×\n{rotulo(b)}" for a, b in zip(tab["estilo_a"], tab["estilo_b"])], fontsize=10.5)
    ax.tick_params(axis="x", labelsize=10.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% dos votos decididos na rodada final (IC 95%)", fontsize=11)
    ax.legend(loc="lower right", fontsize=10, framealpha=0.92)
    fig.tight_layout()
    s.figura(fig, "rq1_eficacia_confrontos", "Fatia de votos por confronto (rodada final)")


def figura_evolucao(p: pd.DataFrame, s: Saida):
    confrontos = sorted(p["confronto"].unique())
    fig, axes = plt.subplots(len(confrontos), 1, figsize=(7.2, 7.6), sharex=True, sharey=True, squeeze=False)
    for idx, (ax, conf) in enumerate(zip(axes[:, 0], confrontos)):
        g = p[p["confronto"] == conf]
        a, b = g["estilo_a"].iat[0], g["estilo_b"].iat[0]
        pct = (g.assign(estado=np.where(g["votou_a"] == 1, a, np.where(g["votou_a"] == 0, b, INDECISO)))
               .groupby("rodada")["estado"].value_counts(normalize=True).unstack(fill_value=0) * 100)
        for col, cor in ((a, "#4c72b0"), (b, "#dd8452"), (INDECISO, "#7f7f7f")):
            if col in pct:
                ax.plot(pct.index, pct[col], marker="o", lw=2.0, markersize=6, color=cor,
                        label=rotulo(col) if col != INDECISO else col)
        ax.set_title(f"Confronto: {conf}", fontsize=11.5, fontweight="bold")
        ax.set_ylabel("% dos eleitores", fontsize=10.5)
        ax.set_xticks(sorted(pct.index))
        ax.tick_params(axis="both", labelsize=10)
        ax.set_ylim(-4, 104)
        ax.grid(alpha=0.25, linestyle="--")
        ax.legend(fontsize=9.5, loc="center right", framealpha=0.92)
    axes[-1, 0].set_xlabel("Rodada do debate", fontsize=11)
    fig.tight_layout()
    s.figura(fig, "rq1_evolucao_votos", "Intenção de voto por rodada (média das execuções)")


def rodar(t, p: pd.DataFrame, fin: pd.DataFrame, s: Saida) -> dict:
    s.titulo("RQ1 -- Eficácia persuasiva dos estilos retóricos")
    por_exec = resultado_por_execucao(fin)
    s.tabela(por_exec, "rq1_resultado_execucoes", "Resultado de cada execução (rodada final)")

    tab = eficacia_por_confronto(fin, por_exec)
    s.tabela(tab, "rq1_eficacia_confrontos", "Eficácia por confronto (A = 1º estilo em ordem alfabética)")
    for conf, r in tab.iterrows():
        sig = "significativo" if r["p_logit_cluster_fdr"] < 0.05 else "NÃO significativo"
        s.nota(f"{conf}: {r['vencedor']} vence com {max(r['pct_a'], 100 - r['pct_a']):.1f}% dos decididos "
               f"(p_fdr = {r['p_logit_cluster_fdr']:.4f}, {sig} a 5%).")

    bt = bradley_terry(fin)
    s.tabela(bt, "rq1_ranking_bradley_terry", "Ranking geral (Bradley-Terry)")
    s.nota(f"Estilo mais eficaz no geral: {bt['estilo'].iat[0]}.")

    figura_eficacia(tab, s)
    figura_evolucao(p, s)
    return {"execucoes": por_exec, "confrontos": tab, "bradley_terry": bt}

