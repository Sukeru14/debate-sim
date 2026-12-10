"""
RQ2 -- Alinhamento psicológico e moral.

Como os traços de personalidade (Big Five) e os fundamentos morais modulam
a afinidade a cada estilo e a suscetibilidade à persuasão?

Como os traços foram SORTEADOS independentemente do perfil demográfico
e entre si, eles funcionam como
"tratamentos" aleatorizados: os modelos usam só os traços, sem precisar
controlar demografia, e os coeficientes não sofrem multicolinearidade.

Modelos (traços padronizados: efeitos por +1 desvio-padrão; EP agrupado por
eleitor; p-valores corrigidos por FDR de Benjamini-Hochberg entre os 10
traços de cada modelo):

  A. Afinidade a cada estilo s -- logit, só execuções em que s participa,
     entre os decididos na rodada final:
         votou_em_s ~ traços + oponente               (efeito = odds ratio)
  B. Suscetibilidade -- Poisson do nº de mudanças de voto a partir da
     rodada 2 (a 1ª decisão não conta):
         n_mudancas ~ traços + confronto              (efeito = razão de taxas)
  C. Indecisão persistente -- logit de terminar o debate indeciso:
         indeciso_final ~ traços + confronto          (efeito = odds ratio)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.comum import (ESTILOS, TRACOS, Saida, ajustar_cluster, fdr, features, padronizar,
                            rotulo, tabela_coeficientes)


def _modelo(nome, tipo, y, X_tracos, X_controle, grupos, efeito):
    n_clusters = pd.Series(grupos).nunique()
    # Com poucos eleitores (< 25) ou separação no modelo conjunto,
    # estima um modelo por traço (válido porque os traços são independentes).
    res = None
    if n_clusters >= 25:
        res = ajustar_cluster(tipo, y, X_tracos.join(X_controle), grupos)
    if res is not None:
        tab = tabela_coeficientes(res, exponenciar=True, nome_efeito=efeito)
        tab = tab.loc[[c for c in tab.index if c in TRACOS]].copy()
        espec = "conjunto"
        n_obs = int(res.nobs)
    else:
        linhas = []
        n_obs = len(y)
        for traco in TRACOS:
            r = ajustar_cluster(tipo, y, X_tracos[[traco]].join(X_controle), grupos)
            if r is None:
                continue
            t = tabela_coeficientes(r, exponenciar=True, nome_efeito=efeito)
            if traco in t.index:
                linhas.append(t.loc[[traco]])
        if not linhas:
            return None
        tab = pd.concat(linhas)
        espec = "marginal_por_traco"
    tab["p_fdr"] = fdr(tab["p"])
    tab.insert(0, "modelo", nome)
    tab.insert(1, "especificacao", espec)
    tab.insert(2, "n_obs", n_obs)
    return tab.rename_axis("traco").reset_index()


def afinidade_por_estilo(fin: pd.DataFrame) -> pd.DataFrame:
    tabelas = []
    dec = fin[fin["votou_a"].notna()]
    for s in ESTILOS:
        d = dec[(dec["estilo_a"] == s) | (dec["estilo_b"] == s)].copy()
        if d.empty or d["intencao_voto"].nunique() < 2:
            continue
        d["oponente"] = np.where(d["estilo_a"] == s, d["estilo_b"], d["estilo_a"])
        X_tracos = padronizar(d[TRACOS].astype(float))
        X_ctrl = (pd.get_dummies(d["oponente"], prefix="oponente", drop_first=True, dtype=float)
                  if d["oponente"].nunique() > 1 else pd.DataFrame(index=d.index))
        y = (d["intencao_voto"] == s).astype(float)
        tab = _modelo(f"A_afinidade_{s}", "logit", y, X_tracos, X_ctrl, d["eleitor_id"], "odds_ratio")
        if tab is not None:
            tab.insert(1, "estilo", s)
            tabelas.append(tab)
    return pd.concat(tabelas, ignore_index=True) if tabelas else pd.DataFrame()


def suscetibilidade(fin: pd.DataFrame) -> pd.DataFrame:
    X_tracos = padronizar(fin[TRACOS].astype(float))
    X_ctrl = features(fin, ("confronto",))
    tabelas = []
    if fin["n_mudancas"].sum() > 0:
        tabelas.append(_modelo("B_n_mudancas", "poisson", fin["n_mudancas"].astype(float), X_tracos, X_ctrl,
                               fin["eleitor_id"], "razao_taxas"))
    indeciso = fin["votou_a"].isna().astype(float)
    if 0 < indeciso.sum() < len(indeciso):
        tabelas.append(_modelo("C_indeciso_final", "logit", indeciso, X_tracos, X_ctrl,
                               fin["eleitor_id"], "odds_ratio"))
    tabelas = [x for x in tabelas if x is not None]
    return pd.concat(tabelas, ignore_index=True) if tabelas else pd.DataFrame()


def figura_afinidade(af: pd.DataFrame, s: Saida):
    if af.empty:
        return
    m = af.pivot(index="traco", columns="estilo", values="coef").reindex(TRACOS)
    pf = af.pivot(index="traco", columns="estilo", values="p_fdr").reindex(TRACOS)
    m, pf = m[[e for e in ESTILOS if e in m]], pf[[e for e in ESTILOS if e in pf]]
    lim = max(np.nanmax(np.abs(m.values)), 0.1)
    fig, ax = plt.subplots(figsize=(7.4, 5.8))
    im = ax.imshow(m.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v, p = m.values[i, j], pf.values[i, j]
            if np.isfinite(v):
                estrela = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
                cor_txt = "white" if abs(v) > 0.65 * lim else "black"
                ax.text(j, i, f"{np.exp(v):.2f}{estrela}", ha="center", va="center",
                        fontsize=10.5, fontweight="bold" if estrela else "normal", color=cor_txt)
    ax.set_xticks(range(m.shape[1]), [rotulo(e) for e in m.columns], rotation=12, fontsize=10.5)
    ax.set_yticks(range(m.shape[0]), m.index, fontsize=10.5)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Log-odds por +1 DP do traço", fontsize=10.5)
    cbar.ax.tick_params(labelsize=10)
    ax.set_title("Afinidade traço × estilo (Odds Ratio; * p_fdr < 0,05)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    s.figura(fig, "rq2_afinidade_heatmap", "Odds ratio de votar em cada estilo por +1 DP de cada traço")


def figura_forest(tab: pd.DataFrame, modelo: str, efeito: str, s: Saida, nome: str, titulo: str):
    if efeito not in tab.columns:
        return
    d = tab[tab["modelo"] == modelo].set_index("traco").reindex(TRACOS).dropna(subset=[efeito])
    if d.empty:
        return
    import matplotlib.ticker as mticker
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    y = np.arange(len(d))
    cores = np.where(d["p_fdr"] < 0.05, "#c44e52", "#4c72b0")
    ax.errorbar(d[efeito], y, xerr=[d[efeito] - d[f"{efeito}_ic_inf"], d[f"{efeito}_ic_sup"] - d[efeito]],
                fmt="none", ecolor="#555555", elinewidth=1.4, capsize=4)
    ax.scatter(d[efeito], y, c=cores, s=55, zorder=3)
    ax.axvline(1.0, color="#333333", ls="--", lw=1.2)
    ax.set_xscale("log")
    ticks = [0.90, 0.95, 1.00, 1.05, 1.10, 1.15]
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_yticks(y, d.index, fontsize=10.5)
    ax.tick_params(axis="x", labelsize=10.5)
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    ax.set_xlabel("Razão de taxas (IRR) por +1 DP (IC 95%; vermelho = p_fdr < 0,05)", fontsize=10.5)
    ax.set_title(titulo, fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    s.figura(fig, nome, titulo)


def rodar(t, p: pd.DataFrame, fin: pd.DataFrame, s: Saida) -> dict:
    s.titulo("RQ2 -- Traços de personalidade e fundamentos morais x estilos")
    af = afinidade_por_estilo(fin)
    if not af.empty:
        s.tabela(af.round(4), "rq2_afinidade_estilos",
                 "Modelo A: odds ratio de votar em cada estilo por +1 DP do traço", index=False)
        sig = af[af["p_fdr"] < 0.05]
        if sig.empty:
            s.nota("Nenhum traço modula significativamente a afinidade a um estilo (p_fdr < 0,05).")
        for _, r in sig.iterrows():
            direcao = "aumenta" if r["odds_ratio"] > 1 else "reduz"
            s.nota(f"+1 DP de {r['traco']} {direcao} a chance de votar em {rotulo(r['estilo'])} "
                   f"(OR = {r['odds_ratio']:.2f}, p_fdr = {r['p_fdr']:.4f}).")
        figura_afinidade(af, s)

    sus = suscetibilidade(fin)
    if not sus.empty:
        s.tabela(sus.round(4), "rq2_suscetibilidade",
                 "Modelos B (nº de mudanças, Poisson) e C (terminar indeciso, logit)", index=False)
        figura_forest(sus, "B_n_mudancas", "razao_taxas", s, "rq2_suscetibilidade_forest",
                      "Traços x nº de mudanças de voto (razão de taxas)")
    else:
        s.nota("Sem variação em mudanças de voto/indecisão para modelar a suscetibilidade.")
    return {"afinidade": af, "suscetibilidade": sus}

