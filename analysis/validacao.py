"""
Validação antes das RQs:

1. Qualidade dos dados: execuções incompletas e respostas faltantes
   (eleitores cujo JSON falhou nas 5 tentativas).
2. Checagem de manipulação: os candidatos realmente argumentaram no estilo
   pedido? Indicadores textuais simples por estilo (números para logos,
   trajetória para ethos, linguagem afetiva/narrativa para pathos), com
   teste de Kruskal-Wallis entre os estilos. Se não houver diferença, as
   comparações entre estilos das RQs ficam sem sentido.
"""

import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from analysis.comum import ESTILOS, MODO, Saida, fdr, rotulo


PADROES = {
    # logos
    "numeros": r"\d+(?:[.,]\d+)?\s*%?|\bpor cento\b|\bmil\b|\bmilh(?:ão|ões)\b|\bbilh(?:ão|ões)\b",
    # ethos
    "trajetoria": r"\bprefeit\w*|\bmandato\w*|\bsecret[aá]ri\w*|\bprofessor\w*|\bexperi[eê]ncia\w*"
                  r"|\bcumpri\w*|\bentreguei\b|\bgest[aã]o\b|\bcontas aprovadas\b|\bfiz\b",
    # pathos
    "afeto_narrativa": r"\bm[aã]e\b|\bpai\b|\bfilh[oa]s?\b|\bfam[ií]lia\w*|\bhist[oó]ria\w*|\bsonh\w*"
                       r"|\besperan[cç]a\b|\bdor\b|\bmedo\b|\bsofr\w*|\bcora[cç][aã]o\b|\bvoc[eê]\b",
}
ESPERADO = {"numeros": "logico", "trajetoria": "credibilidade", "afeto_narrativa": "emocional"}


def qualidade(t: dict[str, pd.DataFrame], s: Saida) -> pd.DataFrame:
    runs, resp, el = t["runs"], t["respostas"], t["eleitores"]
    n_el = el.groupby("run_id").size().rename("n_eleitores")
    r = resp[resp["rodada"] >= 1]
    tab = (runs.set_index("run_id")[["orientacao", "repeticao", "seed", "n_rodadas"]]
           .join(n_el)
           .join(r.groupby("run_id")["rodada"].max().rename("ultima_rodada"))
           .join(r.groupby("run_id").size().rename("respostas")))
    tab["esperadas"] = tab["n_eleitores"] * tab["n_rodadas"]
    tab["faltantes"] = tab["esperadas"] - tab["respostas"].fillna(0)
    tab["pct_faltantes"] = 100 * tab["faltantes"] / tab["esperadas"]
    tab["completa"] = tab["ultima_rodada"].fillna(0) >= tab["n_rodadas"]
    s.tabela(tab, "val_qualidade_execucoes", "Execuções: respostas esperadas x obtidas")
    if (~tab["completa"]).any():
        s.nota(f"ATENÇÃO: {(~tab['completa']).sum()} execução(ões) incompleta(s) -- considere "
               f"excluí-las (--excluir-runs) ou rodá-las de novo.")
    s.nota(f"Respostas faltantes no total: {int(tab['faltantes'].sum())} "
           f"({100 * tab['faltantes'].sum() / tab['esperadas'].sum():.2f}%).")
    return tab


def checagem_manipulacao(t: dict[str, pd.DataFrame], s: Saida) -> pd.DataFrame:
    f = t["falas"][t["falas"]["tipo_candidato"].notna()].copy()
    if f.empty:
        s.nota("Sem falas de candidatos no banco.")
        return pd.DataFrame()
    f["palavras"] = f["texto"].str.split().str.len().clip(lower=1)
    for nome, padrao in PADROES.items():
        n = f["texto"].str.lower().map(lambda x, p=padrao: len(re.findall(p, x)))
        f[nome] = 100 * n / f["palavras"]  # ocorrências por 100 palavras

    indicadores = ["palavras"] + list(PADROES)
    medias = f.groupby("tipo_candidato")[indicadores].mean().reindex(ESTILOS)
    medias.index = [rotulo(e) for e in medias.index]

    testes = []
    for ind in indicadores:
        grupos = [f.loc[f["tipo_candidato"] == e, ind] for e in ESTILOS if (f["tipo_candidato"] == e).any()]
        h, p = stats.kruskal(*grupos) if len(grupos) > 1 and f[ind].nunique() > 1 else (np.nan, np.nan)
        maior = f.groupby("tipo_candidato")[ind].mean().idxmax()
        testes.append({"indicador": ind, "H_kruskal": h, "p": p, "estilo_com_maior_media": maior,
                       "esperado": ESPERADO.get(ind, "-"),
                       "ok": (maior == ESPERADO[ind]) if ind in ESPERADO else None})
    testes = pd.DataFrame(testes).set_index("indicador")
    testes["p_fdr"] = fdr(testes["p"])

    s.tabela(medias.T, "val_manipulacao_medias",
             "Checagem de manipulação: média por fala (indicadores = ocorrências por 100 palavras)")
    s.tabela(testes, "val_manipulacao_testes", "Checagem de manipulação: Kruskal-Wallis entre estilos")
    falhas = testes[testes["ok"] == False]  # noqa: E712
    if len(falhas):
        s.nota(f"ATENÇÃO: indicador(es) sem o padrão esperado: {', '.join(falhas.index)}. "
               f"Leia algumas falas antes de interpretar as RQs.")
    else:
        s.nota("Cada indicador é maior no estilo esperado (manipulação aparentemente bem-sucedida).")

    fig, axes = plt.subplots(1, len(PADROES), figsize=(8.4, 3.6))
    titulos_pt = {
        "numeros": "Números e metas",
        "trajetoria": "Trajetória e currículo",
        "afeto_narrativa": "Afeto e narrativa",
    }
    for i, (ax, ind) in enumerate(zip(np.atleast_1d(axes), PADROES)):
        dados = [f.loc[f["tipo_candidato"] == e, ind] for e in ESTILOS]
        bp = ax.boxplot(dados, tick_labels=[MODO.get(e, e) for e in ESTILOS], widths=0.52, patch_artist=True)
        for patch, cor in zip(bp["boxes"], ("#d95f02", "#4c72b0", "#55a868")):
            patch.set_facecolor(cor)
            patch.set_alpha(0.35)
        ax.set_title(titulos_pt.get(ind, ind), fontsize=11, fontweight="bold")
        ax.tick_params(axis="both", labelsize=10)
        if i == 0:
            ax.set_ylabel("Ocorrências / 100 palavras", fontsize=10.5)
        ax.grid(axis="y", alpha=0.25, linestyle="--")
    fig.tight_layout()
    s.figura(fig, "val_manipulacao", "Indicadores textuais por estilo de candidato")
    return testes


def rodar(t: dict[str, pd.DataFrame], s: Saida) -> None:
    s.titulo("Validação: qualidade dos dados e checagem de manipulação")
    qualidade(t, s)
    checagem_manipulacao(t, s)
