"""
Roda TODA a análise (validação + RQ1 a RQ4) de um banco da simulação e
salva tabelas (.csv), figuras (.png) e um resumo.md numa pasta.

    python -m analysis.relatorio --db storage/experimento.db
    python -m analysis.relatorio --db storage/experimento.db --out analysis/resultados/final --permutacoes 500
"""

import argparse
from pathlib import Path
import time

from analysis import rq1_eficacia, rq2_perfil, rq3_dinamica, rq4_previsao_robustez, validacao
from analysis.comum import Saida, carregar, finais, painel


def filtrar_runs(t: dict, excluir: list[str]) -> dict:
    return {nome: df[~df["run_id"].isin(excluir)].reset_index(drop=True) for nome, df in t.items()}


def main():
    parser = argparse.ArgumentParser(description="Análise completa das RQs do TCC")
    parser.add_argument("--db", default="storage/experimento.db")
    parser.add_argument("--out", default=None, help="pasta de saída (padrão: analysis/resultados/<nome do banco>)")
    parser.add_argument("--permutacoes", type=int, default=200,
                        help="nº de permutações do teste da RQ4 (0 desliga; mais = p-valor mais preciso)")
    parser.add_argument("--excluir-runs", nargs="*", default=[], help="run_ids a ignorar")
    parser.add_argument("--incluir-incompletas", action="store_true",
                        help="mantém execuções interrompidas antes da última rodada")
    args = parser.parse_args()

    inicio = time.time()
    out = args.out or str(Path("analysis/resultados") / Path(args.db).stem)
    s = Saida(out)
    t = carregar(args.db)

    s.nota(f"Banco: {args.db} | execuções: {len(t['runs'])} | "
           f"eleitores distintos: {t['eleitores']['eleitor_id'].nunique()} | "
           f"confrontos: {', '.join(sorted(t['runs']['confronto'].unique()))}")
    validacao.rodar(t, s)

    excluir = list(args.excluir_runs)
    if not args.incluir_incompletas:
        r = t["respostas"]
        ultima = r.groupby("run_id")["rodada"].max()
        incompletas = [rid for rid, n in t["runs"].set_index("run_id")["n_rodadas"].items()
                       if ultima.get(rid, 0) < n]
        if incompletas:
            s.nota(f"Excluindo {len(incompletas)} execução(ões) incompleta(s): {', '.join(incompletas)}")
        excluir += incompletas
    if excluir:
        t = filtrar_runs(t, excluir)

    p = painel(t)
    fin = finais(p)
    rq1_eficacia.rodar(t, p, fin, s)
    rq2_perfil.rodar(t, p, fin, s)
    rq3_dinamica.rodar(t, p, fin, s)
    rq4_previsao_robustez.rodar(t, p, fin, s, n_perm=args.permutacoes)

    caminho = s.escrever_markdown(f"Resultados da simulação -- {Path(args.db).name}")
    print(f"\nConcluído em {time.time() - inicio:.0f}s. Resumo: {caminho}")


if __name__ == "__main__":
    main()

