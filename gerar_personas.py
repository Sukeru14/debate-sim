"""
ETAPA 1: gera o lote de eleitores e salva em JSON (legível e editável à
mão). O mesmo lote é reaproveitado em todos os confrontos de main.py.

    python gerar_personas.py --n 50 --arquivo storage/PNADC_012026.txt --out personas/lote_final.json

O perfil sociodemográfico vem do arquivo bruto da PNAD Contínua (FTP do
IBGE), ponderado pelo peso amostral. Os traços (Big Five e Fundamentos
Morais) são sorteados de forma independente; o LLM só escreve a narrativa.
"""

import argparse

from llm.client import ConfigLLM, LLMClient
from persona.gerador_estatistico_pnadc_bruto import GeradorPerfilPNADCBruto
from persona.gerador_subjetivo import GeradorTracosIndependente, gerar_persona
from schemas import salvar_eleitores_json


def main():
    parser = argparse.ArgumentParser(description="Gera um lote de personas de eleitores")
    parser.add_argument("--n", type=int, default=10, help="número de eleitores")
    parser.add_argument("--arquivo", required=True, help="arquivo bruto de microdados da PNAD Contínua (.txt)")
    parser.add_argument("--fonte-tracos", choices=["independente"], default="independente",
                        help="modo de amostragem dos traços psicométricos")
    parser.add_argument("--out", default="personas/lote_eleitores.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--modelo", default="llama3.1:latest")
    args = parser.parse_args()

    gerador_perfil = GeradorPerfilPNADCBruto(args.arquivo, seed=args.seed)
    gerador_tracos = GeradorTracosIndependente(seed=args.seed)
    llm = LLMClient(ConfigLLM(modelo=args.modelo, temperatura=0.8, seed=args.seed))

    eleitores = []
    for i, perfil in enumerate(gerador_perfil.amostrar_lote(args.n), start=1):
        persona = gerar_persona(f"eleitor_{i:03d}", perfil, gerador_tracos, llm)
        eleitores.append(persona)
        print(f"  [{i}/{args.n}] {persona.id}: {perfil.idade} anos, {perfil.genero}, {perfil.uf}")

    salvar_eleitores_json(eleitores, args.out)
    print(f"\n{len(eleitores)} eleitores salvos em {args.out}")


if __name__ == "__main__":
    main()
