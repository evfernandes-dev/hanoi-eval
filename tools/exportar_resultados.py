"""Exporta as execuções e os resultados do MySQL para CSV.

Uso:
    python tools/exportar_resultados.py
    python tools/exportar_resultados.py --saida resultados

O script lê apenas as colunas usadas na análise (sem prompt e sem resposta
bruta) e grava dois arquivos: execucoes.csv e resultados.csv.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

import database  # noqa: E402

CAMPOS_EXECUCOES = (
    "id",
    "data",
    "modelo",
    "discos",
    "repeticoes",
    "modo",
    "prompt_versao",
    "rag_versao",
)
CAMPOS_RESULTADOS = (
    "execucao_id",
    "tentativa",
    "resolveu",
    "status",
    "seed",
    "movimentos_feitos",
    "movimentos_minimos",
    "tempo_segundos",
    "temperatura",
)


def _consultar(conn, sql):
    cursor = conn.cursor(dictionary=True)
    try:
        cursor.execute(sql)
        return cursor.fetchall()
    finally:
        cursor.close()


def _escrever(caminho, campos, linhas):
    with caminho.open("w", encoding="utf-8-sig", newline="") as arquivo:
        escritor = csv.DictWriter(
            arquivo, fieldnames=campos, extrasaction="ignore", restval=""
        )
        escritor.writeheader()
        for linha in linhas:
            escritor.writerow(linha)
    return len(linhas)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Exporta os resultados do MySQL para CSV."
    )
    parser.add_argument(
        "--saida",
        type=Path,
        default=BASE / "resultados",
        help="Pasta de saída (padrão: resultados/).",
    )
    args = parser.parse_args(argv)
    args.saida.mkdir(parents=True, exist_ok=True)

    conn = database.conectar()
    try:
        execucoes = _consultar(
            conn,
            """
            SELECT id, data, modelo, discos, repeticoes, modo,
                   prompt_versao, rag_versao
            FROM execucoes
            ORDER BY id
            """,
        )
        resultados = _consultar(
            conn,
            """
            SELECT execucao_id, tentativa, resolveu, status, seed,
                   movimentos_feitos, movimentos_minimos, tempo_segundos,
                   temperatura
            FROM resultados
            ORDER BY execucao_id, tentativa, id
            """,
        )
    finally:
        conn.close()

    n_execucoes = _escrever(
        args.saida / "execucoes.csv", CAMPOS_EXECUCOES, execucoes
    )
    n_resultados = _escrever(
        args.saida / "resultados.csv", CAMPOS_RESULTADOS, resultados
    )
    print(f"execucoes: {n_execucoes} linhas")
    print(f"resultados: {n_resultados} linhas")
    print(f"saida: {args.saida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
