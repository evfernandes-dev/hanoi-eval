"""Mostra uma execucao do Hanoi AI Lab lendo apenas o MySQL.

Uso:
    python show_execucao.py 77

O script nao escreve no banco e nao imprime host, usuario, senha
nem string de conexao.
"""

import argparse
import json
import sys

import database
import validator


def _movimento_escolhido(resposta):
    movimentos = validator.extrair_movimentos(resposta or "")
    if not movimentos:
        return "-"
    return ", ".join(f"{origem}->{destino}" for origem, destino in movimentos)


def _seed_formatada(seed_min, seed_max):
    if seed_min is None:
        return "-"
    if seed_max is None or seed_min == seed_max:
        return str(seed_min)
    return f"{seed_min}..{seed_max}"


def mostrar(execucao_id):
    conn = database.conectar()
    cursor = conn.cursor(dictionary=True)
    try:
        cursor.execute(
            """
            SELECT e.id, e.data, e.modelo, e.modo, e.prompt_versao, e.discos,
                   MIN(r.seed) AS seed_min, MAX(r.seed) AS seed_max
            FROM execucoes e
            LEFT JOIN resultados r ON r.execucao_id = e.id
            WHERE e.id = %s
            GROUP BY e.id, e.data, e.modelo, e.modo, e.prompt_versao, e.discos
            """,
            (execucao_id,),
        )
        execucao = cursor.fetchone()
        if not execucao:
            print(f"Execucao #{execucao_id} nao encontrada.")
            return 1

        cursor.execute(
            """
            SELECT id, tentativa, rodada, status, resposta_bruta,
                   movimentos_feitos, estado_final, resolveu
            FROM resultados
            WHERE execucao_id = %s
            ORDER BY id
            """,
            (execucao_id,),
        )
        registros = cursor.fetchall()
    finally:
        cursor.close()
        conn.close()

    print(f"Execucao #{execucao['id']}")
    print(f"Modelo: {execucao['modelo']}")
    print(f"Estrategia: {execucao['modo']}")
    print(f"Versao do prompt: {execucao['prompt_versao']}")
    print(f"Discos: {execucao['discos']}")
    print(
        "Seed: "
        + _seed_formatada(execucao["seed_min"], execucao["seed_max"])
    )
    print(f"Data: {execucao['data']}")
    print()

    print(f"{'#':>3} | {'Tent.':>5} | {'Etapa':>5} | {'Movimento':<12} | Status")
    print("-" * 48)
    for numero, registro in enumerate(registros, start=1):
        movimento = _movimento_escolhido(registro["resposta_bruta"])
        print(
            f"{numero:>3} | {registro['tentativa']:>5} | "
            f"{registro['rodada']:>5} | {movimento:<12} | {registro['status']}"
        )

    chamadas = len(registros)
    aplicados = sum(registro["movimentos_feitos"] for registro in registros)
    ciclos = sum(1 for registro in registros if registro["status"] == "ciclo")
    ultimo = registros[-1] if registros else None

    print()
    if execucao["modo"] == "sorteio":
        print(f"Decisões registradas (sem modelo): {chamadas}")
    else:
        print(f"Chamadas ao Ollama: {chamadas}")
    print(f"Movimentos aplicados: {aplicados}")
    print(f"Ciclos rejeitados: {ciclos}")
    if ultimo is None:
        print("Estado final: sem registros")
        print("resolveu: sem registros")
    else:
        try:
            estado = json.loads(ultimo["estado_final"])
            estado_texto = validator.estado_para_texto(estado)
        except (TypeError, ValueError):
            estado_texto = ultimo["estado_final"]
        print(f"Estado final: {estado_texto}")
        print(f"resolveu: {ultimo['resolveu']}")
    print()
    print("Fonte: MySQL, tabelas execucoes e resultados")
    if execucao["modo"] == "sorteio":
        print("Controle por sorteio (sem modelo). Fonte: MySQL")
    else:
        print(
            "Execucao real do Qwen2.5 3B "
            f"(prompt {execucao['prompt_versao']}). Fonte: MySQL"
        )
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Mostra uma execucao do Hanoi AI Lab (somente leitura)."
    )
    parser.add_argument("execucao_id", type=int, help="ID da execucao")
    args = parser.parse_args(argv)
    return mostrar(args.execucao_id)


if __name__ == "__main__":
    sys.exit(main())
