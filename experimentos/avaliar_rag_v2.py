"""Avaliação do RAG v2 contra o corpus antigo, nos 7 estados do caminho ótimo.

Mede precisão da seleção da regra e o contexto entregue. Não decide jogadas,
não altera o loop e não chama o modelo de geração.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

import config
import database
import rag
import rag_v2
import validator

CORPUS_V2 = BASE / "rag_v2" / "corpus"
SAIDA = BASE / "rag_v2" / "avaliacao.json"

DISCOS = 3
CAMINHO = (
    ("A", "C"),
    ("A", "B"),
    ("C", "B"),
    ("A", "C"),
    ("B", "A"),
    ("B", "C"),
    ("A", "C"),
)
ANTIGO_ESPERADO = {
    "S0": "situacao_inicio.md",
    "S1": "situacao_disco_1.md",
    "S2": "situacao_outro_disco.md",
}
NOVO_ESPERADO = {"S0": "R-S0-S2", "S1": "R-S1", "S2": "R-S0-S2"}


def estados_caminho():
    estado = {"A": [3, 2, 1], "B": [], "C": []}
    ultimo = None
    saida = []
    for origem, destino in CAMINHO:
        copia = {p: list(estado[p]) for p in validator.PINOS}
        saida.append((copia, ultimo))
        disco = estado[origem][-1]
        aplicacao = validator.aplicar_movimento(estado, origem, destino)
        if aplicacao.status != "ok":
            raise RuntimeError(aplicacao.erro)
        estado = aplicacao.estado
        ultimo = disco
    return saida


def main() -> int:
    conn = database.conectar()
    try:
        digest = rag.obter_digest_modelo(config.MODELO_EMBEDDING) or ""
        rag.indexar(conn, config.PASTA_CONHECIMENTO, config.MODELO_EMBEDDING, digest)
        rag_v2.indexar(conn, CORPUS_V2, config.MODELO_EMBEDDING, digest)

        linhas = []
        for indice, (estado, ultimo) in enumerate(estados_caminho()):
            situacao = rag_v2.situacao_de(ultimo)
            legais = validator.movimentos_legais(estado)

            antigos = rag.buscar_situacao(
                conn,
                discos=DISCOS,
                estado=estado,
                ultimo_disco_movido=ultimo,
                movimentos_legais=legais,
                limite=1,
                modelo_embedding=config.MODELO_EMBEDDING,
                modelo_digest=digest,
                pasta=config.PASTA_CONHECIMENTO,
            )
            antigo = antigos[0] if antigos else None

            novo_completo = rag_v2.buscar_situacao(
                conn,
                discos=DISCOS,
                estado=estado,
                ultimo_disco_movido=ultimo,
                movimentos_legais=legais,
                limite=1,
                modelo_embedding=config.MODELO_EMBEDDING,
                modelo_digest=digest,
            )
            novo = novo_completo[0] if novo_completo else None

            variantes = {}
            for nome, estado_flag, legais_flag in (
                ("completa", True, True),
                ("sem_estado", False, True),
                ("sem_legais", True, False),
                ("so_situacao", False, False),
            ):
                consulta = rag_v2.montar_consulta(
                    DISCOS,
                    estado,
                    ultimo,
                    legais,
                    incluir_estado=estado_flag,
                    incluir_legais=legais_flag,
                )
                achados = rag_v2.buscar(
                    conn,
                    consulta,
                    situacao,
                    DISCOS,
                    modelo_embedding=config.MODELO_EMBEDDING,
                    modelo_digest=digest,
                    limite=1,
                )
                escolhido = achados[0] if achados else None
                variantes[nome] = {
                    "doc_id": escolhido.get("doc_id") if escolhido else None,
                    "documento": escolhido.get("documento") if escolhido else None,
                    "score": round(escolhido["score"], 4) if escolhido else None,
                    "consulta": consulta,
                    "acertou": bool(
                        escolhido
                        and escolhido.get("doc_id") == NOVO_ESPERADO[situacao]
                    ),
                }

            linhas.append(
                {
                    "estado": indice,
                    "ultimo": ultimo,
                    "situacao": situacao,
                    "antigo_esperado": ANTIGO_ESPERADO[situacao],
                    "antigo_doc": antigo["documento"] if antigo else None,
                    "antigo_score": round(antigo["score"], 4) if antigo else None,
                    "antigo_ok": bool(
                        antigo
                        and antigo["documento"] == ANTIGO_ESPERADO[situacao]
                    ),
                    "novo_esperado": NOVO_ESPERADO[situacao],
                    "novo_doc": novo.get("doc_id") if novo else None,
                    "novo_score": round(novo["score"], 4) if novo else None,
                    "novo_ok": bool(
                        novo and novo.get("doc_id") == NOVO_ESPERADO[situacao]
                    ),
                    "variantes": variantes,
                }
            )
    finally:
        conn.close()

    total = len(linhas)
    antigo_ok = sum(1 for linha in linhas if linha["antigo_ok"])
    novo_ok = sum(1 for linha in linhas if linha["novo_ok"])
    variantes_ok = {
        nome: sum(1 for linha in linhas if linha["variantes"][nome]["acertou"])
        for nome in ("completa", "sem_estado", "sem_legais", "so_situacao")
    }
    resumo = {
        "total": total,
        "antigo_ok": antigo_ok,
        "novo_ok": novo_ok,
        "variantes_ok": variantes_ok,
        "linhas": linhas,
    }
    SAIDA.parent.mkdir(exist_ok=True)
    SAIDA.write_text(json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{'S':>2} {'ultimo':>6} {'situacao':>8} | {'antigo':<28} {'ok':>2} | {'novo':<10} {'ok':>2}")
    for linha in linhas:
        print(
            f"{linha['estado']:>2} {str(linha['ultimo']):>6} {linha['situacao']:>8} | "
            f"{str(linha['antigo_doc']):<28} {int(linha['antigo_ok']):>2} | "
            f"{str(linha['novo_doc']):<10} {int(linha['novo_ok']):>2}"
        )
    print()
    print(f"antigo: {antigo_ok}/{total} | novo: {novo_ok}/{total} | variantes: {variantes_ok}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
