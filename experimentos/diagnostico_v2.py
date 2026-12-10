"""Diagnóstico do RAG v2: mostra estado, regra recuperada, resposta bruta e
por que cada jogada foi aceita ou recusada. Não altera o jogo.
"""
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import config
import database
import hanoi_eval
import hanoiplay
import rag
import rag_v2
import validator

DISCOS = 3
SEED = 7000


def chave(estado):
    return tuple((p, tuple(estado[p])) for p in validator.PINOS)


def main():
    conn = database.conectar()
    try:
        digest = rag.obter_digest_modelo(config.MODELO_EMBEDDING) or ""
        with hanoiplay.redirect_stdout(__import__("io").StringIO()):
            rag_v2.indexar(
                conn, hanoiplay.PASTA_V2, config.MODELO_EMBEDDING, digest
            )
        estado = validator.estado_inicial(DISCOS)
        ultimo = None
        visitados = {chave(estado)}
        recusas = 0
        rejeicao = ""
        for passo in range(1, 15):
            legais = validator.movimentos_legais(estado)
            trechos = rag_v2.buscar_situacao(
                conn,
                discos=DISCOS,
                estado=estado,
                ultimo_disco_movido=ultimo,
                movimentos_legais=legais,
                limite=1,
                modelo_embedding=config.MODELO_EMBEDDING,
                modelo_digest=digest,
            )
            doc = trechos[0] if trechos else None
            regra = doc["texto"] if doc else ""
            prompt = hanoiplay._prompt_v2(estado, ultimo, legais, regra, rejeicao)
            resposta = hanoi_eval.chamar_ollama(
                prompt, temperatura=0.5, seed=SEED
            )
            movs = [
                (o, d)
                for o, d in validator.extrair_movimentos(resposta)
                if o != d
            ]
            escolha = movs[0] if len(movs) == 1 else None
            print(f"\n=== passo {passo} ===")
            print(f"estado: {estado} | ultimo: {ultimo}")
            print(f"legais: {legais}")
            print(f"doc: {doc['doc_id'] if doc else None} score: {doc.get('score') if doc else None}")
            print(f"resposta bruta: {resposta!r}")
            print(f"movimentos lidos: {movs}")
            if escolha not in legais:
                print(f"RECUSADO: fora da lista (escolha={escolha})")
                recusas += 1
                rejeicao = "A escolha anterior foi rejeitada: use um movimento da lista legal."
                if recusas >= 3:
                    print("FIM: 3 recusas")
                    break
                continue
            disco = estado[escolha[0]][-1]
            if ultimo == 1 and disco == 1:
                print(f"RECUSADO: move o disco 1 em S1 (escolha={escolha})")
                recusas += 1
                rejeicao = (
                    "A escolha anterior foi rejeitada: em S1 o disco 1 fica "
                    "parado. Escolha um movimento que não use o disco 1."
                )
                if recusas >= 3:
                    print("FIM: 3 recusas")
                    break
                continue
            if disco == 1:
                ciclo = (
                    {"A": "C", "C": "B", "B": "A"}
                    if DISCOS % 2
                    else {"A": "B", "B": "C", "C": "A"}
                )
                esperado = ciclo[escolha[0]]
                if escolha[1] != esperado:
                    print(
                        f"RECUSADO: sentido errado do ciclo "
                        f"({escolha[0]}->{escolha[1]}, esperado {esperado})"
                    )
                    recusas += 1
                    rejeicao = (
                        "A escolha anterior foi rejeitada: o próximo pino "
                        f"depois de {escolha[0]} é {esperado}. "
                        "Não mova o disco 1 no sentido contrário."
                    )
                    if recusas >= 3:
                        print("FIM: 3 recusas")
                        break
                    continue
            aplicacao = validator.aplicar_movimento(estado, *escolha)
            nova = chave(aplicacao.estado)
            if nova in visitados:
                print(f"RECUSADO: ciclo (escolha={escolha})")
                recusas += 1
                rejeicao = "A escolha anterior foi rejeitada: ela volta a um estado já visto."
                if recusas >= 3:
                    print("FIM: 3 recusas")
                    break
                continue
            disco = estado[escolha[0]][-1]
            estado = aplicacao.estado
            visitados.add(nova)
            ultimo = disco
            recusas = 0
            rejeicao = ""
            print(f"ACEITO: {escolha[0]}->{escolha[1]} (disco {disco})")
            if estado["C"] == [3, 2, 1]:
                print("RESOLVEU")
                break
        print(f"\nfinal: {estado}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
