#!/usr/bin/env python3
"""RAG v3 - Torre de Hanoi (3 discos) com Ollama.

Papel de cada parte:
  - Python: monta a consulta, recupera o documento, valida e aplica a jogada.
  - Modelo: escolhe a jogada, copiando a linha JOGADA do documento recuperado.
  - O Python NAO escolhe a jogada e NAO tem fallback de solver.

ATENCAO: o corpus tem a jogada por estado exato (gabarito por estado).
Isso mede recuperacao + copia, nao aplicacao de regra abstrata. Rotule como v3.

Uso:
  python rag_hanoi_v3.py --verificar              # corpus + replay (+ recuperacao se o Ollama estiver no ar)
  python rag_hanoi_v3.py --partidas 10            # joga 10 partidas
  python rag_hanoi_v3.py --partidas 10 --modelo qwen2.5:7b
"""
import argparse
import copy
import math
import re
import sys
from collections import deque

import requests

OLLAMA = "http://localhost:11434"
MODELO = "qwen2.5:7b"
MODELO_EMB = "nomic-embed-text"
TEMPERATURA = 0.5
MAX_RECUSAS = 5      # recusas por estado antes de encerrar
MAX_LANCES = 14      # 2x o minimo de 7
PINOS = "ABC"
ALVO = [3, 2, 1]     # pino C no fim (base -> topo)

# --------------------------------------------------------------------------
# 1. CORPUS: um documento por estado exato do caminho de 7 lances.
#    Cada documento tem UMA linha JOGADA e a lista completa do que e proibido
#    (todo movimento legal do estado esta em JOGADA ou em proibido).
#    O estado final nao tem documento: o jogo termina antes da busca.
# --------------------------------------------------------------------------
CORPUS = [
    dict(
        id="R-S0",
        situacao="S0 (inicio, nenhum disco movido)",
        estado="A=[3,2,1] B=[] C=[]",
        jogada="A->C",
        motivo="o disco 1 sai de A e vai para C, o pino de destino.",
        proibido=["A->B"],
    ),
    dict(
        id="R-S1-A",
        situacao="S1 (ultimo movido: disco 1)",
        estado="A=[3,2] B=[] C=[1]",
        jogada="A->B",
        motivo="o disco 2 esta no topo de A e B esta vazio.",
        proibido=["C->A", "C->B"],
    ),
    dict(
        id="R-S2-A",
        situacao="S2 (ultimo movido: disco 2)",
        estado="A=[3] B=[2] C=[1]",
        jogada="C->B",
        motivo="o disco 1 vai sobre o disco 2. De C o disco 1 NAO vai para A.",
        proibido=["C->A", "B->A"],
    ),
    dict(
        id="R-S1-B",
        situacao="S1 (ultimo movido: disco 1)",
        estado="A=[3] B=[2,1] C=[]",
        jogada="A->C",
        motivo="o disco 3 esta sozinho em A e C esta vazio.",
        proibido=["B->A", "B->C"],
    ),
    dict(
        id="R-S3",
        situacao="S3 (ultimo movido: disco 3)",
        estado="A=[] B=[2,1] C=[3]",
        jogada="B->A",
        motivo="o disco 1 vai para A, que esta vazio, e libera o disco 2.",
        proibido=["B->C", "C->A"],
    ),
    dict(
        id="R-S1-C",
        situacao="S1 (ultimo movido: disco 1)",
        estado="A=[1] B=[2] C=[3]",
        jogada="B->C",
        motivo="o disco 2 vai sobre o disco 3.",
        proibido=["A->B", "A->C"],
    ),
    dict(
        id="R-S2-B",
        situacao="S2 (ultimo movido: disco 2)",
        estado="A=[1] B=[] C=[3,2]",
        jogada="A->C",
        motivo="o disco 1 vai sobre o disco 2 e termina a torre em C.",
        proibido=["A->B", "C->B"],
    ),
]


def texto(d):
    """Texto do documento: e isto que e embutido e entregue ao modelo."""
    return (
        f"id: {d['id']}\n"
        f"situacao: {d['situacao']}\n"
        f"estado: {d['estado']}\n"
        f"JOGADA: {d['jogada']}\n"
        f"motivo: {d['motivo']}\n"
        f"proibido: {', '.join(d['proibido'])}"
    )


# --------------------------------------------------------------------------
# 2. ESTADO DO JOGO
# --------------------------------------------------------------------------
def estado_inicial():
    return {"A": [3, 2, 1], "B": [], "C": []}


def estado_str(e):
    return " ".join(f"{p}=[{','.join(map(str, e[p]))}]" for p in PINOS)


def parse_estado(s):
    e = {p: [] for p in PINOS}
    for pino, discos in re.findall(r"([ABC])=\[([\d,]*)\]", s):
        e[pino] = [int(x) for x in discos.split(",") if x]
    return e


def legais(e):
    out = []
    for o in PINOS:
        if not e[o]:
            continue
        for d in PINOS:
            if d != o and (not e[d] or e[d][-1] > e[o][-1]):
                out.append(f"{o}->{d}")
    return out


def aplicar(e, mv):
    o, d = mv.split("->")
    disco = e[o].pop()
    e[d].append(disco)
    return disco


def situacao(ultimo):
    return "S0" if ultimo is None else f"S{ultimo}"


# --------------------------------------------------------------------------
# 3. RECUPERACAO: embedding (Ollama) + filtro por estado exato
# --------------------------------------------------------------------------
def embed_ollama(textos):
    r = requests.post(
        f"{OLLAMA}/api/embed",
        json={"model": MODELO_EMB, "input": textos},
        timeout=120,
    )
    r.raise_for_status()
    return r.json()["embeddings"]


def _cos(a, b):
    num = sum(x * y for x, y in zip(a, b))
    den = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return num / den if den else 0.0


class Recuperador:
    def __init__(self, embed=None):
        self.embed = embed or embed_ollama
        self.vetores = self.embed([texto(d) for d in CORPUS])

    def buscar(self, estado, ultimo):
        """Devolve (doc, score, posicao_antes_do_filtro).

        1) ranqueia o corpus por similaridade com a consulta;
        2) filtro de metadata: so aceita o documento cujo estado e identico
           ao estado atual (evita recuperar o documento do estado vizinho).
        posicao == 1 significa que o embedding sozinho ja acertaria.
        """
        alvo = estado_str(estado)
        consulta = f"situacao: {situacao(ultimo)} estado: {alvo}"
        q = self.embed([consulta])[0]
        ordem = sorted(range(len(CORPUS)), key=lambda i: -_cos(q, self.vetores[i]))
        for pos, i in enumerate(ordem, start=1):
            if CORPUS[i]["estado"] == alvo:
                return CORPUS[i], _cos(q, self.vetores[i]), pos
        return None, 0.0, None


# --------------------------------------------------------------------------
# 4. PROMPT + MODELO
#    Ordem fixa. Termina em "JOGADA:" para o modelo so copiar.
# --------------------------------------------------------------------------
def montar_prompt(estado, doc, leg):
    return (
        "Torre de Hanoi com 3 discos.\n"
        f"ESTADO: {estado_str(estado)}\n"
        "DOCUMENTO RECUPERADO:\n"
        f"{texto(doc)}\n"
        f"LEGAIS: {', '.join(leg)}\n"
        "Responda so com a jogada que esta na linha JOGADA do documento, no formato X->Y.\n"
        "JOGADA:"
    )


def chat(mensagens, seed, modelo):
    r = requests.post(
        f"{OLLAMA}/api/chat",
        json={
            "model": modelo,
            "messages": mensagens,
            "stream": False,
            "options": {"temperature": TEMPERATURA, "seed": seed, "num_predict": 16},
        },
        timeout=180,
    )
    r.raise_for_status()
    return r.json()["message"]["content"]


def extrair_jogada(resposta):
    m = re.search(r"([ABC])\s*->\s*([ABC])", resposta.upper())
    return f"{m.group(1)}->{m.group(2)}" if m else None


# --------------------------------------------------------------------------
# 5. VALIDADOR (so rejeita; nunca escolhe a jogada)
# --------------------------------------------------------------------------
def validar(estado, ultimo, mv, doc, leg):
    if mv is None:
        return "a resposta nao tem jogada no formato X->Y"
    if mv not in leg:
        return f"{mv} e ilegal neste estado"
    if mv in doc["proibido"]:
        return f"{mv} esta na lista 'proibido' do documento"
    if estado[mv[0]][-1] == ultimo:
        return f"o disco {ultimo} ja foi movido no lance anterior"
    return None


# --------------------------------------------------------------------------
# 6. PARTIDA
#    Recusa vira turno de chat (resposta errada + correcao) e a seed muda.
# --------------------------------------------------------------------------
def jogar(rec, modelo, tentativa=1, verbose=True, chat_fn=None):
    chat_fn = chat_fn or chat
    e = estado_inicial()
    ultimo = None
    lance = 0
    recusas_total = 0
    log = []

    def fim(ok, motivo):
        return dict(ok=ok, lances=lance, recusas=recusas_total, motivo=motivo, log=log)

    while e["C"] != ALVO:
        if lance >= MAX_LANCES:
            return fim(False, "estourou o limite de lances")
        doc, score, pos = rec.buscar(e, ultimo)
        if doc is None:
            return fim(False, f"estado fora do corpus: {estado_str(e)}")
        leg = legais(e)
        msgs = [{"role": "user", "content": montar_prompt(e, doc, leg)}]
        aceito = None
        for r in range(MAX_RECUSAS):
            seed = 1000 * tentativa + 10 * lance + r
            resposta = chat_fn(msgs, seed, modelo)
            mv = extrair_jogada(resposta)
            erro = validar(e, ultimo, mv, doc, leg)
            if erro is None:
                aceito = mv
                break
            recusas_total += 1
            msgs.append({"role": "assistant", "content": resposta.strip()})
            msgs.append({
                "role": "user",
                "content": (
                    f"Rejeitada: {erro}. Releia a linha JOGADA do documento "
                    f"({doc['jogada']}) e copie exatamente.\nJOGADA:"
                ),
            })
        if aceito is None:
            return fim(False, f"{MAX_RECUSAS} recusas seguidas em {estado_str(e)}")
        ultimo = aplicar(e, aceito)
        lance += 1
        log.append(f"lance {lance}: {aceito} ok [{doc['id']}, score {score:.2f}, pos {pos}]")
        if verbose:
            print(log[-1])
    return fim(True, "resolvido")


# --------------------------------------------------------------------------
# 7. VERIFICACAO (so avaliacao: o BFS NUNCA e usado durante o jogo)
# --------------------------------------------------------------------------
def _otima(e0):
    alvo = {"A": [], "B": [], "C": list(ALVO)}
    fila = deque([(e0, None)])
    visto = {estado_str(e0)}
    while fila:
        e, primeiro = fila.popleft()
        if e == alvo:
            return primeiro
        for mv in legais(e):
            n = copy.deepcopy(e)
            aplicar(n, mv)
            k = estado_str(n)
            if k not in visto:
                visto.add(k)
                fila.append((n, primeiro or mv))
    return None


def verificar_corpus():
    erros = []
    # 1) cada documento: jogada otima e cobertura total dos movimentos legais
    for d in CORPUS:
        e = parse_estado(d["estado"])
        if _otima(e) != d["jogada"]:
            erros.append(f"{d['id']}: JOGADA {d['jogada']} nao e a otima ({_otima(e)})")
        if set(legais(e)) != {d["jogada"], *d["proibido"]}:
            erros.append(f"{d['id']}: JOGADA + proibido nao cobrem os movimentos legais {legais(e)}")
    # 2) replay do caminho: 7 lances, rotulo S coerente com o ultimo disco movido
    e = estado_inicial()
    ultimo = None
    lances = 0
    while e["C"] != ALVO and lances < MAX_LANCES:
        achados = [d for d in CORPUS if d["estado"] == estado_str(e)]
        if len(achados) != 1:
            erros.append(f"replay: {len(achados)} documentos para {estado_str(e)}")
            break
        d = achados[0]
        if not d["situacao"].startswith(situacao(ultimo)):
            erros.append(f"replay: {d['id']} rotulado '{d['situacao']}' mas o estado e {situacao(ultimo)}")
        ultimo = aplicar(e, d["jogada"])
        lances += 1
    if e["C"] != ALVO or lances != 7:
        erros.append(f"replay terminou em {estado_str(e)} com {lances} lances (esperado 7)")
    return erros


def verificar_recuperacao():
    rec = Recuperador()
    e = estado_inicial()
    ultimo = None
    sem_filtro = 0
    n = 0
    while e["C"] != ALVO:
        doc, score, pos = rec.buscar(e, ultimo)
        n += 1
        sem_filtro += pos == 1
        print(f"  {estado_str(e):<24} -> {doc['id']:<7} score {score:.2f}  posicao antes do filtro: {pos}")
        ultimo = aplicar(e, doc["jogada"])
    print(f"recuperacao: {n}/{n} com filtro; {sem_filtro}/{n} so com embedding (top-1)")


def main():
    global MODELO
    ap = argparse.ArgumentParser()
    ap.add_argument("--verificar", action="store_true")
    ap.add_argument("--partidas", type=int, default=0)
    ap.add_argument("--modelo", default=MODELO)
    args = ap.parse_args()
    MODELO = args.modelo

    if args.verificar:
        erros = verificar_corpus()
        print("corpus: OK (7 documentos, replay de 7 lances)" if not erros else "corpus: ERROS")
        for x in erros:
            print("  -", x)
        try:
            verificar_recuperacao()
        except requests.RequestException as ex:
            print(f"recuperacao: pulada (Ollama indisponivel: {ex.__class__.__name__})")
        return 1 if erros else 0

    if args.partidas:
        rec = Recuperador()
        ok = 0
        for t in range(1, args.partidas + 1):
            print(f"--- partida {t} ({MODELO}, T={TEMPERATURA}) ---")
            r = jogar(rec, MODELO, tentativa=t)
            ok += r["ok"]
            print(f"fim: {'RESOLVEU' if r['ok'] else 'FALHOU'} | lances {r['lances']} | recusas {r['recusas']} | {r['motivo']}")
        print(f"\nRAG v3: {ok}/{args.partidas} partidas resolvidas")
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
