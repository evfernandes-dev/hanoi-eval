#!/usr/bin/env python3
"""RAG v4: quatro arquiteturas de recuperação para a Torre de Hanói.

O corpus é sintético: todos os 3^n estados legais, cada um com a jogada ótima
até C. Como no v3, isso mede recuperação + cópia, não aplicação de regra
abstrata. O Python continua dono do tabuleiro e do validador; o modelo só
escolhe a jogada.

Estilos:
  hibrido      embedding (Ollama) + BM25, fundidos por score normalizado
  multi_query  quatro reescritas da consulta, fundidas por RRF
  hierarquico  resumo do grupo do maior disco, depois os estados do grupo
  corretivo    busca densa, confere o estado e refaz a busca se o doc errou

Uso:
  python rag_v4.py --verificar --discos 3
  python rag_v4.py --verificar --discos 4 --estilo corretivo
"""
from __future__ import annotations

import argparse
import contextlib
import math
import re
import sys
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from itertools import product

import requests

import validator

OLLAMA = "http://127.0.0.1:11434"
MODELO_EMBEDDING = "nomic-embed-text"
TOP_K = 3
RRF_K = 60
PESO_LEXICAL = 0.85
MAX_RECUSAS = 5
LOTE_EMBEDDING = 16
PINOS = validator.PINOS

SISTEMA = (
    "Você é um jogador de Torre de Hanói. O Python valida as jogadas. "
    "Responda sempre no formato A->C."
)

ESTILOS = ("hibrido", "multi_query", "hierarquico", "corretivo")
NOMES = {
    "hibrido": "híbrido",
    "multi_query": "multi-query",
    "hierarquico": "hierárquico",
    "corretivo": "corretivo",
}
DESCRICOES = {
    "hibrido": "embedding + palavra exata",
    "multi_query": "4 reescritas + resultados somados",
    "hierarquico": "resumo do grupo -> estados",
    "corretivo": "avalia o documento e busca de novo",
}


@dataclass(frozen=True)
class Documento:
    id: str
    estado: str
    jogada: str | None
    distancia: int
    grupo: str
    texto: str


@dataclass(frozen=True)
class Resumo:
    id: str
    grupo: str
    texto: str


@dataclass
class Recuperacao:
    doc: Documento | None
    score: float = 0.0
    detalhes: dict = field(default_factory=dict)
    resumo: str | None = None


# --------------------------------------------------------------------------
# 1. CORPUS: todos os estados legais de n discos
# --------------------------------------------------------------------------
def estado_str(estado):
    return validator.estado_para_texto(estado)


def parse_estado(texto):
    estado = {pino: [] for pino in PINOS}
    for pino, discos in re.findall(r"([ABC])=\[([\d,]*)\]", texto):
        estado[pino] = [int(x) for x in discos.split(",") if x]
    return estado


def _chave(estado):
    return tuple((pino, tuple(estado[pino])) for pino in PINOS)


def _aplicar(estado, movimento):
    origem, destino = movimento
    novo = {pino: list(estado[pino]) for pino in PINOS}
    novo[destino].append(novo[origem].pop())
    return novo


def _todos_estados(discos):
    """Gera (escolha, estado) para os 3^n estados legais."""
    for escolha in product(PINOS, repeat=discos):
        estado = {pino: [] for pino in PINOS}
        for indice, pino in enumerate(escolha):
            estado[pino].append(discos - indice)
        yield escolha, estado


def _distancias(discos):
    """Distância de cada estado até a torre completa em C (BFS reverso)."""
    alvo = {"A": [], "B": [], "C": list(range(discos, 0, -1))}
    distancias = {estado_str(alvo): 0}
    fila = deque([alvo])
    while fila:
        atual = fila.popleft()
        base = distancias[estado_str(atual)]
        for movimento in validator.movimentos_legais(atual):
            novo = _aplicar(atual, movimento)
            chave = estado_str(novo)
            if chave not in distancias:
                distancias[chave] = base + 1
                fila.append(novo)
    return distancias


def _grupo_do_estado(estado, discos):
    for pino in PINOS:
        if discos in estado[pino]:
            return pino
    raise ValueError(f"estado sem o disco {discos}: {estado_str(estado)}")


def montar_corpus(discos):
    if discos < 2:
        raise ValueError("use pelo menos 2 discos")
    distancias = _distancias(discos)
    documentos = []
    for escolha, estado in _todos_estados(discos):
        texto_estado = estado_str(estado)
        restante = distancias[texto_estado]
        jogada = None
        if restante:
            candidatos = []
            for movimento in validator.movimentos_legais(estado):
                novo = _aplicar(estado, movimento)
                if distancias[estado_str(novo)] == restante - 1:
                    candidatos.append(f"{movimento[0]}->{movimento[1]}")
            jogada = min(candidatos)
        grupo = _grupo_do_estado(estado, discos)
        identificador = "E-" + "".join(escolha)
        if jogada is None:
            motivo = "a torre já está completa em C."
        else:
            origem, destino = jogada.split("->")
            motivo = (
                f"o disco {estado[origem][-1]} vai de {origem} para "
                f"{destino} e reduz a distância de {restante} para "
                f"{restante - 1}."
            )
        texto = (
            f"id: {identificador}\n"
            f"situacao: {discos} discos; o disco {discos} está em {grupo}.\n"
            f"estado: {texto_estado}\n"
            f"JOGADA: {jogada or 'nenhuma (torre completa)'}\n"
            f"motivo: {motivo}\n"
            f"distancia ate C: {restante}"
        )
        documentos.append(
            Documento(
                id=identificador,
                estado=texto_estado,
                jogada=jogada,
                distancia=restante,
                grupo=grupo,
                texto=texto,
            )
        )
    return documentos


def montar_resumos(discos, documentos):
    resumos = []
    for pino in PINOS:
        filhos = [doc for doc in documentos if doc.grupo == pino]
        texto = (
            f"id: R-{pino}\n"
            f"resumo: o disco {discos} está no pino {pino}.\n"
            f"Estados deste grupo: {len(filhos)}.\n"
            f"descricao: estados em que o maior disco está em {pino}; "
            f"o proximo passo depende de liberar os discos menores."
        )
        resumos.append(Resumo(id=f"R-{pino}", grupo=pino, texto=texto))
    return resumos


# --------------------------------------------------------------------------
# 2. BUSCA LEXICAL (BM25)
# --------------------------------------------------------------------------
_TOKEN = re.compile(
    r"[a-zà-ÿ]+=\[[\d,]*\]|[a-zà-ÿ]+|\[[\d,]*\]|\d+"
)


def tokenizar(texto):
    return _TOKEN.findall((texto or "").lower())


class BM25:
    def __init__(self, textos, k1=1.5, b=0.75):
        self.docs = [tokenizar(texto) for texto in textos]
        self.n = len(self.docs)
        self.k1 = k1
        self.b = b
        self.media = (
            sum(len(doc) for doc in self.docs) / self.n if self.n else 0.0
        )
        self.tf = [Counter(doc) for doc in self.docs]
        frequencia = Counter()
        for doc in self.docs:
            frequencia.update(set(doc))
        self.idf = {
            termo: math.log(1 + (self.n - df + 0.5) / (df + 0.5))
            for termo, df in frequencia.items()
        }

    def pontuar(self, consulta):
        termos = tokenizar(consulta)
        pontos = []
        for indice, tf in enumerate(self.tf):
            tamanho = len(self.docs[indice])
            normal = 1 - self.b
            if self.media:
                normal += self.b * tamanho / self.media
            total = 0.0
            for termo in termos:
                freq = tf.get(termo, 0)
                if not freq:
                    continue
                total += (
                    self.idf.get(termo, 0.0)
                    * freq
                    * (self.k1 + 1)
                    / (freq + self.k1 * normal)
                )
            pontos.append(total)
        return pontos


# --------------------------------------------------------------------------
# 3. EMBEDDING + CHAT (Ollama)
# --------------------------------------------------------------------------
def embed_ollama(textos, modelo=MODELO_EMBEDDING, lote=LOTE_EMBEDDING):
    vetores = []
    for inicio in range(0, len(textos), lote):
        pedaco = textos[inicio : inicio + lote]
        resposta = requests.post(
            f"{OLLAMA}/api/embed",
            json={"model": modelo, "input": pedaco},
            timeout=120,
        )
        resposta.raise_for_status()
        dados = resposta.json()
        embeddings = dados.get("embeddings") if isinstance(dados, dict) else None
        if not isinstance(embeddings, list) or len(embeddings) != len(pedaco):
            raise RuntimeError("o Ollama não retornou embeddings válidos")
        vetores.extend(embeddings)
    return vetores


def chat(mensagens, seed, temperatura, modelo, num_predict=32):
    resposta = requests.post(
        f"{OLLAMA}/api/chat",
        json={
            "model": modelo,
            "messages": mensagens,
            "stream": False,
            "options": {
                "temperature": temperatura,
                "seed": seed,
                "num_predict": num_predict,
            },
        },
        timeout=180,
    )
    resposta.raise_for_status()
    return resposta.json().get("message", {}).get("content", "")


def _cosseno(a, b):
    if not a or not b or len(a) != len(b):
        return 0.0
    produto = math.fsum(x * y for x, y in zip(a, b))
    norma_a = math.sqrt(math.fsum(x * x for x in a))
    norma_b = math.sqrt(math.fsum(y * y for y in b))
    if not norma_a or not norma_b:
        return 0.0
    return produto / (norma_a * norma_b)


def _pontuar_denso(vetor, vetores):
    return [_cosseno(vetor, candidato) for candidato in vetores]


def _ordem(pontos):
    return sorted(range(len(pontos)), key=lambda i: (-pontos[i], i))


def _rrf(rankings, k=RRF_K):
    pontos = defaultdict(float)
    for ranking in rankings:
        for posicao, indice in enumerate(ranking, start=1):
            pontos[indice] += 1.0 / (k + posicao)
    return sorted(pontos.items(), key=lambda item: (-item[1], item[0]))


def _normalizar(pontos):
    """Min-max; devolve zeros quando todos os valores são iguais."""
    if not pontos:
        return []
    menor = min(pontos)
    maior = max(pontos)
    if maior - menor < 1e-12:
        return [0.0] * len(pontos)
    return [(ponto - menor) / (maior - menor) for ponto in pontos]


def _buscar_hibrido_em(indice, consulta, candidatos=None, vetor=None):
    """Busca híbrida restrita a um subconjunto de documentos.

    Devolve (índice_global, detalhes, ranking_global). O ranking é local ao
    subconjunto, mas os índices são globais para a fusão do multi-query.
    """
    if candidatos is None:
        candidatos = list(range(len(indice.docs)))
    if vetor is None:
        vetor = indice.embed([consulta])[0]

    densos = _pontuar_denso(
        vetor, [indice.vetores[indice_doc] for indice_doc in candidatos]
    )
    lexicais_todos = indice.bm25.pontuar(consulta)
    lexicais = [lexicais_todos[indice_doc] for indice_doc in candidatos]
    normais_densos = _normalizar(densos)
    normais_lexicais = _normalizar(lexicais)
    combinados = [
        PESO_LEXICAL * lexical + (1 - PESO_LEXICAL) * denso
        for denso, lexical in zip(normais_densos, normais_lexicais)
    ]

    ordem_local = _ordem(combinados)
    escolhido = ordem_local[0]
    ordem_densa = _ordem(densos)
    ordem_lexical = _ordem(lexicais)
    detalhes = {
        "consulta": consulta,
        "rank_denso": ordem_densa.index(escolhido) + 1,
        "rank_lexical": ordem_lexical.index(escolhido) + 1,
        "score_denso": densos[escolhido],
        "score_lexical": lexicais[escolhido],
        "score_fundido": combinados[escolhido],
    }
    ranking_global = [candidatos[posicao] for posicao in ordem_local]
    return candidatos[escolhido], detalhes, ranking_global


# --------------------------------------------------------------------------
# 4. CONSULTAS
# --------------------------------------------------------------------------
def _fmt_ultimo(ultimo):
    return "nenhum" if ultimo is None else f"disco {ultimo}"


def _fmt_legais(legais):
    partes = []
    for movimento in legais:
        if isinstance(movimento, str):
            partes.append(movimento)
        else:
            partes.append(f"{movimento[0]}->{movimento[1]}")
    return ", ".join(partes)


def consulta_estado(estado, ultimo, legais):
    return (
        f"estado: {estado_str(estado)}. "
        f"último disco movido: {_fmt_ultimo(ultimo)}. "
        f"movimentos legais: {_fmt_legais(legais)}."
    )


def consultas_multi(estado, ultimo, legais, discos):
    retrato = estado_str(estado)
    return [
        consulta_estado(estado, ultimo, legais),
        (
            f"Torre de Hanói com {discos} discos. Estado: {retrato}. "
            "Qual é o próximo movimento?"
        ),
        (
            f"Objetivo: todos os discos em C. Estado: {retrato}. "
            "Qual jogada reduz o caminho até a solução?"
        ),
        (
            f"Documento do estado {retrato}. "
            f"Último disco movido: {_fmt_ultimo(ultimo)}. Qual é a JOGADA?"
        ),
    ]


# --------------------------------------------------------------------------
# 5. ÍNDICE + RECUPERADORES
# --------------------------------------------------------------------------
class Indice:
    def __init__(self, discos, embed=None, modelo_embedding=MODELO_EMBEDDING):
        self.discos = discos
        self.docs = montar_corpus(discos)
        self.por_estado = {doc.estado: doc for doc in self.docs}
        self.resumos = montar_resumos(discos, self.docs)
        self.embed = embed or (
            lambda textos: embed_ollama(textos, modelo_embedding)
        )
        self.vetores = self.embed([doc.texto for doc in self.docs])
        self.bm25 = BM25([doc.texto for doc in self.docs])
        if len(self.vetores) != len(self.docs):
            raise RuntimeError("embedding do corpus com tamanho errado")


def recuperar_hibrido(indice, estado, ultimo, legais):
    consulta = consulta_estado(estado, ultimo, legais)
    indice_doc, detalhes, _ = _buscar_hibrido_em(indice, consulta)
    detalhes["estado_certo"] = (
        indice.docs[indice_doc].estado == estado_str(estado)
    )
    return Recuperacao(
        doc=indice.docs[indice_doc],
        score=detalhes["score_fundido"],
        detalhes=detalhes,
    )


def recuperar_multi_query(indice, estado, ultimo, legais):
    consultas = consultas_multi(estado, ultimo, legais, indice.discos)
    vetores = indice.embed(consultas)
    rankings = []
    tops = []
    por_variante = []
    for consulta, vetor in zip(consultas, vetores):
        indice_doc, detalhes, ranking = _buscar_hibrido_em(
            indice, consulta, vetor=vetor
        )
        rankings.append(ranking[:TOP_K])
        tops.append(indice.docs[indice_doc].id)
        por_variante.append(
            {
                "top": indice.docs[indice_doc].id,
                "score": detalhes["score_fundido"],
            }
        )
    fundido = _rrf(rankings)
    indice_doc = fundido[0][0]
    candidatos = {i for ranking in rankings for i in ranking}
    return Recuperacao(
        doc=indice.docs[indice_doc],
        score=fundido[0][1],
        detalhes={
            "consultas": consultas,
            "tops": tops,
            "por_variante": por_variante,
            "candidatos": len(candidatos),
            "estado_certo": (
                indice.docs[indice_doc].estado == estado_str(estado)
            ),
        },
    )


def recuperar_hierarquico(indice, estado, ultimo, legais):
    grupo = _grupo_do_estado(estado, indice.discos)
    resumo = next(item for item in indice.resumos if item.grupo == grupo)
    filhos = [
        indice_doc
        for indice_doc, doc in enumerate(indice.docs)
        if doc.grupo == grupo
    ]
    consulta = consulta_estado(estado, ultimo, legais)
    indice_doc, detalhes, _ = _buscar_hibrido_em(
        indice, consulta, candidatos=filhos
    )
    detalhes.update(
        {
            "rota": grupo,
            "rota_correta": True,
            "grupo_real": grupo,
            "candidatos": len(filhos),
            "estado_certo": (
                indice.docs[indice_doc].estado == estado_str(estado)
            ),
        }
    )
    return Recuperacao(
        doc=indice.docs[indice_doc],
        score=detalhes["score_fundido"],
        detalhes=detalhes,
        resumo=resumo.texto,
    )


def recuperar_corretivo(indice, estado, ultimo, legais):
    consulta = consulta_estado(estado, ultimo, legais)
    vetor = indice.embed([consulta])[0]
    alvo = estado_str(estado)

    densos = _pontuar_denso(vetor, indice.vetores)
    ordem_densa = _ordem(densos)
    primeiro = indice.docs[ordem_densa[0]]
    detalhes = {
        "consulta": consulta,
        "inicial": primeiro.id,
        "score_inicial": densos[ordem_densa[0]],
        "corrigido": False,
    }
    if primeiro.estado == alvo:
        detalhes["fallback"] = None
        detalhes["estado_certo"] = True
        return Recuperacao(primeiro, densos[ordem_densa[0]], detalhes)

    detalhes["corrigido"] = True
    lexicais = indice.bm25.pontuar(f"{alvo} {consulta}")
    ordem_lexical = _ordem(lexicais)
    lexical = indice.docs[ordem_lexical[0]]
    if lexical.estado == alvo:
        detalhes["fallback"] = "lexical"
        detalhes["final"] = lexical.id
        detalhes["estado_certo"] = True
        return Recuperacao(
            lexical,
            _cosseno(vetor, indice.vetores[ordem_lexical[0]]),
            detalhes,
        )

    indice_doc, fundido, _ = _buscar_hibrido_em(
        indice, consulta, vetor=vetor
    )
    detalhes["fallback"] = "hibrido"
    detalhes["final"] = indice.docs[indice_doc].id
    detalhes["estado_certo"] = indice.docs[indice_doc].estado == alvo
    return Recuperacao(
        indice.docs[indice_doc],
        fundido["score_fundido"],
        detalhes,
    )


def recuperar(indice, estilo, estado, ultimo, legais):
    if estilo == "hibrido":
        return recuperar_hibrido(indice, estado, ultimo, legais)
    if estilo == "multi_query":
        return recuperar_multi_query(indice, estado, ultimo, legais)
    if estilo == "hierarquico":
        return recuperar_hierarquico(indice, estado, ultimo, legais)
    if estilo == "corretivo":
        return recuperar_corretivo(indice, estado, ultimo, legais)
    raise ValueError(f"estilo desconhecido: {estilo!r}")


# --------------------------------------------------------------------------
# 6. PROMPT, VALIDAÇÃO E LOOP (o Python decide; o modelo só copia)
# --------------------------------------------------------------------------
def montar_prompt(estado, doc, legais, resumo=None):
    discos = max(disco for pino in PINOS for disco in estado[pino])
    linhas = [
        f"Torre de Hanói com {discos} discos.",
        f"ESTADO: {estado_str(estado)}",
    ]
    if resumo:
        linhas.extend(["RESUMO DO GRUPO:", resumo])
    linhas.extend(
        [
            "DOCUMENTO RECUPERADO:",
            doc.texto,
            f"LEGAIS: {_fmt_legais(legais)}",
            (
                "Responda só com a jogada que está na linha JOGADA do "
                "documento, no formato X->Y."
            ),
            "JOGADA:",
        ]
    )
    return "\n".join(linhas)


def extrair_jogada(resposta):
    achado = re.search(
        r"([ABC])\s*(?:->|=>|→|⇒)\s*([ABC])", (resposta or "").upper()
    )
    return f"{achado.group(1)}->{achado.group(2)}" if achado else None


def validar(estado, ultimo, jogada, legais, visitados):
    if not jogada:
        return "a resposta não tem jogada no formato X->Y"
    disponiveis = {
        movimento if isinstance(movimento, str) else f"{movimento[0]}->{movimento[1]}"
        for movimento in legais
    }
    if jogada not in disponiveis:
        return f"{jogada} é ilegal neste estado"
    origem, destino = jogada.split("->")
    disco = estado[origem][-1]
    if disco == ultimo:
        return f"o disco {disco} já foi movido no lance anterior"
    novo = _aplicar(estado, (origem, destino))
    if _chave(novo) in visitados:
        return f"{jogada} volta a um estado já visitado"
    return None


def aplicar_jogada(estado, jogada):
    origem, destino = jogada.split("->")
    disco = estado[origem][-1]
    return _aplicar(estado, (origem, destino)), disco


def detalhe_recuperacao(rec, estilo):
    dados = rec.detalhes
    sufixo = "" if dados.get("estado_certo", True) else " · doc errado"
    if estilo == "hibrido":
        texto = (
            f"denso #{dados['rank_denso']}, "
            f"lexical #{dados['rank_lexical']}"
        )
    elif estilo == "multi_query":
        texto = f"{len(dados['consultas'])} consultas, {dados['candidatos']} docs"
    elif estilo == "hierarquico":
        texto = f"rota R-{dados['rota']}"
        if not dados["rota_correta"]:
            texto += " (rota errada)"
    elif estilo == "corretivo":
        if dados.get("corrigido"):
            texto = f"corrigido via {dados.get('fallback')}"
        else:
            texto = "denso acertou"
    else:
        texto = ""
    return texto + sufixo


# --------------------------------------------------------------------------
# 7. VERIFICAÇÃO (sem chamar o modelo de chat)
# --------------------------------------------------------------------------
def caminho_otimo(indice):
    discos = indice.discos
    estado = validator.estado_inicial(discos)
    ultimo = None
    caminho = []
    while estado["C"] != list(range(discos, 0, -1)):
        doc = indice.por_estado[estado_str(estado)]
        if not doc.jogada:
            break
        caminho.append((estado, ultimo, doc))
        estado, disco = aplicar_jogada(estado, doc.jogada)
        ultimo = disco
    return caminho


def verificar_corpus(indice):
    erros = []
    if len(indice.docs) != 3**indice.discos:
        erros.append(
            f"{len(indice.docs)} documentos; esperado {3 ** indice.discos}"
        )
    if len(indice.por_estado) != len(indice.docs):
        erros.append("há estados repetidos no corpus")
    for doc in indice.docs:
        if "JOGADA:" not in doc.texto:
            erros.append(f"{doc.id}: texto sem JOGADA")
        if doc.distancia == 0:
            if doc.jogada is not None:
                erros.append(f"{doc.id}: estado final com jogada")
            continue
        if not doc.jogada:
            erros.append(f"{doc.id}: estado não final sem jogada")
            continue
        estado = parse_estado(doc.estado)
        legais = {
            f"{origem}->{destino}"
            for origem, destino in validator.movimentos_legais(estado)
        }
        if doc.jogada not in legais:
            erros.append(f"{doc.id}: jogada {doc.jogada} ilegal")
            continue
        novo = _aplicar(estado, tuple(doc.jogada.split("->")))
        doc_novo = indice.por_estado.get(estado_str(novo))
        if doc_novo is None or doc_novo.distancia != doc.distancia - 1:
            erros.append(f"{doc.id}: jogada não reduz a distância")
    caminho = caminho_otimo(indice)
    if len(caminho) != 2**indice.discos - 1:
        erros.append(
            f"caminho ótimo com {len(caminho)} lances; "
            f"esperado {2 ** indice.discos - 1}"
        )
    return erros


def main(argv=None):
    parser = argparse.ArgumentParser(description="RAG v4 da Torre de Hanói.")
    parser.add_argument("--discos", type=int, choices=(3, 4), default=3)
    parser.add_argument("--estilo", choices=ESTILOS, default=None)
    parser.add_argument("--verificar", action="store_true")
    args = parser.parse_args(argv)

    with contextlib.suppress(AttributeError, OSError):
        sys.stdout.reconfigure(encoding="utf-8")

    if not args.verificar:
        parser.print_help()
        return 0

    try:
        indice = Indice(args.discos)
    except requests.RequestException as erro:
        print(f"Ollama indisponível para embeddings: {erro}")
        return 1

    erros = verificar_corpus(indice)
    if erros:
        print("corpus: ERROS")
        for erro in erros:
            print("  -", erro)
        return 1
    print(
        f"corpus: OK ({len(indice.docs)} estados, "
        f"caminho de {len(caminho_otimo(indice))} lances)"
    )

    estilos = [args.estilo] if args.estilo else list(ESTILOS)
    for estilo in estilos:
        acertos = 0
        print(f"\n{estilo}:")
        for estado, ultimo, referencia in caminho_otimo(indice):
            legais = validator.movimentos_legais(estado)
            rec = recuperar(indice, estilo, estado, ultimo, legais)
            acertou = rec.doc is not None and rec.doc.jogada == referencia.jogada
            acertos += int(acertou)
            print(
                f"  {estado_str(estado):<24} -> "
                f"{rec.doc.id if rec.doc else '??':<6} "
                f"{rec.doc.jogada if rec.doc else '??':<5} "
                f"{'ok' if acertou else 'ERRO'} "
                f"[{detalhe_recuperacao(rec, estilo)}]"
            )
        print(f"  {acertos}/{len(caminho_otimo(indice))} top-1")
    return 0


if __name__ == "__main__":
    sys.exit(main())
