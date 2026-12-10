"""Teste do RAG v3: documento por fato (disco 1 em A/C/B ou S1).

7 estados x 3 seeds. Mede a primeira jogada; não altera o jogo.
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

import requests

import config
import hanoi_eval
import rag_v2
import validator

CORPUS = BASE / "rag_v3" / "corpus"
MODELO = config.MODELO
TEMPERATURA = 0.5
SEEDS = (1, 2, 3)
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

FRONTMATTER = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|\Z)", re.DOTALL)
RE_MOV = re.compile(r"([ABC])\s*->\s*([ABC])", re.IGNORECASE)


def carregar():
    docs = []
    for caminho in sorted(CORPUS.glob("*.md")):
        bruto = caminho.read_text(encoding="utf-8")
        achado = FRONTMATTER.match(bruto)
        meta = {}
        corpo = bruto
        if achado:
            for linha in achado.group(1).splitlines():
                if ":" in linha:
                    chave, valor = linha.split(":", 1)
                    meta[chave.strip().lower()] = valor.strip()
            corpo = bruto[achado.end():].strip()
        docs.append({"id": meta.get("id"), **meta, "texto": corpo})
    return docs


def embedding(texto):
    resposta = requests.post(
        config.OLLAMA_EMBED_URL,
        json={"model": config.MODELO_EMBEDDING, "input": texto},
        timeout=config.TIMEOUT_EMBEDDING,
    )
    resposta.raise_for_status()
    return resposta.json()["embeddings"][0]


def cosseno(a, b):
    produto = math.fsum(x * y for x, y in zip(a, b))
    na = math.sqrt(math.fsum(x * x for x in a))
    nb = math.sqrt(math.fsum(y * y for y in b))
    return produto / (na * nb) if na and nb else 0.0


def disco1_em(estado):
    for pino in validator.PINOS:
        if 1 in estado[pino]:
            return pino
    return None


def estados_caminho():
    estado = {"A": [3, 2, 1], "B": [], "C": []}
    ultimo = None
    saida = []
    for origem, destino in CAMINHO:
        copia = {p: list(estado[p]) for p in validator.PINOS}
        saida.append((copia, ultimo, (origem, destino)))
        disco = estado[origem][-1]
        aplicacao = validator.aplicar_movimento(estado, origem, destino)
        if aplicacao.status != "ok":
            raise RuntimeError(aplicacao.erro)
        estado = aplicacao.estado
        ultimo = disco
    return saida


def estado_texto(estado):
    linhas = []
    for pino in validator.PINOS:
        discos = estado[pino]
        if discos:
            linhas.append(f"{pino}: " + ", ".join(str(d) for d in reversed(discos)))
        else:
            linhas.append(f"{pino}: vazio")
    return "\n".join(linhas)


def montar_prompt(estado, ultimo, legais, doc):
    linhas = [
        "Você está resolvendo a Torre de Hanói com 3 discos.",
        "Estado atual (do topo para a base):",
        estado_texto(estado),
        "Movimentos legais neste estado: "
        + ", ".join(f"{o}->{d}" for o, d in legais)
        + ".",
        "Último disco movido: "
        + ("nenhum" if ultimo is None else f"disco {ultimo}")
        + ".",
        "Regra recuperada:",
        doc["texto"],
        "Pela regra recuperada, a jogada é:",
    ]
    return "\n".join(linhas)


def main():
    docs = carregar()
    for doc in docs:
        doc["embedding"] = embedding(doc["texto"])

    acertos = 0
    total = 0
    for indice, (estado, ultimo, referencia) in enumerate(estados_caminho()):
        situacao = rag_v2.situacao_de(ultimo)
        posicao = disco1_em(estado)
        if situacao == "S1":
            candidatos = [d for d in docs if d["id"] == "F-S1"]
        else:
            candidatos = [d for d in docs if d.get("disco1") == posicao]
        consulta = rag_v2.montar_consulta(
            DISCOS, estado, ultimo, validator.movimentos_legais(estado)
        )
        vetor = embedding(consulta)
        doc = max(candidatos, key=lambda d: cosseno(vetor, d["embedding"]))
        legais = validator.movimentos_legais(estado)
        prompt = montar_prompt(estado, ultimo, legais, doc)
        linha = [f"S{indice} {situacao} disco1={posicao} doc={doc['id']}"]
        for seed in SEEDS:
            resposta = hanoi_eval.chamar_ollama(
                prompt, temperatura=TEMPERATURA, seed=seed
            )
            achado = RE_MOV.search(resposta or "")
            jogada = (
                (achado.group(1).upper(), achado.group(2).upper())
                if achado
                else None
            )
            ok = jogada == referencia
            acertos += int(ok)
            total += 1
            linha.append(
                f"seed {seed}: {jogada} {'ok' if ok else 'ERRO'} ({resposta!r})"
            )
        print(" | ".join(linha), flush=True)
    print(f"\n{acertos}/{total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
