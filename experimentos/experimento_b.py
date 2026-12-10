"""Experimento B: RAG com exemplos de situações (sem soluções completas).

Braços:
  A: corpus rag_v2 (regras afirmativas)
  B: experimento_b sem o contraste
  C: experimento_b com o contraste

7 estados do caminho ótimo de 3 discos x 3 seeds. Mede recuperação e a
primeira jogada; não altera o jogo, o validador nem a decisão do Python.
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

import requests

import config
import hanoiplay
import rag_v2
import validator

CORPUS_A = BASE / "rag_v2" / "corpus"
CORPUS_B = BASE / "experimento_b" / "corpus"
SAIDA = BASE / "experimento_b" / "resultados.json"

MODELO = "qwen2.5:3b"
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
ESPERADO = {
    "A": {"S0": "R-S0-S2", "S1": "R-S1", "S2": "R-S0-S2"},
    "B": {"S0": "E02", "S1": "E03", "S2": "E04"},
    "C": {"S0": "E02", "S1": "E03", "S2": "E04"},
}
INSTRUCAO = (
    "Use o exemplo recuperado como referência para interpretar a regra "
    "aplicável à situação atual. Não copie movimentos do exemplo. Analise o "
    "estado atual e selecione um movimento legal que corresponda à regra."
)

FRONTMATTER = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|\Z)", re.DOTALL)


def carregar(pasta):
    documentos = []
    for caminho in sorted(Path(pasta).glob("*.md")):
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
        documentos.append(
            {
                "documento": caminho.name,
                "id": meta.get("id", caminho.stem),
                "situacao": meta.get("situacao", "geral"),
                "tipo": meta.get("tipo", "contexto"),
                "texto": corpo,
                "embedding": None,
            }
        )
    return documentos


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


def buscar(documentos, consulta, situacao):
    vetor = embedding(consulta)
    exatos = [
        d for d in documentos
        if situacao in [s.strip() for s in d["situacao"].split(",")]
    ]
    gerais = [d for d in documentos if "geral" in d["situacao"]]
    candidatos = exatos or gerais
    if not candidatos:
        return None, 0.0
    melhor = max(candidatos, key=lambda d: cosseno(vetor, d["embedding"]))
    return melhor, cosseno(vetor, melhor["embedding"])


def chamar(prompt, seed):
    inicio = time.time()
    resposta = requests.post(
        "http://127.0.0.1:11434/api/generate",
        json={
            "model": MODELO,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": TEMPERATURA, "seed": seed},
        },
        timeout=180,
    )
    resposta.raise_for_status()
    return resposta.json().get("response", ""), time.time() - inicio


def montar_prompt(estado, ultimo, legais, texto):
    prompt = hanoiplay._prompt_v2(estado, ultimo, legais, texto, "")
    return prompt.replace(
        "Escolha exatamente", INSTRUCAO + "\n\nEscolha exatamente", 1
    )


_RE_MOV = re.compile(r"([ABC])\s*->\s*([ABC])", re.IGNORECASE)


def interpretar(texto):
    achado = _RE_MOV.search(texto or "")
    return (achado.group(1).upper(), achado.group(2).upper()) if achado else None


def estados_caminho():
    estado = {"A": [3, 2, 1], "B": [], "C": []}
    ultimo = None
    saida = []
    for origem, destino in CAMINHO:
        copia = {p: list(estado[p]) for p in validator.PINOS}
        disco = estado[origem][-1]
        saida.append((copia, ultimo, (origem, destino)))
        aplicacao = validator.aplicar_movimento(estado, origem, destino)
        if aplicacao.status != "ok":
            raise RuntimeError(aplicacao.erro)
        estado = aplicacao.estado
        ultimo = disco
    return saida


def main() -> int:
    corpus = {
        "A": carregar(CORPUS_A),
        "B": [d for d in carregar(CORPUS_B) if d["id"] != "B07"],
        "C": carregar(CORPUS_B),
    }
    for nome, docs in corpus.items():
        for doc in docs:
            doc["embedding"] = embedding(doc["texto"])

    resultados = {"meta": {"modelo": MODELO, "temperatura": TEMPERATURA, "seeds": list(SEEDS)}, "bracos": {}}
    for braco, docs in corpus.items():
        registros = []
        for indice, (estado, ultimo, referencia) in enumerate(estados_caminho()):
            situacao = rag_v2.situacao_de(ultimo)
            legais = validator.movimentos_legais(estado)
            consulta = rag_v2.montar_consulta(DISCOS, estado, ultimo, legais)
            doc, score = buscar(docs, consulta, situacao)
            prompt = montar_prompt(estado, ultimo, legais, doc["texto"])
            for seed in SEEDS:
                resposta, latencia = chamar(prompt, seed)
                jogada = interpretar(resposta)
                registros.append(
                    {
                        "estado": indice,
                        "situacao": situacao,
                        "seed": seed,
                        "referencia": f"{referencia[0]}->{referencia[1]}",
                        "jogada": f"{jogada[0]}->{jogada[1]}" if jogada else None,
                        "acertou": jogada == referencia,
                        "legal": jogada in legais,
                        "latencia": round(latencia, 2),
                        "doc": doc["id"],
                        "doc_esperado": ESPERADO[braco][situacao],
                        "doc_ok": doc["id"] == ESPERADO[braco][situacao],
                        "score": round(score, 4),
                        "resposta": resposta,
                    }
                )
        por_estado = [
            sum(1 for r in registros if r["estado"] == i and r["acertou"])
            for i in range(7)
        ]
        doc_ok = sum(1 for r in registros if r["doc_ok"])
        resultados["bracos"][braco] = {
            "acertos": sum(1 for r in registros if r["acertou"]),
            "total": len(registros),
            "legais": sum(1 for r in registros if r["legal"]),
            "doc_ok": doc_ok,
            "por_estado": por_estado,
            "latencia_media": round(
                sum(r["latencia"] for r in registros) / len(registros), 2
            ),
            "registros": registros,
        }
        SAIDA.parent.mkdir(exist_ok=True)
        SAIDA.write_text(
            json.dumps(resultados, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        info = resultados["bracos"][braco]
        print(
            f"{braco}: {info['acertos']}/{info['total']} jogadas | "
            f"{info['legais']}/{info['total']} legais | "
            f"{info['doc_ok']}/{info['total']} doc certo | "
            f"por estado {info['por_estado']} | {info['latencia_media']}s",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
