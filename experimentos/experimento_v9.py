"""Experimento v9: um fator por braco (3 discos, T=0,5, seeds 1..10).

Pre-registro em docs/PREREGISTRO_v9.md. Nao altera knowledge/ nem o loop do jogo.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

import requests

import validator

OUT = BASE / "experimento_v9"
CORPUS_NOVO = OUT / "corpus"
CORPUS_ANTIGO = BASE / "knowledge"
RESULTADOS = OUT / "resultados.json"

MODELO = "qwen2.5:3b"
TEMPERATURA = 0.5
SEEDS = tuple(range(1, 11))
FINAL = [3, 2, 1]
CAMINHO = (
    ("A", "C"),
    ("A", "B"),
    ("C", "B"),
    ("A", "C"),
    ("B", "A"),
    ("B", "C"),
    ("A", "C"),
)
PINOS = validator.PINOS

CABECALHO = (
    "Você está resolvendo a Torre de Hanói com 3 discos. "
    "Os pinos são A, B e C. O objetivo é levar todos os discos para C. "
    "O estado atual é o abaixo."
)

_CAFE = (
    "O café coado fica melhor quando a água está um pouco abaixo da fervura. "
    "Use moagem média, umedeça o filtro antes de despejar e espere o pó inchar "
    "por alguns segundos. Despeje a água em círculos, devagar, sem encostar nas "
    "bordas do filtro. Sirva logo depois de coar. "
)


def texto_irrelevante(n_chars: int) -> str:
    base = (_CAFE * (n_chars // len(_CAFE) + 1))[:n_chars]
    if len(base) == n_chars and not base.endswith(" "):
        base = base[: base.rfind(" ")]
    return base.rstrip()


def estados_caminho():
    estado = {"A": [3, 2, 1], "B": [], "C": []}
    ultimo = None
    saida = []
    for origem, destino in CAMINHO:
        copia = {p: list(estado[p]) for p in PINOS}
        disco = estado[origem][-1]
        saida.append((copia, ultimo, (origem, destino)))
        aplicacao = validator.aplicar_movimento(estado, origem, destino)
        if aplicacao.status != "ok":
            raise RuntimeError(aplicacao.erro)
        estado = aplicacao.estado
        ultimo = disco
    return saida


def situacao(estado, ultimo):
    if ultimo is None:
        return "inicio"
    if ultimo == 1:
        return "disco_1"
    return "outro_disco"


def ler_trecho(pasta: Path, chave: str) -> str:
    caminho = pasta / f"situacao_{chave}.md"
    return caminho.read_text(encoding="utf-8").strip()


def fmt_estado(estado, topo: bool) -> str:
    linhas = []
    for pino in PINOS:
        discos = estado[pino]
        if topo:
            if not discos:
                linhas.append(f"{pino} (vazio)")
            else:
                ordem = ", ".join(str(d) for d in reversed(discos))
                linhas.append(f"{pino} (do topo para a base): {ordem}")
        else:
            linhas.append(f"{pino}=[{', '.join(str(d) for d in discos)}]")
    return "\n".join(linhas)


def fmt_legais(estado, legais, anotar: bool) -> str:
    itens = []
    for origem, destino in legais:
        texto = f"{origem}->{destino}"
        if anotar:
            texto += f" (disco {estado[origem][-1]})"
        itens.append(texto)
    return ", ".join(itens)


def fmt_ultimo(ultimo) -> str:
    return "nenhum" if ultimo is None else f"disco {ultimo}"


# Exemplos de 2 discos: decisoes isoladas, nunca a solucao de 3.
EXEMPLOS = (
    ({"A": [2, 1], "B": [], "C": []}, None, ("A", "B")),
    ({"A": [2], "B": [1], "C": []}, 1, ("A", "C")),
    ({"A": [], "B": [1], "C": [2]}, 2, ("B", "C")),
)


def bloco_exemplos(seed: int) -> str:
    exemplos = list(EXEMPLOS)
    random.Random(seed).shuffle(exemplos)
    linhas = []
    for indice, (estado, ultimo, jogada) in enumerate(exemplos, start=1):
        legais = validator.movimentos_legais(estado)
        linhas.append(f"Exemplo {indice} (2 discos):")
        linhas.append("Estado atual:")
        linhas.append(fmt_estado(estado, False))
        linhas.append(
            "Movimentos legais neste estado: "
            + fmt_legais(estado, legais, False)
            + "."
        )
        linhas.append(f"Último disco movido: {fmt_ultimo(ultimo)}.")
        linhas.append(f"JOGADA: {jogada[0]}->{jogada[1]}")
        linhas.append("")
    return "\n".join(linhas)


def montar_prompt(braco: dict, estado, ultimo, seed: int) -> str:
    legais = validator.movimentos_legais(estado)
    chave = situacao(estado, ultimo)
    trecho = None
    if braco["trecho"] == "antigo":
        trecho = ler_trecho(CORPUS_ANTIGO, chave)
    elif braco["trecho"] == "novo":
        trecho = ler_trecho(CORPUS_NOVO, chave)
    elif braco["trecho"] == "irrelevante":
        trecho = texto_irrelevante(len(ler_trecho(CORPUS_NOVO, chave)))

    partes = [CABECALHO]
    if braco["fewshot"]:
        partes.append(bloco_exemplos(seed))
    partes.append("Estado atual:")
    partes.append(fmt_estado(estado, braco["topo"]))
    partes.append(
        "Movimentos legais neste estado: "
        + fmt_legais(estado, legais, braco["anotar"])
        + "."
    )
    partes.append(f"Último disco movido: {fmt_ultimo(ultimo)}.")
    if trecho:
        if braco["moldura"] == "imperativa":
            partes.append("Regra desta situação (aplique-a):")
        else:
            partes.append("Conhecimento disponível:")
        partes.append(trecho)
    if braco["saida"] == "rotulado":
        partes.append(
            "Responda em cinco linhas, nesta ordem: ULTIMO_DISCO, "
            "DISCO_1_FOI_O_ULTIMO, REGRA, DISCO_MOVIDO, JOGADA: ORIGEM->DESTINO."
        )
    else:
        partes.append("Responda apenas com JOGADA: ORIGEM->DESTINO.")
    return "\n".join(partes)


def chamar(prompt: str, seed: int) -> str:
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
    return resposta.json().get("response", "")


_RE_JOGADA = re.compile(r"JOGADA:\s*([ABC])\s*->\s*([ABC])", re.IGNORECASE)


def interpretar(texto: str):
    achado = _RE_JOGADA.search(texto)
    if achado:
        return (achado.group(1).upper(), achado.group(2).upper())
    movimentos = validator.extrair_movimentos(texto)
    return movimentos[0] if movimentos else None


BASE_BRACO = {
    "topo": False,
    "anotar": False,
    "trecho": None,
    "moldura": "disponivel",
    "saida": "jogada",
    "fewshot": False,
}


def braco(**mudancas):
    novo = dict(BASE_BRACO)
    novo.update(mudancas)
    return novo


BRACOS = {
    "P": braco(),
    "A": braco(topo=True),
    "B": braco(anotar=True),
    "C": braco(trecho="antigo"),
    "D": braco(trecho="novo"),
    "G": braco(trecho="novo", moldura="imperativa"),
    "E": braco(saida="rotulado"),
    "F": braco(fewshot=True),
    "BC": braco(anotar=True, trecho="antigo"),
    "BD": braco(anotar=True, trecho="novo"),
    "D_irr": braco(trecho="irrelevante"),
}


def salvar(resultados: dict) -> None:
    OUT.mkdir(exist_ok=True)
    RESULTADOS.write_text(
        json.dumps(resultados, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def rodar_por_estado(seeds=SEEDS) -> dict:
    estados = estados_caminho()
    resultados = {
        "meta": {
            "modelo": MODELO,
            "temperatura": TEMPERATURA,
            "seeds": list(seeds),
            "inicio": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
        "bracos": {},
    }
    for nome, braco_atual in BRACOS.items():
        linhas = []
        for indice, (estado, ultimo, referencia) in enumerate(estados):
            prompt = montar_prompt(braco_atual, estado, ultimo, seeds[0])
            for seed in seeds:
                prompt = montar_prompt(braco_atual, estado, ultimo, seed)
                resposta = chamar(prompt, seed)
                jogada = interpretar(resposta)
                acertou = jogada == referencia
                linhas.append(
                    {
                        "estado": indice,
                        "seed": seed,
                        "referencia": f"{referencia[0]}->{referencia[1]}",
                        "resposta": resposta,
                        "jogada": f"{jogada[0]}->{jogada[1]}" if jogada else None,
                        "acertou": acertou,
                    }
                )
        acertos = sum(1 for item in linhas if item["acertou"])
        por_estado = [
            sum(1 for item in linhas if item["estado"] == i and item["acertou"])
            for i in range(len(estados))
        ]
        resultados["bracos"][nome] = {
            "acertos": acertos,
            "total": len(linhas),
            "por_estado": por_estado,
            "respostas": linhas,
        }
        salvar(resultados)
        print(
            f"{nome:6s} {acertos:2d}/{len(linhas)}  por estado {por_estado}",
            flush=True,
        )
    return resultados


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--etapa", choices=("autoteste", "por-estado"), default="por-estado")
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args(argv)

    if args.etapa == "autoteste":
        estados = estados_caminho()
        print(f"estados: {len(estados)}")
        for indice, (estado, ultimo, referencia) in enumerate(estados):
            legais = validator.movimentos_legais(estado)
            assert referencia in legais, (indice, referencia, legais)
            print(
                indice,
                fmt_ultimo(ultimo),
                f"{referencia[0]}->{referencia[1]}",
                fmt_legais(estado, legais, False),
            )
        for nome, braco_atual in BRACOS.items():
            prompt = montar_prompt(braco_atual, estados[1][0], estados[1][1], 1)
            assert "JOGADA" in prompt, nome
        print("autoteste ok")
        return 0

    seed_lista = tuple(range(1, args.seeds + 1))
    resultados = rodar_por_estado(seed_lista)
    print(json.dumps(
        {nome: dados["acertos"] for nome, dados in resultados["bracos"].items()},
        ensure_ascii=False,
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
