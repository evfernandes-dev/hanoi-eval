"""Jogo de terminal: o qwen2.5:3b joga a Torre de Hanói com 3 discos.

Você escolhe RAG (com/sem), temperatura e número de tentativas, e vê o
tabuleiro mudando a cada jogada.

Uso: hanoiplay  (ou python hanoiplay.py)
"""

import io
import re
import sys
import time
from contextlib import redirect_stdout

import config
import database
import hanoi_eval
import rag
import validator

DISCOS = 3
PASTA_DEMO = config.BASE_DIR / "demo"
LARGURA_COLUNA = 13
CORES = {1: "\033[33m", 2: "\033[34m", 3: "\033[35m"}
RESET = "\033[0m"
CINZA = "\033[90m"


def limpar():
    print("\033[2J\033[H", end="")


def centralizar(texto, largura):
    sobra = max(0, largura - len(texto))
    esquerda = sobra // 2
    return " " * esquerda + texto + " " * (sobra - esquerda)


def linha_tabuleiro(estado):
    linhas = []
    for altura in range(DISCOS, 0, -1):
        partes = []
        for pino in ("A", "B", "C"):
            if len(estado[pino]) >= altura:
                disco = estado[pino][altura - 1]
                bloco = "█" * (3 + disco * 2)
                sobra = LARGURA_COLUNA - len(bloco)
                esquerda = sobra // 2
                partes.append(
                    " " * esquerda
                    + CORES[disco]
                    + bloco
                    + RESET
                    + " " * (sobra - esquerda)
                )
            else:
                partes.append(" " * LARGURA_COLUNA)
        linhas.append("".join(partes).rstrip())
    linhas.append("".join("─" * LARGURA_COLUNA for _ in range(3)))
    linhas.append(
        "".join(centralizar(letra, LARGURA_COLUNA) for letra in ("A", "B", "C"))
    )
    return linhas


def desenhar(cabecalho, contexto, estado, status, historico):
    limpar()
    print()
    print(f"  {CINZA}HANÓI · qwen2.5:3b · 3 discos{RESET}")
    print(f"  {CINZA}{'─' * 40}{RESET}")
    print(f"  {cabecalho}")
    print(f"  {CINZA}contexto: {contexto}{RESET}")
    print()
    for linha in linha_tabuleiro(estado):
        print("  " + linha)
    print()
    if status:
        print(f"  {status}")
    if historico:
        print()
        for item in historico[-3:]:
            print(f"  {CINZA}{item}{RESET}")
    print()


def preparar_contexto(discos, pasta):
    conn = database.conectar()
    try:
        with redirect_stdout(io.StringIO()):
            digest = rag.obter_digest_modelo(config.MODELO_EMBEDDING)
            rag.indexar(
                conn,
                pasta,
                config.MODELO_EMBEDDING,
                digest or "",
            )
            trechos = rag.buscar(
                conn,
                rag.pergunta_para_discos(discos),
                config.MODELO_EMBEDDING,
                pasta,
                config.TOP_K,
                discos=discos,
                max_por_documento=config.MAX_TRECHOS_POR_DOCUMENTO,
                modelo_digest=digest,
            )
    finally:
        conn.close()
    return rag.montar_contexto(trechos), len(trechos)


def jogar_uma(texto, temperatura, rotulo, contexto, numero):
    estado = validator.estado_inicial(DISCOS)
    cabecalho = f"{rotulo} · T={temperatura:g} · tentativa {numero}"
    desenhar(cabecalho, contexto, estado, "consultando o modelo...", [])

    movimentos = [
        (origem, destino)
        for origem, destino in validator.extrair_movimentos(texto)
        if origem != destino
    ]
    if not movimentos:
        desenhar(cabecalho, contexto, estado, "o modelo não devolveu movimento", [])
        return False, 0, "sem movimento"

    historico = []
    for indice, (origem, destino) in enumerate(movimentos, start=1):
        aplicacao = validator.aplicar_movimento(estado, origem, destino)
        if aplicacao.status != "ok":
            motivo = re.sub(r"^\d+\s*\(", "(", aplicacao.erro or "").strip("() ")
            desenhar(
                cabecalho,
                contexto,
                estado,
                f"\033[31mfalhou no lance {indice}: {motivo}{RESET}",
                historico,
            )
            time.sleep(1.2)
            return False, len(aplicacao.movimentos), aplicacao.erro
        estado = aplicacao.estado
        historico.append(f"lance {indice}: {origem}->{destino}  ok")
        desenhar(
            cabecalho,
            contexto,
            estado,
            f"\033[32mlance {indice}: {origem}->{destino}{RESET}",
            historico,
        )
        time.sleep(0.45)

    resolved = estado["C"] == list(range(DISCOS, 0, -1))
    if resolved:
        status = f"\033[32mresolveu em {len(movimentos)} movimentos{RESET}"
        time.sleep(0.6)
        desenhar(cabecalho, contexto, estado, status, historico)
        return True, len(movimentos), "ok"
    status = f"\033[31mtorre incompleta após {len(movimentos)} movimentos{RESET}"
    desenhar(cabecalho, contexto, estado, status, historico)
    return False, len(movimentos), "torre_incompleta"


def perguntar(texto, padrao):
    try:
        resposta = input(f"  {texto} [{padrao}]: ").strip()
    except EOFError:
        return str(padrao)
    return resposta or str(padrao)


def escolher_rag():
    print()
    print("  RAG?")
    print("    1) RAG com solucao (demo, resolve 7 movimentos)")
    print("    2) RAG de regras (experimento)")
    print("    3) sem RAG")
    escolha = perguntar("escolha", "1")
    return {"2": "regras", "3": "sem"}.get(escolha, "demo")


def escolher_temperatura():
    while True:
        valor = perguntar("temperatura (0 a 1.5)", "0.5")
        try:
            temperatura = float(valor.replace(",", "."))
        except ValueError:
            print("  número inválido")
            continue
        if 0.0 <= temperatura <= 1.5:
            return temperatura
        print("  use um valor entre 0 e 1.5")


def escolher_tentativas():
    while True:
        valor = perguntar("tentativas (1 a 5)", "1")
        if valor.isdigit() and 1 <= int(valor) <= 5:
            return int(valor)
        print("  use um número de 1 a 5")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    limpar()
    print()
    print("  \033[1mHANÓI\033[0m · você escolhe, o qwen joga")
    modo = escolher_rag()
    temperatura = escolher_temperatura()
    tentativas = escolher_tentativas()

    if modo != "sem":
        pasta = PASTA_DEMO if modo == "demo" else config.PASTA_CONHECIMENTO
        try:
            contexto, _ = preparar_contexto(DISCOS, pasta)
        except Exception as erro:  # noqa: BLE001 - aviso curto no jogo
            print(f"\n  não deu para preparar o RAG: {erro}")
            return 1
        prompt = hanoi_eval.montar_prompt_rag(DISCOS, contexto, "v5b")
        if modo == "demo":
            rotulo = "DEMO · solução no corpus"
            contexto_txt = "solução de referência"
        else:
            rotulo = "RAG de regras"
            contexto_txt = "3 trechos do corpus"
    else:
        prompt = hanoi_eval.montar_prompt_base(DISCOS, "v5b")
        rotulo = "SEM RAG"
        contexto_txt = "nenhum"

    acertos = 0
    for numero in range(1, tentativas + 1):
        try:
            texto = hanoi_eval.chamar_ollama(
                prompt, temperatura=temperatura, seed=8400 + numero
            )
        except hanoi_eval.OllamaErro as erro:
            print(f"\n  falha no Ollama: {erro}")
            return 1
        venceu, _, _ = jogar_uma(texto, temperatura, rotulo, contexto_txt, numero)
        acertos += int(venceu)
        time.sleep(0.8)

    if modo == "demo":
        print(
            "  \033[90mmodo demo: o corpus traz a solução pronta; isso mede cópia, "
            "não raciocínio.\033[0m"
        )
    try:
        input(f"\n  fim: {acertos}/{tentativas} · Enter para jogar de novo (ou Ctrl+C) ")
    except EOFError:
        return 0
    return main()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n  até a próxima")
        sys.exit(0)
