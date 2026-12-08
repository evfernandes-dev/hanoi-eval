"""Jogo de terminal: o qwen joga a Torre de Hanói.

Você escolhe o número de discos (3 ou 4), RAG, temperatura e tentativas, e vê
o tabuleiro mudando a cada jogada.

Uso: hanoiplay  (ou python hanoiplay.py)
"""

import argparse
import io
import re
import sys
import time
from contextlib import redirect_stdout

import config
import database
import hanoi_eval
import rag
import rag_v2
import rag_v3
import rag_v4
import validator

DISCOS = 3
PASTA_DEMO = config.BASE_DIR / "demo"
PASTA_V2 = config.BASE_DIR / "rag_v2" / "corpus"
LARGURA_COLUNA = 13
CORES = {1: "\033[33m", 2: "\033[34m", 3: "\033[35m", 4: "\033[36m"}
CICLO_IMPAR = {"A": "C", "C": "B", "B": "A"}
CICLO_PAR = {"A": "B", "B": "C", "C": "A"}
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
    print(f"  {CINZA}HANÓI · {config.MODELO} · {DISCOS} discos{RESET}")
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


PROMPT_PASSO = (
    "Você está resolvendo a Torre de Hanói com {discos} discos. "
    "Estado atual (listas da base para o topo): {estado}.\n"
    "Movimentos legais neste estado: {legais}.\n"
    "{rejeicao}"
    "Escolha exatamente um movimento da lista. "
    "Responda apenas com ORIGEM->DESTINO, sem explicações."
)


def _chave(estado):
    return tuple((pino, tuple(estado[pino])) for pino in validator.PINOS)


def jogar_python(temperatura, tentativas, seed_base=7000):
    """Loop com estado + movimentos legais: o modelo escolhe, o Python valida."""
    acertos = 0
    for numero in range(1, tentativas + 1):
        estado = validator.estado_inicial(DISCOS)
        visitados = {_chave(estado)}
        historico = []
        recusas = 0
        rejeicao = ""
        rotulo = f"LÓGICA PYTHON · T={temperatura:g} · tentativa {numero}"
        desenhar(
            rotulo,
            "estado + movimentos legais",
            estado,
            "consultando o modelo...",
            [],
        )
        venceu = False
        movimentos_feitos = 0
        ultimo = None
        for passo in range(1, 2 * (2**DISCOS - 1) + 1):
            legais = validator.movimentos_legais(estado)
            prompt = hanoi_eval._montar_prompt_bloco_v6(
                DISCOS,
                estado,
                1,
                1,
                DISCOS,
                "A",
                "C",
                "B",
                movimentos_feitos,
                legais,
                movimentos_feitos,
                rejeicao or None,
            )
            texto = hanoi_eval.chamar_ollama(
                prompt,
                temperatura=temperatura,
                seed=seed_base + (numero - 1) * 10 + recusas,
            )
            movimentos = [
                (origem, destino)
                for origem, destino in validator.extrair_movimentos(texto)
                if origem != destino
            ]
            escolha = movimentos[0] if len(movimentos) == 1 else None
            if escolha not in legais:
                recusas += 1
                rejeicao = "escolha um movimento da lista legal"
                if recusas >= 3:
                    desenhar(
                        rotulo,
                        "estado + movimentos legais",
                        estado,
                        "\033[31mtrês escolhas fora da lista; tentativa encerrada\033[0m",
                        historico,
                    )
                    time.sleep(1.0)
                    break
                continue
            disco = estado[escolha[0]][-1]
            if ultimo == 1 and disco == 1:
                recusas += 1
                rejeicao = (
                    "em S1 o disco 1 fica parado; "
                    "escolha um movimento que não use o disco 1"
                )
                if recusas >= 3:
                    desenhar(
                        rotulo,
                        "estado + movimentos legais",
                        estado,
                        "\033[31mtrês escolhas movendo o disco 1 em S1\033[0m",
                        historico,
                    )
                    time.sleep(1.0)
                    break
                continue
            if disco == 1:
                ciclo = CICLO_IMPAR if DISCOS % 2 else CICLO_PAR
                esperado = ciclo[escolha[0]]
                if escolha[1] != esperado:
                    recusas += 1
                    rejeicao = (
                        f"o próximo pino depois de {escolha[0]} é {esperado}; "
                        "não mova o disco 1 no sentido contrário"
                    )
                    if recusas >= 3:
                        desenhar(
                            rotulo,
                            "estado + movimentos legais",
                            estado,
                            "\033[31mtrês escolhas no sentido errado do ciclo\033[0m",
                            historico,
                        )
                        time.sleep(1.0)
                        break
                    continue
            aplicacao = validator.aplicar_movimento(estado, *escolha)
            nova = _chave(aplicacao.estado)
            if nova in visitados:
                recusas += 1
                rejeicao = (
                    f"o movimento {escolha[0]}->{escolha[1]} "
                    "retorna a um estado já visitado"
                )
                if recusas >= 3:
                    desenhar(
                        rotulo,
                        "estado + movimentos legais",
                        estado,
                        "\033[31mtrês escolhas em ciclo; tentativa encerrada\033[0m",
                        historico,
                    )
                    time.sleep(1.0)
                    break
                continue
            estado = aplicacao.estado
            visitados.add(nova)
            recusas = 0
            rejeicao = ""
            movimentos_feitos += 1
            ultimo = disco
            origem, destino = escolha
            historico.append(f"lance {passo}: {origem}->{destino}  ok")
            desenhar(
                rotulo,
                "estado + movimentos legais",
                estado,
                f"\033[32mlance {passo}: {origem}->{destino}\033[0m",
                historico,
            )
            time.sleep(0.45)
            if estado["C"] == list(range(DISCOS, 0, -1)):
                venceu = True
                break
        if venceu:
            desenhar(
                rotulo,
                "estado + movimentos legais",
                estado,
                f"\033[32mresolveu em {passo} movimentos\033[0m",
                historico,
            )
        acertos += int(venceu)
        time.sleep(0.8)
    return acertos


def _prompt_v2(estado, ultimo, legais, regra, rejeicao):
    linhas = [
        "Você está resolvendo a Torre de Hanói com 3 discos. "
        "Os pinos são A, B e C. O objetivo é levar todos os discos para C.",
        "Estado atual (do topo para a base):",
    ]
    for pino in validator.PINOS:
        discos = estado[pino]
        if discos:
            linhas.append(f"{pino}: " + ", ".join(str(d) for d in reversed(discos)))
        else:
            linhas.append(f"{pino}: vazio")
    linhas.append(
        "Último disco movido: "
        + ("nenhum" if ultimo is None else f"disco {ultimo}")
        + "."
    )
    if regra:
        linhas.append("Regra desta situação (aplique-a):")
        linhas.append(regra)
    if rejeicao:
        linhas.append(rejeicao)
    linhas.append(
        "Movimentos legais neste estado (use somente um destes): "
        + ", ".join(f"{origem}->{destino}" for origem, destino in legais)
        + "."
    )
    linhas.append(
        "Escolha exatamente um movimento da lista legal. "
        "Responda apenas com ORIGEM->DESTINO."
    )
    return "\n".join(linhas)


def jogar_rag_v2(temperatura, tentativas, seed_base=7000):
    conn = database.conectar()
    acertos = 0
    try:
        with redirect_stdout(io.StringIO()):
            digest = rag.obter_digest_modelo(config.MODELO_EMBEDDING) or ""
            rag_v2.indexar(conn, PASTA_V2, config.MODELO_EMBEDDING, digest)
        for numero in range(1, tentativas + 1):
            estado = validator.estado_inicial(DISCOS)
            visitados = {_chave(estado)}
            historico = []
            recusas = 0
            rejeicao = ""
            ultimo = None
            rotulo = f"RAG v2 · T={temperatura:g} · tentativa {numero}"
            desenhar(
                rotulo,
                "regra da situação",
                estado,
                "consultando o modelo...",
                [],
            )
            venceu = False
            for passo in range(1, 2 * (2**DISCOS - 1) + 1):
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
                regra = trechos[0]["texto"] if trechos else ""
                prompt = _prompt_v2(estado, ultimo, legais, regra, rejeicao)
                texto = hanoi_eval.chamar_ollama(
                    prompt,
                    temperatura=temperatura,
                    seed=seed_base + (numero - 1) * 10 + recusas,
                )
                movimentos = [
                    (origem, destino)
                    for origem, destino in validator.extrair_movimentos(texto)
                    if origem != destino
                ]
                escolha = movimentos[0] if len(movimentos) == 1 else None
                if escolha not in legais:
                    recusas += 1
                    rejeicao = (
                        "A escolha anterior foi rejeitada: "
                        "use um movimento da lista legal."
                    )
                    if recusas >= 3:
                        desenhar(
                            rotulo,
                            "regra da situação",
                            estado,
                            "\033[31mtrês escolhas fora da lista\033[0m",
                            historico,
                        )
                        time.sleep(1.0)
                        break
                    continue
                disco = estado[escolha[0]][-1]
                if ultimo == 1 and disco == 1:
                    recusas += 1
                    rejeicao = (
                        "A escolha anterior foi rejeitada: em S1 o disco 1 "
                        "fica parado. Escolha um movimento que não use o disco 1."
                    )
                    if recusas >= 3:
                        desenhar(
                            rotulo,
                            "regra da situação",
                            estado,
                            "\033[31mtrês escolhas movendo o disco 1 em S1\033[0m",
                            historico,
                        )
                        time.sleep(1.0)
                        break
                    continue
                if disco == 1:
                    ciclo = CICLO_IMPAR if DISCOS % 2 else CICLO_PAR
                    esperado = ciclo[escolha[0]]
                    if escolha[1] != esperado:
                        recusas += 1
                        rejeicao = (
                            "A escolha anterior foi rejeitada: o próximo pino "
                            f"depois de {escolha[0]} é {esperado}. "
                            "Não mova o disco 1 no sentido contrário."
                        )
                        if recusas >= 3:
                            desenhar(
                                rotulo,
                                "regra da situação",
                                estado,
                                "\033[31mtrês escolhas no sentido errado do ciclo\033[0m",
                                historico,
                            )
                            time.sleep(1.0)
                            break
                        continue
                aplicacao = validator.aplicar_movimento(estado, *escolha)
                nova = _chave(aplicacao.estado)
                if nova in visitados:
                    recusas += 1
                    rejeicao = (
                        "A escolha anterior foi rejeitada: "
                        "ela volta a um estado já visto."
                    )
                    if recusas >= 3:
                        desenhar(
                            rotulo,
                            "regra da situação",
                            estado,
                            "\033[31mtrês escolhas em ciclo\033[0m",
                            historico,
                        )
                        time.sleep(1.0)
                        break
                    continue
                estado = aplicacao.estado
                visitados.add(nova)
                ultimo = disco
                recusas = 0
                rejeicao = ""
                origem, destino = escolha
                historico.append(f"lance {passo}: {origem}->{destino}  ok")
                desenhar(
                    rotulo,
                    "regra da situação",
                    estado,
                    f"\033[32mlance {passo}: {origem}->{destino}\033[0m",
                    historico,
                )
                time.sleep(0.45)
                if estado["C"] == list(range(DISCOS, 0, -1)):
                    venceu = True
                    break
            if venceu:
                desenhar(
                    rotulo,
                    "regra da situação",
                    estado,
                    f"\033[32mresolveu em {passo} movimentos\033[0m",
                    historico,
                )
            acertos += int(venceu)
            time.sleep(0.8)
    finally:
        conn.close()
    return acertos


def jogar_solver(temperatura=None, tentativas=1, seed_base=0):
    """Solver determinístico: o Python escolhe a jogada; o modelo não participa."""
    acertos = 0
    for numero in range(1, tentativas + 1):
        estado = validator.estado_inicial(DISCOS)
        historico = []
        ultimo = None
        rotulo = f"LÓGICA PYTHON · solver · tentativa {numero}"
        desenhar(rotulo, "o Python decide", estado, "resolvendo...", [])
        venceu = False
        for passo in range(1, 2 * (2**DISCOS - 1) + 1):
            legais = validator.movimentos_legais(estado)
            escolha = None
            if ultimo == 1:
                for movimento in legais:
                    if estado[movimento[0]][-1] != 1:
                        escolha = movimento
                        break
            else:
                ciclo = CICLO_IMPAR if DISCOS % 2 else CICLO_PAR
                for movimento in legais:
                    if (
                        estado[movimento[0]][-1] == 1
                        and movimento[1] == ciclo[movimento[0]]
                    ):
                        escolha = movimento
                        break
            if escolha is None:
                desenhar(
                    rotulo,
                    "o Python decide",
                    estado,
                    "\033[31msem jogada determinística\033[0m",
                    historico,
                )
                break
            disco = estado[escolha[0]][-1]
            aplicacao = validator.aplicar_movimento(estado, *escolha)
            estado = aplicacao.estado
            ultimo = disco
            origem, destino = escolha
            historico.append(f"lance {passo}: {origem}->{destino}  ok")
            desenhar(
                rotulo,
                "o Python decide",
                estado,
                f"\033[32mlance {passo}: {origem}->{destino}\033[0m",
                historico,
            )
            time.sleep(0.45)
            if estado["C"] == list(range(DISCOS, 0, -1)):
                venceu = True
                break
        if venceu:
            desenhar(
                rotulo,
                "o Python decide",
                estado,
                f"\033[32mresolveu em {passo} movimentos\033[0m",
                historico,
            )
        acertos += int(venceu)
        time.sleep(0.8)
    return acertos


def jogar_rag_v3(temperatura, tentativas, seed_base=7000):
    """RAG v3: documento por estado exato; o modelo copia a linha JOGADA."""
    rag_v3.TEMPERATURA = temperatura
    rec = rag_v3.Recuperador()
    acertos = 0
    for numero in range(1, tentativas + 1):
        estado = validator.estado_inicial(DISCOS)
        ultimo = None
        historico = []
        rotulo = f"RAG v3 · T={temperatura:g} · tentativa {numero}"
        desenhar(
            rotulo,
            "documento por estado",
            estado,
            "consultando o modelo...",
            [],
        )
        venceu = False
        for passo in range(1, 2 * (2**DISCOS - 1) + 1):
            doc, score, posicao = rec.buscar(estado, ultimo)
            if doc is None:
                desenhar(
                    rotulo,
                    "documento por estado",
                    estado,
                    "\033[31mestado fora do corpus\033[0m",
                    historico,
                )
                break
            legais = rag_v3.legais(estado)
            mensagens = [
                {"role": "user", "content": rag_v3.montar_prompt(estado, doc, legais)}
            ]
            aceito = None
            for recusa in range(5):
                seed = seed_base + (numero - 1) * 100 + passo * 10 + recusa
                resposta = rag_v3.chat(mensagens, seed, config.MODELO)
                jogada = rag_v3.extrair_jogada(resposta)
                erro = rag_v3.validar(estado, ultimo, jogada, doc, legais)
                if erro is None:
                    aceito = jogada
                    break
                mensagens.append(
                    {"role": "assistant", "content": (resposta or "").strip()}
                )
                mensagens.append(
                    {
                        "role": "user",
                        "content": (
                            f"Rejeitada: {erro}. Releia a linha JOGADA do "
                            f"documento ({doc['jogada']}) e copie exatamente.\n"
                            "JOGADA:"
                        ),
                    }
                )
            if aceito is None:
                desenhar(
                    rotulo,
                    "documento por estado",
                    estado,
                    "\033[31m5 recusas no mesmo estado\033[0m",
                    historico,
                )
                time.sleep(1.0)
                break
            disco = rag_v3.aplicar(estado, aceito)
            ultimo = disco
            historico.append(f"lance {passo}: {aceito}  ok [{doc['id']}]")
            desenhar(
                rotulo,
                "documento por estado",
                estado,
                f"\033[32mlance {passo}: {aceito}\033[0m",
                historico,
            )
            time.sleep(0.45)
            if estado["C"] == list(range(DISCOS, 0, -1)):
                venceu = True
                break
        if venceu:
            desenhar(
                rotulo,
                "documento por estado",
                estado,
                f"\033[32mresolveu em {passo} movimentos\033[0m",
                historico,
            )
        acertos += int(venceu)
        time.sleep(0.8)
    return acertos


def jogar_rag_v4(estilo, temperatura, tentativas, seed_base=7000):
    """RAG v4: quatro estilos de recuperação; o modelo copia a JOGADA."""
    print(f"  indexando {3 ** DISCOS} estados para o RAG v4 ({estilo})...")
    indice = rag_v4.Indice(DISCOS)
    acertos = 0
    nome = rag_v4.NOMES[estilo]
    contexto = rag_v4.DESCRICOES[estilo]
    for numero in range(1, tentativas + 1):
        estado = validator.estado_inicial(DISCOS)
        ultimo = None
        visitados = {_chave(estado)}
        historico = []
        rotulo = f"RAG v4 · {nome} · T={temperatura:g} · tentativa {numero}"
        desenhar(rotulo, contexto, estado, "consultando o modelo...", [])
        venceu = False
        for passo in range(1, 2 * (2**DISCOS - 1) + 1):
            legais = validator.movimentos_legais(estado)
            rec = rag_v4.recuperar(indice, estilo, estado, ultimo, legais)
            if rec.doc is None or not rec.doc.jogada:
                desenhar(
                    rotulo,
                    contexto,
                    estado,
                    "\033[31msem documento para este estado\033[0m",
                    historico,
                )
                break
            mensagens = [
                {"role": "system", "content": rag_v4.SISTEMA},
                {
                    "role": "user",
                    "content": rag_v4.montar_prompt(
                        estado, rec.doc, legais, rec.resumo
                    ),
                },
            ]
            aceito = None
            for recusa in range(rag_v4.MAX_RECUSAS):
                seed = seed_base + (numero - 1) * 100 + passo * 10 + recusa
                resposta = rag_v4.chat(
                    mensagens, seed, temperatura, config.MODELO
                )
                jogada = rag_v4.extrair_jogada(resposta)
                erro = rag_v4.validar(estado, ultimo, jogada, legais, visitados)
                if erro is None:
                    aceito = jogada
                    break
                desenhar(
                    rotulo,
                    contexto,
                    estado,
                    f"\033[33mrejeitada ({recusa + 1}/{rag_v4.MAX_RECUSAS}): "
                    f"{erro}\033[0m",
                    historico,
                )
                mensagens.append(
                    {"role": "assistant", "content": (resposta or "").strip()}
                )
                mensagens.append(
                    {
                        "role": "user",
                        "content": (
                            f"Rejeitada: {erro}. Releia a linha JOGADA do "
                            f"documento ({rec.doc.jogada}) e copie "
                            "exatamente.\nJOGADA:"
                        ),
                    }
                )
            if aceito is None:
                desenhar(
                    rotulo,
                    contexto,
                    estado,
                    f"\033[31m{rag_v4.MAX_RECUSAS} recusas no mesmo "
                    "estado\033[0m",
                    historico,
                )
                time.sleep(1.0)
                break
            estado, disco = rag_v4.aplicar_jogada(estado, aceito)
            ultimo = disco
            visitados.add(_chave(estado))
            detalhe = rag_v4.detalhe_recuperacao(rec, estilo)
            historico.append(
                f"lance {passo}: {aceito}  ok [{rec.doc.id} · {detalhe}]"
            )
            desenhar(
                rotulo,
                contexto,
                estado,
                f"\033[32mlance {passo}: {aceito}\033[0m",
                historico,
            )
            time.sleep(0.45)
            if estado["C"] == list(range(DISCOS, 0, -1)):
                venceu = True
                break
        if venceu:
            desenhar(
                rotulo,
                contexto,
                estado,
                f"\033[32mresolveu em {passo} movimentos\033[0m",
                historico,
            )
        acertos += int(venceu)
        time.sleep(0.8)
    return acertos


def perguntar(texto, padrao):
    try:
        resposta = input(f"  {texto} [{padrao}]: ").strip()
    except EOFError:
        return str(padrao)
    return resposta or str(padrao)


def escolher_discos():
    valor = perguntar("discos (3 ou 4)", "3")
    return 4 if valor.strip() == "4" else 3


def escolher_rag():
    print()
    print("  RAG?")
    print("    1) v4 híbrido        (embedding + palavra exata)")
    print("    2) v4 multi-query    (4 reescritas da pergunta)")
    print("    3) v4 hierárquico    (resumo do grupo -> estado)")
    print("    4) v4 corretivo      (avalia o documento e busca de novo)")
    print("    5) v3                (documento por estado)")
    print("    6) solução pronta    (demo)")
    print("    7) sem RAG")
    print("    8) lógica Python     (solver)")
    escolha = perguntar("escolha", "1")
    return {
        "1": ("v4", "hibrido"),
        "2": ("v4", "multi_query"),
        "3": ("v4", "hierarquico"),
        "4": ("v4", "corretivo"),
        "5": ("v2", "hibrido"),
        "6": ("demo", "hibrido"),
        "7": ("sem", "hibrido"),
        "8": ("solver", "hibrido"),
    }.get(escolha, ("v4", "hibrido"))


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


def rodar(modo, temperatura, tentativas, seed_base=7000, estilo="hibrido"):
    if modo == "solver":
        return jogar_solver(temperatura, tentativas, seed_base)
    if modo == "v4":
        return jogar_rag_v4(estilo, temperatura, tentativas, seed_base)
    if modo == "v2":
        return jogar_rag_v3(temperatura, tentativas, seed_base)
    if modo == "python":
        return jogar_python(temperatura, tentativas, seed_base)

    if modo in ("regras", "demo"):
        pasta = PASTA_DEMO if modo == "demo" else config.PASTA_CONHECIMENTO
        contexto, _ = preparar_contexto(DISCOS, pasta)
        prompt = hanoi_eval.montar_prompt_rag(DISCOS, contexto, "v5b")
        if modo == "demo":
            rotulo, contexto_txt = "DEMO · solução", "solução"
        else:
            rotulo, contexto_txt = "RAG · regras", "3 trechos"
    else:
        prompt = hanoi_eval.montar_prompt_base(DISCOS, "v5b")
        rotulo, contexto_txt = "SEM RAG", "nenhum"

    acertos = 0
    for numero in range(1, tentativas + 1):
        texto = hanoi_eval.chamar_ollama(
            prompt, temperatura=temperatura, seed=seed_base + numero
        )
        venceu, _, _ = jogar_uma(texto, temperatura, rotulo, contexto_txt, numero)
        acertos += int(venceu)
        time.sleep(0.8)

    if modo == "demo":
        print(
            "  \033[90mdemo: solução pronta no corpus; mede cópia, "
            "não raciocínio.\033[0m"
        )
    return acertos


def main(argv=None):
    global DISCOS
    parser = argparse.ArgumentParser(description="Torre de Hanói com o qwen.")
    parser.add_argument(
        "--modo",
        choices=(
            "rag",
            "prompt",
            "demo",
            "regras",
            "sem",
            "python",
            "solver",
            "v4",
        ),
    )
    parser.add_argument(
        "--estilo", choices=rag_v4.ESTILOS, default="hibrido"
    )
    parser.add_argument("--discos", type=int, choices=(3, 4), default=None)
    parser.add_argument("--temperatura", type=float, default=None)
    parser.add_argument("--repeticoes", type=int, default=None)
    parser.add_argument("--modelo", default=None)
    parser.add_argument("--seed-base", type=int, default=7000)
    args = parser.parse_args(argv)

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    if args.modelo:
        config.MODELO = args.modelo.strip()

    if args.discos:
        DISCOS = args.discos

    if args.modo:
        modo = {"rag": "v2", "prompt": "sem"}.get(args.modo, args.modo)
        if DISCOS != 3 and modo in ("v2", "demo", "regras"):
            print("  esse modo só existe com 3 discos")
            return 1
        temperatura = 0.5 if args.temperatura is None else args.temperatura
        tentativas = 1 if not args.repeticoes else args.repeticoes
        try:
            acertos = rodar(
                modo,
                temperatura,
                tentativas,
                args.seed_base,
                args.estilo,
            )
        except Exception as erro:  # noqa: BLE001 - aviso curto no CLI
            print(f"  erro: {erro}")
            return 1
        print(f"\n  fim: {acertos}/{tentativas}")
        return 0

    limpar()
    print()
    print("  \033[1mHANÓI\033[0m · você escolhe, o qwen joga")
    DISCOS = escolher_discos()
    modo, estilo = escolher_rag()
    if DISCOS != 3 and modo in ("v2", "demo"):
        print(
            "\n  esse modo só existe com 3 discos. "
            "Para 4 discos, use um estilo do RAG v4, sem RAG "
            "ou a lógica Python."
        )
        return main()
    temperatura = escolher_temperatura()
    tentativas = escolher_tentativas()
    try:
        acertos = rodar(
            modo, temperatura, tentativas, estilo=estilo
        )
    except Exception as erro:  # noqa: BLE001 - aviso curto no jogo
        print(f"\n  não deu para rodar: {erro}")
        return 1
    try:
        input(f"\n  fim: {acertos}/{tentativas} · Enter para jogar de novo ")
    except EOFError:
        return 0
    return main()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n  até a próxima")
        sys.exit(0)
