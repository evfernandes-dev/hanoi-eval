"""Execução dos experimentos da Torre de Hanói.

Estratégias:
- baseline: uma chamada ao modelo, sem contexto externo.
- rag: uma chamada com trechos recuperados de knowledge/.
- blocos: uma chamada por bloco, com o estado atualizado entre elas.
"""

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass

import mysql.connector
import requests

import config
import database
import rag
import validator


class OllamaErro(Exception):
    """Falha de comunicação com o Ollama."""

    def __init__(self, mensagem, status, fatal=False):
        super().__init__(mensagem)
        self.status = status
        self.fatal = fatal


@dataclass
class Tentativa:
    sucesso: bool
    valida: bool
    tempo: float
    movimentos: int
    etapas_ok: int = 0
    resposta: str | None = None


def chamar_ollama(prompt, *, temperatura, seed):
    """Envia o prompt ao Ollama e traduz falhas para OllamaErro."""
    try:
        resposta = requests.post(
            config.OLLAMA_URL,
            json={
                "model": config.MODELO,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": temperatura, "seed": seed},
            },
            timeout=config.TIMEOUT_GERACAO,
        )
        resposta.raise_for_status()
    except requests.exceptions.ConnectionError as erro:
        raise OllamaErro(
            "O Ollama não está rodando em http://localhost:11434",
            "erro_ollama",
            fatal=True,
        ) from erro
    except requests.exceptions.ReadTimeout as erro:
        raise OllamaErro("timeout na geração", "timeout") from erro
    except requests.exceptions.HTTPError as erro:
        codigo = erro.response.status_code if erro.response is not None else None
        if codigo == 404:
            raise OllamaErro(
                f"modelo '{config.MODELO}' não encontrado",
                "modelo_ausente",
                fatal=True,
            ) from erro
        raise OllamaErro(f"HTTP {codigo}: {erro}", "http_erro") from erro
    except requests.exceptions.RequestException as erro:
        raise OllamaErro(
            f"falha na comunicação com o Ollama: {erro}", "erro_ollama"
        ) from erro

    try:
        return resposta.json().get("response", "")
    except ValueError as erro:
        raise OllamaErro("O Ollama retornou JSON inválido", "erro_ollama") from erro


def obter_digest_modelo():
    """Busca o digest exato do modelo para registrar a versão usada."""
    try:
        resposta = requests.get(config.OLLAMA_TAGS_URL, timeout=10)
        resposta.raise_for_status()
        modelos = resposta.json().get("models", [])
    except (requests.exceptions.RequestException, ValueError):
        return None

    alvo = config.MODELO.strip()
    for item in modelos:
        if alvo in (item.get("name"), item.get("model")):
            return item.get("digest")
    if ":" in alvo:
        return None
    for item in modelos:
        nome = item.get("name") or item.get("model") or ""
        if nome.split(":")[0] == alvo:
            return item.get("digest")
    return None


def verificar_modelos(usar_rag):
    """Confere se o Ollama está acessível e se os modelos existem."""
    try:
        if not rag.modelo_instalado(config.MODELO):
            print(
                f"ERRO: modelo '{config.MODELO}' não instalado. "
                f"Rode: ollama pull {config.MODELO}"
            )
            return False
        if usar_rag and not rag.modelo_instalado(config.MODELO_EMBEDDING):
            print(
                f"ERRO: modelo de embedding '{config.MODELO_EMBEDDING}' "
                f"não instalado. Rode: ollama pull {config.MODELO_EMBEDDING}"
            )
            return False
    except (RuntimeError, TypeError) as erro:
        print(f"ERRO: {erro}")
        return False
    except requests.exceptions.RequestException:
        print("ERRO: o Ollama não está rodando em http://localhost:11434.")
        return False
    return True


def _montar_prompt_base_v5a(discos):
    return (
        f"Resolva a Torre de Hanói com {discos} discos. Os pinos são A, B e C, "
        "todos os discos começam em A e devem terminar em C.\n\n"
        "Planeje internamente a escolha da haste auxiliar, mantenha a haste de "
        "destino livre para o maior disco e confira a validade de cada movimento. "
        "Não escreva o planejamento. Responda só com os movimentos, um por linha, "
        "no formato A->C. Sem explicações."
    )


def _montar_prompt_base_v5b(discos):
    estado = validator.estado_inicial(discos)
    return (
        f"Resolva a Torre de Hanói com {discos} discos. Os pinos são A, B e C. "
        "Estado inicial (listas da base para o topo): "
        f"{validator.estado_para_texto(estado)}.\n\n"
        "Antes de cada movimento, confira: a haste de origem não está vazia; o "
        "disco movido é o que está no topo da origem; a haste de destino está "
        "vazia ou o disco no topo é maior. Não escreva o planejamento. Responda "
        "só com os movimentos, um por linha, no formato ORIGEM->DESTINO, "
        "substituindo ORIGEM e DESTINO pelas letras das hastes. Sem explicações."
    )


def montar_prompt_base(discos, versao="v5a"):
    if versao in ("v5b", "v6", "v6b"):
        return _montar_prompt_base_v5b(discos)
    return _montar_prompt_base_v5a(discos)


def montar_prompt_rag(discos, contexto, versao="v5a"):
    return (
        "Conhecimentos recuperados sobre a Torre de Hanói:\n"
        f"{contexto}\n\n" + montar_prompt_base(discos, versao)
    )


def _montar_prompt_bloco_v5a(
    discos,
    estado,
    etapa,
    total,
    k,
    origem,
    destino,
    auxiliar,
    feitos_etapa,
):
    minimo_etapa = 2**k - 1
    rotulo = "disco" if k == 1 else "discos"
    return (
        f"Você está resolvendo a Torre de Hanói com {discos} discos.\n"
        "Estado atual (listas da base para o topo): "
        f"{validator.estado_para_texto(estado)}.\n\n"
        f"Etapa {etapa} de {total}: mover {k} {rotulo} da haste {origem} para a "
        f"haste {destino} usando {auxiliar} como auxiliar.\n"
        f"Movimentos já feitos nesta etapa: {feitos_etapa} de no mínimo "
        f"{minimo_etapa}.\n\n"
        "Escolha o próximo movimento válido. Responda só com um movimento no "
        "formato A->C. Sem explicações."
    )


def _montar_prompt_bloco_v5b(
    discos,
    estado,
    etapa,
    total,
    k,
    origem,
    destino,
    auxiliar,
    feitos_etapa,
):
    minimo_etapa = 2**k - 1
    rotulo = "disco" if k == 1 else "discos"
    return (
        f"Você está resolvendo a Torre de Hanói com {discos} discos.\n"
        "Estado atual (listas da base para o topo): "
        f"{validator.estado_para_texto(estado)}.\n\n"
        f"Etapa {etapa} de {total}: mover {k} {rotulo} da haste {origem} para a "
        f"haste {destino} usando {auxiliar} como auxiliar.\n"
        f"Movimentos já feitos nesta etapa: {feitos_etapa} de no mínimo "
        f"{minimo_etapa}.\n\n"
        "Antes de responder, confira a legalidade: a origem não está vazia; o "
        "disco movido é o do topo da origem; o destino está vazio ou o disco no "
        "topo do destino é maior. Escolha o próximo movimento válido. Responda "
        "só com um movimento no formato ORIGEM->DESTINO, substituindo ORIGEM e "
        "DESTINO pelas letras das hastes. Sem explicações."
    )


def _montar_prompt_bloco_v6(
    discos,
    estado,
    etapa,
    total,
    k,
    origem,
    destino,
    auxiliar,
    feitos_etapa,
    legais,
    movimentos_feitos,
    rejeicao=None,
):
    minimo_etapa = 2**k - 1
    minimo_global = 2**discos - 1
    rotulo = "disco" if k == 1 else "discos"
    lista = ", ".join(
        f"{origem_mov}->{destino_mov}" for origem_mov, destino_mov in legais
    )
    if not lista:
        lista = "(nenhum movimento legal disponível)"
    partes = [
        f"Você está resolvendo a Torre de Hanói com {discos} discos.",
        "Torre inicial: A. Torre de destino: C. Objetivo final: todos os discos em C, na ordem do maior para o menor.",
        (
            "Estado atual (listas da base para o topo): "
            f"{validator.estado_para_texto(estado)}."
        ),
    ]
    if total == 1:
        partes.append(
            f"Objetivo: mover {k} {rotulo} da haste {origem} para a "
            f"haste {destino} usando {auxiliar} como auxiliar."
        )
    else:
        partes.append(
            f"Etapa {etapa} de {total}: mover {k} {rotulo} da haste {origem} para a "
            f"haste {destino} usando {auxiliar} como auxiliar."
        )
    partes.extend(
        [
            (
                f"Movimentos já realizados: {movimentos_feitos}. Mínimo teórico: {minimo_global}. "
                f"Movimentos desta etapa: {feitos_etapa} de no mínimo {minimo_etapa}."
            ),
            f"Movimentos legais disponíveis neste estado: {lista}.",
            (
                "Escolha exatamente um movimento da lista acima. Regras: não repita um movimento "
                "que deixe o estado inalterado; não escolha origem vazia; não coloque disco "
                "maior sobre menor; não invente hastes ou movimentos; considere o estado atual, "
                "não o inicial; prefira o movimento que ajude a levar todos os discos para C; "
                "não repita um padrão sem conferir o estado."
            ),
            (
                "Responda apenas com o movimento escolhido, no formato ORIGEM->DESTINO, usando "
                "as letras reais das hastes. Sem explicações."
            ),
        ]
    )
    if rejeicao:
        partes.insert(
            -1,
            f"A escolha anterior foi rejeitada: {rejeicao}. Escolha outra opção da lista.",
        )
    return "\n".join(partes)


def montar_prompt_bloco(
    discos,
    estado,
    etapa,
    total,
    k,
    origem,
    destino,
    auxiliar,
    feitos_etapa,
    versao="v5a",
    legais=None,
    movimentos_feitos=0,
    rejeicao=None,
):
    if versao in ("v6", "v6b"):
        return _montar_prompt_bloco_v6(
            discos,
            estado,
            etapa,
            total,
            k,
            origem,
            destino,
            auxiliar,
            feitos_etapa,
            legais if legais is not None else [],
            movimentos_feitos,
            rejeicao,
        )
    if versao == "v5b":
        return _montar_prompt_bloco_v5b(
            discos,
            estado,
            etapa,
            total,
            k,
            origem,
            destino,
            auxiliar,
            feitos_etapa,
        )
    return _montar_prompt_bloco_v5a(
        discos,
        estado,
        etapa,
        total,
        k,
        origem,
        destino,
        auxiliar,
        feitos_etapa,
    )


def decompor(discos, origem="A", destino="C", auxiliar="B"):
    """Decompõe o problema nos três blocos clássicos."""
    if discos == 1:
        return [
            {
                "k": 1,
                "origem": origem,
                "destino": destino,
                "auxiliar": auxiliar,
            }
        ]
    sub = discos - 1
    return [
        {"k": sub, "origem": origem, "destino": auxiliar, "auxiliar": destino},
        {"k": 1, "origem": origem, "destino": destino, "auxiliar": auxiliar},
        {"k": sub, "origem": auxiliar, "destino": destino, "auxiliar": origem},
    ]


def plano(k, origem, destino, auxiliar):
    """Plano determinístico mínimo de k discos entre duas hastes."""
    if k == 0:
        return []
    return (
        plano(k - 1, origem, auxiliar, destino)
        + [(origem, destino)]
        + plano(k - 1, auxiliar, destino, origem)
    )


def registrar_falha(
    conn,
    execucao_id,
    discos,
    tentativa,
    rodada,
    erro,
    tempo,
    status,
    prompt,
    chunks,
    seed,
    movimentos_feitos=0,
    resposta_bruta=None,
    estado_final=None,
):
    database.registrar_resultado(
        conn,
        execucao_id=execucao_id,
        modelo=config.MODELO,
        discos=discos,
        tentativa=tentativa,
        rodada=rodada,
        resolveu=False,
        movimentos_feitos=movimentos_feitos,
        movimentos_minimos=2**discos - 1,
        erro=erro,
        tempo_segundos=tempo,
        status=status,
        prompt=prompt,
        resposta_bruta=resposta_bruta,
        estado_final=estado_final,
        chunks=chunks,
        temperatura=config.TEMPERATURA,
        seed=seed,
        usou_rag=bool(chunks),
    )


def executar_tentativa_simples(
    conn, execucao_id, discos, tentativa, prompt, seed, chunks
):
    inicio = time.perf_counter()
    try:
        texto = chamar_ollama(prompt, temperatura=config.TEMPERATURA, seed=seed)
    except OllamaErro as erro:
        tempo = time.perf_counter() - inicio
        registrar_falha(
            conn,
            execucao_id,
            discos,
            tentativa,
            1,
            str(erro),
            tempo,
            erro.status,
            prompt,
            chunks,
            seed,
        )
        print(f"  tentativa {tentativa}: {erro.status} ({erro}) | {tempo:.2f}s")
        if erro.fatal:
            raise
        return Tentativa(False, False, tempo, 0)

    tempo = time.perf_counter() - inicio
    resultado = validator.validar_torre(texto, discos)
    database.registrar_resultado(
        conn,
        execucao_id=execucao_id,
        modelo=config.MODELO,
        discos=discos,
        tentativa=tentativa,
        rodada=1,
        resolveu=resultado.resolveu,
        movimentos_feitos=resultado.movimentos,
        movimentos_minimos=2**discos - 1,
        erro=resultado.erro,
        tempo_segundos=tempo,
        status=resultado.status,
        prompt=prompt,
        resposta_bruta=texto,
        estado_final=resultado.estado_final,
        chunks=chunks,
        temperatura=config.TEMPERATURA,
        seed=seed,
        usou_rag=bool(chunks),
    )
    situacao = (
        "OK" if resultado.status == "ok" else f"{resultado.status}: {resultado.erro}"
    )
    print(
        f"  tentativa {tentativa}: {situacao} | "
        f"{resultado.movimentos} movimentos | {tempo:.2f}s"
    )
    return Tentativa(
        sucesso=resultado.resolveu,
        valida=True,
        tempo=tempo,
        movimentos=resultado.movimentos,
        resposta=texto,
    )


def aplicar_resposta_bloco(texto, estado):
    """Aplica só o primeiro movimento; respostas com mais de um são violação."""
    movimentos = validator.extrair_movimentos(texto)
    if len(movimentos) > 1:
        origem, destino = movimentos[0]
        aplicacao = validator.aplicar_sequencia(f"{origem}->{destino}", estado)
        erro = f"{len(movimentos)} movimentos na resposta; aplicado apenas o primeiro"
        if aplicacao.status != "ok":
            erro += f" (primeiro inválido: {aplicacao.erro})"
        return validator.Aplicacao(
            estado=aplicacao.estado,
            movimentos=aplicacao.movimentos,
            erro=erro,
            status="multiplos_movimentos",
        )
    return validator.aplicar_sequencia(texto, estado)


def _chave_estado(estado):
    return tuple((pino, tuple(estado[pino])) for pino in validator.PINOS)


def _executar_tentativa_blocos_v6(
    conn, execucao_id, discos, tentativa, seed, usar_blocos=True
):
    """Decisão única com lista legal; global (v6) ou por blocos (v6b)."""
    estado = validator.estado_inicial(discos)
    if usar_blocos:
        blocos = decompor(discos)
    else:
        blocos = [{"k": discos, "origem": "A", "destino": "C", "auxiliar": "B"}]
    tempo_total = 0.0
    movimentos_total = 0
    etapas_ok = 0
    respostas = []
    estados_visitados = {_chave_estado(estado)}

    for etapa, bloco in enumerate(blocos, start=1):
        plano_bloco = plano(
            bloco["k"],
            bloco["origem"],
            bloco["destino"],
            bloco["auxiliar"],
        )
        esperado = validator.aplicar(estado, plano_bloco)
        if usar_blocos:
            maximo_movimentos_etapa = len(plano_bloco) + 2
        else:
            maximo_movimentos_etapa = 2 * len(plano_bloco)
        feitos_etapa = 0
        chamadas_etapa = 0
        tentativas_estado = 0
        falhas_estado = set()
        rejeicao = None
        prompt = ""

        while feitos_etapa < maximo_movimentos_etapa and estado != esperado:
            legais = validator.movimentos_legais(estado)
            prompt = montar_prompt_bloco(
                discos,
                estado,
                etapa,
                len(blocos),
                bloco["k"],
                bloco["origem"],
                bloco["destino"],
                bloco["auxiliar"],
                feitos_etapa,
                versao="v6",
                legais=legais,
                movimentos_feitos=movimentos_total,
                rejeicao=rejeicao,
            )

            inicio = time.perf_counter()
            try:
                texto = chamar_ollama(prompt, temperatura=config.TEMPERATURA, seed=seed)
            except OllamaErro as erro:
                tempo = time.perf_counter() - inicio
                tempo_total += tempo
                registrar_falha(
                    conn,
                    execucao_id,
                    discos,
                    tentativa,
                    etapa,
                    str(erro),
                    tempo,
                    erro.status,
                    prompt,
                    None,
                    seed,
                    movimentos_feitos=feitos_etapa,
                    resposta_bruta=respostas[-1] if respostas else None,
                    estado_final=json.dumps(estado, ensure_ascii=False),
                )
                print(
                    f"  tentativa {tentativa} etapa {etapa}: {erro.status} "
                    f"({erro}) | {tempo:.2f}s"
                )
                if erro.fatal:
                    raise
                return Tentativa(
                    sucesso=False,
                    valida=False,
                    tempo=tempo_total,
                    movimentos=movimentos_total,
                    etapas_ok=etapas_ok,
                    resposta="\n".join(respostas) if respostas else None,
                )

            respostas.append(texto)
            tempo = time.perf_counter() - inicio
            tempo_total += tempo
            chamadas_etapa += 1
            tentativas_estado += 1
            movimentos = validator.extrair_movimentos(texto)
            status = "ok"
            erro = None
            escolha = None

            if not movimentos:
                status = "formato_invalido"
                erro = "nenhum movimento reconhecido"
            elif len(movimentos) > 1:
                status = "multiplos_movimentos"
                erro = (
                    f"{len(movimentos)} movimentos na resposta; apenas um é permitido"
                )
            else:
                escolha = movimentos[0]
                chave_escolha = (_chave_estado(estado), escolha)
                if escolha not in legais:
                    if chave_escolha in falhas_estado:
                        status = "movimento_repetido"
                        erro = (
                            f"movimento {escolha[0]}->{escolha[1]} "
                            "já foi rejeitado neste estado"
                        )
                    else:
                        status = "fora_da_lista"
                        erro = (
                            f"movimento {escolha[0]}->{escolha[1]} "
                            "não está na lista legal"
                        )
                    falhas_estado.add(chave_escolha)
                    rejeicao = erro
                elif chave_escolha in falhas_estado:
                    status = "movimento_repetido"
                    erro = (
                        f"movimento {escolha[0]}->{escolha[1]} "
                        "já foi rejeitado neste estado"
                    )
                    rejeicao = erro
                else:
                    aplicacao = validator.aplicar_sequencia(
                        f"{escolha[0]}->{escolha[1]}", estado
                    )
                    if aplicacao.status != "ok":
                        status = "lance_ilegal"
                        erro = aplicacao.erro
                        falhas_estado.add(chave_escolha)
                        rejeicao = erro
                    else:
                        nova_chave = _chave_estado(aplicacao.estado)
                        if nova_chave in estados_visitados:
                            status = "ciclo"
                            erro = (
                                f"o movimento {escolha[0]}->{escolha[1]} "
                                "retorna a um estado já visitado"
                            )
                            falhas_estado.add(chave_escolha)
                            rejeicao = erro
                        else:
                            estado = aplicacao.estado
                            estados_visitados.add(nova_chave)
                            movimentos_total += 1
                            feitos_etapa += 1
                            tentativas_estado = 0
                            falhas_estado = set()
                            rejeicao = None

            if status != "ok":
                if tentativas_estado >= 3:
                    status = "limite_tentativas"
                    erro = f"{erro}; limite de 3 tentativas para o mesmo estado"
                database.registrar_resultado(
                    conn,
                    execucao_id=execucao_id,
                    modelo=config.MODELO,
                    discos=discos,
                    tentativa=tentativa,
                    rodada=etapa,
                    resolveu=False,
                    movimentos_feitos=0,
                    movimentos_minimos=2**discos - 1,
                    erro=erro,
                    tempo_segundos=tempo,
                    status=status,
                    prompt=prompt,
                    resposta_bruta=texto,
                    estado_final=json.dumps(estado, ensure_ascii=False),
                    chunks=None,
                    temperatura=config.TEMPERATURA,
                    seed=seed,
                    usou_rag=False,
                )
                print(
                    f"  tentativa {tentativa} etapa {etapa}/{len(blocos)} "
                    f"chamada {chamadas_etapa}: {status} | {erro} | "
                    f"{tempo:.2f}s"
                )
                if status == "limite_tentativas":
                    return Tentativa(
                        sucesso=False,
                        valida=True,
                        tempo=tempo_total,
                        movimentos=movimentos_total,
                        etapas_ok=etapas_ok,
                        resposta="\n".join(respostas),
                    )
                continue

            resolveu = estado["C"] == list(range(discos, 0, -1))
            database.registrar_resultado(
                conn,
                execucao_id=execucao_id,
                modelo=config.MODELO,
                discos=discos,
                tentativa=tentativa,
                rodada=etapa,
                resolveu=resolveu,
                movimentos_feitos=1,
                movimentos_minimos=2**discos - 1,
                erro=None,
                tempo_segundos=tempo,
                status="ok",
                prompt=prompt,
                resposta_bruta=texto,
                estado_final=json.dumps(estado, ensure_ascii=False),
                chunks=None,
                temperatura=config.TEMPERATURA,
                seed=seed,
                usou_rag=False,
            )
            print(
                f"  tentativa {tentativa} etapa {etapa}/{len(blocos)} "
                f"chamada {chamadas_etapa}: ok | 1 movimento | {tempo:.2f}s"
            )
            if estado == esperado:
                etapas_ok += 1
            if resolveu:
                return Tentativa(
                    sucesso=True,
                    valida=True,
                    tempo=tempo_total,
                    movimentos=movimentos_total,
                    etapas_ok=etapas_ok,
                    resposta="\n".join(respostas),
                )

        if estado != esperado:
            erro = (
                "alvo não atingiu o estado esperado após "
                f"{chamadas_etapa} chamadas e {feitos_etapa} movimentos"
            )
            registrar_falha(
                conn,
                execucao_id,
                discos,
                tentativa,
                etapa,
                erro,
                0.0,
                "torre_incompleta",
                prompt,
                None,
                seed,
                movimentos_feitos=feitos_etapa,
                resposta_bruta=respostas[-1] if respostas else None,
                estado_final=json.dumps(estado, ensure_ascii=False),
            )
            print(f"  tentativa {tentativa} etapa {etapa}: torre_incompleta | {erro}")
            return Tentativa(
                sucesso=False,
                valida=True,
                tempo=tempo_total,
                movimentos=movimentos_total,
                etapas_ok=etapas_ok,
                resposta="\n".join(respostas) if respostas else None,
            )

        if estado["C"] == list(range(discos, 0, -1)):
            return Tentativa(
                sucesso=True,
                valida=True,
                tempo=tempo_total,
                movimentos=movimentos_total,
                etapas_ok=etapas_ok,
                resposta="\n".join(respostas) if respostas else None,
            )

    return Tentativa(
        sucesso=False,
        valida=True,
        tempo=tempo_total,
        movimentos=movimentos_total,
        etapas_ok=etapas_ok,
        resposta="\n".join(respostas) if respostas else None,
    )


def executar_tentativa_blocos(
    conn, execucao_id, discos, tentativa, seed, versao_prompt="v5a"
):
    if versao_prompt == "v6":
        return _executar_tentativa_blocos_v6(
            conn, execucao_id, discos, tentativa, seed, usar_blocos=False
        )
    if versao_prompt == "v6b":
        return _executar_tentativa_blocos_v6(
            conn, execucao_id, discos, tentativa, seed, usar_blocos=True
        )
    estado = validator.estado_inicial(discos)
    blocos = decompor(discos)
    tempo_total = 0.0
    movimentos_total = 0
    etapas_ok = 0
    respostas = []

    for etapa, bloco in enumerate(blocos, start=1):
        plano_bloco = plano(
            bloco["k"],
            bloco["origem"],
            bloco["destino"],
            bloco["auxiliar"],
        )
        esperado = validator.aplicar(estado, plano_bloco)
        maximo_chamadas = len(plano_bloco) + 2
        feitos_etapa = 0
        chamadas_etapa = 0
        prompt = ""

        while chamadas_etapa < maximo_chamadas and estado != esperado:
            prompt = montar_prompt_bloco(
                discos,
                estado,
                etapa,
                len(blocos),
                bloco["k"],
                bloco["origem"],
                bloco["destino"],
                bloco["auxiliar"],
                feitos_etapa,
                versao=versao_prompt,
            )

            inicio = time.perf_counter()
            try:
                texto = chamar_ollama(prompt, temperatura=config.TEMPERATURA, seed=seed)
            except OllamaErro as erro:
                tempo = time.perf_counter() - inicio
                tempo_total += tempo
                registrar_falha(
                    conn,
                    execucao_id,
                    discos,
                    tentativa,
                    etapa,
                    str(erro),
                    tempo,
                    erro.status,
                    prompt,
                    None,
                    seed,
                    movimentos_feitos=feitos_etapa,
                    resposta_bruta=respostas[-1] if respostas else None,
                    estado_final=json.dumps(estado, ensure_ascii=False),
                )
                print(
                    f"  tentativa {tentativa} etapa {etapa}: {erro.status} "
                    f"({erro}) | {tempo:.2f}s"
                )
                if erro.fatal:
                    raise
                return Tentativa(
                    sucesso=False,
                    valida=False,
                    tempo=tempo_total,
                    movimentos=movimentos_total,
                    etapas_ok=etapas_ok,
                    resposta="\n".join(respostas) if respostas else None,
                )

            respostas.append(texto)
            tempo = time.perf_counter() - inicio
            tempo_total += tempo
            chamadas_etapa += 1
            aplicacao = aplicar_resposta_bloco(texto, estado)
            movimentos_total += len(aplicacao.movimentos)
            feitos_etapa += len(aplicacao.movimentos)
            resolveu = aplicacao.status == "ok" and aplicacao.estado["C"] == list(
                range(discos, 0, -1)
            )

            database.registrar_resultado(
                conn,
                execucao_id=execucao_id,
                modelo=config.MODELO,
                discos=discos,
                tentativa=tentativa,
                rodada=etapa,
                resolveu=resolveu,
                movimentos_feitos=len(aplicacao.movimentos),
                movimentos_minimos=2**discos - 1,
                erro=aplicacao.erro,
                tempo_segundos=tempo,
                status=aplicacao.status,
                prompt=prompt,
                resposta_bruta=texto,
                estado_final=json.dumps(aplicacao.estado, ensure_ascii=False),
                chunks=None,
                temperatura=config.TEMPERATURA,
                seed=seed,
                usou_rag=False,
            )
            print(
                f"  tentativa {tentativa} etapa {etapa}/{len(blocos)} "
                f"chamada {chamadas_etapa}: {aplicacao.status} | "
                f"{len(aplicacao.movimentos)} movimentos | {tempo:.2f}s"
            )

            if aplicacao.status != "ok":
                return Tentativa(
                    sucesso=False,
                    valida=True,
                    tempo=tempo_total,
                    movimentos=movimentos_total,
                    etapas_ok=etapas_ok,
                    resposta="\n".join(respostas),
                )
            estado = aplicacao.estado
            if estado == esperado:
                etapas_ok += 1
            if resolveu:
                return Tentativa(
                    sucesso=True,
                    valida=True,
                    tempo=tempo_total,
                    movimentos=movimentos_total,
                    etapas_ok=etapas_ok,
                    resposta="\n".join(respostas),
                )

        if estado != esperado:
            erro = (
                "alvo não atingiu o estado esperado após "
                f"{chamadas_etapa} chamadas e {feitos_etapa} movimentos"
            )
            registrar_falha(
                conn,
                execucao_id,
                discos,
                tentativa,
                etapa,
                erro,
                0.0,
                "torre_incompleta",
                prompt,
                None,
                seed,
                movimentos_feitos=feitos_etapa,
                resposta_bruta=respostas[-1] if respostas else None,
                estado_final=json.dumps(estado, ensure_ascii=False),
            )
            print(f"  tentativa {tentativa} etapa {etapa}: torre_incompleta | {erro}")
            return Tentativa(
                sucesso=False,
                valida=True,
                tempo=tempo_total,
                movimentos=movimentos_total,
                etapas_ok=etapas_ok,
                resposta="\n".join(respostas) if respostas else None,
            )

        if estado["C"] == list(range(discos, 0, -1)):
            return Tentativa(
                sucesso=True,
                valida=True,
                tempo=tempo_total,
                movimentos=movimentos_total,
                etapas_ok=etapas_ok,
                resposta="\n".join(respostas) if respostas else None,
            )

    return Tentativa(
        sucesso=False,
        valida=True,
        tempo=tempo_total,
        movimentos=movimentos_total,
        etapas_ok=etapas_ok,
        resposta="\n".join(respostas) if respostas else None,
    )


def intervalo_wilson(acertos, total, z=1.96):
    """Intervalo de confiança de Wilson para uma proporção, em percentual."""
    if total <= 0:
        return 0.0, 0.0
    proporcao = acertos / total
    denominador = 1 + z * z / total
    centro = (proporcao + z * z / (2 * total)) / denominador
    margem = (
        z
        * math.sqrt(proporcao * (1 - proporcao) / total + z * z / (4 * total * total))
        / denominador
    )
    return max(0.0, centro - margem) * 100, min(1.0, centro + margem) * 100


def resumir(estrategia, discos, tentativas, repeticoes=None, versao_prompt=None):
    validas = [tentativa for tentativa in tentativas if tentativa.valida]
    sucessos = [tentativa for tentativa in validas if tentativa.sucesso]
    total = len(validas)
    n_nominal = repeticoes if repeticoes is not None else len(tentativas)
    respostas = {
        tentativa.resposta for tentativa in validas if tentativa.resposta is not None
    }
    n_efetivo = len(respostas)
    taxa = len(sucessos) / total * 100 if total else 0.0
    ic_inf, ic_sup = intervalo_wilson(len(sucessos), total)
    tempo_medio = (
        sum(tentativa.tempo for tentativa in validas) / total if total else 0.0
    )

    print("\n=== Resumo ===")
    print(f"n nominal: {n_nominal} | tentativas registradas: {len(tentativas)}")
    print(
        f"Tentativas válidas: {total} | "
        f"falhas de infraestrutura: {len(tentativas) - total}"
    )
    print(f"n efetivo (respostas distintas): {n_efetivo}")
    print(
        f"Acertos: {len(sucessos)} de {total} = {taxa:.0f}% | "
        f"IC95% Wilson: [{ic_inf:.0f}%, {ic_sup:.0f}%]"
    )
    if sucessos:
        media = sum(t.movimentos for t in sucessos) / len(sucessos)
        print(f"Média de movimentos nos acertos: {media:.1f} | mínimo: {2**discos - 1}")
    else:
        print("Média de movimentos nos acertos: sem acertos")
    if validas:
        print(f"Tempo médio por tentativa válida: {tempo_medio:.2f}s")

    bloco1 = bloco2 = bloco3 = None
    if estrategia == "blocos" and versao_prompt == "v6":
        print("Execução global: sem decomposição em blocos.")
    elif estrategia == "blocos":
        total_etapas = len(decompor(discos))
        atingidos = [
            sum(1 for tentativa in validas if tentativa.etapas_ok >= numero)
            for numero in range(1, total_etapas + 1)
        ]
        for numero, quantidade in enumerate(atingidos, start=1):
            print(f"Bloco {numero} atingido: {quantidade}/{total}")
        bloco1 = atingidos[0] if len(atingidos) >= 1 else 0
        bloco2 = atingidos[1] if len(atingidos) >= 2 else 0
        bloco3 = atingidos[2] if len(atingidos) >= 3 else 0
        fora = sum(
            1
            for tentativa in validas
            if tentativa.sucesso and tentativa.etapas_ok < total_etapas
        )
        print(f"Sucessos fora da decomposição: {fora}/{total}")

    return {
        "estrategia": estrategia,
        "discos": discos,
        "n_nominal": n_nominal,
        "n_registradas": len(tentativas),
        "n_validas": total,
        "n_efetivo": n_efetivo,
        "acertos": len(sucessos),
        "taxa": taxa,
        "ic_inf": ic_inf,
        "ic_sup": ic_sup,
        "tempo_medio": tempo_medio,
        "bloco1": bloco1,
        "bloco2": bloco2,
        "bloco3": bloco3,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Laboratório Torre de Hanói com LLM local."
    )
    parser.add_argument(
        "--estrategia",
        choices=("baseline", "rag", "blocos"),
        required=True,
    )
    parser.add_argument("--discos", type=int, default=config.DISCOS_PADRAO)
    parser.add_argument("--repeticoes", type=int, default=config.REPETICOES_PADRAO)
    parser.add_argument("--seed-base", type=int, default=config.SEED_BASE)
    parser.add_argument(
        "--prompt-versao",
        choices=("v5a", "v5b", "v6", "v6b"),
        default=config.VERSAO_PROMPT,
    )
    args = parser.parse_args(argv)

    if args.discos < 1 or args.repeticoes < 1:
        print("ERRO: discos e repetições devem ser maiores que zero.")
        return 1

    usar_rag = args.estrategia == "rag"
    if not verificar_modelos(usar_rag):
        return 1

    try:
        conn = database.conectar()
    except mysql.connector.Error as erro:
        print(f"ERRO: não foi possível conectar ao MySQL: {erro}")
        print("Confira o .env e se o MySQL está rodando.")
        return 1

    try:
        database.criar_tabelas(conn)
        digest = obter_digest_modelo()
        contexto = None
        chunks = None
        rag_versao = None
        digest_embedding = None

        if usar_rag:
            try:
                digest_embedding = rag.obter_digest_modelo(config.MODELO_EMBEDDING)
                if not digest_embedding:
                    raise RuntimeError(
                        f"digest de '{config.MODELO_EMBEDDING}' não encontrado"
                    )
                rag.indexar(
                    conn,
                    config.PASTA_CONHECIMENTO,
                    config.MODELO_EMBEDDING,
                    digest_embedding,
                )
                trechos = rag.buscar(
                    conn,
                    rag.pergunta_para_discos(args.discos),
                    config.MODELO_EMBEDDING,
                    config.PASTA_CONHECIMENTO,
                    config.TOP_K,
                    discos=args.discos,
                    max_por_documento=config.MAX_TRECHOS_POR_DOCUMENTO,
                    modelo_digest=digest_embedding,
                )
            except (
                requests.exceptions.RequestException,
                RuntimeError,
                TypeError,
            ) as erro:
                print(f"ERRO ao preparar o RAG: {erro}")
                return 1
            if not trechos:
                print("ERRO: nenhum trecho recuperado. Verifique knowledge/.")
                return 1
            contexto = rag.montar_contexto(trechos)
            chunks = json.dumps(
                [
                    {
                        "id": trecho.get("id"),
                        "documento": trecho["documento"],
                        "score": round(trecho["score"], 4),
                    }
                    for trecho in trechos
                ],
                ensure_ascii=False,
            )
            rag_versao = rag.versao_corpus(config.PASTA_CONHECIMENTO)
            print(
                f"RAG: {len(trechos)} trechos | corpus {rag_versao} | "
                f"{len(contexto)} caracteres"
            )
            for trecho in trechos:
                print(
                    f"  [{trecho.get('id')}] {trecho['documento']} | "
                    f"score={trecho['score']:.4f}"
                )

        execucao_id = database.criar_execucao(
            conn,
            modelo=config.MODELO,
            discos=args.discos,
            repeticoes=args.repeticoes,
            modo=args.estrategia,
            modelo_digest=digest,
            prompt_versao=args.prompt_versao,
            rag_versao=rag_versao,
            embedding_digest=digest_embedding,
        )
        print(
            f"=== execução #{execucao_id} | {config.MODELO} | "
            f"{args.discos} discos | estratégia {args.estrategia} | "
            f"prompt {args.prompt_versao} ==="
        )

        prompt_simples = None
        if args.estrategia == "baseline":
            prompt_simples = montar_prompt_base(args.discos, args.prompt_versao)
        elif usar_rag:
            prompt_simples = montar_prompt_rag(
                args.discos, contexto, args.prompt_versao
            )

        tentativas = []
        for numero, seed in enumerate(
            config.seeds(args.repeticoes, args.seed_base), start=1
        ):
            print(f"\ntentativa {numero}/{args.repeticoes} | seed {seed}")
            try:
                if args.estrategia == "blocos":
                    tentativa = executar_tentativa_blocos(
                        conn,
                        execucao_id,
                        args.discos,
                        numero,
                        seed,
                        args.prompt_versao,
                    )
                else:
                    tentativa = executar_tentativa_simples(
                        conn,
                        execucao_id,
                        args.discos,
                        numero,
                        prompt_simples,
                        seed,
                        chunks,
                    )
            except OllamaErro as erro:
                print(f"\nERRO FATAL: {erro}")
                tentativas.append(Tentativa(False, False, 0.0, 0))
                break
            tentativas.append(tentativa)

        resumo = resumir(
            args.estrategia,
            args.discos,
            tentativas,
            repeticoes=args.repeticoes,
            versao_prompt=args.prompt_versao,
        )
        database.salvar_resumo(conn, execucao_id, resumo)
    except mysql.connector.Error as erro:
        print(f"\nERRO no MySQL: {erro}")
        return 1
    finally:
        conn.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
