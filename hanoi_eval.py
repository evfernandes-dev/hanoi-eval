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
from pathlib import Path

import mysql.connector
import requests

import config
import database
import loop_passos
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


# Texto fixo do controle `irrelevante` (prompt v7). Não fica em knowledge/ e
# não contém termos da Torre de Hanói. Com 364 caracteres, fica a +2,8% da
# mediana dos trechos de situação do corpus congelado (354 caracteres).
TEXTO_IRRELEVANTE = (
    "A fotossíntese é o processo pelo qual plantas, algas e algumas bactérias "
    "convertem energia luminosa em energia química. A clorofila absorve a luz do "
    "sol e a usa para transformar gás carbônico e água em glicose, liberando "
    "oxigênio. O processo ocorre nos cloroplastos e sustenta a cadeia alimentar. "
    "Sua eficiência depende da luz, da temperatura e da água disponível."
)

MODOS_V7 = ("rag-passo", "sem-contexto", "irrelevante")


def montar_prompt_v7(
    discos,
    estado,
    movimentos_legais,
    ultimo_disco_movido,
    conhecimento,
    rejeicao=None,
):
    """Monta o prompt v7, congelado para `rag-passo`, `sem-contexto` e `irrelevante`.

    O esqueleto é idêntico nas três condições; a única diferença é o conteúdo
    entre `Conhecimento disponível:` e a linha em branco seguinte. O Python só
    informa o que o loop já sabe (discos, estado, movimentos legais e último
    disco movido); não calcula, filtra nem sugere a jogada. `rejeicao` repete,
    quando existe, o motivo da recusa anterior — a linha é a mesma nas três
    condições.
    """
    if discos < 1:
        raise ValueError("discos deve ser maior que zero")
    lista = (
        ", ".join(f"{origem}->{destino}" for origem, destino in movimentos_legais)
        or "nenhum"
    )
    if ultimo_disco_movido is None:
        ultimo = "nenhum"
    elif ultimo_disco_movido == 1:
        ultimo = "disco 1"
    else:
        ultimo = f"disco {ultimo_disco_movido}"
    partes = [
        (
            f"Você está resolvendo a Torre de Hanói com {discos} discos. Os pinos "
            "são A, B e C; todos os discos começam na haste A e o objetivo é "
            "terminar todos na haste C, na ordem do maior para o menor."
        ),
        (
            "Estado atual (listas da base para o topo): "
            f"{validator.estado_para_texto(estado)}."
        ),
        f"Movimentos legais neste estado: {lista}.",
        f"Último disco movido: {ultimo}.",
        "",
        "Conhecimento disponível:",
    ]
    if conhecimento:
        partes.append(conhecimento)
    if rejeicao:
        partes.extend(
            [
                "",
                (
                    "A escolha anterior foi rejeitada: "
                    f"{rejeicao}. Escolha outra opção da lista."
                ),
            ]
        )
    partes.extend(
        [
            "",
            (
                "Escolha exatamente um movimento da lista de movimentos legais. "
                "Responda apenas com ORIGEM->DESTINO, substituindo ORIGEM e DESTINO "
                "pelas letras das hastes. Não escreva explicações."
            ),
        ]
    )
    return "\n".join(partes)


def _chunks_json(trechos):
    """JSON gravado em `resultados.chunks` com os trechos usados na chamada."""
    return json.dumps(
        [
            {
                "id": trecho.get("id"),
                "documento": trecho["documento"],
                "score": round(trecho["score"], 4),
                "texto": trecho["texto"],
            }
            for trecho in trechos
        ],
        ensure_ascii=False,
    )


def _decisao_de_erro_busca(erro, inicio):
    """Traduz falhas da busca/embedding em uma Decisao de infraestrutura."""
    if isinstance(erro, requests.exceptions.ReadTimeout):
        status, fatal = "timeout", False
    elif isinstance(erro, requests.exceptions.ConnectionError):
        status, fatal = "erro_ollama", True
    elif isinstance(erro, requests.exceptions.HTTPError):
        status, fatal = "http_erro", False
    elif isinstance(erro, requests.exceptions.RequestException):
        status, fatal = "erro_ollama", False
    else:
        status, fatal = "erro_embedding", False
    return loop_passos.Decisao(
        status=status,
        erro=f"falha ao buscar o contexto da situação: {erro}",
        infraestrutura=True,
        fatal=fatal,
        tempo_segundos=time.perf_counter() - inicio,
    )


def criar_politica_v7(conn, modo, *, modelo_digest=None, temperatura=None):
    """Cria a política de uma condição do prompt v7.

    `rag-passo` busca o trecho da situação a cada decisão com
    `rag.buscar_situacao` e grava `id`, `documento`, `score` e `texto` em
    `chunks`. `sem-contexto` e `irrelevante` não chamam a busca: o bloco de
    conhecimento fica vazio no primeiro e recebe `TEXTO_IRRELEVANTE` no
    segundo; os dois gravam `chunks=NULL`. A política só monta o prompt e
    chama o modelo; o loop valida e aplica o movimento.
    """
    if modo not in MODOS_V7:
        raise ValueError(f"modo v7 desconhecido: {modo!r}")
    temperatura = config.TEMPERATURA if temperatura is None else temperatura

    def politica(contexto):
        inicio = time.perf_counter()
        chunks = None
        if modo == "rag-passo":
            try:
                trechos = rag.buscar_situacao(
                    conn,
                    discos=contexto.discos,
                    estado=contexto.estado,
                    ultimo_disco_movido=contexto.ultimo_disco_movido,
                    movimentos_legais=contexto.movimentos_legais,
                    limite=1,
                    modelo_digest=modelo_digest,
                )
            except (
                requests.exceptions.RequestException,
                RuntimeError,
                TypeError,
                ValueError,
            ) as erro:
                return _decisao_de_erro_busca(erro, inicio)
            if not trechos:
                return loop_passos.Decisao(
                    status="contexto_vazio",
                    erro="nenhum trecho de situação recuperado",
                    infraestrutura=True,
                    fatal=False,
                    tempo_segundos=time.perf_counter() - inicio,
                )
            conhecimento = trechos[0]["texto"]
            chunks = _chunks_json(trechos)
        elif modo == "irrelevante":
            conhecimento = TEXTO_IRRELEVANTE
        else:
            conhecimento = ""

        prompt = montar_prompt_v7(
            contexto.discos,
            contexto.estado,
            contexto.movimentos_legais,
            contexto.ultimo_disco_movido,
            conhecimento,
            contexto.rejeicao_anterior,
        )
        try:
            texto = chamar_ollama(
                prompt, temperatura=temperatura, seed=contexto.seed
            )
        except OllamaErro as erro:
            return loop_passos.Decisao(
                prompt=prompt,
                chunks=chunks,
                status=erro.status,
                erro=str(erro),
                infraestrutura=True,
                fatal=erro.fatal,
                tempo_segundos=time.perf_counter() - inicio,
            )
        return loop_passos.Decisao(
            resposta_bruta=texto,
            prompt=prompt,
            chunks=chunks,
            tempo_segundos=time.perf_counter() - inicio,
        )

    return politica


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


def _avaliar_escolha(estado, texto, legais, falhas_estado, estados_visitados):
    """Classifica a resposta do v6 sem alterar o estado recebido.

    Devolve (status, erro, novo_estado, rejeicao). O novo_estado só muda quando
    a escolha é legal, está na lista e não repete um estado já visitado.
    A rejeicao só é preenchida quando havia um movimento para recusar, para o
    prompt seguinte explicar ao modelo por que a escolha não valeu.
    """
    movimentos = validator.extrair_movimentos(texto)
    if not movimentos:
        return "formato_invalido", "nenhum movimento reconhecido", estado, None
    if len(movimentos) > 1:
        erro = f"{len(movimentos)} movimentos na resposta; apenas um é permitido"
        return "multiplos_movimentos", erro, estado, None

    origem, destino = movimentos[0]
    movimento = f"movimento {origem}->{destino}"
    chave = (_chave_estado(estado), movimentos[0])
    if chave in falhas_estado:
        erro = f"{movimento} já foi rejeitado neste estado"
        return "movimento_repetido", erro, estado, erro
    if movimentos[0] not in legais:
        falhas_estado.add(chave)
        erro = f"{movimento} não está na lista legal"
        return "fora_da_lista", erro, estado, erro

    aplicacao = validator.aplicar_sequencia(f"{origem}->{destino}", estado)
    if aplicacao.status != "ok":
        falhas_estado.add(chave)
        return "lance_ilegal", aplicacao.erro, estado, aplicacao.erro
    if _chave_estado(aplicacao.estado) in estados_visitados:
        falhas_estado.add(chave)
        erro = f"o {movimento} retorna a um estado já visitado"
        return "ciclo", erro, estado, erro
    return "ok", None, aplicacao.estado, None


def _tentativa_falha(tempo, movimentos, etapas_ok, respostas, valida=True):
    """Fecha uma tentativa sem acerto, guardando o que foi respondido."""
    return Tentativa(
        sucesso=False,
        valida=valida,
        tempo=tempo,
        movimentos=movimentos,
        etapas_ok=etapas_ok,
        resposta="\n".join(respostas) or None,
    )


def executar_tentativa_blocos(
    conn, execucao_id, discos, tentativa, seed, versao_prompt="v5a"
):
    """Resolve a torre com uma chamada por movimento e o estado carregado.

    v6/v6b recebem a lista legal calculada pelo Python e podem tentar de novo
    no mesmo estado (três tentativas). v5a/v5b recebem só o estado e o objetivo
    da etapa e param no primeiro erro. Só o v6 é global; o resto decompõe.
    """
    modo_legal = versao_prompt in ("v6", "v6b")
    if versao_prompt == "v6":
        blocos = [{"k": discos, "origem": "A", "destino": "C", "auxiliar": "B"}]
    else:
        blocos = decompor(discos)

    estado = validator.estado_inicial(discos)
    estados_visitados = {_chave_estado(estado)}
    alvo_final = list(range(discos, 0, -1))
    tempo_total = 0.0
    movimentos_total = 0
    etapas_ok = 0
    respostas = []

    for etapa, bloco in enumerate(blocos, start=1):
        plano_bloco = plano(
            bloco["k"], bloco["origem"], bloco["destino"], bloco["auxiliar"]
        )
        esperado = validator.aplicar(estado, plano_bloco)
        if versao_prompt == "v6":
            limite_etapa = 2 * len(plano_bloco)
        else:
            limite_etapa = len(plano_bloco) + 2
        feitos_etapa = 0
        chamadas_etapa = 0
        tentativas_estado = 0
        falhas_estado = set()
        rejeicao = None
        prompt = ""

        while estado != esperado and (
            feitos_etapa < limite_etapa
            if modo_legal
            else chamadas_etapa < limite_etapa
        ):
            legais = validator.movimentos_legais(estado) if modo_legal else None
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
                versao="v6" if modo_legal else versao_prompt,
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
                return _tentativa_falha(
                    tempo_total, movimentos_total, etapas_ok, respostas, valida=False
                )

            respostas.append(texto)
            tempo = time.perf_counter() - inicio
            tempo_total += tempo
            chamadas_etapa += 1

            if modo_legal:
                tentativas_estado += 1
                status, erro, proximo, nova_rejeicao = _avaliar_escolha(
                    estado, texto, legais, falhas_estado, estados_visitados
                )
                if nova_rejeicao:
                    rejeicao = nova_rejeicao
                movimentos_feitos = 1 if status == "ok" else 0
            else:
                aplicacao = aplicar_resposta_bloco(texto, estado)
                status, erro, proximo = (
                    aplicacao.status,
                    aplicacao.erro,
                    aplicacao.estado,
                )
                movimentos_feitos = len(aplicacao.movimentos)

            if status == "ok":
                estado = proximo
                estados_visitados.add(_chave_estado(estado))
                movimentos_total += movimentos_feitos
                feitos_etapa += movimentos_feitos
                tentativas_estado = 0
                falhas_estado = set()
                rejeicao = None
            else:
                if modo_legal and tentativas_estado >= 3:
                    status = "limite_tentativas"
                    erro = f"{erro}; limite de 3 tentativas para o mesmo estado"
                if not modo_legal:
                    # no v5 a resposta parcial já foi aplicada antes do erro
                    movimentos_total += movimentos_feitos
                    feitos_etapa += movimentos_feitos

            resolveu = status == "ok" and estado["C"] == alvo_final
            database.registrar_resultado(
                conn,
                execucao_id=execucao_id,
                modelo=config.MODELO,
                discos=discos,
                tentativa=tentativa,
                rodada=etapa,
                resolveu=resolveu,
                movimentos_feitos=movimentos_feitos,
                movimentos_minimos=2**discos - 1,
                erro=erro,
                tempo_segundos=tempo,
                status=status,
                prompt=prompt,
                resposta_bruta=texto,
                estado_final=json.dumps(proximo, ensure_ascii=False),
                chunks=None,
                temperatura=config.TEMPERATURA,
                seed=seed,
                usou_rag=False,
            )
            detalhe = f" | {erro}" if erro else ""
            print(
                f"  tentativa {tentativa} etapa {etapa}/{len(blocos)} "
                f"chamada {chamadas_etapa}: {status}{detalhe} | "
                f"{movimentos_feitos} movimento(s) | {tempo:.2f}s"
            )

            if status == "limite_tentativas" or (status != "ok" and not modo_legal):
                return _tentativa_falha(
                    tempo_total, movimentos_total, etapas_ok, respostas
                )
            if status == "ok":
                if estado == esperado:
                    etapas_ok += 1
                if resolveu:
                    return Tentativa(
                        True,
                        True,
                        tempo_total,
                        movimentos_total,
                        etapas_ok,
                        "\n".join(respostas),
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
            return _tentativa_falha(tempo_total, movimentos_total, etapas_ok, respostas)

        if estado["C"] == alvo_final:
            return Tentativa(
                True,
                True,
                tempo_total,
                movimentos_total,
                etapas_ok,
                "\n".join(respostas),
            )

    return _tentativa_falha(tempo_total, movimentos_total, etapas_ok, respostas)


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
    """Resumo secundário do runner: denominador = tentativas válidas.

    A análise primária do pré-registro é ITT, com denominador nominal e falha
    de infraestrutura contada como não acerto; ela é calculada por
    ``analise.py`` a partir da tabela ``resultados``. Este resumo continua
    sendo gravado no banco e não substitui a ITT.
    """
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


def aplicar_configuracoes(args):
    """Aplica --temperatura e --modelo ao config do processo.

    Devolve uma mensagem de erro, ou None quando está tudo certo.
    """
    temperatura = getattr(args, "temperatura", None)
    if temperatura is not None:
        if not 0.0 <= temperatura <= 2.0:
            return "temperatura deve ficar entre 0 e 2"
        config.TEMPERATURA = temperatura
    modelo = getattr(args, "modelo", None)
    if modelo:
        config.MODELO = modelo.strip()
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Laboratório Torre de Hanói com LLM local."
    )
    parser.add_argument(
        "--estrategia",
        choices=(
            "baseline",
            "rag",
            "blocos",
            "sorteio",
            "rag-passo",
            "sem-contexto",
            "irrelevante",
        ),
        required=True,
    )
    parser.add_argument("--discos", type=int, default=config.DISCOS_PADRAO)
    parser.add_argument("--repeticoes", type=int, default=config.REPETICOES_PADRAO)
    parser.add_argument("--seed-base", type=int, default=config.SEED_BASE)
    parser.add_argument(
        "--corpus",
        type=Path,
        default=None,
        help=(
            "Pasta com arquivos .md para o RAG legado (--estrategia rag); "
            "as condições v7 não aceitam --corpus."
        ),
    )
    parser.add_argument(
        "--prompt-versao",
        choices=("v5a", "v5b", "v6", "v6b"),
        default=config.VERSAO_PROMPT,
    )
    parser.add_argument(
        "--temperatura",
        type=float,
        default=None,
        help="Temperatura de amostragem (padrão: config.py, 0,5).",
    )
    parser.add_argument(
        "--modelo",
        default=None,
        help="Modelo do Ollama (padrão: config.py, qwen2.5:7b; use 3b para o medido).",
    )
    args = parser.parse_args(argv)

    erro_config = aplicar_configuracoes(args)
    if erro_config:
        print(f"ERRO: {erro_config}.")
        return 1

    if args.discos < 1 or args.repeticoes < 1:
        print("ERRO: discos e repetições devem ser maiores que zero.")
        return 1

    if args.estrategia in MODOS_V7 and args.corpus is not None:
        print(
            "ERRO: as condições v7 usam sempre knowledge/ (rag-passo) ou "
            "nenhum corpus (sem-contexto/irrelevante); remova --corpus "
            f"(--estrategia {args.estrategia})."
        )
        return 1

    usar_rag = args.estrategia == "rag"
    usar_busca_passo = args.estrategia == "rag-passo"
    usar_contexto = usar_rag or usar_busca_passo
    if usar_busca_passo:
        # O rag-passo usa sempre o corpus congelado; --corpus fica reservado ao
        # braço `rag` e ao cofre do Obsidian.
        pasta_corpus = config.PASTA_CONHECIMENTO
    else:
        pasta_corpus = (
            args.corpus.expanduser() if args.corpus else config.PASTA_CONHECIMENTO
        )
    if usar_rag and not pasta_corpus.is_dir():
        print(f"ERRO: corpus não encontrado: {pasta_corpus}")
        return 1
    if args.estrategia != "sorteio" and not verificar_modelos(usar_contexto):
        return 1

    try:
        conn = database.conectar()
    except mysql.connector.Error as erro:
        print(f"ERRO: não foi possível conectar ao MySQL: {erro}")
        print("Confira o .env e se o MySQL está rodando.")
        return 1

    try:
        database.criar_tabelas(conn)
        digest = obter_digest_modelo() if args.estrategia != "sorteio" else None
        contexto = None
        chunks = None
        rag_versao = None
        digest_embedding = None

        if usar_contexto:
            try:
                digest_embedding = rag.obter_digest_modelo(config.MODELO_EMBEDDING)
                if not digest_embedding:
                    raise RuntimeError(
                        f"digest de '{config.MODELO_EMBEDDING}' não encontrado"
                    )
                rag.indexar(
                    conn,
                    pasta_corpus,
                    config.MODELO_EMBEDDING,
                    digest_embedding,
                )
            except (
                requests.exceptions.RequestException,
                RuntimeError,
                TypeError,
            ) as erro:
                print(f"ERRO ao preparar o RAG: {erro}")
                return 1
            rag_versao = rag.versao_corpus(pasta_corpus)
            if usar_busca_passo:
                print(f"RAG: corpus {rag_versao} | {pasta_corpus}")

        if usar_rag:
            try:
                trechos = rag.buscar(
                    conn,
                    rag.pergunta_para_discos(args.discos),
                    config.MODELO_EMBEDDING,
                    pasta_corpus,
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
                print(f"ERRO: nenhum trecho recuperado em {pasta_corpus}.")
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
            print(
                f"RAG: {len(trechos)} trechos | corpus {rag_versao} | "
                f"{len(contexto)} caracteres | {pasta_corpus}"
            )
            for trecho in trechos:
                print(
                    f"  [{trecho.get('id')}] {trecho['documento']} | "
                    f"score={trecho['score']:.4f}"
                )

        if args.estrategia == "sorteio":
            prompt_versao = "sorteio"
            modelo_execucao = "sorteio"
        elif args.estrategia in MODOS_V7:
            prompt_versao = "v7"
            modelo_execucao = config.MODELO
        else:
            prompt_versao = args.prompt_versao
            modelo_execucao = config.MODELO

        execucao_id = database.criar_execucao(
            conn,
            modelo=modelo_execucao,
            discos=args.discos,
            repeticoes=args.repeticoes,
            modo=args.estrategia,
            modelo_digest=digest,
            prompt_versao=prompt_versao,
            rag_versao=rag_versao,
            embedding_digest=digest_embedding,
        )
        print(
            f"=== execução #{execucao_id} | {modelo_execucao} | "
            f"{args.discos} discos | estratégia {args.estrategia} | "
            f"prompt {prompt_versao} ==="
        )

        prompt_simples = None
        if args.estrategia == "baseline":
            prompt_simples = montar_prompt_base(args.discos, args.prompt_versao)
        elif usar_rag:
            prompt_simples = montar_prompt_rag(
                args.discos, contexto, args.prompt_versao
            )

        politica_v7 = None
        if args.estrategia in MODOS_V7:
            politica_v7 = criar_politica_v7(
                conn,
                args.estrategia,
                modelo_digest=digest_embedding,
            )

        tentativas = []
        for numero, seed in enumerate(
            config.seeds(args.repeticoes, args.seed_base), start=1
        ):
            print(f"\ntentativa {numero}/{args.repeticoes} | seed {seed}")
            try:
                if args.estrategia in MODOS_V7:
                    tentativa = loop_passos.executar_tentativa_passos(
                        conn,
                        execucao_id,
                        args.discos,
                        numero,
                        seed,
                        politica_v7,
                        modelo=config.MODELO,
                        temperatura=config.TEMPERATURA,
                    )
                elif args.estrategia == "sorteio":
                    tentativa = loop_passos.executar_tentativa_passos(
                        conn,
                        execucao_id,
                        args.discos,
                        numero,
                        seed,
                        loop_passos.criar_politica_sorteio(seed),
                        modelo="sorteio",
                        temperatura=None,
                    )
                elif args.estrategia == "blocos":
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
            except (OllamaErro, loop_passos.ErroPolitica) as erro:
                print(f"\nERRO FATAL: {erro}")
                tentativas.append(Tentativa(False, False, 0.0, 0))
                break
            tentativas.append(tentativa)

        resumo = resumir(
            args.estrategia,
            args.discos,
            tentativas,
            repeticoes=args.repeticoes,
            versao_prompt=prompt_versao,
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
