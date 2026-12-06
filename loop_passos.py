"""Loop compartilhado de decisão passo a passo e controle por sorteio.

O loop é a base da estratégia `rag-passo` (prompt `v7`, subtarefa 3) e do
controle `sorteio`. Ele mantém o estado verdadeiro no Python, pede **um**
movimento por decisão, valida a escolha, aplica no máximo um movimento,
detecta ciclos e grava cada decisão em `resultados`.

Interface da política (o ponto de injeção do INTEGRADOR)
--------------------------------------------------------

Uma política é qualquer callable ``politica(contexto) -> Decisao``. O loop
chama a política uma vez por decisão (movimento), com um `ContextoPasso`
imutável (o dicionário de estado é uma cópia; a política deve tratá-lo como
somente leitura) e espera uma `Decisao` com o texto bruto da resposta em
`resposta_bruta`. O loop faz o parsing com `validator.extrair_movimentos`,
confere a lista legal, aplica, detecta ciclo e registra. A política não deve
alterar o estado nem aplicar movimentos.

Para a busca do `rag-passo`, a política deve montar o prompt `v7`, chamar o
Ollama e devolver ``Decisao(resposta_bruta=texto, prompt=prompt,
chunks=chunks_json, tempo_segundos=...)``. Falhas de infraestrutura viram
``Decisao(status=..., erro=..., infraestrutura=True, fatal=...)`` ou uma
`ErroPolitica`. O loop grava a falha e encerra a tentativa; se `fatal` for
verdadeiro, propaga a exceção.

O controle `sorteio` usa `criar_politica_sorteio(seed)`: escolhe
uniformemente entre ``contexto.movimentos_legais`` com um `random.Random`
semeado pela seed da tentativa. Ele não chama o Ollama e grava
``chunks=NULL``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass
from typing import Callable

import config
import database
import validator

MAX_TENTATIVAS_ESTADO = 3


class ErroPolitica(Exception):
    """Falha de infraestrutura ou de contrato levantada pela política."""

    def __init__(self, mensagem, status="erro_politica", fatal=False):
        super().__init__(mensagem)
        self.status = status
        self.fatal = fatal


@dataclass(frozen=True)
class ContextoPasso:
    """Estado e histórico vistos pela política antes de uma decisão.

    `tentativa_estado` vai de 1 a 3 e indica qual tentativa para o estado
    atual está sendo pedida. `ultimo_disco_movido` é o disco do último
    movimento aplicado (None no início). `historico` contém apenas os
    movimentos aplicados, na ordem. `rejeicao_anterior` explica por que a
    decisão anterior foi recusada, para a política poder repetir o aviso no
    prompt; é None quando a decisão anterior foi aceita ou no início.
    """

    discos: int
    estado: dict[str, list[int]]
    movimentos_legais: tuple[tuple[str, str], ...]
    movimentos_feitos: int
    limite_movimentos: int
    ultimo_disco_movido: int | None
    tentativa_estado: int
    seed: int
    historico: tuple[tuple[str, str], ...]
    rejeicao_anterior: str | None = None


@dataclass(frozen=True)
class Decisao:
    """Resposta de uma política para uma única tentativa de movimento.

    `resposta_bruta` é o texto que o loop vai parsear. `prompt` e `chunks`
    são gravados como vieram (None no sorteio). `tempo_segundos` é o tempo
    da chamada ao modelo, quando houver. `infraestrutura=True` marca falha
    de infraestrutura; nesse caso o loop grava e encerra a tentativa, sem
    tratar o texto como jogada.
    """

    resposta_bruta: str | None = None
    prompt: str | None = None
    chunks: str | None = None
    status: str = "ok"
    erro: str | None = None
    infraestrutura: bool = False
    fatal: bool = False
    tempo_segundos: float = 0.0


@dataclass(frozen=True)
class TentativaPassos:
    """Resultado agregado de uma tentativa do loop compartilhado."""

    sucesso: bool
    valida: bool
    tempo: float
    movimentos: int
    etapas_ok: int = 0
    resposta: str | None = None


Politica = Callable[[ContextoPasso], Decisao]


def _chave_estado(estado):
    return tuple((pino, tuple(estado[pino])) for pino in validator.PINOS)


def _texto_historico(historico):
    if not historico:
        return None
    return "\n".join(f"{origem}->{destino}" for origem, destino in historico)


def _registrar(conn, **parametros):
    if conn is not None:
        database.registrar_resultado(conn, **parametros)


def _log(verbose, mensagem):
    if verbose:
        print(mensagem)


def executar_tentativa_passos(
    conn,
    execucao_id,
    discos,
    tentativa,
    seed,
    politica: Politica,
    *,
    modelo=config.MODELO,
    temperatura=None,
    limite_movimentos=None,
    verbose=True,
):
    """Executa uma tentativa com uma decisão injetável por movimento.

    Regras fixas (não configuráveis pela política): um movimento aplicado por
    decisão aceita; limite global de ``2 * (2**discos - 1)`` movimentos
    aplicados; no máximo três tentativas para o mesmo estado; ciclo (voltar a
    um estado já visitado) é rejeitado sem alterar o estado; `resolveu` só é
    verdadeiro na linha que fecha a torre em C.

    `conn=None` desliga a gravação (usado na simulação local). Para a
    medição real, passe a conexão MySQL e `execucao_id`.
    """
    if discos < 1:
        raise ValueError("discos deve ser maior que zero")
    if limite_movimentos is None:
        limite_movimentos = 2 * (2**discos - 1)
    if limite_movimentos < 1:
        raise ValueError("limite_movimentos deve ser maior que zero")

    estado = validator.estado_inicial(discos)
    alvo_final = list(range(discos, 0, -1))
    estados_visitados = {_chave_estado(estado)}
    falhas_estado = set()
    tentativas_estado = 0
    rejeicao = None
    historico = []
    decisoes = 0
    movimentos_total = 0
    tempo_total = 0.0
    ultimo_disco = None
    ultimo_prompt = None
    ultima_resposta = None

    while True:
        if estado["C"] == alvo_final:
            _log(
                verbose,
                f"  tentativa {tentativa}: OK | {movimentos_total} movimentos",
            )
            return TentativaPassos(
                sucesso=True,
                valida=True,
                tempo=tempo_total,
                movimentos=movimentos_total,
                etapas_ok=0,
                resposta=_texto_historico(historico),
            )

        if movimentos_total >= limite_movimentos:
            erro = (
                f"limite de {limite_movimentos} movimentos aplicados sem "
                "fechar a torre"
            )
            _registrar(
                conn,
                execucao_id=execucao_id,
                modelo=modelo,
                discos=discos,
                tentativa=tentativa,
                rodada=1,
                resolveu=False,
                movimentos_feitos=0,
                movimentos_minimos=2**discos - 1,
                erro=erro,
                tempo_segundos=0.0,
                status="torre_incompleta",
                prompt=ultimo_prompt,
                resposta_bruta=ultima_resposta,
                estado_final=json.dumps(estado, ensure_ascii=False),
                chunks=None,
                temperatura=temperatura,
                seed=seed,
                usou_rag=False,
            )
            _log(verbose, f"  tentativa {tentativa}: torre_incompleta | {erro}")
            return TentativaPassos(
                sucesso=False,
                valida=True,
                tempo=tempo_total,
                movimentos=movimentos_total,
                etapas_ok=0,
                resposta=_texto_historico(historico),
            )

        legais = tuple(validator.movimentos_legais(estado))
        contexto = ContextoPasso(
            discos=discos,
            estado=validator.copiar_estado(estado),
            movimentos_legais=legais,
            movimentos_feitos=movimentos_total,
            limite_movimentos=limite_movimentos,
            ultimo_disco_movido=ultimo_disco,
            tentativa_estado=tentativas_estado + 1,
            seed=seed,
            historico=tuple(historico),
            rejeicao_anterior=rejeicao,
        )

        try:
            decisao = politica(contexto)
        except ErroPolitica as erro:
            _registrar_falha_politica(
                conn,
                execucao_id,
                discos,
                tentativa,
                modelo,
                temperatura,
                seed,
                estado,
                erro,
            )
            _log(
                verbose,
                f"  tentativa {tentativa}: {erro.status} ({erro})",
            )
            if erro.fatal:
                raise
            return TentativaPassos(
                sucesso=False,
                valida=False,
                tempo=tempo_total,
                movimentos=movimentos_total,
                etapas_ok=0,
                resposta=_texto_historico(historico),
            )

        if not isinstance(decisao, Decisao):
            raise TypeError("a política deve devolver uma Decisao")

        tempo_total += float(decisao.tempo_segundos or 0.0)
        texto = decisao.resposta_bruta
        ultimo_prompt = decisao.prompt
        ultima_resposta = texto
        decisoes += 1

        if decisao.infraestrutura:
            status = decisao.status
            if status == "ok":
                status = "erro_politica"
            erro = decisao.erro or "falha de infraestrutura na política"
            _registrar(
                conn,
                execucao_id=execucao_id,
                modelo=modelo,
                discos=discos,
                tentativa=tentativa,
                rodada=1,
                resolveu=False,
                movimentos_feitos=0,
                movimentos_minimos=2**discos - 1,
                erro=erro,
                tempo_segundos=decisao.tempo_segundos,
                status=status,
                prompt=decisao.prompt,
                resposta_bruta=texto,
                estado_final=json.dumps(estado, ensure_ascii=False),
                chunks=decisao.chunks,
                temperatura=temperatura,
                seed=seed,
                usou_rag=bool(decisao.chunks),
            )
            _log(verbose, f"  tentativa {tentativa}: {status} ({erro})")
            if decisao.fatal:
                raise ErroPolitica(erro, status=status, fatal=True)
            return TentativaPassos(
                sucesso=False,
                valida=False,
                tempo=tempo_total,
                movimentos=movimentos_total,
                etapas_ok=0,
                resposta=_texto_historico(historico),
            )

        movimentos = validator.extrair_movimentos(texto or "")
        proximo = estado
        disco_movido = None
        if not movimentos:
            status = "formato_invalido"
            erro = "nenhum movimento reconhecido"
        elif len(movimentos) > 1:
            status = "multiplos_movimentos"
            erro = f"{len(movimentos)} movimentos na resposta; apenas um é permitido"
        else:
            origem, destino = movimentos[0]
            movimento = f"movimento {origem}->{destino}"
            chave = (_chave_estado(estado), movimentos[0])
            if chave in falhas_estado:
                status = "movimento_repetido"
                erro = f"{movimento} já foi rejeitado neste estado"
            elif movimentos[0] not in legais:
                falhas_estado.add(chave)
                status = "fora_da_lista"
                erro = f"{movimento} não está na lista legal"
            else:
                aplicacao = validator.aplicar_sequencia(
                    f"{origem}->{destino}", estado
                )
                if aplicacao.status != "ok":
                    falhas_estado.add(chave)
                    status = "lance_ilegal"
                    erro = aplicacao.erro
                elif _chave_estado(aplicacao.estado) in estados_visitados:
                    falhas_estado.add(chave)
                    status = "ciclo"
                    erro = f"o {movimento} retorna a um estado já visitado"
                else:
                    status = "ok"
                    erro = None
                    proximo = aplicacao.estado
                    disco_movido = estado[origem][-1]

        if status == "ok":
            estado = proximo
            estados_visitados.add(_chave_estado(estado))
            movimentos_total += 1
            historico.append(movimentos[0])
            ultimo_disco = disco_movido
            tentativas_estado = 0
            falhas_estado = set()
            rejeicao = None
            movimentos_feitos = 1
        else:
            tentativas_estado += 1
            movimentos_feitos = 0
            if tentativas_estado >= MAX_TENTATIVAS_ESTADO:
                status = "limite_tentativas"
                erro = (
                    f"{erro}; limite de {MAX_TENTATIVAS_ESTADO} "
                    "tentativas para o mesmo estado"
                )
            rejeicao = erro

        resolveu = status == "ok" and estado["C"] == alvo_final
        _registrar(
            conn,
            execucao_id=execucao_id,
            modelo=modelo,
            discos=discos,
            tentativa=tentativa,
            rodada=1,
            resolveu=resolveu,
            movimentos_feitos=movimentos_feitos,
            movimentos_minimos=2**discos - 1,
            erro=erro,
            tempo_segundos=decisao.tempo_segundos,
            status=status,
            prompt=decisao.prompt,
            resposta_bruta=texto,
            estado_final=json.dumps(estado, ensure_ascii=False),
            chunks=decisao.chunks,
            temperatura=temperatura,
            seed=seed,
            usou_rag=bool(decisao.chunks),
        )
        detalhe = f" | {erro}" if erro else ""
        _log(
            verbose,
            f"  tentativa {tentativa} decisão {decisoes}: "
            f"{status}{detalhe} | {movimentos_feitos} movimento(s)",
        )

        if status == "limite_tentativas":
            return TentativaPassos(
                sucesso=False,
                valida=True,
                tempo=tempo_total,
                movimentos=movimentos_total,
                etapas_ok=0,
                resposta=_texto_historico(historico),
            )

        if resolveu:
            return TentativaPassos(
                sucesso=True,
                valida=True,
                tempo=tempo_total,
                movimentos=movimentos_total,
                etapas_ok=0,
                resposta=_texto_historico(historico),
            )


def _registrar_falha_politica(
    conn,
    execucao_id,
    discos,
    tentativa,
    modelo,
    temperatura,
    seed,
    estado,
    erro,
):
    _registrar(
        conn,
        execucao_id=execucao_id,
        modelo=modelo,
        discos=discos,
        tentativa=tentativa,
        rodada=1,
        resolveu=False,
        movimentos_feitos=0,
        movimentos_minimos=2**discos - 1,
        erro=str(erro),
        tempo_segundos=0.0,
        status=erro.status,
        prompt=None,
        resposta_bruta=None,
        estado_final=json.dumps(estado, ensure_ascii=False),
        chunks=None,
        temperatura=temperatura,
        seed=seed,
        usou_rag=False,
    )


def criar_politica_sorteio(seed):
    """Cria uma política que sorteia uniformemente entre os movimentos legais.

    O `random.Random` é criado uma vez por tentativa; a mesma seed produz a
    mesma sequência de decisões. A política não consulta o modelo.
    """
    rng = random.Random(seed)

    def politica(contexto):
        if not contexto.movimentos_legais:
            raise ErroPolitica(
                "nenhum movimento legal no estado",
                status="sem_movimentos",
            )
        origem, destino = rng.choice(contexto.movimentos_legais)
        return Decisao(resposta_bruta=f"{origem}->{destino}")

    return politica


def intervalo_wilson(acertos, total, z=1.96):
    """Intervalo de confiança de Wilson, em percentual."""
    if total <= 0:
        return 0.0, 0.0
    proporcao = acertos / total
    denominador = 1 + z * z / total
    centro = (proporcao + z * z / (2 * total)) / denominador
    margem = (
        z
        * math.sqrt(
            proporcao * (1 - proporcao) / total + z * z / (4 * total * total)
        )
        / denominador
    )
    return max(0.0, centro - margem) * 100, min(1.0, centro + margem) * 100


def simular_sorteio(discos, episodios=10000, seed_base=50000):
    """Simula o controle por sorteio sem modelo, banco ou corpus."""
    if episodios < 1:
        raise ValueError("episodios deve ser maior que zero")
    acertos = 0
    movimentos_acertos = []
    for indice in range(episodios):
        seed = seed_base + indice
        tentativa = executar_tentativa_passos(
            None,
            None,
            discos,
            indice + 1,
            seed,
            criar_politica_sorteio(seed),
            modelo="sorteio",
            temperatura=None,
            verbose=False,
        )
        if tentativa.sucesso:
            acertos += 1
            movimentos_acertos.append(tentativa.movimentos)
    inferior, superior = intervalo_wilson(acertos, episodios)
    return {
        "discos": discos,
        "episodios": episodios,
        "acertos": acertos,
        "taxa": acertos / episodios * 100,
        "ic_inf": inferior,
        "ic_sup": superior,
        "movimentos_medios_acertos": (
            sum(movimentos_acertos) / len(movimentos_acertos)
            if movimentos_acertos
            else 0.0
        ),
        "seed_base": seed_base,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Simulação local do controle sorteio (sem modelo)."
    )
    parser.add_argument("--simular", action="store_true")
    parser.add_argument("--discos", type=int, nargs="+", default=[3, 4])
    parser.add_argument("--episodios", type=int, default=10000)
    parser.add_argument("--seed-base", type=int, default=50000)
    args = parser.parse_args(argv)
    if not args.simular:
        parser.error("use --simular para rodar a simulação")
    for discos in args.discos:
        resultado = simular_sorteio(
            discos, episodios=args.episodios, seed_base=args.seed_base
        )
        print(json.dumps(resultado, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
