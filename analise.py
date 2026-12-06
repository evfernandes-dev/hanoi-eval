"""Análise primária ITT (intenção de tratar) das execuções do pré-registro.

Uso:
    python analise.py --execucoes ID1,ID2,ID3[,ID4] --discos N --n 30

A análise primária do pré-registro usa o denominador nominal (``n``): cada
seed/tentativa vale como não acerto quando não tem linha em ``resultados`` ou
quando sofreu falha de infraestrutura. A taxa sobre tentativas válidas é
secundária e é reportada ao lado, com denominador menor.

O script lê apenas o MySQL (tabelas ``execucoes`` e ``resultados``), a
biblioteca padrão e ``estatistica.py``. Ele não chama o Ollama, não indexa
corpus e não escreve no banco. ``hanoi_eval.resumir`` continua existindo como
resumo secundário da execução; a análise primária é esta.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass

import mysql.connector

import database
import estatistica

# Status que o loop/política tratam como falha de infraestrutura (tentativa
# inválida). `contexto_vazio` entra aqui porque `criar_politica_v7` encerra a
# tentativa como `infraestrutura=True`; `erro_politica`/`sem_movimentos` vêm de
# `ErroPolitica` no loop e também deixam a tentativa inválida.
STATUS_INFRAESTRUTURA = frozenset(
    {
        "timeout",
        "erro_ollama",
        "erro_embedding",
        "http_erro",
        "modelo_ausente",
        "contexto_vazio",
        "erro_politica",
        "sem_movimentos",
    }
)

# Ordem estável do relatório; status desconhecido é acrescentado no fim.
STATUS_CONHECIDOS = (
    "ok",
    "torre_incompleta",
    "lance_ilegal",
    "formato_invalido",
    "multiplos_movimentos",
    "fora_da_lista",
    "movimento_repetido",
    "ciclo",
    "limite_tentativas",
    "timeout",
    "erro_ollama",
    "erro_embedding",
    "http_erro",
    "modelo_ausente",
    "contexto_vazio",
    "erro_politica",
    "sem_movimentos",
)

MODO_EXPERIMENTAL = "rag-passo"
MODOS_CONTROLE = ("sem-contexto", "irrelevante")
MODO_SORTEIO = "sorteio"


class ErroAnalise(ValueError):
    """Dados ausentes ou inconsistentes para a análise."""


def _valor(linha, campo, padrao=None):
    """Lê um campo de uma linha dict (MySQL) ou de um objeto qualquer."""
    if isinstance(linha, Mapping):
        return linha.get(campo, padrao)
    return getattr(linha, campo, padrao)


def _id_da_linha(linha):
    valor = _valor(linha, "id")
    try:
        return int(valor)
    except (TypeError, ValueError):
        return 0


def _status_da_linha(linha):
    status = _valor(linha, "status")
    if status is None:
        return "desconhecido"
    status = str(status).strip()
    return status or "desconhecido"


def _agrupar_por_tentativa(linhas, n):
    """Agrupa as linhas por tentativa (1..n), recusando dados fora do intervalo.

    A ordem dentro do grupo é a ordem de ``id`` (ordem de gravação), o que
    preserva a sequência das decisões ao juntar as respostas brutas.
    """
    if not isinstance(n, int) or n < 1:
        raise ErroAnalise("n nominal deve ser um inteiro maior que zero")
    grupos = {numero: [] for numero in range(1, n + 1)}
    for linha in linhas:
        tentativa = _valor(linha, "tentativa")
        try:
            numero = int(tentativa)
        except (TypeError, ValueError) as erro:
            raise ErroAnalise(
                f"tentativa inválida em resultado: {tentativa!r}"
            ) from erro
        if numero not in grupos:
            raise ErroAnalise(
                f"tentativa {numero} fora do intervalo 1..{n}; "
                "confira --n e a execução"
            )
        grupos[numero].append(linha)
    for grupo in grupos.values():
        grupo.sort(key=_id_da_linha)
    return grupos


def _tem_falha_infraestrutura(grupo):
    return any(_status_da_linha(linha) in STATUS_INFRAESTRUTURA for linha in grupo)


def _acerto_do_grupo(grupo):
    """Aplica a regra ITT a uma tentativa: MAX(resolveu) e sem falha de infra.

    Uma tentativa sem linha nunca é acerto. Se houver qualquer linha de falha
    de infraestrutura, a tentativa também não é acerto (a falha encerra a
    tentativa no loop; dados mistos são tratados de forma conservadora).
    """
    if not grupo or _tem_falha_infraestrutura(grupo):
        return False
    return any(bool(_valor(linha, "resolveu")) for linha in grupo)


def acertos_por_tentativa(linhas, n):
    """Acerto ITT de cada tentativa 1..n, aplicando MAX(resolveu).

    Tentativa sem linha, com falha de infraestrutura ou apenas com erros
    normais devolve ``False``. O denominador implícito é sempre ``n``.
    """
    grupos = _agrupar_por_tentativa(linhas, n)
    return {numero: _acerto_do_grupo(grupo) for numero, grupo in grupos.items()}


def contar_status(linhas):
    """Conta linhas por status, incluindo tipos conhecidos com zero."""
    contagem = {status: 0 for status in STATUS_CONHECIDOS}
    for linha in linhas:
        status = _status_da_linha(linha)
        contagem[status] = contagem.get(status, 0) + 1
    return contagem


def _resposta_da_tentativa(grupo):
    """Resposta bruta da tentativa: respostas não vazias, na ordem de gravação.

    A regra de "respostas brutas distintas" usa esta concatenação por
    tentativa. ``None`` e textos vazios são omitidos; quebras de linha são
    normalizadas para ``\\n`` e as pontas são removidas.
    """
    partes = []
    for linha in grupo:
        texto = _valor(linha, "resposta_bruta")
        if texto is None:
            continue
        texto = str(texto).replace("\r\n", "\n").replace("\r", "\n").strip()
        if texto:
            partes.append(texto)
    return "\n".join(partes) if partes else None


def respostas_brutas_distintas(linhas, n):
    """Conta respostas brutas distintas entre as tentativas válidas.

    Devolve ``(distintas, tentativas_com_resposta)``. Uma tentativa inválida
    (sem linha ou com falha de infraestrutura) fica fora, como no ``n``
    efetivo de ``hanoi_eval.resumir``. A resposta de uma tentativa é a
    concatenação das respostas brutas não vazias, na ordem de gravação.
    """
    grupos = _agrupar_por_tentativa(linhas, n)
    respostas = [
        resposta
        for grupo in grupos.values()
        if grupo and not _tem_falha_infraestrutura(grupo)
        for resposta in [_resposta_da_tentativa(grupo)]
        if resposta is not None
    ]
    return len(set(respostas)), len(respostas)


def intervalo_wilson(acertos, total, z=1.96):
    """IC95% de Wilson em percentual, igual ao de ``hanoi_eval`` e do loop."""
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


@dataclass(frozen=True)
class ResumoITT:
    """Resumo de uma execução: ITT primária e taxa válida secundária."""

    n_nominal: int
    n_registradas: int
    acertos_itt: int
    taxa_itt: float
    ic_inf: float
    ic_sup: float
    n_validas: int
    acertos_validos: int
    taxa_valida: float
    ic_valido_inf: float
    ic_valido_sup: float
    distintas: int
    tentativas_com_resposta: int
    status: dict[str, int]


def resumir_itt(linhas, n):
    """Calcula o resumo ITT de uma execução a partir das linhas de resultados.

    Função pura: não conhece o banco nem o runner. O denominador primário é
    sempre ``n``; ``n_validas`` (tentativas com ao menos uma linha e sem falha
    de infraestrutura) serve apenas à taxa secundária.
    """
    grupos = _agrupar_por_tentativa(linhas, n)
    acertos = {numero: _acerto_do_grupo(grupo) for numero, grupo in grupos.items()}
    validas = {
        numero
        for numero, grupo in grupos.items()
        if grupo and not _tem_falha_infraestrutura(grupo)
    }
    n_registradas = sum(1 for grupo in grupos.values() if grupo)
    acertos_itt = sum(acertos.values())
    n_validas = len(validas)
    acertos_validos = sum(1 for numero in validas if acertos[numero])
    distintas, com_resposta = respostas_brutas_distintas(linhas, n)
    ic_inf, ic_sup = intervalo_wilson(acertos_itt, n)
    if n_validas:
        ic_valido_inf, ic_valido_sup = intervalo_wilson(acertos_validos, n_validas)
    else:
        ic_valido_inf, ic_valido_sup = 0.0, 0.0
    return ResumoITT(
        n_nominal=n,
        n_registradas=n_registradas,
        acertos_itt=acertos_itt,
        taxa_itt=acertos_itt / n,
        ic_inf=ic_inf,
        ic_sup=ic_sup,
        n_validas=n_validas,
        acertos_validos=acertos_validos,
        taxa_valida=(acertos_validos / n_validas) if n_validas else 0.0,
        ic_valido_inf=ic_valido_inf,
        ic_valido_sup=ic_valido_sup,
        distintas=distintas,
        tentativas_com_resposta=com_resposta,
        status=contar_status(linhas),
    )


def seeds_por_tentativa(linhas, n):
    """Seed de cada tentativa (1..n); levanta erro se houver mais de uma.

    A seed é a unidade pareada do pré-registro. Tentativa sem linha ou sem
    seed fica com ``None``; a comparação exige todas preenchidas.
    """
    grupos = _agrupar_por_tentativa(linhas, n)
    seeds = {}
    for numero, grupo in grupos.items():
        valores = set()
        for linha in grupo:
            valor = _valor(linha, "seed")
            if valor is None:
                continue
            try:
                valores.add(int(valor))
            except (TypeError, ValueError) as erro:
                raise ErroAnalise(
                    f"seed inválida na tentativa {numero}: {valor!r}"
                ) from erro
        if len(valores) > 1:
            raise ErroAnalise(
                f"tentativa {numero} tem seeds diferentes: {sorted(valores)}"
            )
        seeds[numero] = next(iter(valores)) if valores else None
    return seeds


@dataclass(frozen=True)
class Comparacao:
    """McNemar unilateral de A contra B, pareado pela seed."""

    n: int
    b: int
    c: int
    p: float
    seeds: tuple[int, ...]


def comparar_pareado(linhas_a, n_a, linhas_b, n_b):
    """Compara A > B com McNemar exato, pareando as tentativas pela seed.

    Recusa ``n`` diferente, seed ausente em alguma tentativa, seeds repetidas
    ou conjuntos de seeds diferentes. Pares concordantes não entram em ``b``
    e ``c``; ``b`` conta A acerta/B erra e ``c`` conta A erra/B acerta.
    """
    if n_a != n_b:
        raise ErroAnalise(f"n diferente: {n_a} != {n_b}")
    if n_a < 1:
        raise ErroAnalise("n deve ser maior que zero")
    acertos_a = acertos_por_tentativa(linhas_a, n_a)
    acertos_b = acertos_por_tentativa(linhas_b, n_b)
    seeds_a = seeds_por_tentativa(linhas_a, n_a)
    seeds_b = seeds_por_tentativa(linhas_b, n_b)

    faltando_a = [numero for numero, seed in seeds_a.items() if seed is None]
    faltando_b = [numero for numero, seed in seeds_b.items() if seed is None]
    if faltando_a or faltando_b:
        raise ErroAnalise(
            "seed ausente em tentativa sem linha ou sem seed "
            f"(A: {faltando_a or 'nenhuma'}; B: {faltando_b or 'nenhuma'}); "
            "não é possível parear"
        )

    mapa_a = {}
    mapa_b = {}
    for numero, seed in seeds_a.items():
        if seed in mapa_a:
            raise ErroAnalise(f"seed {seed} repetida nas tentativas de A")
        mapa_a[seed] = (numero, acertos_a[numero])
    for numero, seed in seeds_b.items():
        if seed in mapa_b:
            raise ErroAnalise(f"seed {seed} repetida nas tentativas de B")
        mapa_b[seed] = (numero, acertos_b[numero])

    if set(mapa_a) != set(mapa_b):
        apenas_a = sorted(set(mapa_a) - set(mapa_b))
        apenas_b = sorted(set(mapa_b) - set(mapa_a))
        raise ErroAnalise(
            "seeds diferentes entre as execuções; a comparação pareada exige "
            f"a mesma base de seed (só em A: {apenas_a}; só em B: {apenas_b})"
        )

    ordenadas = sorted(mapa_a)
    for seed in ordenadas:
        if mapa_a[seed][0] != mapa_b[seed][0]:
            raise ErroAnalise(
                f"seed {seed} está na tentativa {mapa_a[seed][0]} em A e "
                f"{mapa_b[seed][0]} em B; pareamento inconsistente"
            )

    pares = [(mapa_a[seed][1], mapa_b[seed][1]) for seed in ordenadas]
    resultado = estatistica.mcnemar_pareado(pares)
    return Comparacao(
        n=len(pares),
        b=resultado.b,
        c=resultado.c,
        p=resultado.p,
        seeds=tuple(ordenadas),
    )


def _pct(valor):
    """Formata um percentual com uma casa decimal no padrão pt-BR."""
    return f"{valor:.1f}%".replace(".", ",")


def formatar_execucao(execucao, resumo):
    """Relatório legível de uma execução (ITT primária + válida secundária)."""
    execucao_id = int(execucao["id"])
    modo = execucao["modo"]
    prompt = execucao["prompt_versao"]
    discos = int(execucao["discos"])
    sem_linha = resumo.n_nominal - resumo.n_registradas
    com_infra = resumo.n_registradas - resumo.n_validas
    status = ", ".join(
        f"{nome}={quantidade}"
        for nome, quantidade in resumo.status.items()
        if quantidade
    )
    if not status:
        status = "sem decisões registradas"
    zerados = ", ".join(
        nome for nome, quantidade in resumo.status.items() if not quantidade
    )
    linhas = [
        (
            f"Execução #{execucao_id} | modo={modo} | prompt={prompt} | "
            f"discos={discos} | n={resumo.n_nominal}"
        ),
        (
            f"  ITT (primária): {resumo.acertos_itt}/{resumo.n_nominal} = "
            f"{_pct(resumo.taxa_itt * 100)} | IC95% Wilson: "
            f"[{_pct(resumo.ic_inf)}; {_pct(resumo.ic_sup)}]"
        ),
        (
            f"  Válidas (secundária): {resumo.acertos_validos}/{resumo.n_validas} = "
            f"{_pct(resumo.taxa_valida * 100)} | IC95% Wilson: "
            f"[{_pct(resumo.ic_valido_inf)}; {_pct(resumo.ic_valido_sup)}] | "
            "exclui falha de infraestrutura"
        ),
        (
            f"  Tentativas: {resumo.n_registradas}/{resumo.n_nominal} registradas | "
            f"válidas={resumo.n_validas} | sem linha={sem_linha} | "
            f"com falha de infraestrutura={com_infra}"
        ),
        (
            f"  Respostas brutas distintas: {resumo.distintas} de "
            f"{resumo.tentativas_com_resposta} tentativas válidas com resposta"
        ),
        f"  Status por decisão: {status}",
    ]
    if zerados:
        linhas.append(f"  Status sem ocorrência: {zerados}")
    return "\n".join(linhas)


def formatar_comparacao(execucao_a, execucao_b, comparacao):
    """Relatório legível de uma comparação McNemar pareada por seed."""
    return (
        f"{execucao_a['modo']} (#{int(execucao_a['id'])}) vs "
        f"{execucao_b['modo']} (#{int(execucao_b['id'])}): "
        f"n={comparacao.n} | b={comparacao.b} | c={comparacao.c} | "
        f"p={comparacao.p:.6f} (McNemar exato unilateral, pareado por seed)"
    )


def _parse_ids(texto):
    ids = []
    for pedaco in str(texto).split(","):
        pedaco = pedaco.strip()
        if not pedaco:
            raise ErroAnalise(f"--execucoes inválido: {texto!r}")
        try:
            execucao_id = int(pedaco)
        except ValueError as erro:
            raise ErroAnalise(
                f"--execucoes inválido: {pedaco!r} não é um ID inteiro"
            ) from erro
        if execucao_id < 1:
            raise ErroAnalise(f"--execucoes inválido: ID {execucao_id}")
        if execucao_id in ids:
            raise ErroAnalise(f"--execucoes repete o ID {execucao_id}")
        ids.append(execucao_id)
    if not ids:
        raise ErroAnalise("--execucoes exige ao menos um ID")
    return ids


def carregar_execucoes(conn, ids):
    """Lê as execuções pedidas, preservando a ordem da CLI."""
    marcadores = ", ".join(["%s"] * len(ids))
    cursor = conn.cursor(dictionary=True)
    try:
        cursor.execute(
            f"""
            SELECT id, modo, prompt_versao, discos, repeticoes, modelo,
                   rag_versao
            FROM execucoes
            WHERE id IN ({marcadores})
            """,
            tuple(ids),
        )
        linhas = cursor.fetchall()
    finally:
        cursor.close()

    por_id = {int(linha["id"]): linha for linha in linhas}
    faltando = [execucao_id for execucao_id in ids if execucao_id not in por_id]
    if faltando:
        raise ErroAnalise(f"execução(ões) não encontrada(s): {faltando}")
    return [por_id[execucao_id] for execucao_id in ids]


def carregar_resultados(conn, execucao_id):
    """Lê as linhas de resultados de uma execução, na ordem de gravação."""
    cursor = conn.cursor(dictionary=True)
    try:
        cursor.execute(
            """
            SELECT id, tentativa, resolveu, status, seed, resposta_bruta
            FROM resultados
            WHERE execucao_id = %s
            ORDER BY id
            """,
            (execucao_id,),
        )
        return cursor.fetchall()
    finally:
        cursor.close()


def _validar_execucoes(execucoes, discos, n):
    vistos = {}
    for execucao in execucoes:
        execucao_id = int(execucao["id"])
        if int(execucao["discos"]) != discos:
            raise ErroAnalise(
                f"execução #{execucao_id} tem discos={execucao['discos']}; "
                f"--discos {discos} não confere"
            )
        if int(execucao["repeticoes"]) != n:
            raise ErroAnalise(
                f"execução #{execucao_id} tem repeticoes={execucao['repeticoes']}; "
                f"--n {n} não confere (a ITT usa o n nominal do pré-registro)"
            )
        modo = execucao["modo"]
        if modo in vistos:
            raise ErroAnalise(
                f"mais de uma execução com modo '{modo}' "
                f"(#{vistos[modo]} e #{execucao_id}); passe uma por condição"
            )
        vistos[modo] = execucao_id


def _imprimir_relatorio(execucoes, resultados, discos, n):
    print("=== Análise primária ITT ===")
    print(f"Discos: {discos} | n nominal por execução: {n}")
    print(
        "Primária: denominador = n nominal; tentativa sem linha ou com falha "
        "de infraestrutura conta como não acerto."
    )
    print(
        "Secundária: denominador = tentativas válidas (sem falha de "
        "infraestrutura); não é a análise primária."
    )
    print(
        "Respostas brutas distintas: por tentativa válida, concatenação das "
        "respostas não vazias na ordem de gravação."
    )

    for execucao in execucoes:
        resumo = resumir_itt(resultados[int(execucao["id"])], n)
        print()
        print(formatar_execucao(execucao, resumo))

    print()
    print("Comparações (McNemar exato unilateral, pareado por seed):")
    print(
        "Regra: mesma seed nas duas execuções; b = A acerta e B erra; "
        "c = A erra e B acerta; pares concordantes não entram."
    )
    por_modo = {execucao["modo"]: execucao for execucao in execucoes}
    falhou = False
    if MODO_EXPERIMENTAL not in por_modo:
        print("  rag-passo ausente; nenhum McNemar calculado.")
    else:
        execucao_a = por_modo[MODO_EXPERIMENTAL]
        comparacoes = 0
        for modo_controle in MODOS_CONTROLE:
            execucao_b = por_modo.get(modo_controle)
            if execucao_b is None:
                continue
            try:
                comparacao = comparar_pareado(
                    resultados[int(execucao_a["id"])],
                    n,
                    resultados[int(execucao_b["id"])],
                    n,
                )
            except ErroAnalise as erro:
                print(
                    f"  ERRO em {execucao_a['modo']} vs {modo_controle}: {erro}"
                )
                falhou = True
                continue
            print("  " + formatar_comparacao(execucao_a, execucao_b, comparacao))
            comparacoes += 1
        if not comparacoes and not falhou:
            print("  nenhum controle (sem-contexto/irrelevante) informado.")

    if MODO_SORTEIO in por_modo:
        print(
            "  sorteio: apenas descritivo (taxa reportada acima); "
            "não entra no McNemar."
        )
    return 1 if falhou else 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Análise primária ITT de execuções do pré-registro "
            "(somente MySQL, sem Ollama)."
        )
    )
    parser.add_argument(
        "--execucoes",
        required=True,
        help="IDs explícitos, separados por vírgula (ex.: 88,89,90).",
    )
    parser.add_argument("--discos", type=int, required=True)
    parser.add_argument(
        "--n",
        type=int,
        required=True,
        help="n nominal do pré-registro; exige execucoes.repeticoes == n.",
    )
    args = parser.parse_args(argv)

    if args.discos < 1:
        print("ERRO: --discos deve ser maior que zero.")
        return 1
    if args.n < 1:
        print("ERRO: --n deve ser maior que zero.")
        return 1
    try:
        ids = _parse_ids(args.execucoes)
    except ErroAnalise as erro:
        print(f"ERRO: {erro}")
        return 1

    try:
        conn = database.conectar()
    except mysql.connector.Error as erro:
        print(f"ERRO: não foi possível conectar ao MySQL: {erro}")
        print("Confira o .env e se o MySQL está rodando.")
        return 1

    try:
        try:
            execucoes = carregar_execucoes(conn, ids)
            _validar_execucoes(execucoes, args.discos, args.n)
            resultados = {
                int(execucao["id"]): carregar_resultados(
                    conn, int(execucao["id"])
                )
                for execucao in execucoes
            }
        except ErroAnalise as erro:
            print(f"ERRO: {erro}")
            return 1
    finally:
        conn.close()

    try:
        return _imprimir_relatorio(
            execucoes, resultados, args.discos, args.n
        )
    except ErroAnalise as erro:
        print(f"ERRO: {erro}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
