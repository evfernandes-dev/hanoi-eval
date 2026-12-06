"""RAG v2: corpus com metadados de situação, recuperação top-1 restrita.

Não altera hanoi_eval.py, validator.py, loop_passos.py nem a decisão do jogo.
A tabela nova (rag_trechos_v2) é criada se não existir; nada é apagado.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path

import requests

import config

VERSAO_DIVISAO = "v2"
MAX_CARACTERES_TRECHO = 700
TABELA = "rag_trechos_v2"
PASTA_CORPUS = Path(__file__).resolve().parent / "rag_v2" / "corpus"

FRONTMATTER = re.compile(r"\A\ufeff?---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|\Z)", re.DOTALL)


def _listar_markdown(pasta):
    for raiz, subpastas, arquivos in os.walk(pasta):
        subpastas[:] = sorted(n for n in subpastas if not n.startswith("."))
        for nome in sorted(arquivos):
            if nome.lower().endswith(".md"):
                yield os.path.join(raiz, nome)


def _frontmatter(texto):
    achado = FRONTMATTER.match(texto or "")
    if not achado:
        return {}, texto
    meta = {}
    for linha in achado.group(1).splitlines():
        if ":" not in linha:
            continue
        chave, valor = linha.split(":", 1)
        meta[chave.strip().lower()] = valor.strip()
    return meta, texto[achado.end():]


def dividir_em_trechos(texto, max_caracteres=MAX_CARACTERES_TRECHO):
    secoes = re.split(r"(?m)(?=^#{1,6}\s+)", texto)
    trechos = []
    for secao in secoes:
        secao = secao.strip()
        if not secao:
            continue
        linhas = [linha for linha in secao.splitlines() if linha.strip()]
        if len(linhas) == 1 and linhas[0].lstrip().startswith("#"):
            continue
        if len(secao) <= max_caracteres:
            trechos.append(secao)
            continue
        blocos = [b.strip() for b in re.split(r"\n\s*\n", secao) if b.strip()]
        atual = ""
        for bloco in blocos:
            if len(bloco) > max_caracteres:
                if atual:
                    trechos.append(atual)
                    atual = ""
                trechos.extend(
                    bloco[i : i + max_caracteres]
                    for i in range(0, len(bloco), max_caracteres)
                )
            elif atual and len(atual) + len(bloco) + 2 > max_caracteres:
                trechos.append(atual)
                atual = bloco
            else:
                atual = (atual + "\n\n" + bloco).strip()
        if atual:
            trechos.append(atual)
    return trechos


def calcular_hash(texto):
    return hashlib.sha256(f"{VERSAO_DIVISAO}\n{texto}".encode("utf-8")).hexdigest()


def carregar_documentos(pasta):
    documentos = []
    if not os.path.isdir(pasta):
        return documentos
    for caminho in _listar_markdown(pasta):
        with open(caminho, "r", encoding="utf-8") as arquivo:
            bruto = arquivo.read()
        meta, corpo = _frontmatter(bruto)
        trechos = dividir_em_trechos(corpo)
        if not trechos:
            continue
        documentos.append(
            {
                "documento": os.path.relpath(caminho, pasta).replace(os.sep, "/"),
                "id": meta.get("id", ""),
                "situacao": meta.get("situacao", "geral"),
                "tipo": meta.get("tipo", "contexto"),
                "discos": meta.get("discos", ""),
                "hash": calcular_hash(bruto.strip()),
                "trechos": trechos,
            }
        )
    return documentos


def obter_embedding(texto, modelo_embedding):
    resposta = requests.post(
        config.OLLAMA_EMBED_URL,
        json={"model": modelo_embedding, "input": texto},
        timeout=config.TIMEOUT_EMBEDDING,
    )
    resposta.raise_for_status()
    dados = resposta.json()
    embeddings = dados.get("embeddings") if isinstance(dados, dict) else None
    if not isinstance(embeddings, list) or not embeddings:
        raise RuntimeError("O Ollama não retornou embeddings válidos.")
    return embeddings[0]


def similaridade_cosseno(a, b):
    if not a or not b or len(a) != len(b):
        return 0.0
    produto = math.fsum(x * y for x, y in zip(a, b))
    norma_a = math.sqrt(math.fsum(x * x for x in a))
    norma_b = math.sqrt(math.fsum(y * y for y in b))
    if norma_a == 0 or norma_b == 0:
        return 0.0
    return produto / (norma_a * norma_b)


def criar_tabela(conn):
    cursor = conn.cursor()
    try:
        cursor.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {TABELA} (
                id INT AUTO_INCREMENT PRIMARY KEY,
                documento VARCHAR(255) NOT NULL,
                doc_id VARCHAR(40) NOT NULL,
                situacao VARCHAR(30) NOT NULL,
                tipo VARCHAR(20) NOT NULL,
                discos VARCHAR(10) NOT NULL DEFAULT '',
                hash_documento CHAR(64) NOT NULL,
                ordem INT NOT NULL,
                texto TEXT NOT NULL,
                embedding LONGTEXT NOT NULL,
                modelo_embedding VARCHAR(100) NOT NULL,
                modelo_digest VARCHAR(100) NOT NULL DEFAULT '',
                criado_em DATETIME NOT NULL,
                UNIQUE KEY uniq_trecho (
                    documento, hash_documento, ordem,
                    modelo_embedding, modelo_digest
                )
            ) CHARACTER SET utf8mb4
            """
        )
        conn.commit()
    finally:
        cursor.close()


def indexar(conn, pasta, modelo_embedding, modelo_digest=""):
    criar_tabela(conn)
    digest = modelo_digest or ""
    for doc in carregar_documentos(pasta):
        cursor = conn.cursor()
        try:
            cursor.execute(
                f"""
                SELECT COUNT(*) FROM {TABELA}
                WHERE documento = %s AND hash_documento = %s
                  AND modelo_embedding = %s AND modelo_digest = %s
                """,
                (doc["documento"], doc["hash"], modelo_embedding, digest),
            )
            existentes = cursor.fetchone()[0]
        finally:
            cursor.close()
        if existentes:
            print(f"RAGv2: {doc['documento']} já indexado ({existentes} trechos).")
            continue
        vetores = [
            obter_embedding(trecho, modelo_embedding) for trecho in doc["trechos"]
        ]
        cursor = conn.cursor()
        try:
            for ordem, (trecho, vetor) in enumerate(
                zip(doc["trechos"], vetores), start=1
            ):
                cursor.execute(
                    f"""
                    INSERT INTO {TABELA}
                        (documento, doc_id, situacao, tipo, discos,
                         hash_documento, ordem, texto, embedding,
                         modelo_embedding, modelo_digest, criado_em)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())
                    """,
                    (
                        doc["documento"],
                        doc["id"],
                        doc["situacao"],
                        doc["tipo"],
                        doc["discos"],
                        doc["hash"],
                        ordem,
                        trecho,
                        json.dumps(vetor),
                        modelo_embedding,
                        digest,
                    ),
                )
            conn.commit()
        finally:
            cursor.close()
        print(f"RAGv2: {doc['documento']} indexado.")


def situacao_de(ultimo_disco_movido):
    if ultimo_disco_movido is None:
        return "S0"
    if ultimo_disco_movido == 1:
        return "S1"
    return "S2"


def _estado_texto(estado):
    return " ".join(
        f"{pino}=[{','.join(str(d) for d in estado.get(pino, []))}]"
        for pino in ("A", "B", "C")
    )


def _legais_texto(legais):
    if not legais:
        return "nenhum"
    partes = []
    for movimento in legais:
        if isinstance(movimento, str):
            partes.append(movimento)
        else:
            partes.append(f"{movimento[0]}->{movimento[1]}")
    return ", ".join(partes)


def _cabecalho(situacao, ultimo):
    if situacao == "S0":
        return "Situação S0: nenhum disco foi movido."
    if situacao == "S1":
        return "Situação S1: o disco 1 foi o último movido."
    return (
        "Situação S2: um disco maior que 1 foi o último movido; "
        f"o último foi o disco {ultimo}."
    )


def montar_consulta(
    discos,
    estado,
    ultimo_disco_movido,
    movimentos_legais,
    incluir_estado=True,
    incluir_legais=True,
):
    situacao = situacao_de(ultimo_disco_movido)
    paridade = "ímpar" if discos % 2 else "par"
    ultimo = (
        "nenhum"
        if ultimo_disco_movido is None
        else f"disco {ultimo_disco_movido}"
    )
    linhas = [
        _cabecalho(situacao, ultimo_disco_movido),
        f"Total de discos: {discos} (total {paridade}).",
        f"Último disco movido: {ultimo}.",
    ]
    if incluir_estado:
        linhas.append(f"Estado atual: {_estado_texto(estado)}.")
    if incluir_legais:
        linhas.append(f"Movimentos legais: {_legais_texto(movimentos_legais)}.")
    linhas.append(f"Regra aplicável à situação {situacao}.")
    return "\n".join(linhas)


def buscar(
    conn,
    consulta,
    situacao,
    discos,
    modelo_embedding=None,
    modelo_digest=None,
    limite=1,
    pasta=None,
):
    modelo = modelo_embedding or config.MODELO_EMBEDDING
    corpus = Path(pasta) if pasta is not None else PASTA_CORPUS
    hashes_atuais = {
        (doc["documento"], doc["hash"]) for doc in carregar_documentos(corpus)
    }
    vetor = obter_embedding(consulta, modelo)
    sql = f"""
        SELECT id, documento, hash_documento, doc_id, situacao, tipo, discos,
               texto, embedding
        FROM {TABELA}
        WHERE modelo_embedding = %s
    """
    parametros = [modelo]
    if modelo_digest is not None:
        sql += " AND modelo_digest = %s"
        parametros.append(modelo_digest)
    cursor = conn.cursor()
    try:
        cursor.execute(sql, tuple(parametros))
        linhas = cursor.fetchall()
    finally:
        cursor.close()

    pontuados = []
    for (
        id_trecho,
        documento,
        hash_documento,
        doc_id,
        sit,
        tipo,
        discos_doc,
        texto,
        embedding,
    ) in linhas:
        if (documento, hash_documento) not in hashes_atuais:
            continue
        if discos_doc and str(discos_doc) != str(discos):
            continue
        situacoes = [s.strip() for s in (sit or "").split(",") if s.strip()]
        exata = situacao in situacoes
        geral = "geral" in situacoes
        if not exata and not geral:
            continue
        pontuados.append(
            {
                "id": id_trecho,
                "documento": documento,
                "doc_id": doc_id,
                "situacao": sit,
                "tipo": tipo,
                "exata": exata,
                "texto": texto,
                "score": similaridade_cosseno(vetor, json.loads(embedding)),
            }
        )

    # Precisão: regra exata > qualquer exato > geral.
    grupos = [
        [p for p in pontuados if p["exata"] and p["tipo"] == "regra"],
        [p for p in pontuados if p["exata"]],
        [p for p in pontuados if not p["exata"]],
    ]
    for grupo in grupos:
        if grupo:
            grupo.sort(key=lambda item: item["score"], reverse=True)
            return grupo[:limite]
    return []


def buscar_situacao(
    conn,
    *,
    discos,
    estado,
    ultimo_disco_movido,
    movimentos_legais,
    limite=1,
    modelo_embedding=None,
    modelo_digest=None,
    pasta=None,
):
    situacao = situacao_de(ultimo_disco_movido)
    consulta = montar_consulta(
        discos, estado, ultimo_disco_movido, movimentos_legais
    )
    return buscar(
        conn,
        consulta,
        situacao,
        discos,
        modelo_embedding=modelo_embedding,
        modelo_digest=modelo_digest,
        limite=limite,
        pasta=pasta,
    )


def montar_contexto(trechos):
    return "\n\n".join(
        f"[{trecho.get('doc_id') or trecho['documento']}] {trecho['texto']}"
        for trecho in trechos
    )


def versao_corpus(pasta):
    documentos = carregar_documentos(pasta)
    if not documentos:
        return "vazio"
    base = "\n".join(f"{doc['documento']}:{doc['hash']}" for doc in documentos)
    return "k" + hashlib.sha256(base.encode("utf-8")).hexdigest()[:8]
