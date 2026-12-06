"""RAG simples: documentos markdown, embeddings do Ollama e busca por cosseno."""

import hashlib
import json
import math
import os
import re

import requests

import config

VERSAO_DIVISAO = "v2"
MAX_CARACTERES_TRECHO = 700

SITUACAO_INICIO = "inicio"
SITUACAO_DISCO_1 = "disco_1"
SITUACAO_OUTRO_DISCO = "outro_disco"

DOCUMENTO_SITUACAO_INICIO = "situacao_inicio.md"
DOCUMENTO_SITUACAO_DISCO_1 = "situacao_disco_1.md"
DOCUMENTO_SITUACAO_OUTRO_DISCO = "situacao_outro_disco.md"

DOCUMENTO_POR_SITUACAO = {
    SITUACAO_INICIO: DOCUMENTO_SITUACAO_INICIO,
    SITUACAO_DISCO_1: DOCUMENTO_SITUACAO_DISCO_1,
    SITUACAO_OUTRO_DISCO: DOCUMENTO_SITUACAO_OUTRO_DISCO,
}
SITUACAO_POR_DOCUMENTO = {
    documento: situacao for situacao, documento in DOCUMENTO_POR_SITUACAO.items()
}
DOCUMENTOS_SITUACAO = tuple(DOCUMENTO_POR_SITUACAO.values())

DISCOS_SECAO = re.compile(r"(?im)^#{1,6}\s+.*?\bpara\s+mover\s+(\d+)\s+discos\b")
DISCOS_EXPLICITO = re.compile(
    r"\b(?:mover|mova|resolver)\s+(\d+)\s+discos\b", re.IGNORECASE
)
DECOMPOSICAO_CONCRETA = re.compile(
    r"(?im)^\s*(?:[-*]\s*)?passo\s+1\s*:\s*mover\s+\d+\s+discos\b"
)
FRONTMATTER = re.compile(r"\A\ufeff?---\s*\r?\n.*?\r?\n---\s*(?:\r?\n|\Z)", re.DOTALL)
WIKILINK = re.compile(r"(?<!!)\[\[([^\]\|#]+)(?:#[^\]\|]+)?(?:\|([^\]]+))?\]\]")


def normalizar_markdown(texto):
    """Remove frontmatter e troca wikilinks do Obsidian pelo texto visível."""
    sem_frontmatter = FRONTMATTER.sub("", texto or "")
    return WIKILINK.sub(
        lambda achado: (achado.group(2) or achado.group(1)).strip(),
        sem_frontmatter,
    )


def _listar_arquivos_markdown(pasta):
    """Percorre a pasta recursivamente, ignorando diretórios ocultos."""
    for raiz, subpastas, arquivos in os.walk(pasta):
        subpastas[:] = sorted(nome for nome in subpastas if not nome.startswith("."))
        for nome in sorted(arquivos):
            if nome.lower().endswith(".md"):
                yield os.path.join(raiz, nome)


def discos_do_trecho(texto):
    """Devolve o N de um trecho dedicado a um número específico de discos."""
    achado = DISCOS_SECAO.search(texto or "")
    if achado:
        return int(achado.group(1))
    numeros = {int(numero) for numero in DISCOS_EXPLICITO.findall(texto or "")}
    if len(numeros) == 1:
        return numeros.pop()
    return None


def decomposicao_concreta(texto):
    """Indica se o trecho traz um plano concreto de blocos, não a regra geral."""
    return bool(DECOMPOSICAO_CONCRETA.search(texto or ""))


def calcular_hash(texto):
    """Hash que identifica o conteúdo e a versão da divisão em trechos."""
    conteudo = f"{VERSAO_DIVISAO}\n{texto}"
    return hashlib.sha256(conteudo.encode("utf-8")).hexdigest()


def carregar_documentos(pasta):
    """Lê os .md da pasta (inclusive subpastas) e devolve nome, hash e trechos."""
    documentos = []
    if not os.path.isdir(pasta):
        return documentos
    for caminho in _listar_arquivos_markdown(pasta):
        with open(caminho, "r", encoding="utf-8") as arquivo:
            texto = normalizar_markdown(arquivo.read())
        trechos = dividir_em_trechos(texto)
        if not trechos:
            continue
        nome = os.path.relpath(caminho, pasta).replace(os.sep, "/")
        documentos.append(
            {
                "documento": nome,
                "hash": calcular_hash(texto),
                "trechos": trechos,
            }
        )
    return documentos


def dividir_em_trechos(texto, max_caracteres=MAX_CARACTERES_TRECHO):
    """Divide por seções Markdown para não separar título e conteúdo."""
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
        else:
            trechos.extend(_dividir_secao_longa(secao, max_caracteres))
    return trechos


def _dividir_secao_longa(secao, max_caracteres):
    blocos = [bloco.strip() for bloco in re.split(r"\n\s*\n", secao) if bloco.strip()]
    trechos = []
    atual = ""
    for bloco in blocos:
        if len(bloco) > max_caracteres:
            if atual:
                trechos.append(atual)
                atual = ""
            for inicio in range(0, len(bloco), max_caracteres):
                trechos.append(bloco[inicio : inicio + max_caracteres])
            continue
        if atual and len(atual) + len(bloco) + 2 > max_caracteres:
            trechos.append(atual)
            atual = bloco
        else:
            atual = (atual + "\n\n" + bloco).strip()
    if atual:
        trechos.append(atual)
    return trechos


def obter_embedding(texto, modelo_embedding):
    """Gera o embedding de um texto usando o endpoint /api/embed do Ollama."""
    resposta = requests.post(
        config.OLLAMA_EMBED_URL,
        json={"model": modelo_embedding, "input": texto},
        timeout=config.TIMEOUT_EMBEDDING,
    )
    resposta.raise_for_status()
    try:
        dados = resposta.json()
    except ValueError as erro:
        raise RuntimeError(
            "O Ollama retornou JSON inválido ao gerar embedding."
        ) from erro
    embeddings = dados.get("embeddings") if isinstance(dados, dict) else None
    if not isinstance(embeddings, list) or not embeddings:
        raise RuntimeError("O Ollama não retornou embeddings válidos.")
    return embeddings[0]


def modelo_instalado(modelo):
    """Verifica se um modelo está instalado, sem baixar nada."""
    resposta = requests.get(config.OLLAMA_TAGS_URL, timeout=10)
    resposta.raise_for_status()
    try:
        dados = resposta.json()
    except ValueError as erro:
        raise RuntimeError(
            "O Ollama retornou JSON inválido ao listar modelos."
        ) from erro
    modelos = dados.get("models") if isinstance(dados, dict) else None
    if not isinstance(modelos, list):
        raise TypeError("O Ollama não retornou a lista de modelos.")
    nomes = [item.get("name", "") for item in modelos if isinstance(item, dict)]
    alvo = modelo.strip()
    if alvo in nomes:
        return True
    if ":" in alvo:
        return False
    return any(nome.split(":")[0] == alvo for nome in nomes)


def obter_digest_modelo(modelo):
    """Busca o digest exato de um modelo no /api/tags do Ollama."""
    try:
        resposta = requests.get(config.OLLAMA_TAGS_URL, timeout=10)
        resposta.raise_for_status()
        dados = resposta.json()
    except (requests.exceptions.RequestException, ValueError) as erro:
        raise RuntimeError(
            f"não foi possível obter o digest de '{modelo}': {erro}"
        ) from erro

    modelos = dados.get("models")
    if not isinstance(modelos, list):
        raise TypeError("O Ollama não retornou a lista de modelos.")

    alvo = modelo.strip()
    for item in modelos:
        if isinstance(item, dict) and alvo in (
            item.get("name"),
            item.get("model"),
        ):
            return item.get("digest")
    if ":" not in alvo:
        for item in modelos:
            if not isinstance(item, dict):
                continue
            nome = item.get("name") or item.get("model") or ""
            if nome.split(":")[0] == alvo:
                return item.get("digest")
    return None


def indexar(conn, pasta, modelo_embedding, modelo_digest=""):
    """Indexa no MySQL apenas os documentos ainda não indexados."""
    digest = modelo_digest or ""
    for doc in carregar_documentos(pasta):
        cursor = conn.cursor()
        try:
            cursor.execute(
                """
                SELECT COUNT(*) FROM rag_trechos
                WHERE documento = %s AND hash_documento = %s
                  AND modelo_embedding = %s AND modelo_digest = %s
                """,
                (doc["documento"], doc["hash"], modelo_embedding, digest),
            )
            existentes = cursor.fetchone()[0]
        finally:
            cursor.close()

        if existentes:
            print(f"RAG: {doc['documento']} já indexado ({existentes} trechos).")
            continue

        print(f"RAG: indexando {doc['documento']} ({len(doc['trechos'])} trechos)...")
        vetores = [
            obter_embedding(trecho, modelo_embedding) for trecho in doc["trechos"]
        ]

        cursor = conn.cursor()
        try:
            for ordem, (trecho, vetor) in enumerate(
                zip(doc["trechos"], vetores), start=1
            ):
                cursor.execute(
                    """
                    INSERT INTO rag_trechos
                        (documento, hash_documento, modelo_embedding,
                         modelo_digest, ordem, texto, embedding, criado_em)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, NOW())
                    """,
                    (
                        doc["documento"],
                        doc["hash"],
                        modelo_embedding,
                        digest,
                        ordem,
                        trecho,
                        json.dumps(vetor),
                    ),
                )
            conn.commit()
        finally:
            cursor.close()
        print(f"RAG: {doc['documento']} indexado.")


def similaridade_cosseno(a, b):
    """Similaridade de cosseno entre dois vetores."""
    if not a or not b or len(a) != len(b):
        return 0.0
    produto = math.fsum(x * y for x, y in zip(a, b))
    norma_a = math.sqrt(math.fsum(x * x for x in a))
    norma_b = math.sqrt(math.fsum(y * y for y in b))
    if norma_a == 0 or norma_b == 0:
        return 0.0
    return produto / (norma_a * norma_b)


def ranquear(
    consulta_vetor,
    trechos,
    limite,
    discos=None,
    max_por_documento=None,
    excluir_decomposicao=True,
    documentos=None,
):
    """Ordena por similaridade, filtrando discos e limitando por documento."""
    permitidos = set(documentos) if documentos is not None else None
    pontuados = []
    for trecho in trechos:
        texto = trecho.get("texto", "")
        if permitidos is not None and trecho.get("documento") not in permitidos:
            continue
        if discos is not None:
            especifico = discos_do_trecho(texto)
            if especifico is not None and especifico != discos:
                continue
        if excluir_decomposicao and decomposicao_concreta(texto):
            continue
        vetor = json.loads(trecho["embedding"])
        pontuados.append(
            {
                **trecho,
                "score": similaridade_cosseno(consulta_vetor, vetor),
            }
        )
    pontuados.sort(key=lambda item: item["score"], reverse=True)

    selecionados = []
    por_documento = {}
    for item in pontuados:
        if len(selecionados) >= limite:
            break
        documento = item.get("documento")
        if max_por_documento and documento is not None:
            usados = por_documento.get(documento, 0)
            if usados >= max_por_documento:
                continue
            por_documento[documento] = usados + 1
        selecionados.append(item)
    return selecionados


def buscar(
    conn,
    pergunta,
    modelo_embedding,
    pasta,
    limite=3,
    discos=None,
    max_por_documento=None,
    modelo_digest=None,
    documentos=None,
):
    """Gera o embedding da pergunta e busca os trechos mais parecidos."""
    documentos_atuais = carregar_documentos(pasta)
    hashes_atuais = {
        (doc["documento"], doc["hash"]) for doc in documentos_atuais
    }
    consulta_vetor = obter_embedding(pergunta, modelo_embedding)

    sql = """
        SELECT id, documento, hash_documento, texto, embedding
        FROM rag_trechos
        WHERE modelo_embedding = %s
    """
    parametros = [modelo_embedding]
    if modelo_digest is not None:
        sql += " AND modelo_digest = %s"
        parametros.append(modelo_digest)

    cursor = conn.cursor()
    try:
        cursor.execute(sql, tuple(parametros))
        linhas = [
            {
                "id": id_trecho,
                "documento": documento,
                "texto": texto,
                "embedding": embedding,
            }
            for id_trecho, documento, hash_documento, texto, embedding in cursor.fetchall()
            if (documento, hash_documento) in hashes_atuais
        ]
    finally:
        cursor.close()

    if not linhas:
        return []
    return ranquear(
        consulta_vetor,
        linhas,
        limite,
        discos=discos,
        max_por_documento=max_por_documento,
        documentos=documentos,
    )


def situacao_esperada(ultimo_disco_movido):
    """Classifica a situação: início, disco 1 por último, ou outro disco."""
    if ultimo_disco_movido is None:
        return SITUACAO_INICIO
    if ultimo_disco_movido == 1:
        return SITUACAO_DISCO_1
    return SITUACAO_OUTRO_DISCO


def documento_da_situacao(situacao):
    """Nome do arquivo do corpus que responde a uma situação."""
    try:
        return DOCUMENTO_POR_SITUACAO[situacao]
    except KeyError:
        raise ValueError(f"situação desconhecida: {situacao!r}") from None


def situacao_do_documento(documento):
    """Situação associada a um documento do corpus (ou None)."""
    return SITUACAO_POR_DOCUMENTO.get(documento)


def _formatar_estado(estado):
    return " ".join(
        f"{pino}=[{','.join(str(disco) for disco in estado.get(pino, []))}]"
        for pino in ("A", "B", "C")
    )


def _formatar_movimentos(movimentos_legais):
    partes = []
    for movimento in movimentos_legais or ():
        if isinstance(movimento, str):
            partes.append(movimento)
        else:
            origem, destino = movimento
            partes.append(f"{origem}->{destino}")
    return ", ".join(partes) if partes else "nenhum"


def _cabecalho_situacao(ultimo_disco_movido):
    if ultimo_disco_movido is None:
        return "Situação inicial: nenhum disco foi movido."
    if ultimo_disco_movido == 1:
        return "Situação do disco pequeno: o disco 1 acabou de se mover."
    return (
        "Situação do disco grande: um disco 2, 3 ou 4 acabou de se mover; "
        f"o último foi o disco {ultimo_disco_movido}."
    )


def montar_texto_situacao(discos, estado, ultimo_disco_movido, movimentos_legais):
    """Monta a consulta textual da situação atual, sem escolher a jogada.

    O texto repete apenas o que o loop já sabe: número de discos e paridade,
    estado, movimentos legais e último disco movido. Não calcula, filtra nem
    sugere o próximo movimento. O cabeçalho abre e fecha a consulta para
    ancorar a situação no mesmo vocabulário do trecho correspondente.
    """
    if discos < 1:
        raise ValueError("discos deve ser maior que zero")
    paridade = "ímpar" if discos % 2 else "par"
    cabecalho = _cabecalho_situacao(ultimo_disco_movido)
    if ultimo_disco_movido is None:
        ultimo = "nenhum"
    elif ultimo_disco_movido == 1:
        ultimo = "disco 1"
    else:
        ultimo = f"disco {ultimo_disco_movido}"
    return (
        f"{cabecalho}\n"
        f"Total de discos: {discos} (total {paridade}).\n"
        f"Estado atual: {_formatar_estado(estado)}.\n"
        f"Movimentos legais: {_formatar_movimentos(movimentos_legais)}.\n"
        f"Último disco movido: {ultimo}.\n"
        f"{cabecalho}"
    )


def buscar_situacao(
    conn,
    *,
    discos,
    estado,
    ultimo_disco_movido,
    movimentos_legais,
    limite=1,
    modelo_digest=None,
    modelo_embedding=None,
    pasta=None,
):
    """Busca o trecho da situação atual, restrito ao corpus de situações.

    Usa o mesmo índice e a mesma busca por cosseno de `buscar`; o filtro por
    `documentos` impede que as regras gerais compitam com os trechos de
    situação. `buscar` já descarta trechos de versões antigas pelo hash do
    documento atual, então apenas o corpus congelado é recuperado.
    """
    if limite < 1:
        raise ValueError("limite deve ser maior que zero")
    texto = montar_texto_situacao(
        discos, estado, ultimo_disco_movido, movimentos_legais
    )
    trechos = buscar(
        conn,
        texto,
        modelo_embedding or config.MODELO_EMBEDDING,
        str(pasta or config.PASTA_CONHECIMENTO),
        limite=limite,
        documentos=DOCUMENTOS_SITUACAO,
        modelo_digest=modelo_digest,
    )
    return [
        {
            "id": trecho.get("id"),
            "documento": trecho["documento"],
            "texto": trecho["texto"],
            "score": trecho["score"],
        }
        for trecho in trechos
    ]


def montar_contexto(trechos):
    """Monta o texto que será colocado no prompt do modelo."""
    return "\n\n".join(
        f"[{numero}] {trecho['texto']}"
        for numero, trecho in enumerate(trechos, start=1)
    )


def versao_corpus(pasta):
    """Versão curta e reproduzível do corpus (cabe em VARCHAR(10))."""
    documentos = carregar_documentos(pasta)
    if not documentos:
        return "vazio"
    base = "\n".join(f"{doc['documento']}:{doc['hash']}" for doc in documentos)
    return "k" + hashlib.sha256(base.encode("utf-8")).hexdigest()[:8]


def pergunta_para_discos(discos, origem="A", destino="C", auxiliar="B"):
    return (
        f"mover {discos} discos da haste {origem} para a haste {destino} "
        f"usando {auxiliar} como auxiliar"
    )
