# RAG v2 — pacote completo
## Contexto
Torre de Hanói, 3 discos, qwen2.5:7b no Ollama (CPU), nomic-embed-text, MySQL.
O jogo usa RAG por passo: a cada jogada recupera a regra da situação (S0/S1/S2),mostra estado, movimentos legais e último disco, e o modelo escolhe um movimento.O Python valida, aplica, rejeita ciclo e permite 3 recusas por estado.O problema: o modelo não completa a torre; erra a escolha em S1/S2.
## Resultados medidos
- Recuperação da regra: 7/7 estados (top-1 correto).
- v9 por estado (3b): C=33/70, D=12/70, BC=41/70; S1/S3/S5 = 0/10 em todos.
- experimento B (exemplos de situação, 7b): A=7/21, B=7/21, C=5/21; doc certo 21/21.
- Jogo v2: falha por 'fora da lista' ou 'ciclo' após 3 recusas.
## Corpus

---
### conclusao.md

```markdown
---
id: C-FIM
situacao: geral
tipo: contexto
discos: 3
---
# Conclusão

A partida termina quando todos os discos estão em C, na ordem correta, com o menor no topo.

O mínimo para 3 discos é 7 movimentos. Uma solução com mais movimentos pode ser válida, mas não é ótima.

Pare somente quando C=[3,2,1] e A e B estiverem vazios.
```

---
### erros.md

```markdown
---
id: C-ERR
situacao: geral
tipo: erro
discos: 3
---
# Erros de interpretação

1. "Caso contrário" sem a condição anterior: cada trecho deve dizer a situação em que vale.
2. "Disco 4" em um jogo de 3 discos: os discos são 1, 2 e 3.
3. "Primeira haste do ciclo": o ciclo não tem primeira haste; use o próximo pino a partir do pino atual.
4. Mover o disco 1 duas vezes seguidas: em S1 o disco 1 fica parado.
5. Ler A=[3,2] como topo 3: a lista vai da base para o topo; o topo é o último.
6. Misturar o ciclo ímpar com o par.
```

---
### fundamentos.md

```markdown
---
id: C-FUND
situacao: geral
tipo: contexto
discos: 3
---
# Fundamentos

A Torre de Hanói tem três hastes: A, B e C. No início, os 3 discos estão em A, do maior para o menor, com o disco 1 no topo. O objetivo é levar todos para C na mesma ordem.

Movimento legal: mover o disco do topo de uma haste para uma haste vazia ou para o topo de um disco maior. Um disco por vez. Notação: X->Y.

Estado: as listas vão da base para o topo; em A=[3,2], o topo é o 2.
```

---
### paridade.md

```markdown
---
id: C-PAR
situacao: S0,S2
tipo: contexto
discos: 3
---
# Paridade

O sentido do ciclo do disco 1 depende do total de discos.
Ímpar: A->C, C->B, B->A.
Par: A->B, B->C, C->A.

Use o ciclo do total atual. Com 3 discos, use o ciclo ímpar. Não misture os dois ciclos na mesma partida.
```

---
### regra_s0_s2_ciclo.md

```markdown
---
id: R-S0-S2
situacao: S0,S2
tipo: regra
discos: 3
---
# Regra S0 e S2: mover o disco 1 no ciclo

Aplica-se em S0 e S2.

Mova o disco 1 para o próximo pino do ciclo.
Total ímpar: A->C, C->B, B->A.
Total par: A->B, B->C, C->A.
Com 3 discos (ímpar), o ciclo é A->C, C->B, B->A.

O destino é sempre legal: o disco 1 é o menor e pode ir para qualquer pino. Não mova outro disco nesta jogada.
```

---
### regra_s1_disco1_parado.md

```markdown
---
id: R-S1
situacao: S1
tipo: regra
discos: 3
---
# Regra S1: o disco 1 fica parado

Aplica-se em S1: o disco 1 acabou de se mover.

Nesta jogada o disco 1 fica parado. Faça o único movimento legal entre os dois pinos que não têm o disco 1.

Como encontrar: identifique os dois pinos sem o disco 1. Mova o topo menor para o topo maior ou para o pino vazio.

Não mova o disco 1 duas vezes seguidas.
```

---
### situacoes.md

```markdown
---
id: C-SIT
situacao: geral
tipo: contexto
discos: 3
---
# Situações

S0 — nenhum disco foi movido ainda.
S1 — o último disco movido foi o disco 1.
S2 — o último disco movido foi um disco maior que 1.

Identificação: olhe o último disco movido. No início, S0. Depois de mover o disco 1, S1. Depois de mover um disco maior, S2.

A situação muda a cada jogada e depende apenas do disco que acabou de se mover.
```

---
### transicoes.md

```markdown
---
id: C-TRA
situacao: geral
tipo: contexto
discos: 3
---
# Transições

Início: S0.
Depois de mover o disco 1: S1.
Depois de mover um disco maior que 1: S2.
Depois de S1, qualquer movimento legal move um disco maior e leva a S2.
Depois de S2, a regra manda mover o disco 1, o que leva a S1.
```

---
## rag_v2.py

```python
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

import requests

import config

VERSAO_DIVISAO = "v2"
MAX_CARACTERES_TRECHO = 700
TABELA = "rag_trechos_v2"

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
):
    modelo = modelo_embedding or config.MODELO_EMBEDDING
    vetor = obter_embedding(consulta, modelo)
    sql = f"""
        SELECT id, documento, doc_id, situacao, tipo, discos,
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
    for id_trecho, documento, doc_id, sit, tipo, discos_doc, texto, embedding in linhas:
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

```

---
## Jogo: _prompt_v2 e jogar_rag_v2 (hanoiplay.py)

```python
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
                    prompt, temperatura=temperatura, seed=seed_base + numero - 1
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

```

---
## O que preciso

Explique por que o qwen2.5:7b não completa a torre e proponha correções no corpus, na recuperação ou no prompt, sem colocar solução pronta, sem tabela de movimentos e sem o Python escolher a jogada. O Python só pode informar estado, movimentos legais e último disco.
