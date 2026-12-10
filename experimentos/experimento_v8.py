"""Experimento v8: prompt, trecho recuperado e saída estruturada (3 discos).

Braços (todos com 3 discos, T=0,5, seeds 1..10):

- B0: prompt v7 sem trecho (estado e movimentos no formato atual).
- B1: estado com base/topo explícitos + movimentos legais anotados com o disco
      + trecho do corpus atual (knowledge/).
- B2: B1 + trecho afirmativo do corpus novo (experimento_v8/corpus/).
- B3: B2 + JSON schema no parâmetro ``format`` do Ollama.
- B4: B3 + few-shot com três decisões isoladas de 2 discos.

O script mede (1) a primeira jogada nos sete estados do caminho ótimo e
(2) episódios completos com o loop passo a passo. Os controles do melhor braço
são ``texto irrelevante`` e ``sem-contexto``; o McNemar exato unilateral é
pareado por seed.

Comandos:
    .\\.venv\\Scripts\\python.exe experimentos/experimento_v8.py --etapa autoteste
    .\\.venv\\Scripts\\python.exe experimentos/experimento_v8.py --etapa setup
    .\\.venv\\Scripts\\python.exe experimentos/experimento_v8.py --etapa por-estado
    .\\.venv\\Scripts\\python.exe experimentos/experimento_v8.py --etapa episodios
    .\\.venv\\Scripts\\python.exe experimentos/experimento_v8.py --etapa controles
    .\\.venv\\Scripts\\python.exe experimentos/experimento_v8.py --etapa relatorio
    .\\.venv\\Scripts\\python.exe experimentos/experimento_v8.py --etapa todos

O script não altera hanoi_eval.py, loop_passos.py, validator.py nem
knowledge/. Ele grava apenas experimento_v8/resultados.json e
experimento_v8/RESUMO.md, além de linhas novas em rag_trechos quando o corpus
novo é indexado (não há DELETE nem UPDATE de dados existentes).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import socket
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import requests

import config
import database
import estatistica
import hanoi_eval
import loop_passos
import rag
import validator

OUT_DIR = BASE_DIR / "experimento_v8"
CORPUS_DIR = OUT_DIR / "corpus"
PASTAS_CORPUS = {
    "knowledge": config.PASTA_CONHECIMENTO,
    "novo": CORPUS_DIR,
}
RESULTADOS_PATH = OUT_DIR / "resultados.json"
RESUMO_PATH = OUT_DIR / "RESUMO.md"

DISCOS = 3
TEMPERATURA = 0.5
SEEDS = tuple(range(1, 11))
ALVO_FINAL = [3, 2, 1]
CAMINHO_OTIMO = (
    ("A", "C"),
    ("A", "B"),
    ("C", "B"),
    ("A", "C"),
    ("B", "A"),
    ("B", "C"),
    ("A", "C"),
)
ULTIMOS = (None, 1, 2, 1, 3, 1, 2)
ORDEM_BRACOS = ("B0", "B1", "B2", "B3", "B4")
PINOS = validator.PINOS
LIMITE_MOVIMENTOS = 2 * (2**DISCOS - 1)
MAX_TENTATIVAS_ESTADO = 3
COMANDO_PYTHON = "." + os.sep + str(
    Path(".venv") / "Scripts" / "python.exe"
)

ORDEM_CAMPOS = [
    "ultimo_disco",
    "disco_1_foi_o_ultimo",
    "regra",
    "origem",
    "destino",
]
REGRAS = ("disco_1_parado", "mover_disco_1")

SCHEMA_B3 = {
    "type": "object",
    "properties": {
        "ultimo_disco": {"type": "integer"},
        "disco_1_foi_o_ultimo": {"type": "boolean"},
        "regra": {"type": "string", "enum": list(REGRAS)},
        "origem": {"type": "string", "enum": ["A", "B", "C"]},
        "destino": {"type": "string", "enum": ["A", "B", "C"]},
    },
    "required": list(ORDEM_CAMPOS),
    "additionalProperties": False,
}

CRITERIO = {
    "descricao": (
        "Registrado antes dos resultados: o melhor braço atende ao critério de "
        "acerto quando faz >=63/70 (90%) por estado e >=8/10 episódios. Para "
        "dizer que o trecho contribui, o braço com trecho correto precisa "
        "superar o controle irrelevante com p<0,05 no McNemar exato unilateral "
        "e diferença >=30 pontos percentuais."
    ),
    "por_estado_min": 63,
    "por_estado_total": 70,
    "por_estado_percentual": 90.0,
    "episodios_min": 8,
    "episodios_total": 10,
    "mcnemar_alfa": 0.05,
    "diferenca_min_pp": 30.0,
    "teste_primario": (
        "por estado (7 estados x 10 seeds = 70 pares); o episódio é apoio, "
        "com 10 pares por seed"
    ),
}


@dataclass(frozen=True)
class Braco:
    """Configuração de um braço experimental."""

    nome: str
    estado: str
    corpus: str | None
    texto_modo: str = "correto"
    estruturado: bool = False
    few_shot: bool = False
    base: str | None = None


BRACOS = {
    "B0": Braco("B0", estado="v7", corpus=None, texto_modo="sem-contexto"),
    "B1": Braco(
        "B1", estado="topo", corpus="knowledge", texto_modo="correto"
    ),
    "B2": Braco("B2", estado="topo", corpus="novo", texto_modo="correto"),
    "B3": Braco(
        "B3",
        estado="topo",
        corpus="novo",
        texto_modo="correto",
        estruturado=True,
    ),
    "B4": Braco(
        "B4",
        estado="topo",
        corpus="novo",
        texto_modo="correto",
        estruturado=True,
        few_shot=True,
    ),
}


class ErroOllama(Exception):
    """Falha de comunicação/geração com o Ollama."""

    def __init__(self, mensagem, status, fatal=False):
        super().__init__(mensagem)
        self.status = status
        self.fatal = fatal


class FormatoNaoSuportado(ErroOllama):
    """O Ollama não aceitou o parâmetro ``format`` com JSON schema."""


@dataclass(frozen=True)
class ResultadoChamada:
    """Resposta de uma decisão isolada, já parseada."""

    movimento: tuple[str, str] | None
    status: str
    erro: str | None
    texto: str | None
    prompt: str
    tempo_geracao: float
    tempo_busca: float
    detalhes: dict = field(default_factory=dict)
    conhecimento: dict = field(default_factory=dict)
    fatal: bool = False


def agora_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _chave_estado(estado):
    return tuple((pino, tuple(estado[pino])) for pino in PINOS)


def estados_do_caminho():
    """Os sete estados antes de cada jogada do caminho ótimo de 3 discos."""
    estado = validator.estado_inicial(DISCOS)
    saida = []
    for indice, (origem, destino) in enumerate(CAMINHO_OTIMO):
        saida.append(
            (
                validator.copiar_estado(estado),
                ULTIMOS[indice],
                (origem, destino),
            )
        )
        estado = validator.aplicar(estado, [(origem, destino)])
    return saida


def _contexto(
    estado,
    ultimo,
    seed,
    movimentos_feitos,
    historico,
    rejeicao=None,
    tentativa_estado=1,
):
    return loop_passos.ContextoPasso(
        discos=DISCOS,
        estado=validator.copiar_estado(estado),
        movimentos_legais=tuple(validator.movimentos_legais(estado)),
        movimentos_feitos=movimentos_feitos,
        limite_movimentos=LIMITE_MOVIMENTOS,
        ultimo_disco_movido=ultimo,
        tentativa_estado=tentativa_estado,
        seed=seed,
        historico=tuple(historico),
        rejeicao_anterior=rejeicao,
    )


def _ultimo_texto(ultimo):
    if ultimo is None:
        return "nenhum"
    if ultimo == 1:
        return "disco 1"
    return f"disco {ultimo}"


def estado_topo_texto(estado):
    """Estado com base/topo explícitos; pino vazio aparece como 'vazia'."""
    partes = []
    for pino in PINOS:
        pilha = estado[pino]
        if not pilha:
            partes.append(f"{pino}: vazia")
        elif len(pilha) == 1:
            partes.append(f"{pino}: base {pilha[0]}, topo {pilha[0]}")
        else:
            partes.append(f"{pino}: base {pilha[0]}, topo {pilha[-1]}")
    return "; ".join(partes)


def movimentos_anotados(estado, legais):
    """Cada movimento legal com o disco que seria movido."""
    if not legais:
        return "nenhum"
    return ", ".join(
        f"{origem}->{destino} (disco {estado[origem][-1]})"
        for origem, destino in legais
    )


def _instrucao_texto():
    return (
        "Escolha exatamente um movimento da lista de movimentos legais. "
        "Responda apenas com ORIGEM->DESTINO, substituindo ORIGEM e DESTINO "
        "pelas letras das hastes. Não escreva explicações."
    )


def _instrucao_json():
    return (
        "Escolha exatamente um movimento da lista de movimentos legais. "
        "Responda apenas com um objeto JSON, com os campos nesta ordem: "
        "ultimo_disco (inteiro; use 0 quando nenhum disco foi movido), "
        "disco_1_foi_o_ultimo (booleano), "
        'regra ("disco_1_parado" quando o disco 1 foi o último; '
        '"mover_disco_1" nos demais casos), '
        'origem ("A", "B" ou "C"), '
        'destino ("A", "B" ou "C"). '
        "Origem e destino podem ser quaisquer pinos. "
        "Escreva apenas o objeto JSON, sem texto antes ou depois."
    )


def _exemplos_fewshot():
    """Três decisões isoladas de 2 discos; nunca a solução completa."""
    return (
        "Exemplos de decisões isoladas com 2 discos. Cada exemplo mostra uma "
        "única jogada, sem a solução completa.\n"
        "Exemplo 1. Estado: A: vazia; B: base 2, topo 2; C: base 1, topo 1. "
        "Último disco movido: disco 1. Resposta: "
        '{"ultimo_disco": 1, "disco_1_foi_o_ultimo": true, '
        '"regra": "disco_1_parado", "origem": "B", "destino": "A"}\n'
        "Exemplo 2. Estado: A: vazia; B: base 2, topo 2; C: base 1, topo 1. "
        "Último disco movido: disco 2. Resposta: "
        '{"ultimo_disco": 2, "disco_1_foi_o_ultimo": false, '
        '"regra": "mover_disco_1", "origem": "C", "destino": "A"}\n'
        "Exemplo 3. Estado: A: base 2, topo 2; B: vazia; C: base 1, topo 1. "
        "Último disco movido: disco 1. Resposta: "
        '{"ultimo_disco": 1, "disco_1_foi_o_ultimo": true, '
        '"regra": "disco_1_parado", "origem": "A", "destino": "B"}\n'
        "Use os exemplos como referência de formato e de regra; resolva o "
        "estado atual."
    )


def montar_prompt(braco, contexto, conhecimento):
    """Prompt do braço, sem calcular nem filtrar a jogada."""
    if braco.estado == "v7":
        return hanoi_eval.montar_prompt_v7(
            contexto.discos,
            contexto.estado,
            contexto.movimentos_legais,
            contexto.ultimo_disco_movido,
            "",
            contexto.rejeicao_anterior,
        )

    legais = tuple(contexto.movimentos_legais)
    partes = [
        (
            f"Você está resolvendo a Torre de Hanói com {contexto.discos} "
            "discos. Os pinos são A, B e C; todos os discos começam na haste A "
            "e o objetivo é terminar todos na haste C, na ordem do maior para "
            "o menor."
        ),
        (
            "Estado atual (base e topo de cada pino): "
            f"{estado_topo_texto(contexto.estado)}."
        ),
        (
            "Movimentos legais neste estado: "
            f"{movimentos_anotados(contexto.estado, legais)}."
        ),
        f"Último disco movido: {_ultimo_texto(contexto.ultimo_disco_movido)}.",
        "",
        "Conhecimento disponível:",
        conhecimento or "",
    ]
    if contexto.rejeicao_anterior:
        partes.extend(
            [
                "",
                (
                    "A escolha anterior foi rejeitada: "
                    f"{contexto.rejeicao_anterior}. Escolha outra opção da lista."
                ),
            ]
        )
    if braco.few_shot:
        partes.extend(["", _exemplos_fewshot()])
    partes.extend(
        ["", _instrucao_json() if braco.estruturado else _instrucao_texto()]
    )
    return "\n".join(partes)


def extrair_json(texto):
    """Extrai o primeiro objeto JSON, aceitando bloco markdown."""
    texto = (texto or "").strip()
    if not texto:
        return None
    texto = re.sub(r"^```(?:json)?\s*", "", texto, flags=re.IGNORECASE)
    texto = re.sub(r"\s*```$", "", texto)
    try:
        return json.loads(texto)
    except (TypeError, ValueError):
        pass
    inicio = texto.find("{")
    fim = texto.rfind("}")
    if inicio >= 0 and fim > inicio:
        try:
            return json.loads(texto[inicio : fim + 1])
        except (TypeError, ValueError):
            return None
    return None


def parse_resposta(texto, estruturado):
    """Devolve (movimento, status, detalhes) sem aplicar a jogada."""
    if estruturado:
        objeto = extrair_json(texto)
        if not isinstance(objeto, dict):
            return None, "json_invalido", {"motivo": "JSON ausente ou inválido"}
        campos = list(objeto.keys())
        detalhes = {
            "campos": campos,
            "ordem_ok": campos == ORDEM_CAMPOS,
        }
        try:
            ultimo = objeto["ultimo_disco"]
            disco_1 = objeto["disco_1_foi_o_ultimo"]
            regra = objeto["regra"]
            origem = str(objeto["origem"]).strip().upper()
            destino = str(objeto["destino"]).strip().upper()
        except (KeyError, TypeError):
            detalhes["motivo"] = "campos ausentes"
            return None, "json_invalido", detalhes
        tipos_ok = (
            isinstance(ultimo, int)
            and not isinstance(ultimo, bool)
            and isinstance(disco_1, bool)
            and isinstance(regra, str)
            and isinstance(objeto["origem"], str)
            and isinstance(objeto["destino"], str)
        )
        detalhes.update(
            {
                "ultimo_disco": ultimo,
                "disco_1_foi_o_ultimo": disco_1,
                "regra": regra,
                "origem": origem,
                "destino": destino,
                "tipos_ok": tipos_ok,
                "regra_valida": regra in REGRAS,
            }
        )
        if (
            not tipos_ok
            or regra not in REGRAS
            or origem not in PINOS
            or destino not in PINOS
        ):
            detalhes["motivo"] = "campos com tipo/enum inválido"
            return None, "json_invalido", detalhes
        return (origem, destino), "ok", detalhes

    movimentos = validator.extrair_movimentos(texto or "")
    if not movimentos:
        return None, "formato_invalido", {}
    if len(movimentos) > 1:
        return (
            None,
            "multiplos_movimentos",
            {"movimentos": [[o, d] for o, d in movimentos]},
        )
    return movimentos[0], "ok", {}


class BuscaRAG:
    """Busca o trecho da situação no MySQL ou, como fallback, em memória."""

    def __init__(self, conn, info):
        self.conn = conn
        self.info = info
        self.cache = {}
        self._embeddings = {}

    def fechar(self):
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None

    def _embedding(self, texto, chave):
        if chave in self._embeddings:
            return self._embeddings[chave]
        vetor = rag.obter_embedding(texto, config.MODELO_EMBEDDING)
        self._embeddings[chave] = vetor
        return vetor

    def _buscar_memoria(self, pasta, contexto):
        consulta = rag.montar_texto_situacao(
            contexto.discos,
            contexto.estado,
            contexto.ultimo_disco_movido,
            contexto.movimentos_legais,
        )
        vetor_consulta = self._embedding(consulta, ("consulta", consulta))
        permitidos = set(rag.DOCUMENTOS_SITUACAO)
        pontuados = []
        for documento in rag.carregar_documentos(pasta):
            if documento["documento"] not in permitidos:
                continue
            for ordem, trecho in enumerate(documento["trechos"], start=1):
                chave = (
                    "trecho",
                    str(pasta),
                    documento["documento"],
                    documento["hash"],
                    ordem,
                )
                vetor = self._embedding(trecho, chave)
                pontuados.append(
                    {
                        "documento": documento["documento"],
                        "texto": trecho,
                        "score": rag.similaridade_cosseno(vetor_consulta, vetor),
                    }
                )
        pontuados.sort(key=lambda item: item["score"], reverse=True)
        return pontuados[:1]

    def _formatar(self, pasta, contexto, trechos):
        if not trechos:
            raise RuntimeError(
                f"nenhum trecho recuperado em {pasta} para o estado "
                f"{estado_topo_texto(contexto.estado)}"
            )
        trecho = trechos[0]
        situacao = rag.situacao_esperada(contexto.ultimo_disco_movido)
        esperado = rag.documento_da_situacao(situacao)
        resultado = {
            "modo": self.info.get("modo_busca", "memoria"),
            "texto": trecho["texto"],
            "documento": trecho["documento"],
            "score": float(trecho.get("score") or 0.0),
            "doc_ok": trecho["documento"] == esperado,
            "esperado": esperado,
            "pasta": str(pasta),
        }
        self.cache[
            (
                str(pasta),
                _chave_estado(contexto.estado),
                contexto.ultimo_disco_movido,
            )
        ] = resultado
        return resultado

    def buscar(self, pasta, contexto):
        if pasta is None:
            raise ValueError("pasta do corpus não informada")
        chave = (
            str(pasta),
            _chave_estado(contexto.estado),
            contexto.ultimo_disco_movido,
        )
        if chave in self.cache:
            return self.cache[chave]

        if self.conn is not None:
            try:
                trechos = rag.buscar_situacao(
                    self.conn,
                    discos=contexto.discos,
                    estado=contexto.estado,
                    ultimo_disco_movido=contexto.ultimo_disco_movido,
                    movimentos_legais=contexto.movimentos_legais,
                    limite=1,
                    modelo_digest=None,
                    modelo_embedding=config.MODELO_EMBEDDING,
                    pasta=pasta,
                )
                if trechos:
                    return self._formatar(pasta, contexto, trechos)
                if self.conn is not None:
                    try:
                        self.conn.close()
                    except Exception:
                        pass
                    self.conn = None
                    self.info["modo_busca"] = "memoria"
                    print(
                        "AVISO: busca no MySQL voltou vazia; usando memória."
                    )
            except Exception as erro:
                print(
                    "AVISO: busca no MySQL falhou "
                    f"({type(erro).__name__}: {erro}); usando memória."
                )
                if self.conn is not None:
                    try:
                        self.conn.close()
                    except Exception:
                        pass
                self.conn = None
                self.info["modo_busca"] = "memoria"

        trechos = self._buscar_memoria(pasta, contexto)
        return self._formatar(pasta, contexto, trechos)


def chamar_ollama(prompt, *, temperatura=TEMPERATURA, seed=1, formato=None):
    """Chama /api/generate; se ``formato`` for dict, envia o JSON schema."""
    payload = {
        "model": config.MODELO,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperatura, "seed": seed},
    }
    if formato is not None:
        payload["format"] = formato
    try:
        resposta = requests.post(
            config.OLLAMA_URL, json=payload, timeout=config.TIMEOUT_GERACAO
        )
        resposta.raise_for_status()
    except requests.exceptions.ConnectionError as erro:
        raise ErroOllama(
            "O Ollama não está rodando em http://localhost:11434",
            "erro_ollama",
            fatal=True,
        ) from erro
    except requests.exceptions.ReadTimeout as erro:
        raise ErroOllama("timeout na geração", "timeout") from erro
    except requests.exceptions.HTTPError as erro:
        codigo = erro.response.status_code if erro.response is not None else None
        corpo = ""
        if erro.response is not None:
            try:
                corpo = (erro.response.text or "")[:300]
            except Exception:
                corpo = ""
        if formato is not None and codigo in (400, 422):
            raise FormatoNaoSuportado(
                f"HTTP {codigo} ao enviar format: {corpo}",
                "formato_nao_suportado",
            ) from erro
        if codigo == 404:
            raise ErroOllama(
                f"modelo '{config.MODELO}' não encontrado",
                "modelo_ausente",
                fatal=True,
            ) from erro
        raise ErroOllama(f"HTTP {codigo}: {corpo}", "http_erro") from erro
    except requests.exceptions.RequestException as erro:
        raise ErroOllama(
            f"falha na comunicação com o Ollama: {erro}", "erro_ollama"
        ) from erro

    try:
        dados = resposta.json()
    except ValueError as erro:
        raise ErroOllama("O Ollama retornou JSON inválido", "erro_ollama") from erro
    if not isinstance(dados, dict):
        raise ErroOllama("O Ollama retornou JSON inesperado", "erro_ollama")
    texto = dados.get("response", "")
    return texto if isinstance(texto, str) else str(texto)


def obter_versao_ollama():
    base = config.OLLAMA_TAGS_URL.split("/api/")[0]
    try:
        resposta = requests.get(f"{base}/api/version", timeout=10)
        resposta.raise_for_status()
        return resposta.json().get("version")
    except (requests.exceptions.RequestException, ValueError, AttributeError):
        return None


def testar_b3():
    """Testa se a versão aceita o schema e mantém a ordem dos campos."""
    prompt = (
        "Responda apenas com um objeto JSON com os campos nesta ordem: "
        "ultimo_disco (inteiro), disco_1_foi_o_ultimo (booleano), "
        'regra ("disco_1_parado" ou "mover_disco_1"), '
        'origem ("A", "B" ou "C"), destino ("A", "B" ou "C"). '
        "Use exatamente: ultimo_disco=0, disco_1_foi_o_ultimo=false, "
        'regra="mover_disco_1", origem="A", destino="B".'
    )
    probes = []
    for seed in (1, 2):
        try:
            texto = chamar_ollama(
                prompt, temperatura=0.0, seed=seed, formato=SCHEMA_B3
            )
        except FormatoNaoSuportado as erro:
            return {
                "suporte": False,
                "motivo": f"format não suportado: {erro}",
                "probes": probes,
            }
        except ErroOllama as erro:
            return {
                "suporte": False,
                "motivo": f"falha ao testar format: {erro}",
                "probes": probes,
            }
        objeto = extrair_json(texto)
        campos = list(objeto.keys()) if isinstance(objeto, dict) else []
        ordem_ok = campos == ORDEM_CAMPOS
        probes.append(
            {
                "seed": seed,
                "resposta": texto,
                "campos": campos,
                "ordem_ok": ordem_ok,
            }
        )
        if not ordem_ok:
            return {
                "suporte": False,
                "motivo": (
                    "Ollama aceitou o schema, mas a ordem/campos do JSON não "
                    "foi respeitada"
                ),
                "probes": probes,
            }
    return {
        "suporte": True,
        "motivo": "schema aceito e ordem respeitada em 2/2 probes",
        "probes": probes,
    }


def decidir(braco, contexto, busca):
    """Monta o prompt, chama o modelo e parseia a decisão (sem aplicar)."""
    inicio = time.perf_counter()
    info_conhecimento = {
        "modo": "nenhum",
        "texto": "",
        "documento": None,
        "score": None,
        "doc_ok": None,
        "esperado": None,
        "pasta": None,
    }
    conhecimento = ""
    if braco.estado == "v7":
        info_conhecimento["modo"] = "v7_sem_trecho"
    elif braco.texto_modo == "correto":
        pasta = PASTAS_CORPUS.get(braco.corpus)
        if pasta is None:
            raise ValueError(f"corpus desconhecido no braço {braco.nome}")
        info_conhecimento = busca.buscar(pasta, contexto)
        conhecimento = info_conhecimento["texto"]
    elif braco.texto_modo == "irrelevante":
        conhecimento = hanoi_eval.TEXTO_IRRELEVANTE
        info_conhecimento = {
            "modo": "irrelevante",
            "texto": conhecimento,
            "documento": None,
            "score": None,
            "doc_ok": None,
            "esperado": None,
            "pasta": None,
        }
    else:
        info_conhecimento = {
            "modo": "sem-contexto",
            "texto": "",
            "documento": None,
            "score": None,
            "doc_ok": None,
            "esperado": None,
            "pasta": None,
        }

    tempo_busca = time.perf_counter() - inicio
    prompt = montar_prompt(braco, contexto, conhecimento)
    inicio_geracao = time.perf_counter()
    try:
        texto = chamar_ollama(
            prompt,
            temperatura=TEMPERATURA,
            seed=contexto.seed,
            formato=SCHEMA_B3 if braco.estruturado else None,
        )
    except FormatoNaoSuportado as erro:
        return ResultadoChamada(
            movimento=None,
            status="formato_nao_suportado",
            erro=str(erro),
            texto=None,
            prompt=prompt,
            tempo_geracao=time.perf_counter() - inicio_geracao,
            tempo_busca=tempo_busca,
            detalhes={},
            conhecimento=info_conhecimento,
            fatal=False,
        )
    except ErroOllama as erro:
        return ResultadoChamada(
            movimento=None,
            status=erro.status,
            erro=str(erro),
            texto=None,
            prompt=prompt,
            tempo_geracao=time.perf_counter() - inicio_geracao,
            tempo_busca=tempo_busca,
            detalhes={},
            conhecimento=info_conhecimento,
            fatal=erro.fatal,
        )
    tempo_geracao = time.perf_counter() - inicio_geracao
    movimento, status, detalhes = parse_resposta(texto, braco.estruturado)
    return ResultadoChamada(
        movimento=movimento,
        status=status,
        erro=None,
        texto=texto,
        prompt=prompt,
        tempo_geracao=tempo_geracao,
        tempo_busca=tempo_busca,
        detalhes=detalhes,
        conhecimento=info_conhecimento,
        fatal=False,
    )


def _porta_aberta(host, porta, timeout=1.0):
    try:
        with socket.create_connection((host, porta), timeout=timeout):
            return True
    except OSError:
        return False


def _esperar(condicao, segundos, intervalo=0.5):
    limite = time.time() + segundos
    while time.time() < limite:
        if condicao():
            return True
        time.sleep(intervalo)
    return False


def _iniciar_ollama():
    executavel = (
        Path(os.environ.get("LOCALAPPDATA", ""))
        / "Programs"
        / "Ollama"
        / "ollama.exe"
    )
    if not executavel.exists():
        return False
    print("Ollama parado; iniciando com 'ollama serve'...")
    subprocess.Popen(
        [str(executavel), "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "DETACHED_PROCESS", 0),
    )
    return _esperar(lambda: _porta_aberta("localhost", 11434), 60)


def garantir_ollama():
    def tags_ok():
        try:
            resposta = requests.get(config.OLLAMA_TAGS_URL, timeout=2)
            return resposta.ok
        except requests.exceptions.RequestException:
            return False

    if not tags_ok() and not _iniciar_ollama() and not tags_ok():
        raise RuntimeError(
            "O Ollama não está acessível em http://localhost:11434. "
            "Inicie com: Start-Process "
            '"$env:LOCALAPPDATA\\Programs\\Ollama\\ollama.exe" '
            '-ArgumentList "serve" -WindowStyle Hidden'
        )
    if not _esperar(tags_ok, 60):
        raise RuntimeError("O Ollama não respondeu a /api/tags em 60s")
    for modelo in (config.MODELO, config.MODELO_EMBEDDING):
        try:
            if not rag.modelo_instalado(modelo):
                raise RuntimeError(
                    f"modelo '{modelo}' não instalado; rode: ollama pull {modelo}"
                )
        except requests.exceptions.RequestException as erro:
            raise RuntimeError(f"falha ao consultar os modelos do Ollama: {erro}")


def garantir_mysql():
    if _porta_aberta("localhost", 3306):
        return True
    executavel = Path(
        r"c:\wamp64\bin\mysql\mysql8.4.7\bin\mysqld.exe"
    )
    ini = Path(r"c:\wamp64\bin\mysql\mysql8.4.7\my.ini")
    if not executavel.exists():
        return False
    print("MySQL parado na porta 3306; iniciando com mysqld...")
    subprocess.Popen(
        [str(executavel), f"--defaults-file={ini}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "DETACHED_PROCESS", 0),
    )
    return _esperar(lambda: _porta_aberta("localhost", 3306), 60)


def garantir_servicos():
    garantir_ollama()
    mysql_ok = garantir_mysql()
    if not mysql_ok:
        print(
            "AVISO: MySQL não abriu a porta 3306; a busca do RAG usará "
            "embeddings em memória (mesmo corpus e mesma similaridade)."
        )
    return {"ollama": "ok", "mysql": "ok" if mysql_ok else "fechado"}


def preparar_rag():
    info = {
        "mysql": "nao_testado",
        "modo_busca": "memoria",
        "digest_embedding": None,
        "corpus_atual": rag.versao_corpus(config.PASTA_CONHECIMENTO),
        "corpus_novo": rag.versao_corpus(CORPUS_DIR),
        "erro_mysql": None,
    }
    conn = None
    try:
        for tentativa in range(3):
            try:
                conn = database.conectar()
                break
            except Exception as erro:
                if tentativa == 2:
                    raise
                time.sleep(2)
        database.criar_tabelas(conn)
        digest = rag.obter_digest_modelo(config.MODELO_EMBEDDING)
        if not digest:
            raise RuntimeError(
                f"digest de '{config.MODELO_EMBEDDING}' não encontrado"
            )
        rag.indexar(
            conn,
            config.PASTA_CONHECIMENTO,
            config.MODELO_EMBEDDING,
            digest,
        )
        rag.indexar(conn, CORPUS_DIR, config.MODELO_EMBEDDING, digest)
        info.update(
            {
                "mysql": "ok",
                "modo_busca": "mysql",
                "digest_embedding": digest,
            }
        )
        return conn, info
    except Exception as erro:
        info["mysql"] = "indisponivel"
        info["erro_mysql"] = f"{type(erro).__name__}: {erro}"
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        print(
            "AVISO: MySQL indisponível "
            f"({type(erro).__name__}: {erro}); usando busca em memória."
        )
        return None, info


def verificar_recuperacao(busca):
    registros = []
    for indice, (estado, ultimo, _otimo) in enumerate(estados_do_caminho()):
        contexto = _contexto(
            estado,
            ultimo,
            seed=1,
            movimentos_feitos=indice,
            historico=CAMINHO_OTIMO[:indice],
        )
        for pasta, rotulo in (
            (config.PASTA_CONHECIMENTO, "knowledge"),
            (CORPUS_DIR, "novo"),
        ):
            info = busca.buscar(pasta, contexto)
            registros.append(
                {
                    "estado_idx": indice,
                    "ultimo_disco": ultimo,
                    "corpus": rotulo,
                    "documento": info["documento"],
                    "esperado": info["esperado"],
                    "doc_ok": info["doc_ok"],
                    "score": round(info["score"], 4),
                }
            )
    return registros


def _tentativa_por_estado(estado_idx, estado, ultimo, otimo, seed, res, classificacao):
    return {
        "estado_idx": estado_idx,
        "seed": seed,
        "ultimo_disco": ultimo,
        "estado": estado,
        "otimo": list(otimo),
        "movimento": list(res.movimento) if res.movimento else None,
        "classificacao": classificacao,
        "status_parse": res.status,
        "erro": res.erro,
        "resposta": res.texto,
        "prompt": res.prompt,
        "tempo_geracao": round(res.tempo_geracao, 4),
        "tempo_busca": round(res.tempo_busca, 4),
        "detalhes": res.detalhes,
        "conhecimento": res.conhecimento,
    }


def executar_por_estado(braco, busca, container, chave, resultados, forcar=False):
    existente = container.get(chave)
    if existente and existente.get("completo") and not forcar:
        print(f"{chave}: por-estado já completo; pulando.")
        return

    tentativas = []
    por_estado = []
    falhas_gerais = Counter()
    acertos_total = 0
    tempo_total = 0.0

    for indice, (estado, ultimo, otimo) in enumerate(estados_do_caminho()):
        legais = tuple(validator.movimentos_legais(estado))
        acertos = 0
        falhas = Counter()
        tempos = []
        for seed in SEEDS:
            contexto = _contexto(
                estado,
                ultimo,
                seed,
                movimentos_feitos=indice,
                historico=CAMINHO_OTIMO[:indice],
            )
            res = decidir(braco, contexto, busca)
            tempo_total += res.tempo_geracao
            tempos.append(res.tempo_geracao)
            if res.status == "formato_nao_suportado":
                raise FormatoNaoSuportado(
                    f"{chave}: Ollama recusou o format no estado S{indice}",
                    "formato_nao_suportado",
                )
            if res.fatal:
                raise RuntimeError(f"{chave}: falha fatal: {res.erro}")

            if res.movimento is None:
                classificacao = res.status
            elif res.movimento == otimo:
                classificacao = "acerto"
                acertos += 1
                acertos_total += 1
            elif res.movimento not in legais:
                classificacao = "fora_da_lista"
            else:
                classificacao = "legal_nao_otimo"

            if classificacao != "acerto":
                falhas[classificacao] += 1
                falhas_gerais[classificacao] += 1
            tentativas.append(
                _tentativa_por_estado(
                    indice,
                    estado,
                    ultimo,
                    otimo,
                    seed,
                    res,
                    classificacao,
                )
            )

        por_estado.append(
            {
                "estado_idx": indice,
                "ultimo_disco": ultimo,
                "estado": estado,
                "otimo": list(otimo),
                "legais": [[o, d] for o, d in legais],
                "acertos": acertos,
                "total": len(SEEDS),
                "falhas": dict(falhas),
                "tempo_medio": (
                    sum(tempos) / len(tempos) if tempos else 0.0
                ),
            }
        )
        print(
            f"{chave} S{indice}: {acertos}/{len(SEEDS)} | {dict(falhas)}"
        )
        container[chave] = {
            "completo": False,
            "acertos": acertos_total,
            "total": len(tentativas),
            "acertos_disco1": sum(
                item["acertos"]
                for item in por_estado
                if item["ultimo_disco"] == 1
            ),
            "por_estado": por_estado,
            "tentativas": tentativas,
            "falhas": dict(falhas_gerais),
            "tempo_total": round(tempo_total, 3),
            "tempo_medio": (
                tempo_total / len(tentativas) if tentativas else 0.0
            ),
        }
        salvar_resultados(resultados)

    container[chave]["completo"] = True
    salvar_resultados(resultados)


def executar_episodio(braco, seed, busca):
    estado = validator.estado_inicial(DISCOS)
    visitados = {_chave_estado(estado)}
    falhas_estado = set()
    tentativas_estado = 0
    rejeicao = None
    historico = []
    decisoes = []
    movimentos = 0
    tempo_total = 0.0
    ultimo = None
    falhas = Counter()

    while True:
        if estado["C"] == ALVO_FINAL:
            return {
                "seed": seed,
                "sucesso": True,
                "valida": True,
                "movimentos": movimentos,
                "decisoes": len(decisoes),
                "tempo": round(tempo_total, 3),
                "historico": [[o, d] for o, d in historico],
                "estado_final": estado,
                "falhas": dict(falhas),
                "erro_final": None,
                "detalhes": decisoes,
            }

        if movimentos >= LIMITE_MOVIMENTOS:
            falhas["limite_movimentos"] += 1
            return {
                "seed": seed,
                "sucesso": False,
                "valida": True,
                "movimentos": movimentos,
                "decisoes": len(decisoes),
                "tempo": round(tempo_total, 3),
                "historico": [[o, d] for o, d in historico],
                "estado_final": estado,
                "falhas": dict(falhas),
                "erro_final": (
                    f"limite de {LIMITE_MOVIMENTOS} movimentos aplicados "
                    "sem fechar a torre"
                ),
                "detalhes": decisoes,
            }

        legais = tuple(validator.movimentos_legais(estado))
        contexto = _contexto(
            estado,
            ultimo,
            seed,
            movimentos,
            historico,
            rejeicao,
            tentativas_estado + 1,
        )
        res = decidir(braco, contexto, busca)
        tempo_total += res.tempo_geracao
        if res.status == "formato_nao_suportado":
            raise FormatoNaoSuportado(
                f"{braco.nome}: Ollama recusou o format na seed {seed}",
                "formato_nao_suportado",
            )
        if res.fatal:
            raise RuntimeError(f"{braco.nome}: falha fatal: {res.erro}")

        status_original = res.status
        status = res.status
        erro = res.erro
        proximo = estado
        disco_movido = None

        if res.movimento is None:
            if status == "ok":
                status = "formato_invalido"
                erro = "nenhum movimento reconhecido"
        else:
            origem, destino = res.movimento
            movimento = f"{origem}->{destino}"
            chave_movimento = (_chave_estado(estado), res.movimento)
            if chave_movimento in falhas_estado:
                status = "movimento_repetido"
                erro = f"{movimento} já foi rejeitado neste estado"
            elif res.movimento not in legais:
                falhas_estado.add(chave_movimento)
                status = "fora_da_lista"
                erro = f"{movimento} não está na lista legal"
            else:
                aplicacao = validator.aplicar_sequencia(movimento, estado)
                if aplicacao.status != "ok":
                    falhas_estado.add(chave_movimento)
                    status = "lance_ilegal"
                    erro = aplicacao.erro
                elif _chave_estado(aplicacao.estado) in visitados:
                    falhas_estado.add(chave_movimento)
                    status = "ciclo"
                    erro = (
                        f"o movimento {movimento} retorna a um estado já "
                        "visitado"
                    )
                else:
                    status = "ok"
                    erro = None
                    proximo = aplicacao.estado
                    disco_movido = estado[origem][-1]

        if status == "ok":
            estado = proximo
            visitados.add(_chave_estado(estado))
            movimentos += 1
            historico.append(res.movimento)
            ultimo = disco_movido
            tentativas_estado = 0
            falhas_estado = set()
            rejeicao = None
        else:
            tentativas_estado += 1
            if erro is None:
                erro = status
            falhas[status] += 1
            if tentativas_estado >= MAX_TENTATIVAS_ESTADO:
                status = "limite_tentativas"
                erro = (
                    f"{erro}; limite de {MAX_TENTATIVAS_ESTADO} tentativas "
                    "para o mesmo estado"
                )
                falhas["limite_tentativas"] += 1
            rejeicao = erro

        decisoes.append(
            {
                "seed": seed,
                "movimentos_feitos": movimentos,
                "estado": estado,
                "ultimo_disco": ultimo,
                "legais": [[o, d] for o, d in legais],
                "movimento": list(res.movimento) if res.movimento else None,
                "status_original": status_original,
                "status": status,
                "erro": erro,
                "resposta": res.texto,
                "prompt": res.prompt,
                "tempo_geracao": round(res.tempo_geracao, 4),
                "tempo_busca": round(res.tempo_busca, 4),
                "detalhes": res.detalhes,
                "conhecimento": res.conhecimento,
            }
        )

        if status == "limite_tentativas":
            return {
                "seed": seed,
                "sucesso": False,
                "valida": True,
                "movimentos": movimentos,
                "decisoes": len(decisoes),
                "tempo": round(tempo_total, 3),
                "historico": [[o, d] for o, d in historico],
                "estado_final": estado,
                "falhas": dict(falhas),
                "erro_final": erro,
                "detalhes": decisoes,
            }


def executar_episodios(braco, busca, container, chave, resultados, forcar=False):
    existente = container.get(chave)
    if existente and existente.get("completo") and not forcar:
        print(f"{chave}: episódios já completos; pulando.")
        return

    tentativas = []
    acertos = 0
    movimentos_acertos = []
    falhas = Counter()
    tempo_total = 0.0

    for numero, seed in enumerate(SEEDS, start=1):
        episodio = executar_episodio(braco, seed, busca)
        tentativas.append(episodio)
        if episodio["sucesso"]:
            acertos += 1
            movimentos_acertos.append(episodio["movimentos"])
        for status, quantidade in episodio["falhas"].items():
            falhas[status] += quantidade
        tempo_total += episodio["tempo"]
        print(
            f"{chave} seed {seed} ({numero}/{len(SEEDS)}): "
            f"{'OK' if episodio['sucesso'] else 'falha'} | "
            f"{episodio['movimentos']} movimentos | "
            f"{episodio['falhas']}"
        )
        container[chave] = {
            "completo": False,
            "acertos": acertos,
            "total": len(tentativas),
            "movimentos_medios_acertos": (
                sum(movimentos_acertos) / len(movimentos_acertos)
                if movimentos_acertos
                else 0.0
            ),
            "falhas": dict(falhas),
            "tempo_total": round(tempo_total, 3),
            "tempo_medio": tempo_total / len(tentativas),
            "tentativas": tentativas,
        }
        salvar_resultados(resultados)

    container[chave]["completo"] = True
    salvar_resultados(resultados)


def selecionar_bracos(resultados):
    """Escolhe o melhor braço pelo critério primário (por estado)."""
    completos = [
        nome
        for nome in ORDEM_BRACOS
        if resultados.get("por_estado", {}).get(nome, {}).get("completo")
    ]
    if not completos:
        return {}

    def rank(nome):
        dados = resultados["por_estado"][nome]
        return (
            dados.get("acertos", 0),
            dados.get("acertos_disco1", 0),
            -float(dados.get("tempo_medio", 1e9)),
        )

    melhor = max(
        completos, key=lambda nome: (rank(nome), -ORDEM_BRACOS.index(nome))
    )
    com_trecho = [nome for nome in completos if nome != "B0"]
    melhor_trecho = (
        max(
            com_trecho,
            key=lambda nome: (rank(nome), -ORDEM_BRACOS.index(nome)),
        )
        if com_trecho
        else None
    )
    selecao = {
        "melhor_braco": melhor,
        "melhor_com_trecho": melhor_trecho,
        "completos": completos,
        "desempate": (
            "maior acerto por estado; depois maior acerto nos estados em que "
            "o disco 1 foi o último (S1, S3, S5); depois menor tempo médio; "
            "por fim a ordem B0..B4"
        ),
    }
    resultados["selecao"] = selecao
    return selecao


def _pares_por_estado(dados_a, dados_b):
    mapa_a = {
        (item["estado_idx"], item["seed"]): item["classificacao"] == "acerto"
        for item in dados_a.get("tentativas", [])
    }
    mapa_b = {
        (item["estado_idx"], item["seed"]): item["classificacao"] == "acerto"
        for item in dados_b.get("tentativas", [])
    }
    chaves = sorted(set(mapa_a) & set(mapa_b))
    if not chaves:
        return None
    pares = [(mapa_a[chave], mapa_b[chave]) for chave in chaves]
    resultado = estatistica.mcnemar_pareado(pares)
    acertos_a = sum(1 for a, _b in pares if a)
    acertos_b = sum(1 for _a, b in pares if b)
    return {
        "n": len(pares),
        "b": resultado.b,
        "c": resultado.c,
        "p": resultado.p,
        "diferenca_pp": round(
            (acertos_a - acertos_b) / len(pares) * 100, 1
        ),
        "acertos_a": acertos_a,
        "acertos_b": acertos_b,
    }


def _pares_por_episodio(dados_a, dados_b):
    mapa_a = {
        item["seed"]: bool(item["sucesso"])
        for item in dados_a.get("tentativas", [])
    }
    mapa_b = {
        item["seed"]: bool(item["sucesso"])
        for item in dados_b.get("tentativas", [])
    }
    chaves = sorted(set(mapa_a) & set(mapa_b))
    if not chaves:
        return None
    pares = [(mapa_a[chave], mapa_b[chave]) for chave in chaves]
    resultado = estatistica.mcnemar_pareado(pares)
    acertos_a = sum(1 for a, _b in pares if a)
    acertos_b = sum(1 for _a, b in pares if b)
    return {
        "n": len(pares),
        "b": resultado.b,
        "c": resultado.c,
        "p": resultado.p,
        "diferenca_pp": round(
            (acertos_a - acertos_b) / len(pares) * 100, 1
        ),
        "acertos_a": acertos_a,
        "acertos_b": acertos_b,
    }


def _comparacao(nome_a, nome_b, dados_a, dados_b, episodios_a=None, episodios_b=None):
    return {
        "a": nome_a,
        "b": nome_b,
        "por_estado": _pares_por_estado(dados_a, dados_b),
        "episodio": (
            _pares_por_episodio(episodios_a, episodios_b)
            if episodios_a is not None and episodios_b is not None
            else None
        ),
    }


def calcular_mcnemar(resultados):
    por = resultados.get("por_estado", {})
    eps = resultados.get("episodios", {})
    controles = resultados.get("controles", {})
    cpor = controles.get("por_estado", {})
    ceps = controles.get("episodios", {})
    selecao = resultados.get("selecao", {})
    melhor = selecao.get("melhor_braco")
    base = controles.get("base")

    saida = {}
    if melhor and melhor in por and melhor != "B0":
        irrelevante = f"{melhor}_irrelevante"
        sem_contexto = f"{melhor}_sem-contexto"
        if cpor.get(irrelevante, {}).get("completo"):
            saida["melhor_vs_irrelevante"] = _comparacao(
                melhor,
                irrelevante,
                por[melhor],
                cpor[irrelevante],
                eps.get(melhor),
                ceps.get(irrelevante),
            )
        if cpor.get(sem_contexto, {}).get("completo"):
            saida["melhor_vs_sem_contexto"] = _comparacao(
                melhor,
                sem_contexto,
                por[melhor],
                cpor[sem_contexto],
                eps.get(melhor),
                ceps.get(sem_contexto),
            )

    if base and base in por and por[base].get("completo"):
        irrelevante = f"{base}_irrelevante"
        sem_contexto = f"{base}_sem-contexto"
        if cpor.get(irrelevante, {}).get("completo"):
            saida["trecho_vs_irrelevante"] = _comparacao(
                base,
                irrelevante,
                por[base],
                cpor[irrelevante],
                eps.get(base),
                ceps.get(irrelevante),
            )
        if cpor.get(sem_contexto, {}).get("completo"):
            saida["trecho_vs_sem_contexto"] = _comparacao(
                base,
                sem_contexto,
                por[base],
                cpor[sem_contexto],
                eps.get(base),
                ceps.get(sem_contexto),
            )

    for nome in ("B1", "B2", "B3", "B4"):
        if (
            por.get(nome, {}).get("completo")
            and por.get("B0", {}).get("completo")
        ):
            saida[f"{nome}_vs_B0"] = _comparacao(
                nome, "B0", por[nome], por["B0"]
            )
    return saida


def calcular_veredito(resultados):
    selecao = resultados.get("selecao", {})
    melhor = selecao.get("melhor_braco")
    melhor_trecho = selecao.get("melhor_com_trecho")
    por = resultados.get("por_estado", {})
    eps = resultados.get("episodios", {})
    controles = resultados.get("controles", {})
    mcnemar = resultados.get("mcnemar", {})

    if not melhor or melhor not in por:
        return {
            "status": "pendente",
            "motivo": "medição por estado ainda não executada",
        }

    dados_melhor = por[melhor]
    episodio_melhor = eps.get(melhor)
    episodio_completo = bool(
        episodio_melhor and episodio_melhor.get("completo")
    )
    criterio_acerto = (
        dados_melhor.get("acertos", 0) >= CRITERIO["por_estado_min"]
        and episodio_completo
        and episodio_melhor.get("acertos", 0) >= CRITERIO["episodios_min"]
    )

    base = controles.get("base")
    comparacao = mcnemar.get("trecho_vs_irrelevante")
    p_estado = None
    diferenca_estado = None
    p_episodio = None
    diferenca_episodio = None
    if comparacao:
        estado = comparacao.get("por_estado") or {}
        episodio = comparacao.get("episodio") or {}
        p_estado = estado.get("p")
        diferenca_estado = estado.get("diferenca_pp")
        p_episodio = episodio.get("p")
        diferenca_episodio = episodio.get("diferenca_pp")
    episodio_controle_completo = bool(
        comparacao
        and (comparacao.get("episodio") or {}).get("n")
        == CRITERIO["episodios_total"]
    )

    criterio_trecho = bool(
        base
        and comparacao
        and p_estado is not None
        and p_estado < CRITERIO["mcnemar_alfa"]
        and diferenca_estado is not None
        and diferenca_estado >= CRITERIO["diferenca_min_pp"]
    )
    criterio_trecho_episodio = bool(
        base
        and comparacao
        and episodio_controle_completo
        and p_episodio is not None
        and p_episodio < CRITERIO["mcnemar_alfa"]
        and diferenca_episodio is not None
        and diferenca_episodio >= CRITERIO["diferenca_min_pp"]
    )

    observacoes = []
    if melhor == "B0":
        observacoes.append(
            "O melhor braço geral (B0) não usa trecho; a contribuição do "
            "trecho foi testada no melhor braço com trecho "
            f"({melhor_trecho or 'indisponível'})."
        )
    if base and base != melhor:
        observacoes.append(
            f"Controles aplicados ao braço com trecho {base} (o melhor geral "
            f"é {melhor})."
        )
    if not episodio_completo:
        observacoes.append(
            "Episódios do melhor braço ainda não estão completos; "
            "o critério de acerto fica pendente."
        )
    if not comparacao:
        observacoes.append(
            "Controles/McNemar do trecho ainda não executados; a contribuição "
            "do trecho fica pendente."
        )
    elif not episodio_controle_completo:
        observacoes.append(
            "Episódios dos controles ainda não estão completos; o apoio por "
            "episódio fica pendente."
        )

    return {
        "status": (
            "concluido"
            if episodio_completo and episodio_controle_completo
            else "parcial"
        ),
        "melhor_braco": melhor,
        "melhor_com_trecho": melhor_trecho,
        "base_controles": base,
        "criterio_acerto": criterio_acerto,
        "criterio_acerto_detalhe": {
            "por_estado": (
                f"{dados_melhor.get('acertos', 0)}/"
                f"{dados_melhor.get('total', 0)}"
            ),
            "minimo_por_estado": CRITERIO["por_estado_min"],
            "episodios": (
                f"{episodio_melhor.get('acertos', 0)}/"
                f"{episodio_melhor.get('total', 0)}"
                if episodio_melhor
                else "não executado"
            ),
            "minimo_episodios": CRITERIO["episodios_min"],
        },
        "criterio_trecho": criterio_trecho,
        "criterio_trecho_por_episodio": criterio_trecho_episodio,
        "criterio_trecho_detalhe": {
            "p_por_estado": p_estado,
            "diferenca_pp_por_estado": diferenca_estado,
            "p_episodio": p_episodio,
            "diferenca_pp_episodio": diferenca_episodio,
            "exigido": "p<0,05 e diferença >=30 p.p. (primário por estado)",
        },
        "observacoes": observacoes,
    }


def _resultados_padrao():
    return {
        "status": "pendente_execucao",
        "meta": {
            "criado_em": agora_iso(),
            "atualizado_em": agora_iso(),
            "modelo": config.MODELO,
            "modelo_embedding": config.MODELO_EMBEDDING,
            "temperatura": TEMPERATURA,
            "seeds": list(SEEDS),
            "discos": DISCOS,
            "criterio": CRITERIO,
            "setup_ok": False,
        },
        "b3": {},
        "recuperacao": [],
        "por_estado": {},
        "episodios": {},
        "controles": {},
        "selecao": {},
        "mcnemar": {},
        "veredito": {},
    }


def carregar_resultados():
    dados = {}
    if RESULTADOS_PATH.exists():
        try:
            dados = json.loads(RESULTADOS_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError) as erro:
            print(f"AVISO: resultados.json ilegível ({erro}); recomeçando.")
            dados = {}
    if not isinstance(dados, dict):
        print("AVISO: resultados.json não é um objeto JSON; recomeçando.")
        dados = {}
    padrao = _resultados_padrao()
    for chave, valor in padrao.items():
        dados.setdefault(chave, valor)
    if not isinstance(dados.get("meta"), dict):
        dados["meta"] = padrao["meta"]
    dados["meta"].setdefault("criado_em", agora_iso())
    dados["meta"]["atualizado_em"] = agora_iso()
    dados["meta"]["modelo"] = config.MODELO
    dados["meta"]["modelo_embedding"] = config.MODELO_EMBEDDING
    dados["meta"]["temperatura"] = TEMPERATURA
    dados["meta"]["seeds"] = list(SEEDS)
    dados["meta"]["discos"] = DISCOS
    dados["meta"]["criterio"] = CRITERIO
    return dados


def salvar_resultados(resultados):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    resultados["meta"]["atualizado_em"] = agora_iso()
    temporario = RESULTADOS_PATH.with_suffix(".json.tmp")
    temporario.write_text(
        json.dumps(resultados, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temporario, RESULTADOS_PATH)


def coletar_git():
    info = {"commit": None, "branch": None, "status": None, "erro": None}
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if commit.returncode == 0:
            info["commit"] = commit.stdout.strip()
        branch = subprocess.run(
            ["git", "branch", "--show-current"],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if branch.returncode == 0:
            info["branch"] = branch.stdout.strip()
        status = subprocess.run(
            ["git", "status", "--short"],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if status.returncode == 0:
            info["status"] = status.stdout.strip()
        else:
            info["erro"] = status.stderr.strip()
    except (OSError, subprocess.SubprocessError) as erro:
        info["erro"] = f"{type(erro).__name__}: {erro}"
    return info


def etapa_setup(resultados):
    servicos = garantir_servicos()
    versao = obter_versao_ollama()
    digest_modelo = hanoi_eval.obter_digest_modelo()
    b3 = testar_b3()
    conn, info_rag = preparar_rag()
    busca = BuscaRAG(conn, info_rag)
    try:
        recuperacao = verificar_recuperacao(busca)
    finally:
        busca.fechar()

    resultados["meta"].update(
        {
            "setup_ok": True,
            "servicos": servicos,
            "ollama_version": versao,
            "modelo_digest": digest_modelo,
            "embedding_digest": info_rag.get("digest_embedding"),
            "mysql": info_rag.get("mysql"),
            "modo_busca": info_rag.get("modo_busca"),
            "erro_mysql": info_rag.get("erro_mysql"),
            "corpus_atual": info_rag.get("corpus_atual"),
            "corpus_novo": info_rag.get("corpus_novo"),
            "python": sys.version,
            "plataforma": platform.platform(),
            "git": coletar_git(),
        }
    )
    resultados["b3"] = b3
    resultados["recuperacao"] = recuperacao
    resultados["status"] = "setup_ok"
    salvar_resultados(resultados)

    print("\n=== Setup ===")
    print(f"Ollama: {versao or 'versão não informada'}")
    print(f"MySQL: {info_rag.get('mysql')} | busca: {info_rag.get('modo_busca')}")
    print(f"B3 (format/ordem): {'suportado' if b3.get('suporte') else 'pulado'}")
    if not b3.get("suporte"):
        print(f"  motivo: {b3.get('motivo')}")
    print(
        "Recuperação: "
        f"{sum(1 for item in recuperacao if item['doc_ok'])}/"
        f"{len(recuperacao)} trechos corretos"
    )
    for item in recuperacao:
        if not item["doc_ok"]:
            print(
                f"  AVISO S{item['estado_idx']} {item['corpus']}: "
                f"veio {item['documento']}, esperado {item['esperado']}"
            )


def garantir_setup(resultados):
    if not resultados.get("meta", {}).get("setup_ok"):
        etapa_setup(resultados)


def etapa_por_estado(resultados, forcar=False):
    garantir_setup(resultados)
    conn, info_rag = preparar_rag()
    resultados["meta"]["mysql"] = info_rag.get("mysql")
    resultados["meta"]["modo_busca"] = info_rag.get("modo_busca")
    resultados["meta"]["erro_mysql"] = info_rag.get("erro_mysql")
    busca = BuscaRAG(conn, info_rag)
    try:
        b3_ok = bool(resultados.get("b3", {}).get("suporte"))
        ativos = ["B0", "B1", "B2"] + (["B3", "B4"] if b3_ok else [])
        for nome in ("B3", "B4"):
            if nome not in ativos:
                resultados["por_estado"][nome] = {
                    "pulado": True,
                    "motivo": "B3/B4 pulados: format/ordem não suportados",
                }
        for nome in ativos:
            try:
                executar_por_estado(
                    BRACOS[nome],
                    busca,
                    resultados["por_estado"],
                    nome,
                    resultados,
                    forcar=forcar,
                )
            except FormatoNaoSuportado as erro:
                if nome not in ("B3", "B4"):
                    raise
                resultados["por_estado"][nome] = {
                    "pulado": True,
                    "motivo": f"format recusado durante a medição: {erro}",
                }
                if nome == "B3":
                    resultados["b3"] = {
                        **resultados.get("b3", {}),
                        "suporte": False,
                        "motivo": f"format recusado durante a medição: {erro}",
                    }
                    resultados["por_estado"]["B4"] = {
                        "pulado": True,
                        "motivo": "B4 depende do B3",
                    }
                print(
                    f"AVISO: {nome} pulado porque o Ollama recusou o format "
                    f"({erro})."
                )
                break
    finally:
        busca.fechar()
    resultados["meta"]["modo_busca"] = info_rag.get("modo_busca")
    selecionar_bracos(resultados)
    resultados["status"] = "por_estado_ok"
    salvar_resultados(resultados)
    print("\nSeleção: " + json.dumps(resultados["selecao"], ensure_ascii=False))


def etapa_episodios(resultados, forcar=False):
    garantir_setup(resultados)
    selecao = selecionar_bracos(resultados)
    if not selecao:
        raise RuntimeError("rode --etapa por-estado antes dos episódios")
    melhor = selecao["melhor_braco"]
    melhor_trecho = selecao.get("melhor_com_trecho")

    alvos = ["B0"]
    if melhor != "B0":
        alvos.append(melhor)
    elif melhor_trecho:
        alvos.append(melhor_trecho)
    alvos = list(dict.fromkeys(alvos))

    conn, info_rag = preparar_rag()
    resultados["meta"]["mysql"] = info_rag.get("mysql")
    resultados["meta"]["modo_busca"] = info_rag.get("modo_busca")
    resultados["meta"]["erro_mysql"] = info_rag.get("erro_mysql")
    busca = BuscaRAG(conn, info_rag)
    try:
        for nome in alvos:
            executar_episodios(
                BRACOS[nome],
                busca,
                resultados["episodios"],
                nome,
                resultados,
                forcar=forcar,
            )
    finally:
        busca.fechar()
    resultados["meta"]["modo_busca"] = info_rag.get("modo_busca")
    selecionar_bracos(resultados)
    resultados["status"] = "episodios_ok"
    salvar_resultados(resultados)


def criar_controle(base, modo):
    nome = f"{base.nome}_{modo}"
    return Braco(
        nome=nome,
        estado=base.estado,
        corpus=base.corpus,
        texto_modo=modo,
        estruturado=base.estruturado,
        few_shot=base.few_shot,
        base=base.nome,
    )


def etapa_controles(resultados, forcar=False):
    garantir_setup(resultados)
    selecao = selecionar_bracos(resultados)
    if not selecao:
        raise RuntimeError("rode --etapa por-estado antes dos controles")
    melhor = selecao["melhor_braco"]
    melhor_trecho = selecao.get("melhor_com_trecho")
    if melhor != "B0":
        base_nome = melhor
    else:
        base_nome = melhor_trecho
    if base_nome is None or base_nome == "B0":
        resultados["controles"] = {
            "base": None,
            "melhor_braco": melhor,
            "melhor_com_trecho": melhor_trecho,
            "nota": (
                "Não há braço com trecho para controlar; o melhor geral é B0."
            ),
        }
        resultados["status"] = "controles_pulados"
        salvar_resultados(resultados)
        print("Controles pulados: não há braço com trecho.")
        return

    base = BRACOS[base_nome]
    if (
        resultados.get("controles", {}).get("base") != base_nome
        or forcar
    ):
        resultados["controles"] = {
            "base": base_nome,
            "melhor_braco": melhor,
            "melhor_com_trecho": melhor_trecho,
            "nota": (
                "Controles do melhor braço com trecho; prompt/estado/formato "
                "idênticos ao braço-base, trocando apenas o bloco de "
                "conhecimento."
            ),
            "por_estado": {},
            "episodios": {},
        }
    controles = resultados["controles"]
    controles.setdefault("por_estado", {})
    controles.setdefault("episodios", {})

    conn, info_rag = preparar_rag()
    resultados["meta"]["mysql"] = info_rag.get("mysql")
    resultados["meta"]["modo_busca"] = info_rag.get("modo_busca")
    resultados["meta"]["erro_mysql"] = info_rag.get("erro_mysql")
    busca = BuscaRAG(conn, info_rag)
    try:
        for modo in ("irrelevante", "sem-contexto"):
            controle = criar_controle(base, modo)
            executar_por_estado(
                controle,
                busca,
                controles["por_estado"],
                controle.nome,
                resultados,
                forcar=forcar,
            )
            executar_episodios(
                controle,
                busca,
                controles["episodios"],
                controle.nome,
                resultados,
                forcar=forcar,
            )
    finally:
        busca.fechar()
    resultados["meta"]["modo_busca"] = info_rag.get("modo_busca")
    resultados["status"] = "controles_ok"
    salvar_resultados(resultados)


def _fmt_tempo(segundos):
    if segundos is None:
        return "—"
    segundos = float(segundos)
    if segundos < 60:
        return f"{segundos:.1f}s"
    minutos = segundos / 60
    if minutos < 60:
        return f"{minutos:.1f}min"
    return f"{minutos / 60:.1f}h"


def _fmt_falhas(dados, limite=4):
    falhas = dados.get("falhas") or {}
    if not falhas:
        return "—"
    itens = sorted(falhas.items(), key=lambda item: item[1], reverse=True)
    return ", ".join(f"{nome} {quantidade}" for nome, quantidade in itens[:limite])


def _fmt_taxa(acertos, total):
    if not total:
        return "—"
    return f"{acertos}/{total} ({acertos / total * 100:.0f}%)"


def _fmt_mcnemar(item):
    if not item:
        return "—"
    return (
        f"b={item['b']}, c={item['c']}, p={item['p']:.3f}, "
        f"Δ={item['diferenca_pp']:+.1f} p.p."
    )


def gerar_resumo(resultados):
    linhas = []
    linhas.append("# Experimento v8 — prompt, trecho e saída estruturada")
    linhas.append("")
    linhas.append(
        "Torre de Hanói com 3 discos, `qwen2.5:3b`, temperatura 0,5, "
        "seeds 1..10."
    )
    linhas.append("")

    linhas.append("## Critério (registrado antes dos resultados)")
    linhas.append("")
    linhas.append(
        "- **Acerto do melhor braço:** ≥90% por estado (≥63/70) e ≥8/10 "
        "episódios."
    )
    linhas.append(
        "- **Contribuição do trecho:** o braço com trecho correto precisa "
        "superar o controle com texto irrelevante no McNemar exato "
        "unilateral, com p<0,05 e diferença ≥30 pontos percentuais."
    )
    linhas.append(
        "- **Teste primário:** 7 estados × 10 seeds = 70 pares por braço; "
        "o episódio (10 seeds) é apoio."
    )
    linhas.append("")

    linhas.append("## Protocolo")
    linhas.append("")
    linhas.append(
        "- B0: prompt v7 sem trecho, estado/movimentos no formato atual."
    )
    linhas.append(
        "- B1: base/topo explícitos, movimentos legais anotados com o disco "
        "e trecho do corpus atual (`knowledge/`)."
    )
    linhas.append(
        "- B2: B1 com o corpus novo afirmativo (`experimento_v8/corpus/`)."
    )
    linhas.append(
        "- B3: B2 com `format` JSON schema na ordem `ultimo_disco`, "
        "`disco_1_foi_o_ultimo`, `regra`, `origem`, `destino`; origem/destino "
        "limitados apenas a A/B/C."
    )
    linhas.append(
        "- B4: B3 com três decisões isoladas de 2 discos (few-shot), sem "
        "solução completa."
    )
    linhas.append("")

    linhas.append("## Status da execução")
    linhas.append("")
    meta = resultados.get("meta", {})
    linhas.append(f"- status: `{resultados.get('status', 'desconhecido')}`")
    linhas.append(f"- atualizado em: {meta.get('atualizado_em', '—')}")
    linhas.append(f"- modelo: `{meta.get('modelo', config.MODELO)}`")
    linhas.append(f"- Ollama: {meta.get('ollama_version') or '—'}")
    linhas.append(f"- MySQL: {meta.get('mysql') or '—'}")
    linhas.append(f"- busca: {meta.get('modo_busca') or '—'}")
    linhas.append(
        f"- corpus atual: `{meta.get('corpus_atual') or '—'}` | "
        f"corpus novo: `{meta.get('corpus_novo') or '—'}`"
    )
    if not any(
        dados.get("completo")
        for dados in resultados.get("por_estado", {}).values()
        if isinstance(dados, dict)
    ):
        linhas.append("")
        linhas.append(
            "**Nenhuma medição foi executada ainda.** Rode `--etapa setup` e "
            "`--etapa por-estado` para começar."
        )
    linhas.append("")

    linhas.append("## Resultados por braço")
    linhas.append("")
    linhas.append(
        "| Braço | Por estado | Episódios | Mov. médios nos acertos | "
        "Principais falhas | Tempo |"
    )
    linhas.append("|---|---:|---:|---:|---|---:|")
    for nome in ORDEM_BRACOS:
        dados_estado = resultados.get("por_estado", {}).get(nome)
        if dados_estado and dados_estado.get("pulado"):
            linhas.append(
                f"| {nome} | pulado | — | — | {dados_estado.get('motivo', '')} | — |"
            )
            continue
        estado_txt = (
            _fmt_taxa(dados_estado.get("acertos", 0), dados_estado.get("total", 0))
            if dados_estado and dados_estado.get("completo")
            else "—"
        )
        episodio = resultados.get("episodios", {}).get(nome)
        ep_txt = (
            _fmt_taxa(episodio.get("acertos", 0), episodio.get("total", 0))
            if episodio and episodio.get("completo")
            else "—"
        )
        mov_txt = (
            f"{episodio.get('movimentos_medios_acertos', 0):.1f}"
            if episodio and episodio.get("acertos")
            else "—"
        )
        tempo = (dados_estado or {}).get("tempo_total", 0) + (
            episodio or {}
        ).get("tempo_total", 0)
        falhas_txt = _fmt_falhas(dados_estado or {})
        linhas.append(
            f"| {nome} | {estado_txt} | {ep_txt} | {mov_txt} | "
            f"{falhas_txt} | {_fmt_tempo(tempo)} |"
        )

    controles = resultados.get("controles", {})
    if controles.get("base"):
        linhas.append("")
        linhas.append(
            f"Controles do braço com trecho `{controles['base']}` "
            "(mesmo prompt/formato, trocando apenas o conhecimento):"
        )
        linhas.append("")
        linhas.append(
            "| Controle | Por estado | Episódios | Principais falhas | Tempo |"
        )
        linhas.append("|---|---:|---:|---|---:|")
        for modo in ("irrelevante", "sem-contexto"):
            dados_estado = controles.get("por_estado", {}).get(
                f"{controles['base']}_{modo}"
            )
            episodio = controles.get("episodios", {}).get(
                f"{controles['base']}_{modo}"
            )
            estado_txt = (
                _fmt_taxa(dados_estado.get("acertos", 0), dados_estado.get("total", 0))
                if dados_estado and dados_estado.get("completo")
                else "—"
            )
            ep_txt = (
                _fmt_taxa(episodio.get("acertos", 0), episodio.get("total", 0))
                if episodio and episodio.get("completo")
                else "—"
            )
            falhas_txt = _fmt_falhas(dados_estado or {})
            tempo = (dados_estado or {}).get("tempo_total", 0) + (
                episodio or {}
            ).get("tempo_total", 0)
            linhas.append(
                f"| {modo} | {estado_txt} | {ep_txt} | {falhas_txt} | "
                f"{_fmt_tempo(tempo)} |"
            )
    linhas.append("")

    linhas.append("## Acerto por estado")
    linhas.append("")
    cabecalho = "| Estado | Último | Ótima | " + " | ".join(
        ORDEM_BRACOS
    ) + " |"
    linhas.append(cabecalho)
    linhas.append("|---|---|---|---:|---:|---:|---:|---:|")
    for indice, (_estado, ultimo, otimo) in enumerate(estados_do_caminho()):
        celulas = []
        for nome in ORDEM_BRACOS:
            dados = resultados.get("por_estado", {}).get(nome)
            item = None
            if dados and dados.get("por_estado"):
                for candidato in dados["por_estado"]:
                    if candidato["estado_idx"] == indice:
                        item = candidato
                        break
            celulas.append(
                f"{item['acertos']}/{item['total']}" if item else "—"
            )
        ultimo_txt = _ultimo_texto(ultimo)
        linhas.append(
            f"| S{indice} | {ultimo_txt} | "
            f"{otimo[0]}->{otimo[1]} | " + " | ".join(celulas) + " |"
        )
    linhas.append("")

    linhas.append("## Episódios")
    linhas.append("")
    linhas.append(
        "| Braço | Resolvidos | Mov. médios nos acertos | Tempo | Falhas |"
    )
    linhas.append("|---|---:|---:|---:|---|")
    for nome in ORDEM_BRACOS:
        episodio = resultados.get("episodios", {}).get(nome)
        if not episodio:
            continue
        linhas.append(
            f"| {nome} | {_fmt_taxa(episodio.get('acertos', 0), episodio.get('total', 0))} | "
            f"{episodio.get('movimentos_medios_acertos', 0):.1f} | "
            f"{_fmt_tempo(episodio.get('tempo_total', 0))} | "
            f"{_fmt_falhas(episodio)} |"
        )
    linhas.append("")

    linhas.append("## McNemar exato unilateral")
    linhas.append("")
    linhas.append("Pareado por seed; `b` = A acerta e B erra; `c` = A erra e B acerta.")
    linhas.append("")
    linhas.append("| Comparação | Escopo | b | c | p | Diferença |")
    linhas.append("|---|---|---:|---:|---:|---:|")
    for chave, comparacao in resultados.get("mcnemar", {}).items():
        estado = comparacao.get("por_estado")
        episodio = comparacao.get("episodio")
        if estado:
            linhas.append(
                f"| {chave} | por estado (n={estado['n']}) | {estado['b']} | "
                f"{estado['c']} | {estado['p']:.3f} | "
                f"{estado['diferenca_pp']:+.1f} p.p. |"
            )
        if episodio:
            linhas.append(
                f"| {chave} | episódio (n={episodio['n']}) | {episodio['b']} | "
                f"{episodio['c']} | {episodio['p']:.3f} | "
                f"{episodio['diferenca_pp']:+.1f} p.p. |"
            )
    linhas.append("")

    linhas.append("## Saída estruturada (B3)")
    linhas.append("")
    b3 = resultados.get("b3", {})
    if b3:
        linhas.append(
            f"- suporte: {'sim' if b3.get('suporte') else 'não'}"
        )
        linhas.append(f"- motivo: {b3.get('motivo', '—')}")
        for probe in b3.get("probes", []):
            linhas.append(
                f"- probe seed {probe.get('seed')}: ordem_ok="
                f"{probe.get('ordem_ok')}; campos={probe.get('campos')}"
            )
    else:
        linhas.append("- ainda não testado")
    linhas.append("")

    linhas.append("## Recuperação do trecho")
    linhas.append("")
    recuperacao = resultados.get("recuperacao", [])
    if recuperacao:
        linhas.append("| Estado | Corpus | Documento | Esperado | OK | Score |")
        linhas.append("|---|---|---|---|---|---:|")
        for item in recuperacao:
            linhas.append(
                f"| S{item['estado_idx']} | {item['corpus']} | "
                f"{item['documento']} | {item['esperado']} | "
                f"{'sim' if item['doc_ok'] else 'não'} | "
                f"{item['score']:.4f} |"
            )
    else:
        linhas.append("Ainda não verificado.")
    linhas.append("")

    linhas.append("## Veredito contra o critério")
    linhas.append("")
    veredito = resultados.get("veredito", {})
    if not veredito or veredito.get("status") == "pendente":
        linhas.append("**Pendente:** ainda não há medição por estado.")
    else:
        melhor = veredito.get("melhor_braco")
        detalhe_acerto = veredito.get("criterio_acerto_detalhe") or {}
        detalhe_trecho = veredito.get("criterio_trecho_detalhe") or {}
        linhas.append(
            f"- Melhor braço: **{melhor}** "
            f"(melhor com trecho: {veredito.get('melhor_com_trecho')})."
        )
        linhas.append(
            f"- Critério de acerto: "
            f"**{'ATENDIDO' if veredito.get('criterio_acerto') else 'NÃO ATENDIDO'}** "
            f"— por estado {detalhe_acerto.get('por_estado')}, "
            f"episódios {detalhe_acerto.get('episodios')}."
        )
        if detalhe_trecho.get("p_por_estado") is None:
            linhas.append(
                "- Contribuição do trecho: **NÃO AVALIADA** — controles/McNemar "
                "ainda pendentes."
            )
        else:
            linhas.append(
                f"- Contribuição do trecho (primário por estado): "
                f"**{'ATENDIDA' if veredito.get('criterio_trecho') else 'NÃO ATENDIDA'}** "
                f"— p={detalhe_trecho.get('p_por_estado')}, "
                f"Δ={detalhe_trecho.get('diferenca_pp_por_estado')} p.p."
            )
            linhas.append(
                f"- Apoio por episódio: "
                f"p={detalhe_trecho.get('p_episodio')}, "
                f"Δ={detalhe_trecho.get('diferenca_pp_episodio')} p.p."
            )
        for observacao in veredito.get("observacoes", []):
            linhas.append(f"- {observacao}")
    linhas.append("")

    linhas.append("## Arquivos e reprodução")
    linhas.append("")
    linhas.append("- Runner: `experimentos/experimento_v8.py`")
    linhas.append("- Corpus afirmativo: `experimento_v8/corpus/`")
    linhas.append("- Resultados: `experimento_v8/resultados.json`")
    linhas.append("- Este resumo: `experimento_v8/RESUMO.md`")
    linhas.append("")
    linhas.append("```powershell")
    linhas.append(".\\\\.venv\\\\Scripts\\\\python.exe experimentos/experimento_v8.py --etapa autoteste")
    linhas.append(".\\\\.venv\\\\Scripts\\\\python.exe experimentos/experimento_v8.py --etapa setup")
    linhas.append(".\\\\.venv\\\\Scripts\\\\python.exe experimentos/experimento_v8.py --etapa por-estado")
    linhas.append(".\\\\.venv\\\\Scripts\\\\python.exe experimentos/experimento_v8.py --etapa episodios")
    linhas.append(".\\\\.venv\\\\Scripts\\\\python.exe experimentos/experimento_v8.py --etapa controles")
    linhas.append(".\\\\.venv\\\\Scripts\\\\python.exe experimentos/experimento_v8.py --etapa relatorio")
    linhas.append("```")
    for indice, linha in enumerate(linhas):
        if "experimentos/experimento_v8.py --etapa" in linha:
            etapa = linha.rsplit("--etapa ", 1)[1].strip()
            linhas[indice] = f"{COMANDO_PYTHON} experimentos/experimento_v8.py --etapa {etapa}"
    linhas.append("")

    linhas.append("## Desvios e decisões")
    linhas.append("")
    linhas.append(
        "- A ordem dos episódios é B0, melhor braço e, se o melhor for B0, "
        "também o melhor braço com trecho; os controles vêm depois, como "
        "pedido."
    )
    linhas.append(
        "- Se o melhor geral for B0, os controles são aplicados ao melhor "
        "braço com trecho, pois controlar B0 com texto irrelevante seria "
        "comparar o mesmo prompt consigo mesmo."
    )
    linhas.append(
        "- Se o MySQL estiver indisponível, a busca usa os mesmos documentos, "
        "o mesmo modelo de embedding e a mesma similaridade de cosseno em "
        "memória; o modo fica registrado em `meta.modo_busca`."
    )
    linhas.append(
        "- B3/B4 são pulados se o Ollama recusar o schema ou não mantiver a "
        "ordem dos campos; os probes ficam em `b3.probes`."
    )
    linhas.append(
        "- Nenhum commit ou push é feito. `knowledge/` e os runners antigos "
        "não são alterados."
    )
    linhas.append("")

    git = resultados.get("meta", {}).get("git") or {}
    linhas.append("## Git")
    linhas.append("")
    linhas.append(f"- commit: `{git.get('commit') or '—'}`")
    linhas.append(f"- branch: `{git.get('branch') or '—'}`")
    if git.get("status") is not None:
        linhas.append("")
        linhas.append("```text")
        linhas.append(git["status"])
        linhas.append("```")
    else:
        linhas.append(
            f"- status: não coletado ({git.get('erro') or '—'})"
        )
    linhas.append("")

    RESUMO_PATH.write_text("\n".join(linhas), encoding="utf-8")


def etapa_relatorio(resultados):
    selecionar_bracos(resultados)
    resultados["mcnemar"] = calcular_mcnemar(resultados)
    resultados["veredito"] = calcular_veredito(resultados)
    if resultados["veredito"].get("status") == "concluido":
        resultados["status"] = "concluido"
    elif resultados.get("por_estado"):
        resultados["status"] = "parcial"
    salvar_resultados(resultados)
    gerar_resumo(resultados)
    print(f"Relatório gravado em {RESUMO_PATH}")


def autoteste():
    estados = estados_do_caminho()
    if len(estados) != 7:
        raise AssertionError("o caminho ótimo deve ter 7 estados")
    if [ultimo for _estado, ultimo, _otimo in estados] != list(ULTIMOS):
        raise AssertionError("últimos discos do caminho ótimo divergentes")
    estado = validator.estado_inicial(DISCOS)
    for origem, destino in CAMINHO_OTIMO:
        estado = validator.aplicar(estado, [(origem, destino)])
    if estado["C"] != ALVO_FINAL:
        raise AssertionError("o caminho ótimo não fecha a torre em C")
    for indice, (estado_atual, _ultimo, otimo) in enumerate(estados):
        if otimo not in validator.movimentos_legais(estado_atual):
            raise AssertionError(f"jogada ótima ilegal em S{indice}")

    for documento in rag.DOCUMENTOS_SITUACAO:
        caminho = CORPUS_DIR / documento
        if not caminho.exists():
            raise AssertionError(f"corpus novo sem {documento}")
        texto = caminho.read_text(encoding="utf-8").lower()
        for palavra in ("não", "nunca", "sem "):
            if palavra in texto:
                raise AssertionError(
                    f"{documento} contém negação/restrição: {palavra!r}"
                )

    if list(SCHEMA_B3["properties"]) != ORDEM_CAMPOS:
        raise AssertionError("ordem do schema B3 divergente")
    amostra = (
        '{"ultimo_disco": 1, "disco_1_foi_o_ultimo": true, '
        '"regra": "disco_1_parado", "origem": "B", "destino": "A"}'
    )
    movimento, status, detalhes = parse_resposta(amostra, True)
    if movimento != ("B", "A") or status != "ok" or not detalhes["ordem_ok"]:
        raise AssertionError("parse do JSON estruturado falhou")
    if parse_resposta("A->B (disco 1)", False)[0] != ("A", "B"):
        raise AssertionError("parse de movimento anotado falhou")
    mcnemar = estatistica.mcnemar_pareado(
        [(True, False), (True, False), (False, True)]
    )
    if (mcnemar.b, mcnemar.c) != (2, 1):
        raise AssertionError("McNemar pareado inesperado")
    comparacao = _comparacao(
        "A",
        "B",
        {
            "tentativas": [
                {"estado_idx": 0, "seed": 1, "classificacao": "acerto"},
                {"estado_idx": 0, "seed": 2, "classificacao": "ciclo"},
            ]
        },
        {
            "tentativas": [
                {"estado_idx": 0, "seed": 1, "classificacao": "ciclo"},
                {"estado_idx": 0, "seed": 2, "classificacao": "ciclo"},
            ]
        },
    )
    if comparacao["por_estado"]["n"] != 2 or comparacao["episodio"] is not None:
        raise AssertionError("comparação pareada por estado falhou")

    contexto = _contexto(
        estados[0][0],
        None,
        seed=1,
        movimentos_feitos=0,
        historico=(),
    )
    for nome, braco in BRACOS.items():
        prompt = montar_prompt(braco, contexto, "trecho de teste")
        if not isinstance(prompt, str) or not prompt.strip():
            raise AssertionError(f"prompt vazio no braço {nome}")
    print("AUTOTESTE OK")
    print(f"Corpus: {CORPUS_DIR}")
    print(f"Estado S0: {estado_topo_texto(estados[0][0])}")
    print(f"Movimentos S0: {movimentos_anotados(estados[0][0], validator.movimentos_legais(estados[0][0]))}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Experimento v8 da Torre de Hanói (3 discos)."
    )
    parser.add_argument(
        "--etapa",
        choices=(
            "autoteste",
            "setup",
            "por-estado",
            "episodios",
            "controles",
            "relatorio",
            "todos",
        ),
        default="todos",
    )
    parser.add_argument(
        "--forcar",
        action="store_true",
        help="refaz etapas já marcadas como completas",
    )
    args = parser.parse_args(argv)

    if args.etapa == "autoteste":
        return autoteste()

    resultados = carregar_resultados()
    try:
        if args.etapa in ("setup", "todos"):
            etapa_setup(resultados)
        if args.etapa in ("por-estado", "todos"):
            etapa_por_estado(resultados, forcar=args.forcar)
        if args.etapa in ("episodios", "todos"):
            etapa_episodios(resultados, forcar=args.forcar)
        if args.etapa in ("controles", "todos"):
            etapa_controles(resultados, forcar=args.forcar)
        if args.etapa in ("relatorio", "todos"):
            etapa_relatorio(resultados)
    except KeyboardInterrupt:
        print("\nInterrompido; resultados parciais salvos.")
        resultados["status"] = "interrompido"
        resultados["meta"]["ultimo_erro"] = "KeyboardInterrupt"
        salvar_resultados(resultados)
        return 130
    except Exception as erro:
        print(f"\nERRO: {type(erro).__name__}: {erro}")
        resultados["status"] = "erro"
        resultados["meta"]["ultimo_erro"] = f"{type(erro).__name__}: {erro}"
        salvar_resultados(resultados)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
