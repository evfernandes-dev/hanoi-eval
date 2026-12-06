"""Recuperação por situação: testes puros e teste completo com Ollama/MySQL.

O teste de integração percorre todos os estados alcançáveis de 3 e 4 discos.
Para cada estado, testa cada disco que pode ter sido o último movido (todo
disco no topo de alguma haste é um último movimento possível em um estado não
inicial, porque o movimento inverso é legal). A situação esperada vem de
`rag.situacao_esperada`, não do texto recuperado.
"""

import json
import os
import re
import tempfile
import unittest
from unittest import mock

import config
import database
import rag
import validator

DOCUMENTOS_ESPERADOS = {
    "composicao.md",
    "estrategias_torre_hanoi.md",
    "regras_torre_hanoi.md",
    "situacao_disco_1.md",
    "situacao_inicio.md",
    "situacao_outro_disco.md",
}

REGRA_DISCO_1 = (
    "Se o disco 1 foi o último movido, faça o movimento legal que não usa o disco 1."
)
REGRA_CICLO = (
    "Caso contrário (inclusive no início), mova o disco 1 no ciclo "
    "A->C->B->A se o total de discos for ímpar, ou A->B->C->A se for par."
)


def _chave(estado):
    return tuple((pino, tuple(estado[pino])) for pino in validator.PINOS)


def estados_alcancaveis(discos):
    """Todos os estados válidos alcançáveis a partir do estado inicial."""
    inicial = validator.estado_inicial(discos)
    estados = {_chave(inicial): inicial}
    fila = [inicial]
    while fila:
        estado = fila.pop(0)
        for origem, destino in validator.movimentos_legais(estado):
            novo = validator.aplicar_movimento(estado, origem, destino).estado
            chave = _chave(novo)
            if chave not in estados:
                estados[chave] = novo
                fila.append(novo)
    return list(estados.values())


def situacoes_alcancaveis(discos):
    """Pares (estado, último disco possível) e a lista legal de cada estado.

    No início não há último disco. Em qualquer outro estado, cada disco no topo
    de uma haste pode ter sido o último movido: o movimento inverso é legal.
    """
    inicial = _chave(validator.estado_inicial(discos))
    for estado in estados_alcancaveis(discos):
        legais = validator.movimentos_legais(estado)
        if _chave(estado) == inicial:
            yield estado, None, legais
            continue
        for pino in validator.PINOS:
            if estado[pino]:
                yield estado, estado[pino][-1], legais


def avaliar_recuperacao(conn, discos, modelo_digest=None):
    """Roda `buscar_situacao` em todas as situações e agrega os acertos."""
    resultado = {
        "discos": discos,
        "total": 0,
        "acertos": 0,
        "por_situacao": {},
        "falhas": [],
    }
    for estado, ultimo, legais in situacoes_alcancaveis(discos):
        esperada = rag.situacao_esperada(ultimo)
        documento_esperado = rag.documento_da_situacao(esperada)
        trechos = rag.buscar_situacao(
            conn,
            discos=discos,
            estado=estado,
            ultimo_disco_movido=ultimo,
            movimentos_legais=legais,
            limite=1,
            modelo_digest=modelo_digest,
        )
        obtido = trechos[0]["documento"] if trechos else None
        agregado = resultado["por_situacao"].setdefault(
            esperada, {"total": 0, "acertos": 0}
        )
        agregado["total"] += 1
        resultado["total"] += 1
        if obtido == documento_esperado:
            agregado["acertos"] += 1
            resultado["acertos"] += 1
        else:
            resultado["falhas"].append(
                {
                    "estado": validator.estado_para_texto(estado),
                    "ultimo_disco": ultimo,
                    "situacao": esperada,
                    "esperado": documento_esperado,
                    "obtido": obtido,
                    "score": round(trechos[0]["score"], 4) if trechos else None,
                }
            )
    return resultado


class SituacaoTest(unittest.TestCase):
    def test_mapeamento_da_situacao(self):
        self.assertEqual(rag.situacao_esperada(None), rag.SITUACAO_INICIO)
        self.assertEqual(rag.situacao_esperada(1), rag.SITUACAO_DISCO_1)
        for disco in (2, 3, 4):
            self.assertEqual(
                rag.situacao_esperada(disco), rag.SITUACAO_OUTRO_DISCO
            )

    def test_documento_e_situacao_ida_e_volta(self):
        for situacao in (
            rag.SITUACAO_INICIO,
            rag.SITUACAO_DISCO_1,
            rag.SITUACAO_OUTRO_DISCO,
        ):
            documento = rag.documento_da_situacao(situacao)
            self.assertIn(documento, rag.DOCUMENTOS_SITUACAO)
            self.assertEqual(rag.situacao_do_documento(documento), situacao)
        self.assertIsNone(rag.situacao_do_documento("regras_torre_hanoi.md"))
        with self.assertRaises(ValueError):
            rag.documento_da_situacao("inexistente")

    def test_texto_de_inicio_traz_estado_legais_e_paridade(self):
        estado = validator.estado_inicial(3)
        legais = validator.movimentos_legais(estado)
        texto = rag.montar_texto_situacao(3, estado, None, legais)
        self.assertIn("Situação inicial: nenhum disco foi movido.", texto)
        self.assertEqual(
            texto.count("Situação inicial: nenhum disco foi movido."), 2
        )
        self.assertIn("A=[3,2,1] B=[] C=[]", texto)
        self.assertIn("total ímpar", texto)
        self.assertIn("A->B, A->C", texto)
        self.assertIn("Último disco movido: nenhum", texto)
        self.assertEqual(texto.count("->"), len(legais))

    def test_texto_de_disco_1_e_de_outro_disco(self):
        estado = validator.aplicar_movimento(
            validator.estado_inicial(4), "A", "C"
        ).estado
        legais = validator.movimentos_legais(estado)
        texto = rag.montar_texto_situacao(4, estado, 1, legais)
        self.assertIn(
            "Situação do disco pequeno: o disco 1 acabou de se mover.", texto
        )
        self.assertEqual(
            texto.count("Situação do disco pequeno: o disco 1 acabou de se mover."),
            2,
        )
        self.assertIn("total par", texto)
        self.assertIn("Último disco movido: disco 1", texto)
        self.assertEqual(texto.count("->"), len(legais))

        estado2 = validator.aplicar_movimento(
            validator.estado_inicial(4), "A", "B"
        ).estado
        texto2 = rag.montar_texto_situacao(
            4, estado2, 4, validator.movimentos_legais(estado2)
        )
        self.assertIn(
            "Situação do disco grande: um disco 2, 3 ou 4 acabou de se mover",
            texto2,
        )
        self.assertIn("o último foi o disco 4", texto2)
        self.assertIn("Último disco movido: disco 4", texto2)
        self.assertEqual(texto2.count("->"), len(validator.movimentos_legais(estado2)))

    def test_texto_rejeita_discos_invalidos(self):
        with self.assertRaises(ValueError):
            rag.montar_texto_situacao(
                0, {"A": [], "B": [], "C": []}, None, []
            )


class CorpusTest(unittest.TestCase):
    def _documentos(self):
        return {
            doc["documento"]: doc
            for doc in rag.carregar_documentos(str(config.PASTA_CONHECIMENTO))
        }

    def test_corpus_congelado_tem_os_documentos_esperados(self):
        self.assertEqual(set(self._documentos()), DOCUMENTOS_ESPERADOS)

    def test_exemplo_de_3_discos_foi_removido(self):
        caminho = os.path.join(
            str(config.PASTA_CONHECIMENTO), "exemplo_3_discos.md"
        )
        self.assertFalse(os.path.exists(caminho))
        self.assertNotIn("exemplo_3_discos.md", self._documentos())

    def test_cada_situacao_e_um_unico_trecho_curto(self):
        documentos = self._documentos()
        for nome in rag.DOCUMENTOS_SITUACAO:
            doc = documentos[nome]
            self.assertEqual(len(doc["trechos"]), 1, nome)
            trecho = doc["trechos"][0]
            self.assertLessEqual(len(trecho), rag.MAX_CARACTERES_TRECHO)
            self.assertIsNone(rag.discos_do_trecho(trecho))
            self.assertFalse(rag.decomposicao_concreta(trecho))

    def test_regras_obrigatorias_estao_no_corpus(self):
        documentos = self._documentos()
        disco_1 = documentos["situacao_disco_1.md"]["trechos"][0]
        inicio = documentos["situacao_inicio.md"]["trechos"][0]
        outro = documentos["situacao_outro_disco.md"]["trechos"][0]
        self.assertIn(REGRA_DISCO_1, disco_1)
        for trecho in (inicio, outro):
            self.assertIn(REGRA_CICLO, trecho)
            self.assertNotRegex(trecho, r"\b[34]\s+discos\b")

    def test_situacoes_nao_tem_sequencia_pronta(self):
        for nome in rag.DOCUMENTOS_SITUACAO:
            texto = self._documentos()[nome]["trechos"][0].lower()
            for proibido in ("gabarito", "exemplo", "passo 1", "sequência:"):
                self.assertNotIn(proibido, texto, nome)
            self.assertIsNone(re.search(r"\bmover\s+[34]\s+discos\b", texto))

    def test_versao_do_corpus_e_estavel(self):
        versao = rag.versao_corpus(str(config.PASTA_CONHECIMENTO))
        self.assertEqual(
            versao, rag.versao_corpus(str(config.PASTA_CONHECIMENTO))
        )
        self.assertTrue(versao.startswith("k"))
        self.assertLessEqual(len(versao), 10)


class FakeCursor:
    def __init__(self, linhas, log):
        self.linhas = linhas
        self.log = log

    def execute(self, sql, params=None):
        self.log.append((sql, params))

    def fetchall(self):
        return self.linhas

    def close(self):
        pass


class FakeConn:
    def __init__(self, linhas):
        self.linhas = linhas
        self.log = []

    def cursor(self):
        return FakeCursor(self.linhas, self.log)


class BuscarSituacaoTest(unittest.TestCase):
    def _criar_corpus(self, pasta):
        textos = {
            "situacao_inicio.md": "# Início\n\nNenhum disco foi movido ainda.\n",
            "situacao_disco_1.md": "# Disco 1\n\nO disco 1 foi o último movido.\n",
            "situacao_outro_disco.md": "# Outro\n\nO disco 1 não foi o último.\n",
            "regras_torre_hanoi.md": "# Regras gerais\n\nApenas um disco por vez.\n",
        }
        hashes = {}
        for nome, texto in textos.items():
            caminho = os.path.join(pasta, nome)
            with open(caminho, "w", encoding="utf-8") as arquivo:
                arquivo.write(texto)
            hashes[nome] = rag.calcular_hash(texto)
        return hashes

    def test_filtra_documentos_de_situacao_e_devolve_campos(self):
        with tempfile.TemporaryDirectory() as pasta:
            hashes = self._criar_corpus(pasta)
            vetores = {
                "situacao_inicio.md": [1.0, 0.0],
                "situacao_disco_1.md": [0.5, 1.0],
                "situacao_outro_disco.md": [0.5, 1.0],
                "regras_torre_hanoi.md": [1.0, 0.0],
            }
            linhas = [
                (
                    indice,
                    nome,
                    hashes[nome],
                    f"texto {nome}",
                    json.dumps(vetores[nome]),
                )
                for indice, nome in enumerate(hashes, start=1)
            ]
            conn = FakeConn(linhas)

            with mock.patch("rag.obter_embedding", return_value=[1.0, 0.0]):
                resultado = rag.buscar_situacao(
                    conn,
                    discos=3,
                    estado=validator.estado_inicial(3),
                    ultimo_disco_movido=None,
                    movimentos_legais=(("A", "B"), ("A", "C")),
                    modelo_embedding="nomic",
                    pasta=pasta,
                )

            self.assertEqual(len(resultado), 1)
            self.assertEqual(set(resultado[0]), {"id", "documento", "texto", "score"})
            self.assertEqual(resultado[0]["documento"], "situacao_inicio.md")
            self.assertEqual(resultado[0]["id"], 1)
            self.assertGreater(resultado[0]["score"], 0.0)

    def test_descarta_hash_antigo_do_corpus(self):
        with tempfile.TemporaryDirectory() as pasta:
            self._criar_corpus(pasta)
            linhas = [
                (
                    1,
                    "situacao_inicio.md",
                    "hash-antigo",
                    "texto antigo",
                    json.dumps([1.0, 0.0]),
                )
            ]
            conn = FakeConn(linhas)
            with mock.patch("rag.obter_embedding", return_value=[1.0, 0.0]):
                resultado = rag.buscar_situacao(
                    conn,
                    discos=3,
                    estado=validator.estado_inicial(3),
                    ultimo_disco_movido=None,
                    movimentos_legais=(("A", "B"), ("A", "C")),
                    modelo_embedding="nomic",
                    pasta=pasta,
                )
            self.assertEqual(resultado, [])


def _ollama_disponivel():
    try:
        return rag.modelo_instalado(config.MODELO_EMBEDDING)
    except Exception:
        return False


def _mysql_disponivel():
    try:
        conn = database.conectar()
        conn.close()
        return True
    except Exception:
        return False


OLLAMA_DISPONIVEL = _ollama_disponivel()
MYSQL_DISPONIVEL = _mysql_disponivel()


@unittest.skipUnless(
    OLLAMA_DISPONIVEL, "Ollama indisponível ou sem nomic-embed-text"
)
@unittest.skipUnless(MYSQL_DISPONIVEL, "MySQL indisponível")
class RecuperacaoPorSituacaoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = database.conectar()
        database.criar_tabelas(cls.conn)
        cls.digest = rag.obter_digest_modelo(config.MODELO_EMBEDDING)
        rag.indexar(
            cls.conn,
            str(config.PASTA_CONHECIMENTO),
            config.MODELO_EMBEDDING,
            cls.digest or "",
        )
        cls.resultados = {}

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()

    def test_top1_em_todos_os_estados_de_3_e_4_discos(self):
        for discos in (3, 4):
            self.resultados[discos] = avaliar_recuperacao(
                self.conn, discos, modelo_digest=self.digest
            )

        linhas = []
        for discos, resultado in self.resultados.items():
            linhas.append(
                f"{discos}D: {resultado['acertos']}/{resultado['total']}"
            )
            for situacao, agregado in sorted(
                resultado["por_situacao"].items()
            ):
                linhas.append(
                    f"  {discos}D {situacao}: "
                    f"{agregado['acertos']}/{agregado['total']}"
                )
            for falha in resultado["falhas"][:10]:
                linhas.append(f"  FALHA {discos}D {falha}")
        print("RECUPERAÇÃO POR SITUAÇÃO | " + " | ".join(linhas))

        for discos, resultado in self.resultados.items():
            with self.subTest(discos=discos):
                self.assertEqual(
                    resultado["falhas"],
                    [],
                    f"{discos}D: {resultado['falhas'][:5]}",
                )
                for situacao, agregado in resultado["por_situacao"].items():
                    self.assertEqual(
                        agregado["acertos"],
                        agregado["total"],
                        f"{discos}D {situacao}",
                    )


if __name__ == "__main__":
    unittest.main()
