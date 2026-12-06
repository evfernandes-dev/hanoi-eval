"""Testes do prompt v7 e das condições rag-passo, sem-contexto e irrelevante.

Nenhum teste daqui chama Ollama ou MySQL: a busca, a geração e a gravação são
substituídas por mocks. O teste de integração real fica na fumaça manual.
"""

import io
import json
import re
import statistics
import unittest
from unittest import mock

import config
import hanoi_eval
import loop_passos
import rag
import validator

SOLUCAO_3D = [
    "A->C",
    "A->B",
    "C->B",
    "A->C",
    "B->A",
    "B->C",
    "A->C",
]

TRECHO = {
    "id": 7,
    "documento": "situacao_inicio.md",
    "texto": (
        "# Situação inicial: nenhum disco foi movido\n\n"
        "Situação inicial. O tabuleiro está no estado inicial."
    ),
    "score": 0.912345,
}


def contexto_inicial(discos=3, seed=6100, rejeicao=None, ultimo=None):
    estado = validator.estado_inicial(discos)
    return loop_passos.ContextoPasso(
        discos=discos,
        estado=validator.copiar_estado(estado),
        movimentos_legais=tuple(validator.movimentos_legais(estado)),
        movimentos_feitos=0,
        limite_movimentos=2 * (2**discos - 1),
        ultimo_disco_movido=ultimo,
        tentativa_estado=1,
        seed=seed,
        historico=(),
        rejeicao_anterior=rejeicao,
    )


def _pedacos(prompt):
    """Separa prefixo, bloco de conhecimento e sufixo do prompt v7."""
    marcador = "Conhecimento disponível:\n"
    prefixo, resto = prompt.split(marcador, 1)
    pedaco = "Escolha exatamente um movimento"
    bloco, cauda = resto.split(pedaco, 1)
    return prefixo, bloco.strip("\n"), pedaco + cauda


def _linha_de_rejeicao(prompt):
    for linha in prompt.splitlines():
        if linha.startswith("A escolha anterior foi rejeitada:"):
            return linha
    return None


def _executar(modo, *, conn=None, modelo_digest=None):
    politica = hanoi_eval.criar_politica_v7(
        conn, modo, modelo_digest=modelo_digest
    )
    return loop_passos.executar_tentativa_passos(
        object(),
        1,
        3,
        1,
        6100,
        politica,
        modelo=config.MODELO,
        temperatura=config.TEMPERATURA,
        verbose=False,
    )


class PromptV7Test(unittest.TestCase):
    def test_esqueleto_identico_entre_as_tres_condicoes(self):
        contexto = contexto_inicial(4)
        pedacos = [
            _pedacos(
                hanoi_eval.montar_prompt_v7(
                    contexto.discos,
                    contexto.estado,
                    contexto.movimentos_legais,
                    contexto.ultimo_disco_movido,
                    conhecimento,
                )
            )
            for conhecimento in ("", hanoi_eval.TEXTO_IRRELEVANTE, TRECHO["texto"])
        ]

        self.assertEqual(pedacos[0][0], pedacos[1][0])
        self.assertEqual(pedacos[0][0], pedacos[2][0])
        self.assertEqual(pedacos[0][2], pedacos[1][2])
        self.assertEqual(pedacos[0][2], pedacos[2][2])
        self.assertEqual(pedacos[0][1], "")
        self.assertEqual(pedacos[1][1], hanoi_eval.TEXTO_IRRELEVANTE)
        self.assertEqual(pedacos[2][1], TRECHO["texto"])

    def test_prompt_tem_tarefa_estado_legais_ultimo_disco_e_pedido(self):
        contexto = contexto_inicial(4, ultimo=1)
        prompt = hanoi_eval.montar_prompt_v7(
            contexto.discos,
            contexto.estado,
            contexto.movimentos_legais,
            contexto.ultimo_disco_movido,
            "",
        )

        self.assertIn("Torre de Hanói com 4 discos", prompt)
        self.assertIn("Os pinos são A, B e C", prompt)
        self.assertIn("terminar todos na haste C", prompt)
        self.assertIn("Estado atual (listas da base para o topo): A=[4,3,2,1]", prompt)
        self.assertIn("Movimentos legais neste estado: A->B, A->C", prompt)
        self.assertIn("Último disco movido: disco 1", prompt)
        self.assertIn("Conhecimento disponível:", prompt)
        self.assertIn("exatamente um movimento", prompt)
        self.assertIn("ORIGEM->DESTINO", prompt)
        self.assertIn("Não escreva explicações.", prompt)
        self.assertEqual(prompt.count("Escolha exatamente um movimento"), 1)

    def test_prompt_e_deterministico(self):
        argumentos = (3, {"A": [3, 2, 1], "B": [], "C": []}, (("A", "B"),), None, "x")
        self.assertEqual(
            hanoi_eval.montar_prompt_v7(*argumentos),
            hanoi_eval.montar_prompt_v7(*argumentos),
        )

    def test_rejeicao_anterior_aparece_igual_nas_tres_condicoes(self):
        contexto = contexto_inicial(rejeicao="o movimento A->C retorna a um estado já visitado")
        linhas = [
            _linha_de_rejeicao(
                hanoi_eval.montar_prompt_v7(
                    contexto.discos,
                    contexto.estado,
                    contexto.movimentos_legais,
                    contexto.ultimo_disco_movido,
                    conhecimento,
                    contexto.rejeicao_anterior,
                )
            )
            for conhecimento in ("", hanoi_eval.TEXTO_IRRELEVANTE, TRECHO["texto"])
        ]

        self.assertEqual(
            linhas,
            [
                "A escolha anterior foi rejeitada: o movimento A->C retorna a "
                "um estado já visitado. Escolha outra opção da lista.",
            ]
            * 3,
        )

    def test_rejeita_discos_invalidos(self):
        with self.assertRaises(ValueError):
            hanoi_eval.montar_prompt_v7(
                0, {"A": [], "B": [], "C": []}, (), None, ""
            )


class PoliticaRagPassoTest(unittest.TestCase):
    def test_busca_a_cada_decisao_e_grava_chunks_com_documento(self):
        respostas = iter(SOLUCAO_3D)
        with (
            mock.patch(
                "hanoi_eval.rag.buscar_situacao", return_value=[TRECHO]
            ) as buscar,
            mock.patch(
                "hanoi_eval.chamar_ollama",
                side_effect=lambda *args, **kwargs: next(respostas),
            ) as chamar,
            mock.patch("loop_passos.database.registrar_resultado") as registrar,
        ):
            tentativa = _executar(
                "rag-passo", conn=object(), modelo_digest="digest"
            )

        self.assertTrue(tentativa.sucesso)
        self.assertEqual(buscar.call_count, 7)
        self.assertEqual(chamar.call_count, 7)
        self.assertEqual(buscar.call_args.kwargs["limite"], 1)
        self.assertEqual(buscar.call_args.kwargs["modelo_digest"], "digest")
        self.assertEqual(registrar.call_count, 7)

        linhas = [chamada.kwargs for chamada in registrar.call_args_list]
        for linha in linhas:
            self.assertTrue(linha["usou_rag"])
            chunks = json.loads(linha["chunks"])
            self.assertEqual(
                chunks,
                [
                    {
                        "id": 7,
                        "documento": "situacao_inicio.md",
                        "score": 0.9123,
                        "texto": TRECHO["texto"],
                    }
                ],
            )
            self.assertIn(TRECHO["texto"], linha["prompt"])
            self.assertIn("Conhecimento disponível:", linha["prompt"])

    def test_busca_vazia_encerra_com_erro_de_infraestrutura(self):
        politica = hanoi_eval.criar_politica_v7(object(), "rag-passo")
        with (
            mock.patch("hanoi_eval.rag.buscar_situacao", return_value=[]),
            mock.patch("hanoi_eval.chamar_ollama") as chamar,
        ):
            decisao = politica(contexto_inicial())

        self.assertTrue(decisao.infraestrutura)
        self.assertEqual(decisao.status, "contexto_vazio")
        self.assertFalse(decisao.fatal)
        chamar.assert_not_called()

    def test_falha_de_busca_vira_decisao_de_infraestrutura(self):
        politica = hanoi_eval.criar_politica_v7(object(), "rag-passo")
        with (
            mock.patch(
                "hanoi_eval.rag.buscar_situacao",
                side_effect=hanoi_eval.requests.exceptions.ReadTimeout("demorou"),
            ),
            mock.patch("hanoi_eval.chamar_ollama") as chamar,
        ):
            decisao = politica(contexto_inicial())

        self.assertTrue(decisao.infraestrutura)
        self.assertEqual(decisao.status, "timeout")
        self.assertFalse(decisao.fatal)
        chamar.assert_not_called()

    def test_modo_desconhecido_e_rejeitado(self):
        with self.assertRaises(ValueError):
            hanoi_eval.criar_politica_v7(None, "rag")


class ControlesV7Test(unittest.TestCase):
    def _rodar_controle(self, modo, conhecimento_esperado):
        respostas = iter(SOLUCAO_3D)
        with (
            mock.patch("hanoi_eval.rag.buscar_situacao") as buscar,
            mock.patch(
                "hanoi_eval.chamar_ollama",
                side_effect=lambda *args, **kwargs: next(respostas),
            ),
            mock.patch("loop_passos.database.registrar_resultado") as registrar,
        ):
            tentativa = _executar(modo)

        buscar.assert_not_called()
        self.assertTrue(tentativa.sucesso)
        linhas = [chamada.kwargs for chamada in registrar.call_args_list]
        self.assertEqual(len(linhas), 7)
        for linha in linhas:
            self.assertIsNone(linha["chunks"])
            self.assertFalse(linha["usou_rag"])
            if conhecimento_esperado:
                self.assertIn(conhecimento_esperado, linha["prompt"])
            else:
                self.assertIn("Conhecimento disponível:\n\nEscolha", linha["prompt"])
        return linhas

    def test_sem_contexto_nao_busca_e_grava_chunks_nulo(self):
        self._rodar_controle("sem-contexto", None)

    def test_irrelevante_nao_busca_e_grava_chunks_nulo(self):
        linhas = self._rodar_controle("irrelevante", hanoi_eval.TEXTO_IRRELEVANTE)
        self.assertTrue(
            all("Torre de Hanói" in linha["prompt"] for linha in linhas)
        )


class FalhasOllamaTest(unittest.TestCase):
    def test_timeout_vira_decisao_de_infraestrutura_nao_fatal(self):
        politica = hanoi_eval.criar_politica_v7(None, "sem-contexto")
        with mock.patch(
            "hanoi_eval.chamar_ollama",
            side_effect=hanoi_eval.OllamaErro("timeout na geração", "timeout"),
        ):
            decisao = politica(contexto_inicial())

        self.assertTrue(decisao.infraestrutura)
        self.assertFalse(decisao.fatal)
        self.assertEqual(decisao.status, "timeout")
        self.assertIsNotNone(decisao.prompt)
        self.assertIsNone(decisao.chunks)

    def test_conexao_recusada_e_fatal(self):
        politica = hanoi_eval.criar_politica_v7(None, "sem-contexto")
        with mock.patch(
            "hanoi_eval.chamar_ollama",
            side_effect=hanoi_eval.OllamaErro(
                "O Ollama não está rodando", "erro_ollama", fatal=True
            ),
        ):
            decisao = politica(contexto_inicial())

        self.assertTrue(decisao.infraestrutura)
        self.assertTrue(decisao.fatal)
        self.assertEqual(decisao.status, "erro_ollama")

    def test_loop_grava_falha_de_infraestrutura_e_encerra_invalida(self):
        with (
            mock.patch(
                "hanoi_eval.chamar_ollama",
                side_effect=hanoi_eval.OllamaErro("timeout na geração", "timeout"),
            ),
            mock.patch("loop_passos.database.registrar_resultado") as registrar,
        ):
            tentativa = _executar("sem-contexto")

        self.assertFalse(tentativa.sucesso)
        self.assertFalse(tentativa.valida)
        self.assertEqual(registrar.call_count, 1)
        parametros = registrar.call_args.kwargs
        self.assertEqual(parametros["status"], "timeout")
        self.assertIsNone(parametros["chunks"])
        self.assertFalse(parametros["usou_rag"])
        self.assertEqual(parametros["prompt"], hanoi_eval.montar_prompt_v7(
            3,
            validator.estado_inicial(3),
            validator.movimentos_legais(validator.estado_inicial(3)),
            None,
            "",
        ))


class TextoIrrelevanteTest(unittest.TestCase):
    def _tamanhos_das_situacoes(self):
        documentos = {
            documento["documento"]: documento["trechos"][0]
            for documento in rag.carregar_documentos(str(config.PASTA_CONHECIMENTO))
        }
        return [len(documentos[nome]) for nome in rag.DOCUMENTOS_SITUACAO]

    def test_tamanho_dentro_da_tolerancia_da_mediana(self):
        mediana = statistics.median(self._tamanhos_das_situacoes())
        self.assertGreaterEqual(len(hanoi_eval.TEXTO_IRRELEVANTE), mediana * 0.9)
        self.assertLessEqual(len(hanoi_eval.TEXTO_IRRELEVANTE), mediana * 1.1)

    def test_nao_tem_termos_do_problema(self):
        texto = hanoi_eval.TEXTO_IRRELEVANTE.lower()
        for termo in (
            "torre",
            "hanói",
            "hanoi",
            "disco",
            "haste",
            "pino",
            "movimento",
            "mover",
            "mova",
            "jogada",
            "jogo",
            "quebra-cabeça",
            "regra",
            "estado",
            "origem",
            "destino",
            "ciclo",
            "legal",
            "ilegal",
            "resolver",
            "solução",
            "gabarito",
            "exemplo",
            "passo",
            "ímpar",
            "total",
        ):
            with self.subTest(termo=termo):
                self.assertIsNone(re.search(rf"\b{re.escape(termo)}", texto))
        self.assertNotIn("->", hanoi_eval.TEXTO_IRRELEVANTE)
        self.assertNotRegex(hanoi_eval.TEXTO_IRRELEVANTE.lower(), r"\b[34]\s+discos\b")


class CliV7Test(unittest.TestCase):
    def _rodar(self, estrategia, extra=None):
        conn = mock.MagicMock()
        tentativa = loop_passos.TentativaPassos(
            sucesso=True,
            valida=True,
            tempo=0.0,
            movimentos=7,
            etapas_ok=0,
            resposta="A->C",
        )
        argumentos = [
            "--estrategia",
            estrategia,
            "--discos",
            "3",
            "--repeticoes",
            "1",
            "--seed-base",
            "6100",
        ] + list(extra or [])
        with (
            mock.patch("hanoi_eval.verificar_modelos", return_value=True) as verificar,
            mock.patch("hanoi_eval.obter_digest_modelo", return_value="digest-geracao"),
            mock.patch("hanoi_eval.database.conectar", return_value=conn),
            mock.patch("hanoi_eval.database.criar_tabelas"),
            mock.patch(
                "hanoi_eval.database.criar_execucao", return_value=123
            ) as criar,
            mock.patch("hanoi_eval.database.salvar_resumo"),
            mock.patch("hanoi_eval.resumir", return_value={"discos": 3}),
            mock.patch(
                "hanoi_eval.loop_passos.executar_tentativa_passos",
                return_value=tentativa,
            ) as executar,
            mock.patch(
                "hanoi_eval.rag.obter_digest_modelo",
                return_value="digest-embedding",
            ) as digest_embedding,
            mock.patch("hanoi_eval.rag.indexar") as indexar,
            mock.patch("hanoi_eval.rag.versao_corpus", return_value="k70c83b90"),
        ):
            codigo = hanoi_eval.main(argumentos)

        self.assertEqual(codigo, 0)
        return criar.call_args.kwargs, executar, verificar, indexar, digest_embedding

    def test_rag_passo_grava_modo_v7_e_indexa_uma_vez(self):
        parametros, executar, verificar, indexar, digest_embedding = self._rodar(
            "rag-passo"
        )

        self.assertEqual(parametros["modo"], "rag-passo")
        self.assertEqual(parametros["prompt_versao"], "v7")
        self.assertEqual(parametros["modelo"], config.MODELO)
        self.assertEqual(parametros["rag_versao"], "k70c83b90")
        self.assertEqual(parametros["embedding_digest"], "digest-embedding")
        verificar.assert_called_once_with(True)
        indexar.assert_called_once()
        self.assertEqual(indexar.call_args.args[1], config.PASTA_CONHECIMENTO)
        digest_embedding.assert_called_once_with(config.MODELO_EMBEDDING)
        self.assertEqual(executar.call_args.args[4], 6100)
        self.assertAlmostEqual(
            executar.call_args.kwargs["temperatura"], config.TEMPERATURA
        )
        self.assertTrue(callable(executar.call_args.args[5]))

    def test_controles_gravam_modo_v7_sem_indexar(self):
        for estrategia in ("sem-contexto", "irrelevante"):
            with self.subTest(estrategia=estrategia):
                parametros, executar, verificar, indexar, _ = self._rodar(
                    estrategia
                )
                self.assertEqual(parametros["modo"], estrategia)
                self.assertEqual(parametros["prompt_versao"], "v7")
                self.assertIsNone(parametros["rag_versao"])
                self.assertIsNone(parametros["embedding_digest"])
                verificar.assert_called_once_with(False)
                indexar.assert_not_called()
                self.assertEqual(executar.call_args.args[4], 6100)

    def test_prompt_versao_da_cli_nao_sobrescreve_v7(self):
        parametros, _, _, _, _ = self._rodar(
            "irrelevante", ["--prompt-versao", "v5b"]
        )
        self.assertEqual(parametros["prompt_versao"], "v7")


class CorpusGuardTest(unittest.TestCase):
    def test_condicoes_v7_recusam_corpus_antes_de_rede_e_banco(self):
        for estrategia in hanoi_eval.MODOS_V7:
            with self.subTest(estrategia=estrategia):
                with (
                    mock.patch("hanoi_eval.database.conectar") as conectar,
                    mock.patch("hanoi_eval.verificar_modelos") as verificar,
                    mock.patch("hanoi_eval.rag.indexar") as indexar,
                    mock.patch("hanoi_eval.obter_digest_modelo") as digest,
                    mock.patch("hanoi_eval.requests.post") as post,
                    mock.patch("sys.stdout", new_callable=io.StringIO) as saida,
                ):
                    codigo = hanoi_eval.main(
                        [
                            "--estrategia",
                            estrategia,
                            "--discos",
                            "3",
                            "--repeticoes",
                            "1",
                            "--corpus",
                            str(config.PASTA_CONHECIMENTO),
                        ]
                    )
                self.assertEqual(codigo, 1)
                self.assertIn("remova --corpus", saida.getvalue())
                self.assertIn("usam sempre knowledge/", saida.getvalue())
                for chamada in (conectar, verificar, indexar, digest, post):
                    chamada.assert_not_called()

    def test_rag_legado_continua_aceitando_corpus(self):
        with (
            mock.patch(
                "hanoi_eval.verificar_modelos", return_value=False
            ) as verificar,
            mock.patch("hanoi_eval.database.conectar") as conectar,
        ):
            codigo = hanoi_eval.main(
                [
                    "--estrategia",
                    "rag",
                    "--discos",
                    "3",
                    "--repeticoes",
                    "1",
                    "--corpus",
                    str(config.PASTA_CONHECIMENTO),
                ]
            )

        self.assertEqual(codigo, 1)
        verificar.assert_called_once_with(True)
        conectar.assert_not_called()


if __name__ == "__main__":
    unittest.main()
