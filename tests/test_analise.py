"""Testes da análise primária ITT (``analise.py``).

Nenhum teste abre MySQL ou chama Ollama: os testes de funções puras passam
linhas de ``resultados`` em memória; os testes da CLI usam mocks dos loaders.
"""

import io
import unittest
from unittest import mock

import analise
import hanoi_eval


def linha(
    tentativa,
    *,
    resolveu=False,
    status="ok",
    seed=None,
    resposta_bruta=None,
    linha_id=None,
):
    return {
        "id": linha_id,
        "tentativa": tentativa,
        "resolveu": int(bool(resolveu)),
        "status": status,
        "seed": seed,
        "resposta_bruta": resposta_bruta,
    }


def _caso_24_2_4():
    """24 acertos, 2 timeouts e 4 erros normais em n=30."""
    linhas = []
    proximo_id = 1
    for tentativa in range(1, 25):
        linhas.append(
            linha(
                tentativa,
                resolveu=True,
                status="ok",
                seed=5000 + tentativa - 1,
                resposta_bruta="A->C",
                linha_id=proximo_id,
            )
        )
        proximo_id += 1
    for tentativa in range(25, 27):
        linhas.append(
            linha(
                tentativa,
                status="timeout",
                seed=5000 + tentativa - 1,
                linha_id=proximo_id,
            )
        )
        proximo_id += 1
    for tentativa in range(27, 31):
        linhas.append(
            linha(
                tentativa,
                status="torre_incompleta",
                seed=5000 + tentativa - 1,
                resposta_bruta="A->B",
                linha_id=proximo_id,
            )
        )
        proximo_id += 1
    return linhas


class ResumoITTTest(unittest.TestCase):
    def test_24_acertos_2_invalidas_e_4_erros(self):
        linhas = _caso_24_2_4()
        resumo = analise.resumir_itt(linhas, 30)

        self.assertEqual(resumo.n_nominal, 30)
        self.assertEqual(resumo.acertos_itt, 24)
        self.assertAlmostEqual(resumo.taxa_itt, 0.8)
        self.assertAlmostEqual(resumo.taxa_itt, 24 / 30)
        self.assertEqual(resumo.n_registradas, 30)
        self.assertEqual(resumo.n_validas, 28)
        self.assertEqual(resumo.acertos_validos, 24)
        self.assertAlmostEqual(resumo.taxa_valida, 24 / 28)
        self.assertAlmostEqual(resumo.taxa_valida, 0.857142857, places=6)
        self.assertNotAlmostEqual(resumo.taxa_itt, resumo.taxa_valida)
        self.assertEqual(
            (resumo.ic_inf, resumo.ic_sup),
            hanoi_eval.intervalo_wilson(24, 30),
        )
        self.assertEqual(
            (resumo.ic_valido_inf, resumo.ic_valido_sup),
            hanoi_eval.intervalo_wilson(24, 28),
        )
        self.assertEqual(resumo.status["ok"], 24)
        self.assertEqual(resumo.status["timeout"], 2)
        self.assertEqual(resumo.status["torre_incompleta"], 4)

    def test_zero_de_trinta(self):
        resumo = analise.resumir_itt([], 30)

        self.assertEqual(resumo.n_nominal, 30)
        self.assertEqual(resumo.n_registradas, 0)
        self.assertEqual(resumo.acertos_itt, 0)
        self.assertEqual(resumo.taxa_itt, 0.0)
        self.assertEqual(resumo.n_validas, 0)
        self.assertEqual(resumo.acertos_validos, 0)
        self.assertEqual(resumo.taxa_valida, 0.0)
        self.assertEqual(
            (resumo.ic_inf, resumo.ic_sup),
            hanoi_eval.intervalo_wilson(0, 30),
        )
        self.assertEqual(resumo.ic_inf, 0.0)
        self.assertGreater(resumo.ic_sup, 0.0)
        self.assertEqual(
            (resumo.ic_valido_inf, resumo.ic_valido_sup), (0.0, 0.0)
        )
        self.assertEqual(resumo.distintas, 0)
        self.assertEqual(resumo.tentativas_com_resposta, 0)

    def test_max_resolveu_por_tentativa(self):
        linhas = [
            linha(1, status="torre_incompleta", linha_id=1),
            linha(1, resolveu=True, status="ok", linha_id=2),
            linha(2, resolveu=True, status="ok", linha_id=3),
            linha(2, status="timeout", linha_id=4),
        ]
        acertos = analise.acertos_por_tentativa(linhas, 2)

        self.assertTrue(acertos[1])
        # A falha de infraestrutura encerra a tentativa; dados mistos são
        # tratados de forma conservadora como não acerto.
        self.assertFalse(acertos[2])

    def test_falha_de_infraestrutura_em_tentativa_com_resolveu_nao_e_acerto(self):
        linhas = [
            linha(1, resolveu=True, status="ok", linha_id=1),
            linha(1, status="erro_embedding", linha_id=2),
        ]
        resumo = analise.resumir_itt(linhas, 1)

        self.assertEqual(resumo.acertos_itt, 0)
        self.assertEqual(resumo.n_validas, 0)
        self.assertEqual(resumo.taxa_itt, 0.0)

    def test_tentativa_fora_do_intervalo_e_recusada(self):
        with self.assertRaises(analise.ErroAnalise):
            analise.resumir_itt([linha(31, status="ok")], 30)

    def test_n_invalido_e_recusado(self):
        with self.assertRaises(analise.ErroAnalise):
            analise.resumir_itt([], 0)


class StatusTest(unittest.TestCase):
    def test_contagem_inclui_todos_os_tipos_conhecidos(self):
        tipos = [
            "timeout",
            "erro_ollama",
            "erro_embedding",
            "contexto_vazio",
            "lance_ilegal",
            "formato_invalido",
            "multiplos_movimentos",
            "fora_da_lista",
            "movimento_repetido",
            "ciclo",
            "limite_tentativas",
        ]
        linhas = [
            linha(indice, status=tipo, linha_id=indice)
            for indice, tipo in enumerate(tipos, start=1)
        ]
        contagem = analise.contar_status(linhas)

        for tipo in tipos:
            with self.subTest(tipo=tipo):
                self.assertEqual(contagem[tipo], 1)
        self.assertEqual(contagem["ok"], 0)
        self.assertEqual(contagem["torre_incompleta"], 0)

    def test_status_desconhecido_entra_no_fim(self):
        contagem = analise.contar_status([linha(1, status="novo_status")])
        self.assertEqual(contagem["novo_status"], 1)
        self.assertEqual(list(contagem)[-1], "novo_status")


class RespostasDistintasTest(unittest.TestCase):
    def test_conta_concatenacao_por_tentativa_valida(self):
        linhas = [
            linha(1, resolveu=True, status="ok", resposta_bruta="A->C", linha_id=1),
            linha(1, resolveu=False, status="ok", resposta_bruta="A->B", linha_id=2),
            linha(2, resolveu=True, status="ok", resposta_bruta="A->C", linha_id=3),
            linha(2, resolveu=False, status="ok", resposta_bruta="A->B", linha_id=4),
            linha(
                3,
                resolveu=True,
                status="ok",
                resposta_bruta="A->C",
                linha_id=5,
            ),
            linha(
                3,
                resolveu=False,
                status="ok",
                resposta_bruta="C->B",
                linha_id=6,
            ),
            # Tentativa inválida com resposta não entra na contagem.
            linha(4, status="timeout", resposta_bruta="X", linha_id=7),
            # Tentativa sem linha também não entra.
        ]
        distintas, com_resposta = analise.respostas_brutas_distintas(linhas, 5)

        self.assertEqual(distintas, 2)
        self.assertEqual(com_resposta, 3)

    def test_texto_vazio_e_none_nao_contam(self):
        linhas = [
            linha(1, resolveu=True, status="ok", resposta_bruta="  ", linha_id=1),
            linha(1, resolveu=False, status="ok", resposta_bruta=None, linha_id=2),
        ]
        self.assertEqual(analise.respostas_brutas_distintas(linhas, 1), (0, 0))


class McNemarPareadoTest(unittest.TestCase):
    def _execucao(self, acertos, seed_base=5000, n=10):
        linhas = []
        for indice, acertou in enumerate(acertos):
            linhas.append(
                linha(
                    indice + 1,
                    resolveu=acertou,
                    status="ok" if acertou else "torre_incompleta",
                    seed=seed_base + indice,
                    linha_id=indice + 1,
                )
            )
        return linhas

    def test_pareia_por_seed_e_calcula_b_c_p(self):
        # A acerta 5000..5003; B acerta 5004; empates nos demais.
        linhas_a = self._execucao([True] * 4 + [False] * 6)
        linhas_b = self._execucao([False] * 4 + [True] + [False] * 5)
        # Ordem de B invertida para garantir que o pareamento usa a seed.
        linhas_b.reverse()

        comparacao = analise.comparar_pareado(linhas_a, 10, linhas_b, 10)

        self.assertEqual(comparacao.n, 10)
        self.assertEqual(comparacao.b, 4)
        self.assertEqual(comparacao.c, 1)
        self.assertAlmostEqual(comparacao.p, 6 / 32)
        self.assertEqual(comparacao.seeds, tuple(range(5000, 5010)))

    def test_recusa_seeds_diferentes(self):
        linhas_a = self._execucao([True] * 10)
        linhas_b = self._execucao([False] * 10, seed_base=5100)

        with self.assertRaises(analise.ErroAnalise) as contexto:
            analise.comparar_pareado(linhas_a, 10, linhas_b, 10)
        self.assertIn("seeds diferentes", str(contexto.exception))

    def test_recusa_n_diferente(self):
        linhas_a = self._execucao([True] * 10)
        linhas_b = self._execucao([True] * 9)

        with self.assertRaises(analise.ErroAnalise) as contexto:
            analise.comparar_pareado(linhas_a, 10, linhas_b, 9)
        self.assertIn("n diferente", str(contexto.exception))

    def test_recusa_seed_ausente(self):
        linhas_a = self._execucao([True] * 10)
        linhas_b = self._execucao([False] * 10)
        linhas_b[3]["seed"] = None

        with self.assertRaises(analise.ErroAnalise) as contexto:
            analise.comparar_pareado(linhas_a, 10, linhas_b, 10)
        self.assertIn("seed ausente", str(contexto.exception))

    def test_recusa_seed_repetida(self):
        linhas_a = self._execucao([True] * 10)
        linhas_b = self._execucao([False] * 10)
        linhas_b[1]["seed"] = linhas_b[0]["seed"]

        with self.assertRaises(analise.ErroAnalise):
            analise.comparar_pareado(linhas_a, 10, linhas_b, 10)


class CliAnaliseTest(unittest.TestCase):
    def _execucao(self, execucao_id, modo, repeticoes=30, discos=3):
        return {
            "id": execucao_id,
            "modo": modo,
            "prompt_versao": "v7",
            "discos": discos,
            "repeticoes": repeticoes,
            "modelo": "qwen2.5:3b",
            "rag_versao": "k70c83b90",
        }

    def test_recusa_n_diferente_do_cadastrado(self):
        conn = mock.MagicMock()
        execucao = self._execucao(1, "rag-passo", repeticoes=29)
        with (
            mock.patch("analise.database.conectar", return_value=conn),
            mock.patch(
                "analise.carregar_execucoes", return_value=[execucao]
            ) as carregar,
            mock.patch("analise.carregar_resultados") as resultados,
            mock.patch("sys.stdout", new_callable=io.StringIO) as saida,
        ):
            codigo = analise.main(
                ["--execucoes", "1", "--discos", "3", "--n", "30"]
            )

        self.assertEqual(codigo, 1)
        self.assertIn("repeticoes=29", saida.getvalue())
        self.assertIn("--n 30", saida.getvalue())
        carregar.assert_called_once()
        resultados.assert_not_called()
        conn.close.assert_called_once()

    def test_recusa_discos_diferente_do_cadastrado(self):
        conn = mock.MagicMock()
        execucao = self._execucao(1, "rag-passo", discos=4)
        with (
            mock.patch("analise.database.conectar", return_value=conn),
            mock.patch("analise.carregar_execucoes", return_value=[execucao]),
            mock.patch("analise.carregar_resultados") as resultados,
            mock.patch("sys.stdout", new_callable=io.StringIO) as saida,
        ):
            codigo = analise.main(
                ["--execucoes", "1", "--discos", "3", "--n", "30"]
            )

        self.assertEqual(codigo, 1)
        self.assertIn("discos=4", saida.getvalue())
        resultados.assert_not_called()

    def test_relatorio_mostra_itt_e_mcnemar(self):
        conn = mock.MagicMock()
        execucoes = [
            self._execucao(1, "rag-passo", repeticoes=3),
            self._execucao(2, "sem-contexto", repeticoes=3),
            self._execucao(3, "sorteio", repeticoes=3),
        ]
        linhas_a = [
            linha(1, resolveu=True, status="ok", seed=5000, linha_id=1),
            linha(2, resolveu=True, status="ok", seed=5001, linha_id=2),
            linha(3, resolveu=True, status="ok", seed=5002, linha_id=3),
        ]
        linhas_b = [
            linha(1, resolveu=True, status="ok", seed=5000, linha_id=4),
            linha(2, status="torre_incompleta", seed=5001, linha_id=5),
            linha(3, status="torre_incompleta", seed=5002, linha_id=6),
        ]
        linhas_sorteio = [
            linha(1, status="torre_incompleta", seed=5000, linha_id=7),
            linha(2, status="limite_tentativas", seed=5001, linha_id=8),
            linha(3, status="torre_incompleta", seed=5002, linha_id=9),
        ]
        resultados = {1: linhas_a, 2: linhas_b, 3: linhas_sorteio}
        with (
            mock.patch("analise.database.conectar", return_value=conn),
            mock.patch(
                "analise.carregar_execucoes", return_value=execucoes
            ),
            mock.patch(
                "analise.carregar_resultados",
                side_effect=lambda _conn, execucao_id: resultados[execucao_id],
            ),
            mock.patch("sys.stdout", new_callable=io.StringIO) as saida,
        ):
            codigo = analise.main(
                ["--execucoes", "1,2,3", "--discos", "3", "--n", "3"]
            )

        texto = saida.getvalue()
        self.assertEqual(codigo, 0)
        self.assertIn("Análise primária ITT", texto)
        self.assertIn("ITT (primária): 3/3 = 100,0%", texto)
        self.assertIn("Válidas (secundária): 3/3 = 100,0%", texto)
        self.assertIn("b=2 | c=0 | p=0.250000", texto)
        self.assertIn("sorteio: apenas descritivo", texto)
        self.assertNotIn("rag-passo (#1) vs sorteio", texto)
        conn.close.assert_called_once()

    def test_ids_invalidos_e_repetidos(self):
        with mock.patch("sys.stdout", new_callable=io.StringIO):
            self.assertEqual(
                analise.main(["--execucoes", "1,x", "--discos", "3", "--n", "30"]),
                1,
            )
            self.assertEqual(
                analise.main(["--execucoes", "1,1", "--discos", "3", "--n", "30"]),
                1,
            )


if __name__ == "__main__":
    unittest.main()
