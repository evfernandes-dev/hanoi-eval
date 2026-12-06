import io
import json
import unittest
from unittest import mock

import loop_passos

SOLUCAO_3D = [
    "A->C",
    "A->B",
    "C->B",
    "A->C",
    "B->A",
    "B->C",
    "A->C",
]

SOLUCAO_2D = [
    "A->C",
    "C->A",
    "A->B",
    "C->A",
    "B->C",
    "A->C",
]


def politica_sequencia(respostas):
    respostas = list(respostas)
    chamadas = {"n": 0}

    def politica(contexto):
        indice = chamadas["n"]
        chamadas["n"] += 1
        if indice >= len(respostas):
            raise AssertionError("a política scripted acabou")
        return loop_passos.Decisao(resposta_bruta=respostas[indice])

    return politica


class ExecutarPassosTest(unittest.TestCase):
    def test_sequencia_planejada_resolve_e_grava_cada_decisao(self):
        with mock.patch("loop_passos.database.registrar_resultado") as registrar:
            tentativa = loop_passos.executar_tentativa_passos(
                object(),
                10,
                3,
                1,
                1000,
                politica_sequencia(SOLUCAO_3D),
                modelo="sorteio",
                verbose=False,
            )

        self.assertTrue(tentativa.sucesso)
        self.assertTrue(tentativa.valida)
        self.assertEqual(tentativa.movimentos, 7)
        self.assertEqual(registrar.call_count, 7)
        linhas = [chamada.kwargs for chamada in registrar.call_args_list]
        self.assertEqual(
            [linha["resolveu"] for linha in linhas],
            [False] * 6 + [True],
        )
        self.assertTrue(all(linha["chunks"] is None for linha in linhas))
        self.assertTrue(all(linha["usou_rag"] is False for linha in linhas))
        self.assertEqual(
            json.loads(linhas[-1]["estado_final"]),
            {"A": [], "B": [], "C": [3, 2, 1]},
        )
        self.assertEqual(linhas[0]["movimentos_feitos"], 1)
        self.assertEqual(linhas[-1]["movimentos_minimos"], 7)

    def test_contexto_mostra_estado_lista_legal_e_ultimo_disco(self):
        vistos = []

        def politica(contexto):
            vistos.append(contexto)
            indice = len(vistos) - 1
            return loop_passos.Decisao(resposta_bruta=SOLUCAO_3D[indice])

        with mock.patch("loop_passos.database.registrar_resultado"):
            tentativa = loop_passos.executar_tentativa_passos(
                None,
                None,
                3,
                1,
                2000,
                politica,
                verbose=False,
            )

        self.assertTrue(tentativa.sucesso)
        self.assertEqual(len(vistos), 7)
        primeiro = vistos[0]
        self.assertEqual(primeiro.estado, {"A": [3, 2, 1], "B": [], "C": []})
        self.assertEqual(primeiro.movimentos_legais, (("A", "B"), ("A", "C")))
        self.assertIsNone(primeiro.ultimo_disco_movido)
        self.assertEqual(primeiro.movimentos_feitos, 0)
        self.assertEqual(primeiro.limite_movimentos, 14)
        self.assertEqual(primeiro.tentativa_estado, 1)
        segundo = vistos[1]
        self.assertEqual(segundo.estado, {"A": [3, 2], "B": [], "C": [1]})
        self.assertEqual(segundo.ultimo_disco_movido, 1)
        self.assertEqual(segundo.movimentos_feitos, 1)
        terceiro = vistos[2]
        self.assertEqual(terceiro.ultimo_disco_movido, 2)

    def test_contexto_traz_rejeicao_anterior(self):
        vistos = []
        respostas = ["B->C", "A->B", "A->C", "B->C"]

        def politica(contexto):
            vistos.append(contexto)
            return loop_passos.Decisao(
                resposta_bruta=respostas[len(vistos) - 1]
            )

        with mock.patch("loop_passos.database.registrar_resultado"):
            tentativa = loop_passos.executar_tentativa_passos(
                None,
                None,
                2,
                1,
                11000,
                politica,
                verbose=False,
            )

        self.assertTrue(tentativa.sucesso)
        self.assertIsNone(vistos[0].rejeicao_anterior)
        self.assertIn("não está na lista legal", vistos[1].rejeicao_anterior)
        self.assertIsNone(vistos[2].rejeicao_anterior)
        self.assertEqual(vistos[2].tentativa_estado, 1)

    def test_ciclo_nao_altera_estado_e_permite_continuar(self):
        with mock.patch("loop_passos.database.registrar_resultado") as registrar:
            tentativa = loop_passos.executar_tentativa_passos(
                object(),
                11,
                2,
                1,
                3000,
                politica_sequencia(SOLUCAO_2D),
                verbose=False,
            )

        self.assertTrue(tentativa.sucesso)
        self.assertEqual(tentativa.movimentos, 5)
        self.assertEqual(registrar.call_count, 6)
        linhas = [chamada.kwargs for chamada in registrar.call_args_list]
        self.assertEqual(linhas[0]["status"], "ok")
        self.assertEqual(linhas[1]["status"], "ciclo")
        self.assertEqual(
            json.loads(linhas[1]["estado_final"]),
            {"A": [2], "B": [], "C": [1]},
        )
        self.assertEqual(linhas[1]["movimentos_feitos"], 0)

    def test_tres_falhas_no_mesmo_estado_encerram_com_limite(self):
        with mock.patch("loop_passos.database.registrar_resultado") as registrar:
            tentativa = loop_passos.executar_tentativa_passos(
                object(),
                12,
                3,
                1,
                4000,
                lambda contexto: loop_passos.Decisao(resposta_bruta="B->C"),
                verbose=False,
            )

        self.assertFalse(tentativa.sucesso)
        self.assertTrue(tentativa.valida)
        self.assertEqual(tentativa.movimentos, 0)
        self.assertEqual(registrar.call_count, 3)
        linhas = [chamada.kwargs for chamada in registrar.call_args_list]
        self.assertEqual(
            [linha["status"] for linha in linhas],
            ["fora_da_lista", "movimento_repetido", "limite_tentativas"],
        )
        for linha in linhas:
            self.assertEqual(
                json.loads(linha["estado_final"]),
                {"A": [3, 2, 1], "B": [], "C": []},
            )
            self.assertFalse(linha["resolveu"])

    def test_limite_de_movimentos_registra_torre_incompleta(self):
        with mock.patch("loop_passos.database.registrar_resultado") as registrar:
            tentativa = loop_passos.executar_tentativa_passos(
                object(),
                13,
                2,
                1,
                5000,
                politica_sequencia(["A->C", "A->B"]),
                limite_movimentos=2,
                verbose=False,
            )

        self.assertFalse(tentativa.sucesso)
        self.assertEqual(tentativa.movimentos, 2)
        self.assertEqual(registrar.call_count, 3)
        ultima = registrar.call_args.kwargs
        self.assertEqual(ultima["status"], "torre_incompleta")
        self.assertEqual(ultima["movimentos_feitos"], 0)
        self.assertIn("limite de 2 movimentos", ultima["erro"])
        self.assertEqual(
            json.loads(ultima["estado_final"]),
            {"A": [], "B": [2], "C": [1]},
        )

    def test_chunks_e_prompt_da_politica_sao_gravados(self):
        def politica(contexto):
            return loop_passos.Decisao(
                resposta_bruta="A->C",
                prompt="prompt v7",
                chunks='[{"documento": "regras.md", "score": 0.9}]',
                tempo_segundos=0.25,
            )

        with mock.patch("loop_passos.database.registrar_resultado") as registrar:
            loop_passos.executar_tentativa_passos(
                object(),
                14,
                2,
                1,
                6000,
                politica,
                modelo="qwen2.5:3b",
                temperatura=0.5,
                limite_movimentos=1,
                verbose=False,
            )

        primeira = registrar.call_args_list[0].kwargs
        self.assertEqual(
            primeira["chunks"],
            '[{"documento": "regras.md", "score": 0.9}]',
        )
        self.assertEqual(primeira["prompt"], "prompt v7")
        self.assertTrue(primeira["usou_rag"])
        self.assertEqual(primeira["temperatura"], 0.5)
        self.assertAlmostEqual(primeira["tempo_segundos"], 0.25)

    def test_sem_conexao_nao_grava(self):
        with mock.patch("loop_passos.database.registrar_resultado") as registrar:
            tentativa = loop_passos.executar_tentativa_passos(
                None,
                None,
                3,
                1,
                7000,
                politica_sequencia(SOLUCAO_3D),
                verbose=False,
            )

        self.assertTrue(tentativa.sucesso)
        registrar.assert_not_called()

    def test_decisao_de_infraestrutura_encerra_invalida(self):
        def politica(contexto):
            return loop_passos.Decisao(
                status="timeout",
                erro="demorou",
                infraestrutura=True,
                tempo_segundos=1.5,
            )

        with mock.patch("loop_passos.database.registrar_resultado") as registrar:
            tentativa = loop_passos.executar_tentativa_passos(
                object(), 17, 3, 1, 10000, politica, verbose=False
            )

        self.assertFalse(tentativa.sucesso)
        self.assertFalse(tentativa.valida)
        self.assertEqual(registrar.call_count, 1)
        parametros = registrar.call_args.kwargs
        self.assertEqual(parametros["status"], "timeout")
        self.assertAlmostEqual(parametros["tempo_segundos"], 1.5)
        self.assertEqual(
            json.loads(parametros["estado_final"]),
            {"A": [3, 2, 1], "B": [], "C": []},
        )

    def test_erro_de_politica_nao_fatal_encerra_invalida(self):
        def politica(contexto):
            raise loop_passos.ErroPolitica("timeout", status="timeout")

        with mock.patch("loop_passos.database.registrar_resultado") as registrar:
            tentativa = loop_passos.executar_tentativa_passos(
                object(), 15, 3, 1, 8000, politica, verbose=False
            )

        self.assertFalse(tentativa.sucesso)
        self.assertFalse(tentativa.valida)
        self.assertEqual(registrar.call_count, 1)
        self.assertEqual(registrar.call_args.kwargs["status"], "timeout")

    def test_erro_de_politica_fatal_registra_e_propaga(self):
        def politica(contexto):
            raise loop_passos.ErroPolitica(
                "offline", status="erro_ollama", fatal=True
            )

        with (
            mock.patch("loop_passos.database.registrar_resultado") as registrar,
            self.assertRaises(loop_passos.ErroPolitica),
        ):
            loop_passos.executar_tentativa_passos(
                object(), 16, 3, 1, 9000, politica, verbose=False
            )

        self.assertEqual(registrar.call_count, 1)
        self.assertEqual(registrar.call_args.kwargs["status"], "erro_ollama")


class SorteioTest(unittest.TestCase):
    def test_politica_reprodutivel_por_seed(self):
        contexto = loop_passos.ContextoPasso(
            discos=3,
            estado={"A": [3, 2, 1], "B": [], "C": []},
            movimentos_legais=(("A", "B"), ("A", "C")),
            movimentos_feitos=0,
            limite_movimentos=14,
            ultimo_disco_movido=None,
            tentativa_estado=1,
            seed=123,
            historico=(),
        )
        primeira = loop_passos.criar_politica_sorteio(123)
        segunda = loop_passos.criar_politica_sorteio(123)
        sequencia_a = [primeira(contexto).resposta_bruta for _ in range(20)]
        sequencia_b = [segunda(contexto).resposta_bruta for _ in range(20)]
        self.assertEqual(sequencia_a, sequencia_b)
        self.assertTrue(
            all(movimento in ("A->B", "A->C") for movimento in sequencia_a)
        )

    def test_sorteio_nao_grava_chunks_e_usa_seed(self):
        with mock.patch("loop_passos.database.registrar_resultado") as registrar:
            tentativa = loop_passos.executar_tentativa_passos(
                object(),
                20,
                3,
                1,
                5000,
                loop_passos.criar_politica_sorteio(5000),
                modelo="sorteio",
                temperatura=None,
                verbose=False,
            )

        self.assertTrue(tentativa.valida)
        self.assertGreater(registrar.call_count, 0)
        for chamada in registrar.call_args_list:
            parametros = chamada.kwargs
            self.assertEqual(parametros["modelo"], "sorteio")
            self.assertEqual(parametros["seed"], 5000)
            self.assertIsNone(parametros["chunks"])
            self.assertIsNone(parametros["temperatura"])
            self.assertFalse(parametros["usou_rag"])

    def test_simulacao_e_reprodutivel_e_nao_grava(self):
        with mock.patch("loop_passos.database.registrar_resultado") as registrar:
            primeira = loop_passos.simular_sorteio(3, episodios=20, seed_base=50000)
            segunda = loop_passos.simular_sorteio(3, episodios=20, seed_base=50000)

        self.assertEqual(primeira, segunda)
        self.assertEqual(primeira["episodios"], 20)
        self.assertEqual(primeira["seed_base"], 50000)
        registrar.assert_not_called()


class SimulacaoCliTest(unittest.TestCase):
    def test_cli_imprime_json(self):
        with mock.patch("sys.stdout", new_callable=io.StringIO) as saida:
            codigo = loop_passos.main(
                ["--simular", "--discos", "1", "--episodios", "3"]
            )

        self.assertEqual(codigo, 0)
        linhas = [
            json.loads(linha)
            for linha in saida.getvalue().splitlines()
            if linha.strip()
        ]
        self.assertEqual(len(linhas), 1)
        self.assertEqual(linhas[0]["discos"], 1)
        self.assertEqual(linhas[0]["episodios"], 3)


if __name__ == "__main__":
    unittest.main()
