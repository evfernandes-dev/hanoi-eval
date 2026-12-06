import unittest

import estatistica


class McNemarExatoTest(unittest.TestCase):
    def test_caso_conhecido_b10_c0(self):
        self.assertAlmostEqual(
            estatistica.mcnemar_exato(10, 0),
            1 / 1024,
            places=12,
        )

    def test_caso_conhecido_b8_c2(self):
        self.assertAlmostEqual(
            estatistica.mcnemar_exato(8, 2),
            56 / 1024,
            places=12,
        )

    def test_caso_conhecido_b5_c5(self):
        self.assertAlmostEqual(
            estatistica.mcnemar_exato(5, 5),
            638 / 1024,
            places=12,
        )

    def test_caso_conhecido_b15_c3(self):
        self.assertAlmostEqual(
            estatistica.mcnemar_exato(15, 3),
            988 / 262144,
            places=12,
        )

    def test_sem_discordancia_p_valor_um(self):
        self.assertEqual(estatistica.mcnemar_exato(0, 0), 1.0)

    def test_direcao_unilateral(self):
        self.assertEqual(estatistica.mcnemar_exato(0, 10), 1.0)
        self.assertLess(estatistica.mcnemar_exato(10, 0), 0.05)

    def test_valores_negativos_sao_rejeitados(self):
        with self.assertRaises(ValueError):
            estatistica.mcnemar_exato(-1, 0)
        with self.assertRaises(ValueError):
            estatistica.mcnemar_exato(0, -1)


class McNemarPareadoTest(unittest.TestCase):
    def test_conta_discordancias_e_ignora_concordantes(self):
        pares = (
            [(True, False)] * 8
            + [(False, True)] * 2
            + [(True, True)] * 5
            + [(False, False)] * 4
        )
        resultado = estatistica.mcnemar_pareado(pares)
        self.assertEqual(resultado.b, 8)
        self.assertEqual(resultado.c, 2)
        self.assertAlmostEqual(resultado.p, 56 / 1024, places=12)

    def test_todos_concordantes(self):
        resultado = estatistica.mcnemar_pareado([(True, True), (False, False)])
        self.assertEqual(resultado.b, 0)
        self.assertEqual(resultado.c, 0)
        self.assertEqual(resultado.p, 1.0)

    def test_primeiro_melhor_que_segundo(self):
        resultado = estatistica.mcnemar_pareado([(True, False)] * 9 + [(False, True)])
        self.assertEqual(resultado.b, 9)
        self.assertEqual(resultado.c, 1)
        self.assertLess(resultado.p, 0.05)


if __name__ == "__main__":
    unittest.main()
