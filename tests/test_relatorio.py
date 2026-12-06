import unittest

import relatorio


class BarrasSvgTest(unittest.TestCase):
    def test_desenha_rotulos_e_contagens(self):
        svg = relatorio.barras_svg(
            [
                ("3d rag", 0, 30, "#e0a526"),
                ("3d sorteio", 3, 30, "#3aa675"),
            ],
            titulo="teste",
        )

        self.assertIn("<svg", svg)
        self.assertIn("3d rag", svg)
        self.assertIn("3d sorteio", svg)
        self.assertIn("0/30", svg)
        self.assertIn("3/30", svg)

    def test_sem_itens_ainda_e_svg(self):
        self.assertIn("<svg", relatorio.barras_svg([]))


if __name__ == "__main__":
    unittest.main()
