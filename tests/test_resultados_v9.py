"""Recontagem offline das decisões do experimento v9."""

import json
import unittest
from itertools import product

from experimentos.experimento_v9 import BRACOS, CAMINHO, RESULTADOS, SEEDS, interpretar


class ResultadosV9Test(unittest.TestCase):
    def test_decisoes_publicadas(self):
        dados = json.loads(RESULTADOS.read_text(encoding="utf-8"))
        self.assertEqual(set(dados["bracos"]), set(BRACOS))
        pares = set(product(range(len(CAMINHO)), SEEDS))

        for nome, braco in dados["bracos"].items():
            with self.subTest(braco=nome):
                linhas = braco["respostas"]
                self.assertEqual(len(linhas), len(pares))
                self.assertEqual({(r["estado"], r["seed"]) for r in linhas}, pares)
                acertos = [0] * len(CAMINHO)
                for linha in linhas:
                    estado = linha["estado"]
                    jogada = interpretar(linha["resposta"])
                    self.assertEqual(linha["jogada"], "->".join(jogada) if jogada else None)
                    self.assertEqual(linha["referencia"], "->".join(CAMINHO[estado]))
                    correto = linha["jogada"] == linha["referencia"]
                    self.assertEqual(linha["acertou"], correto)
                    acertos[estado] += correto

                self.assertEqual(braco["total"], len(linhas))
                self.assertEqual(braco["acertos"], sum(acertos))
                self.assertEqual(braco["por_estado"], acertos)
