import unittest

import rag_v4
import validator


def indice_falso(discos=3):
    """Embedding constante: isola a parte lexical e a fusão dos estilos."""
    return rag_v4.Indice(
        discos, embed=lambda textos: [[1.0, 0.0] for _ in textos]
    )


def caminho(discos=3):
    indice = indice_falso(discos)
    return indice, rag_v4.caminho_otimo(indice)


class CorpusTests(unittest.TestCase):
    def test_tres_discos_tem_27_estados(self):
        docs = rag_v4.montar_corpus(3)
        self.assertEqual(len(docs), 27)
        self.assertEqual(len({doc.estado for doc in docs}), 27)

    def test_quatro_discos_tem_81_estados(self):
        docs = rag_v4.montar_corpus(4)
        self.assertEqual(len(docs), 81)
        self.assertEqual(len({doc.estado for doc in docs}), 81)

    def test_jogada_sempre_reduz_a_distancia(self):
        indice = indice_falso(3)
        for doc in indice.docs:
            if not doc.jogada:
                self.assertEqual(doc.distancia, 0)
                continue
            estado = rag_v4.parse_estado(doc.estado)
            legais = {
                f"{origem}->{destino}"
                for origem, destino in validator.movimentos_legais(estado)
            }
            self.assertIn(doc.jogada, legais)
            novo, _ = rag_v4.aplicar_jogada(estado, doc.jogada)
            self.assertEqual(
                indice.por_estado[rag_v4.estado_str(novo)].distancia,
                doc.distancia - 1,
            )

    def test_caminho_otimo_tem_sete_lances(self):
        _, passos = caminho(3)
        self.assertEqual(len(passos), 7)
        self.assertEqual(passos[0][2].jogada, "A->C")

    def test_estado_str_roundtrip(self):
        estado = {"A": [3, 2], "B": [1], "C": []}
        self.assertEqual(
            rag_v4.parse_estado(rag_v4.estado_str(estado)), estado
        )

    def test_verificacao_do_corpus(self):
        indice = indice_falso(3)
        self.assertEqual(rag_v4.verificar_corpus(indice), [])


class BuscaTests(unittest.TestCase):
    def test_bm25_coloca_o_estado_exato_primeiro(self):
        indice = indice_falso(3)
        for doc in indice.docs:
            estado = rag_v4.parse_estado(doc.estado)
            consulta = rag_v4.consulta_estado(
                estado, None, validator.movimentos_legais(estado)
            )
            pontos = indice.bm25.pontuar(consulta)
            self.assertEqual(
                indice.docs[rag_v4._ordem(pontos)[0]].estado, doc.estado
            )

    def test_hibrido_devolve_o_estado_exato(self):
        indice, passos = caminho(3)
        for estado, ultimo, referencia in passos:
            rec = rag_v4.recuperar(
                indice,
                "hibrido",
                estado,
                ultimo,
                validator.movimentos_legais(estado),
            )
            self.assertEqual(rec.doc.estado, referencia.estado)

    def test_multi_query_usa_quatro_consultas(self):
        indice, passos = caminho(3)
        estado, ultimo, referencia = passos[3]
        rec = rag_v4.recuperar(
            indice,
            "multi_query",
            estado,
            ultimo,
            validator.movimentos_legais(estado),
        )
        self.assertEqual(len(rec.detalhes["consultas"]), 4)
        self.assertEqual(rec.doc.estado, referencia.estado)

    def test_hierarquico_roteia_pelo_maior_disco(self):
        indice, passos = caminho(3)
        for estado, ultimo, referencia in passos:
            grupo = rag_v4._grupo_do_estado(estado, 3)
            rec = rag_v4.recuperar(
                indice,
                "hierarquico",
                estado,
                ultimo,
                validator.movimentos_legais(estado),
            )
            self.assertEqual(rec.detalhes["rota"], grupo)
            self.assertTrue(rec.detalhes["rota_correta"])
            self.assertEqual(rec.doc.estado, referencia.estado)

    def test_corretivo_usa_lexical_quando_o_denso_erra(self):
        indice, passos = caminho(3)
        estado, ultimo, referencia = passos[1]
        rec = rag_v4.recuperar(
            indice,
            "corretivo",
            estado,
            ultimo,
            validator.movimentos_legais(estado),
        )
        self.assertTrue(rec.detalhes["corrigido"])
        self.assertEqual(rec.detalhes["fallback"], "lexical")
        self.assertEqual(rec.doc.estado, referencia.estado)

    def test_corretivo_nao_corrige_quando_o_denso_acerta(self):
        indice, passos = caminho(3)
        estado, ultimo, referencia = passos[0]
        rec = rag_v4.recuperar(
            indice,
            "corretivo",
            estado,
            ultimo,
            validator.movimentos_legais(estado),
        )
        self.assertFalse(rec.detalhes["corrigido"])
        self.assertEqual(rec.doc.estado, referencia.estado)


class PromptTests(unittest.TestCase):
    def test_prompt_contem_estado_jogada_e_legais(self):
        indice = indice_falso(3)
        estado = validator.estado_inicial(3)
        doc = indice.por_estado[rag_v4.estado_str(estado)]
        prompt = rag_v4.montar_prompt(
            estado, doc, validator.movimentos_legais(estado)
        )
        self.assertIn("ESTADO: A=[3,2,1] B=[] C=[]", prompt)
        self.assertIn("JOGADA: A->C", prompt)
        self.assertIn("LEGAIS: A->B, A->C", prompt)
        self.assertTrue(prompt.rstrip().endswith("JOGADA:"))

    def test_extrair_jogada_aceita_formatos(self):
        self.assertEqual(rag_v4.extrair_jogada("JOGADA: A->C"), "A->C")
        self.assertEqual(rag_v4.extrair_jogada("a → c"), "A->C")
        self.assertIsNone(rag_v4.extrair_jogada("sem jogada"))

    def test_validar_rejeita_ilegal(self):
        estado = validator.estado_inicial(3)
        legais = validator.movimentos_legais(estado)
        visitados = {rag_v4._chave(estado)}
        self.assertIn(
            "ilegal",
            rag_v4.validar(estado, None, "B->A", legais, visitados),
        )

    def test_validar_rejeita_o_mesmo_disco_duas_vezes(self):
        estado = validator.estado_inicial(3)
        legais = validator.movimentos_legais(estado)
        visitados = {rag_v4._chave(estado)}
        self.assertIn(
            "já foi movido",
            rag_v4.validar(estado, 1, "A->C", legais, visitados),
        )

    def test_validar_rejeita_estado_visitado(self):
        estado = validator.estado_inicial(3)
        novo, _ = rag_v4.aplicar_jogada(estado, "A->C")
        visitados = {rag_v4._chave(estado), rag_v4._chave(novo)}
        self.assertIn(
            "já visitado",
            rag_v4.validar(
                estado,
                None,
                "A->C",
                validator.movimentos_legais(estado),
                visitados,
            ),
        )

    def test_aplicar_jogada_move_o_disco_do_topo(self):
        estado = validator.estado_inicial(3)
        novo, disco = rag_v4.aplicar_jogada(estado, "A->C")
        self.assertEqual(disco, 1)
        self.assertEqual(novo["A"], [3, 2])
        self.assertEqual(novo["C"], [1])
        self.assertEqual(estado["A"], [3, 2, 1])


if __name__ == "__main__":
    unittest.main()
