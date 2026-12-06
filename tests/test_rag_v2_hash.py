import json
import unittest
from unittest.mock import patch

import rag_v2


class FakeCursor:
    def __init__(self, rows, store):
        self.rows = rows
        self.store = store
        self.params = ()

    def execute(self, sql, params):
        self.store["sql"] = sql
        self.store["params"] = params
        self.params = params

    def fetchall(self):
        modelo = self.params[0]
        digest = self.params[1] if len(self.params) > 1 else None
        return [
            linha[:9]
            for linha in self.rows
            if linha[9] == modelo and (digest is None or linha[10] == digest)
        ]

    def close(self):
        pass


class FakeConn:
    def __init__(self, rows):
        self.rows = rows
        self.store = {}

    def cursor(self):
        return FakeCursor(self.rows, self.store)


def linha(
    id_trecho,
    documento,
    hash_documento,
    doc_id="R-S1",
    situacao="S1",
    tipo="regra",
    discos="3",
    texto="regra",
    embedding=(1.0, 0.0),
    modelo="nomic-embed-text",
    digest="",
):
    return (
        id_trecho,
        documento,
        hash_documento,
        doc_id,
        situacao,
        tipo,
        discos,
        texto,
        json.dumps(list(embedding)),
        modelo,
        digest,
    )


class BuscaHashTests(unittest.TestCase):
    def buscar(self, rows, documentos, limite=5, situacao="S1"):
        conn = FakeConn(rows)
        with patch.object(
            rag_v2, "carregar_documentos", return_value=documentos
        ), patch.object(
            rag_v2, "obter_embedding", return_value=[1.0, 0.0]
        ):
            return rag_v2.buscar(
                conn,
                "consulta",
                situacao,
                3,
                modelo_embedding="nomic-embed-text",
                modelo_digest=None,
                limite=limite,
            )

    def test_hash_atual_e_recuperado(self):
        resultado = self.buscar(
            [linha(1, "a.md", "H1")],
            [{"documento": "a.md", "hash": "H1"}],
        )
        self.assertEqual([r["id"] for r in resultado], [1])

    def test_hash_antigo_nao_e_recuperado(self):
        resultado = self.buscar(
            [linha(1, "a.md", "H_antigo")],
            [{"documento": "a.md", "hash": "H_novo"}],
        )
        self.assertEqual(resultado, [])

    def test_atualizacao_nao_deixa_versao_antiga(self):
        resultado = self.buscar(
            [linha(1, "a.md", "H1"), linha(2, "a.md", "H2")],
            [{"documento": "a.md", "hash": "H2"}],
        )
        self.assertEqual([r["id"] for r in resultado], [2])

    def test_outro_modelo_nao_contamina(self):
        resultado = self.buscar(
            [
                linha(1, "a.md", "H1"),
                linha(2, "a.md", "H1", modelo="outro-modelo"),
            ],
            [{"documento": "a.md", "hash": "H1"}],
        )
        self.assertEqual([r["id"] for r in resultado], [1])

    def test_todos_com_hash_valido(self):
        resultado = self.buscar(
            [linha(1, "a.md", "H1"), linha(2, "b.md", "H2")],
            [
                {"documento": "a.md", "hash": "H1"},
                {"documento": "b.md", "hash": "H2"},
            ],
            limite=2,
        )
        self.assertEqual([r["id"] for r in resultado], [1, 2])

    def test_ordem_por_similaridade(self):
        resultado = self.buscar(
            [
                linha(1, "a.md", "H1", embedding=(0.2, 0.8)),
                linha(2, "a.md", "H1", embedding=(0.9, 0.1)),
            ],
            [{"documento": "a.md", "hash": "H1"}],
            limite=2,
        )
        self.assertEqual([r["id"] for r in resultado], [2, 1])

    def test_sql_filtra_modelo(self):
        conn = FakeConn([])
        with patch.object(
            rag_v2, "carregar_documentos", return_value=[]
        ), patch.object(
            rag_v2, "obter_embedding", return_value=[1.0, 0.0]
        ):
            rag_v2.buscar(
                conn,
                "consulta",
                "S1",
                3,
                modelo_embedding="nomic-embed-text",
                modelo_digest="digest",
            )
        self.assertIn("modelo_embedding = %s", conn.store["sql"])
        self.assertIn("modelo_digest = %s", conn.store["sql"])
        self.assertEqual(conn.store["params"][0], "nomic-embed-text")
        self.assertEqual(conn.store["params"][1], "digest")


if __name__ == "__main__":
    unittest.main()
