# Hanoi AI Lab

Does retrieval help a small language model solve the Tower of Hanoi?
This Python project compares retrieval, control prompts and random moves.
A deterministic validator checks each move and tracks the puzzle state.

## Findings

- **Full games (v7).** Qwen2.5 3B solved 0 of 30 games in each model
  condition for both three and four disks. Only aggregate results are
  available here. The original MySQL rows are unavailable.
- **Single moves (v9).** The best condition combined disk annotations
  with the original passage and matched 41 of 70 reference moves.
  The target was 63 of 70. The [raw responses](experimento_v9/resultados.json)
  cover 11 conditions, seven states and ten seeds.

## Verify offline

Use Python 3.10+ and install the dependencies. The first test below
recomputes all 770 decisions from the saved responses.

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python -m unittest tests.test_resultados_v9
python -m unittest discover -s tests -t .
```

Integration tests skip when local services are unavailable. See the
[reproduction guide](REPRODUCAO.md) for Ollama models, MySQL setup and
terminal play. The [CSV export guide](resultados/LEIAME.md) covers local runs.

## Research notes (Portuguese)

[Results and limitations](RESULTADOS.md) · [Protocol](docs/EXPERIMENTOS.md) ·
[v9 preregistration](docs/PREREGISTRO_v9.md) · [Audit](docs/AUDITORIA_FINAL.md) ·
[Retrieval methods](docs/RAG_V4.md) · [FAQ](docs/FAQ.md) ·
[Glossary](docs/GLOSSARIO.md)

[Citation](CITATION.cff) · [MIT license](LICENSE)
