# Hanoi AI Lab

Experiment to see whether a small model (`qwen2.5:3b`) can solve the Tower of Hanoi with extra context and Python rules.

## How it works

- Compares strategies: single prompt, RAG, state + legal moves, and random moves
- Every move is validated in code — the model never grades itself
- Saves runs to MySQL and generates a report

## Result (2026-12-05, n=30)

No LLM strategy solved it. What worked was giving the state and the legal moves at every step (blocks: 10/10 at temperature 0).

Details in [docs/EXPERIMENTOS.md](docs/EXPERIMENTOS.md).

## Run

Needs Ollama (`qwen2.5:3b`, `nomic-embed-text`) and MySQL 8.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python hanoi_eval.py --estrategia blocos --discos 3 --repeticoes 10
```

## Tests

```bash
python -m unittest discover -s tests -t .
```
