# Hanoi AI Lab

Experiment to see whether a small model (`qwen2.5:3b`) can solve the Tower of Hanoi with extra context and Python rules.

## Stack

`Python` · `Ollama` · `MySQL`

## How it works

- Compares strategies: single prompt, RAG, state + legal moves, and random moves
- Every move is validated in code — the model never grades itself
- Saves runs to MySQL and generates a report

## Result

The RAG strategy missed all 30 runs. The block strategy — state + legal moves at every step — solved 10/10 at temperature 0.

Details in [docs/EXPERIMENTOS.md](docs/EXPERIMENTOS.md).

## Run

Needs Ollama (`qwen2.5:7b` for the game; the measured result above used
`qwen2.5:3b`) and MySQL 8.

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

## Game

Type `hanoiplay` in a new terminal. The menu asks for RAG on/off, the
temperature and how many attempts; the board is drawn at every move, with the
reason when a move is rejected.

If the command is not found, run `python hanoiplay.py` from the project folder.

For a side-by-side demo, the same game runs headless:
`python hanoiplay.py --modo rag|prompt|python --temperatura 0 --repeticoes 5`
(prompt = no context; python = state + legal moves, one call per move).

Option 1 (`RAG com solucao`) retrieves a ready-made answer from `demo/` and
always solves 3 discs. That is a lookup demo, not the experiment: option 2 is
the rule-based RAG, and its measured result (0/30) is in
[docs/EXPERIMENTOS.md](docs/EXPERIMENTOS.md).
