# Hanoi AI Lab

Can a small LLM solve the Tower of Hanoi with RAG? This lab measures retrieval
and decision separately.

## Stack

`Python` · `Ollama` · `MySQL`

## What it shows

- **Retrieval worked:** the right rule came back in 252/252 states.
- **The 3B model still failed:** `rag-passo` 0/30 in 3 and 4 discs, same as the
  no-context and irrelevant controls; McNemar p=1.0.
- **The 7B model did not fix it:** 7/21 in the per-state test, with S1/S3/S5
  mostly zero. Without RAG it solved 3 discs from memory and, with 4 discs,
  produced 7 moves and stopped — the 3-disc sequence.
- **What completes the tower:** a state-keyed RAG (v3) that retrieves the
  resolved move, and a deterministic Python solver. Both finish in 7 moves;
  neither is evidence of the model reasoning. v3 copies, the solver decides.

## Result

The measured result is negative: RAG did not make the model apply the rule.
The block strategy (state + legal moves) solved 10/10 at temperature 0 with
the 3B model, which shows the bottleneck was applying the rule, not retrieving
it.

Details in [docs/EXPERIMENTOS.md](docs/EXPERIMENTOS.md) and
[AUDITORIA_FINAL.md](AUDITORIA_FINAL.md).

## Run

Needs Ollama (`qwen2.5:7b` for the game; the measured result used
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

Type `hanoiplay` in a new terminal (or `python hanoiplay.py`). The menu asks
the number of discs (3 or 4), the mode, the temperature and how many attempts.

| Option | What it does |
|---|---|
| 1 | copies a ready-made solution from `demo/` (5/5, 7 moves) |
| 2 | RAG v3: retrieves the document for the exact state and copies `JOGADA` (1/1, 7 moves) |
| 3 | no RAG: the model plays alone (0/5; 4 discs recites the 3-disc sequence) |
| 4 | Python solver: deterministic, does not call the model (1/1, 7 moves) |

Options 1 and 2 are lookup/copy, not reasoning. Option 4 is Python deciding.
Option 3 is the only one where the model plays alone.

For a side-by-side demo, the same game runs headless:
`python hanoiplay.py --discos 3 --modo rag|sem|solver --temperatura 0.5 --repeticoes 1`
(`rag` = RAG v3 by state, `sem` = no context, `solver` = Python decides).
