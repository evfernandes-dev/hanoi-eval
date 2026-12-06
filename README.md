# Hanoi AI Lab

This is a lab, not a demo of success.

The goal is to understand how a small language model behaves when it has to
solve the Tower of Hanoi with and without RAG. Getting it right is not the
point — understanding why it gets it wrong is.

## The question

Can a small model (`qwen2.5:3b`, later `7b`) solve the Tower of Hanoi with 3
and 4 discs if we give it the rule?

## How the test works

- Python holds the board and validates every move.
- The model only chooses the move.
- RAG retrieves the rule (or a resolved example) before the answer.
- The main conditions run 30 times with fixed seeds.
- Context controls: no context, irrelevant context, random moves.

## What happened

| What was tested | Result |
|---|---|
| Right rule retrieved | 252/252 |
| 3B with the rule | 0/30 |
| 3B without context | 0/30 |
| 7B with the rule | 7/21 |
| 4 discs, no RAG | 7 moves, incomplete |

The 4-disc case is the clearest: it produced the 7 moves of the 3-disc
solution and stopped. It memorized a sequence; it did not reason about 4 discs.

## What I learned

1. **RAG delivers knowledge, not execution.** The right text arrived; the model
   still could not apply it.
2. **A small model copies an answer but does not apply a rule.** A ready-made
   solution works; an abstract rule does not.
3. **A negative result is still a result.** With pre-registration and controls,
   0/30 is evidence, not a failed demo.

## Run

Needs Ollama (`qwen2.5:7b` for the game; the measured result used
`qwen2.5:3b`) and MySQL 8.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python hanoi_eval.py --estrategia blocos --discos 3 --repeticoes 10
```

## Play

Type `hanoiplay` (or `python hanoiplay.py`). It asks for 3 or 4 discs, the
mode, the temperature and how many attempts.

| Option | What it does | Who decides |
|---|---|---|
| 1 | copies a ready solution from `demo/` | copy |
| 2 | RAG v3: retrieves the document for the exact state | copy |
| 3 | no RAG: the model plays alone | model |
| 4 | deterministic solver | Python |

If you want to see the model **trying**, choose 3. If you want to see the
tower **finished**, choose 1, 2 or 4.

Headless version:

```bash
python hanoiplay.py --discos 3 --modo rag|sem|solver --temperatura 0.5 --repeticoes 1
```

## Tests

```bash
python -m unittest discover -s tests -t .
```

## Read more

- [docs/EXPERIMENTOS.md](docs/EXPERIMENTOS.md) — protocol and measured results.
- [AUDITORIA_FINAL.md](AUDITORIA_FINAL.md) — full audit, including what went wrong.
