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
- The main result is per episode; the ablations also report per decision.

## What happened

The unit matters. `0/30` is 30 complete episodes; `7/21` is 21 isolated
decisions. Do not compare the two directly.

| What was tested | Unit | Result |
|---|---|---|
| Right rule retrieved (3 situation docs) | top-1 | 252/252 |
| 3B, v7, with the rule | 30 episodes | 0/30 |
| 3B, v7, no context | 30 episodes | 0/30 |
| 3B, v7, irrelevant context | 30 episodes | 0/30 |
| 3B, v7, random policy | 30 episodes | 3/30 |
| 3B, v6 procedural prompt, no RAG | 10 episodes | 9/10 |
| 7B, experiment B, rule | 21 decisions | 7/21 |
| 4 discs, no RAG (7B) | 1 episode | 7 moves, incomplete |

The 4-disc main conditions were 0/30 in all four arms (rule, no context,
irrelevant, random). The 0/30 is real for the v7 prompt. It is not the
model's ceiling: the v6 procedural prompt made 9/10 in a 10-episode pilot.
The 7B `7/21` is a per-decision rate, not seven wins. The 3/30 random result
is not statistically different from 0/30 (Fisher one-sided ≈ 0.12); it is
noise.

The 4-disc case is the clearest anecdote: it produced the 7 moves of the
3-disc solution and stopped. It memorized a sequence; it did not reason about
4 discs. That is one episode, not a rate.

## What I learned

1. **RAG delivers knowledge, not execution.** The right text arrived; the
   model still could not apply it.
2. **A small model copies an answer but does not apply a rule.** A ready-made
   solution works; an abstract rule does not.
3. **The prompt is a variable, not a detail.** A procedural prompt (v6) made
   9/10; the rule prompt (v7) made 0/30. The format was the biggest lever.
4. **A negative result is still a result.** With pre-registration and controls,
   0/30 is evidence, not a failed demo — as long as the unit is stated.

## Run

Needs Ollama (`qwen2.5:7b` for the game; the measured result used
`qwen2.5:3b`) and MySQL 8.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# main experiment: v7, 3B, 30 seeds (once per condition)
python hanoi_eval.py --estrategia rag-passo --discos 3 --repeticoes 30 --seed-base 5000 --modelo qwen2.5:3b

# positive control: v6 procedural prompt, no RAG
python hanoi_eval.py --estrategia blocos --prompt-versao v6 --discos 3 --repeticoes 10 --modelo qwen2.5:3b
```

`config.py` defaults to `qwen2.5:7b` for the game; pass
`--modelo qwen2.5:3b` to reproduce the 3B table. The primary analysis is
`analise.py` (ITT), not the runner's summary. All commands and the 4-disc /
control arms are in [REPRODUCAO.md](REPRODUCAO.md).

## Play

Type `hanoiplay` (or `python hanoiplay.py`). It asks for 3 or 4 discs, the
RAG style, the temperature and how many attempts.

| Option | What it does | Who decides |
|---|---|---|
| 1 | RAG v4 hybrid: embedding + exact word, fused | copy |
| 2 | RAG v4 multi-query: 4 rewrites, results fused | copy |
| 3 | RAG v4 hierarchical: group summary, then the state | copy |
| 4 | RAG v4 corrective: grades the doc and searches again | copy |
| 5 | RAG v3: retrieves the document for the exact state | copy |
| 6 | copies a ready solution from `demo/` | copy |
| 7 | no RAG: the model plays alone (open loop) | model |
| 8 | deterministic solver | Python |

The four v4 styles work with 3 and 4 discs. They use a synthetic corpus with
every legal state and the optimal move to C, so they measure retrieval + copy,
not abstract rule application. The history line after each move shows what the
retriever did: dense/lexical ranks, the four queries, the group route, or
whether the corrective pass fired.

If you want to see the model **trying step by step with the legal list**, use
the hidden CLI mode: `python hanoiplay.py --discos 3 --modo python`. If you
want to see the tower **finished**, choose 1, 2, 3, 4, 5, 6 or 8.

Headless version:

```bash
python hanoiplay.py --discos 3 --modo v4 --estilo corretivo --temperatura 0.5
python hanoiplay.py --discos 4 --modo v4 --estilo multi_query --repeticoes 1
```

`--estilo` accepts `hibrido`, `multi_query`, `hierarquico` and `corretivo`.
`--modelo` overrides `config.py` (default `qwen2.5:7b`).

## Tests

210 tests; the integration ones skip when Ollama/MySQL are unavailable.

```bash
python -m unittest discover -s tests -t .
```

## Read more

- [RAG_V4.md](RAG_V4.md) — the four retrieval styles, corpus and diagnostics.
- [RESULTADOS.md](RESULTADOS.md) — canonical table, units and caveats.
- [REPRODUCAO.md](REPRODUCAO.md) — exact commands, models and data gaps.
- [docs/EXPERIMENTOS.md](docs/EXPERIMENTOS.md) — protocol and measured results.
- [AUDITORIA_FINAL.md](AUDITORIA_FINAL.md) — full audit, including what went wrong.
