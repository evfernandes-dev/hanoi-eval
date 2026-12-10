# Hanoi AI Lab

> **Laboratório de estudo, não demo de sucesso.** Este projeto existe para
> entender, na prática, como um LLM pequeno se comporta ao resolver a Torre de
> Hanói com e sem RAG. O Python guarda o tabuleiro e valida cada jogada; o
> modelo só escolhe o movimento.

## Em 30 segundos

A pergunta é simples: **um LLM pequeno resolve a Torre de Hanói se receber a
regra certa?** Testei com RAG, sem RAG, com contexto irrelevante e com
movimentos aleatórios.

O resultado principal é negativo e está documentado: **o contexto certo pode
chegar e o modelo ainda falhar em executar**. O valor do projeto está no método
— pré-registro, controles, validador determinístico e testes — não em "ganhar
o jogo".

## O que os números dizem

- **0/30** com RAG (3 e 4 discos, qwen2.5:3b).
- **0/30** sem RAG.
- **3/30** com movimentos aleatórios (3 discos).
- **9/10** com o prompt procedural v6, num piloto de 10 episódios.

O 0/30 é do prompt v7, não o teto do modelo. As unidades importam: 0/30 é por
episódio; 7/21 é por decisão. Leia [RESULTADOS.md](RESULTADOS.md) antes de
comparar números.

## Três lições

1. **RAG entrega conhecimento, não execução.** O trecho certo chegou e o modelo
   ainda errou a jogada.
2. **Modelo pequeno copia uma resposta pronta; não aplica uma regra abstrata.**
3. **O prompt é uma variável experimental, não um detalhe.** O v6 fez 9/10; o
   v7 fez 0/30 no mesmo modelo.

## O que este laboratório é

- Um estudo reproduzível sobre LLM local + RAG.
- Um conjunto de experimentos com validador independente.
- Um caderno aberto de resultados, incluindo os que deram errado.

## O que este laboratório NÃO é

- Não é um benchmark.
- Não prova que o modelo "raciocina".
- Não é código de produção.
- Não é um produto.

## Status e próximos passos

O laboratório está **estável para estudo**, não para produção. Já existem o
experimento principal com pré-registro, controles, análise ITT, os quatro
estilos do RAG v4 e 210 testes.

O que ainda falta (e está documentado como lacuna):

- Gerar o export dos 240 registros com `tools/exportar_resultados.py` (o CSV
  ainda não está versionado).
- Rodar o RAG v3 em 21 chamadas (7 estados × 3 seeds) para sair do 1/1.
- Comparar 3B e 7B no mesmo protocolo.
- Testar um segundo domínio para separar o que é método e o que é Hanói.

Nada disso muda a conclusão atual: o resultado negativo é o resultado.

## O que você aprende aqui

- Como um LLM local funciona via Ollama.
- O que é RAG e por que retrieval não é execução.
- Embedding denso vs BM25 em identificadores estruturados.
- Retrieval híbrido, multi-query, hierárquico e corretivo (CRAG).
- Avaliação com ITT, IC de Wilson, McNemar e controles.
- Como um resultado negativo vira evidência.

## Como funciona (em 4 passos)

1. O Python monta o tabuleiro e calcula os movimentos legais.
2. O RAG busca a regra ou o estado parecido no corpus.
3. O modelo escolhe **um** movimento no formato `A->C`.
4. O validador determinístico confere a jogada e atualiza o estado.

```text
estado -> RAG -> prompt -> LLM -> validador -> novo estado
```

O modelo nunca decide se acertou: quem valida é o Python. Isso separa erro de
recuperação de erro de decisão.

## Estrutura do repositório

- `hanoiplay.py` — jogo no terminal (menu, tabuleiro e estilos de RAG).
- `hanoi_eval.py` — runner dos experimentos e das condições.
- `rag_v4.py` — corpus sintético e quatro estilos de recuperação.
- `validator.py` — validação determinística das jogadas.
- `analise.py` / `estatistica.py` — ITT, IC de Wilson e McNemar.
- `tests/` — 210 testes; a maioria não precisa de Ollama nem MySQL.
- `docs/` — glossário, auditorias, pré-registro e guias.
- `experimentos/` — scripts históricos dos experimentos B, v3, v8 e v9.
- `resultados/` — como exportar os CSVs do MySQL.

## Comece aqui

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# verificação do corpus, sem LLM
python rag_v4.py --verificar --discos 3

# jogo no terminal (precisa do Ollama)
python hanoiplay.py
```

Se você só quer entender o método, leia [RESULTADOS.md](RESULTADOS.md) e
[REPRODUCAO.md](REPRODUCAO.md). Para gerar os CSVs a partir do seu MySQL, veja
[resultados/LEIAME.md](resultados/LEIAME.md).

## Como estudar este laboratório

1. Leia o [glossário](docs/GLOSSARIO.md) e o [FAQ](docs/FAQ.md).
2. Rode `python rag_v4.py --verificar --discos 3` (não precisa de LLM).
3. Rode `python -m unittest discover -s tests -t .`.
4. Leia [RESULTADOS.md](RESULTADOS.md) e
   [docs/EXPERIMENTOS.md](docs/EXPERIMENTOS.md).
5. Só então rode o jogo com o Ollama.

## Pitch de 30 segundos

> "Construí um laboratório para estudar como um LLM pequeno decide. O Python
> valida, o modelo escolhe. Testei com RAG, sem RAG e com controles. Descobri
> que recuperar o contexto certo não garante execução correta — e documentei o
> resultado negativo com pré-registro e testes."

## Glossário rápido

Não sabe o que é embedding, BM25 ou ITT? O
[glossário](docs/GLOSSARIO.md) tem uma linha para cada termo. Dúvidas comuns
estão no [FAQ](docs/FAQ.md).

---

## Para revisores (English)

This is a lab, not a demo of success.

> **For AI engineering reviewers:** this is a reproducible lab, not a success
> demo. It compares retrieval architectures under a deterministic validator,
> keeps negative results, and ships 210 tests. The headline finding is
> deliberately uncomfortable: the right context can arrive and the small model
> still fail to execute it.

**Latest addition:** a terminal game with four RAG retrieval architectures, 18
new tests, and a retrieval check that exposes where dense embeddings fail on
structured state.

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

## RAG v4: four retrieval architectures

The terminal game adds a second, controlled experiment. The corpus is synthetic:
every legal state for 3 or 4 discs (27/81 documents), each with the optimal move
to C computed by BFS. All four styles share the same corpus, prompt, model and
validator; only the retrieval path changes. Because the document contains the
move, the unit is **retrieval + copy**, not abstract reasoning.

| Style | Technical name | Mechanism | Top-1 on optimal path (3 / 4) |
|---|---|---|---|
| Hybrid | Hybrid Retrieval (dense + sparse) | cosine + BM25, min-max, 0.85 lexical | 7/7 · 15/15 |
| Multi-query | Multi-Query Retrieval (query expansion) | 4 rewrites, top-3 each, RRF | 7/7 · 15/15 |
| Hierarchical | Hierarchical / parent-child retrieval | route by largest-disk group, then hybrid in children | 7/7 · 15/15 |
| Corrective | Corrective RAG (CRAG) | dense → verify state → lexical/hybrid fallback | 7/7 · 15/15 |

Top-1 is measured on the 7/15 states of the optimal path, not on all 27/81
states. The corpus check does cover every state.

The implementations are composable: multi-query and hierarchical reuse the
hybrid retriever, and corrective reuses the lexical fallback. They are
orchestration variants, not four independent code paths.

### The finding that shaped the design

`nomic-embed-text` ranked the exact state document **0/7** on the 3-disc path;
in 4 discs it fell as low as **76th**. The states are permutations of pins, and
dense embeddings treat them as similar. BM25 with an atomic `a=[3,2]` token
(pin + contents) fixed the ranking: **7/7** and **15/15**. The hybrid keeps both
signals; multi-query and hierarchical reuse that fusion; corrective adds a
deterministic verifier and falls back when dense top-1 is wrong.

### Engineering decisions

- **Exact identifiers need exact tokens.** Tokenizing `pin=[disks]` as one unit
  is the difference between a lexical retriever that works and one that cannot
  distinguish `A=[3,2] B=[] C=[1]` from `A=[] B=[1] C=[3,2]`.
- **Fusion is a design choice, not a detail.** The hybrid uses weighted min-max
  (0.85 lexical); multi-query uses RRF (k=60) because the four rankings have
  different score scales.
- **Retrieval and verification are separate.** Corrective RAG checks
  `doc.estado == current state`; the verifier is deterministic and does not ask
  the model to grade itself.
- **Tested without network.** 210 tests; the retrieval/corpus tests use a fake
  embedder and do not require Ollama.

### What I would defend in an interview

- Dense retrieval is not a default answer for structured identifiers.
- The negative result (0/7 dense) motivated the hybrid; it was not a preference.
- The corpus contains the answer, so the experiment measures retrieval + copy.
  It does **not** claim the model learned to solve the puzzle.
- The sample is small (7/15 path states); the numbers are demonstrative, not a
  powered benchmark.

Run the retrieval check without the chat model:

```bash
python rag_v4.py --verificar --discos 3
python rag_v4.py --verificar --discos 4
```

### Engineering signal (for reviewers)

| Area | Evidence |
|---|---|
| Retrieval architecture | Hybrid, multi-query, hierarchical and corrective RAG on one corpus |
| Evaluation | Top-1 exact-state retrieval separated from move accuracy |
| Diagnosis | Dense failure on structured identifiers; BM25 fix; weighted fusion |
| Software quality | 210 tests; deterministic validator; no LangChain/vector DB |
| Local LLM stack | Ollama, `qwen2.5:7b`, `nomic-embed-text`, reproducible seeds |

Code: [rag_v4.py](rag_v4.py) and [tests/test_rag_v4.py](tests/test_rag_v4.py).

## Run

Needs Ollama (`qwen2.5:7b` for the game; the measured result used
`qwen2.5:3b`) and MySQL 8 for the historical runner. The v4 game needs only
Ollama; its corpus is built in memory.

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

Example diagnostics (3 discs, hybrid):

```text
lance 1: A->C  ok [E-AAA · denso #4, lexical #1]
lance 2: A->B  ok [E-AAC · denso #9, lexical #1]
lance 3: C->B  ok [E-ABC · denso #12, lexical #1]
...
lance 7: A->C  ok [E-CCA · denso #12, lexical #1]
resolveu em 7 movimentos
```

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

- [docs/GLOSSARIO.md](docs/GLOSSARIO.md) — termos em linguagem simples.
- [docs/RAG_V4.md](docs/RAG_V4.md) — the four retrieval styles, corpus and diagnostics.
- [resultados/LEIAME.md](resultados/LEIAME.md) — como exportar os CSVs do MySQL.
- [RESULTADOS.md](RESULTADOS.md) — canonical table, units and caveats.
- [REPRODUCAO.md](REPRODUCAO.md) — exact commands, models and data gaps.
- [docs/EXPERIMENTOS.md](docs/EXPERIMENTOS.md) — protocol and measured results.
- [docs/AUDITORIA_FINAL.md](docs/AUDITORIA_FINAL.md) — full audit, including what went wrong.
