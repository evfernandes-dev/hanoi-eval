# Auditoria final — Hanoi AI Lab

## 1. Sumário executivo

O projeto testou se um LLM pequeno resolve a Torre de Hanói com RAG. A resposta
curta:

- **RAG puro não resolveu.** `rag-passo` fez 0/30 em 3 e 4 discos; os controles
  também 0/30; McNemar p=1,0.
- **A recuperação sempre funcionou:** 252/252 no corpus antigo, 7/7 no v2 e
  7/7 no v3 com filtro de estado.
- **O que deu certo no jogo** foi por **cópia** (RAG v3, documento por estado)
  ou por **solver determinístico** (Python decide). Os dois completam em 7
  movimentos; nenhum dos dois é raciocínio do modelo.
- **O 7B é melhor que o 3B, mas não o suficiente:** 7/21 nas regras; sem RAG,
  resolveu 3 discos de memória e, com 4 discos, recitou 7 movimentos e parou.

## 2. O que foi construído

- `hanoi_eval.py`: estratégias (baseline, rag, blocos, sorteio), prompts
  v5a/v5b/v6/v7, validador de execução.
- `rag.py`: corpus markdown, chunking por seção, embeddings nomic, cosseno,
  MySQL, busca por situação.
- `rag_v2.py`: corpus por situação com metadata, top-1, filtro por hash.
- `rag_v3.py`: corpus por estado exato, linha `JOGADA`, lista de proibidos,
  prompt terminando em `JOGADA:`, chat com feedback.
- `hanoiplay.py`: jogo de terminal com 4 modos (cópia, RAG, sem RAG, solver).
- `validator.py`: legalidade independente; o modelo nunca se autoavalia.
- `experimento_v9.py`, `experimento_b.py`, `experimento_v3.py`: experimentos
  controlados.
- `tests/`: 178 testes, incluindo 7 do filtro de hash.

