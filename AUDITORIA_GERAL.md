# Auditoria geral — Hanoi AI Lab

## 1. Objetivo

Testar se um LLM pequeno (qwen2.5:3b, depois 7b) resolve a Torre de Hanói
com 3 e 4 discos usando RAG, e medir se o RAG melhora a decisão em relação a
controles. O validador é Python e independente: o modelo nunca julga a própria
jogada.

## 2. Arquitetura

- Ollama + qwen2.5 (3b → 7b) + nomic-embed-text.
- MySQL com `rag_trechos` (v1) e `rag_trechos_v2` (v2).
- Corpus markdown, chunking por seção, cosseno, top-k.
- Loop por passo: estado, movimentos legais, último disco, trecho recuperado.
- Prompt v7 (regra por situação) e v5b (uma chamada).
- Protocolo pré-registrado: seeds 5000–5029, n=30, T=0,5, 3 e 4 discos,
  ITT, Wilson, McNemar exato pareado.
- Jogo de terminal com modos: cópia, RAG, sem RAG, solver.

