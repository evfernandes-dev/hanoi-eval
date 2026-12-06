# RAG v2 — pacote completo
## Contexto
Torre de Hanói, 3 discos, qwen2.5:7b no Ollama (CPU), nomic-embed-text, MySQL.
O jogo usa RAG por passo: a cada jogada recupera a regra da situação (S0/S1/S2),mostra estado, movimentos legais e último disco, e o modelo escolhe um movimento.O Python valida, aplica, rejeita ciclo e permite 3 recusas por estado.O problema: o modelo não completa a torre; erra a escolha em S1/S2.
## Resultados medidos
- Recuperação da regra: 7/7 estados (top-1 correto).
- v9 por estado (3b): C=33/70, D=12/70, BC=41/70; S1/S3/S5 = 0/10 em todos.
- experimento B (exemplos de situação, 7b): A=7/21, B=7/21, C=5/21; doc certo 21/21.
- Jogo v2: falha por 'fora da lista' ou 'ciclo' após 3 recusas.
