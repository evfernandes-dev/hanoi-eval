# Perguntas frequentes

Respostas curtas para quem está conhecendo o laboratório.

## Isso é um produto?

Não. É um laboratório de estudo. O objetivo é entender o comportamento de um
LLM pequeno e de diferentes estratégias de RAG, não entregar uma aplicação.

## Por que o resultado principal é 0/30?

No protocolo principal, o modelo recebeu a regra certa, mas não conseguiu
converter a regra em jogadas legais até o fim. O 0/30 é o resultado do prompt
v7 com o qwen2.5:3b, não o teto do modelo: um prompt procedural (v6) fez 9/10
em um piloto de 10 episódios.

## O que é RAG?

RAG é buscar documentos antes de gerar a resposta. Neste projeto, o RAG tenta
entregar a regra ou um estado parecido para o modelo.

## O que o RAG v4 mede?

O corpus do v4 contém todos os estados legais e a jogada ótima. Por isso o v4
mede **recuperação + cópia**, não raciocínio abstrato. O README e o
[guia do v4](RAG_V4.md) dizem isso explicitamente.

## Por que o validador é separado do modelo?

Porque o modelo não deve decidir se acertou. O Python aplica as regras da Torre
de Hanói e confere cada jogada. Isso evita autoavaliação e permite medir
recuperação e decisão separadamente.

## 7/21 é melhor que 0/30?

Não são a mesma unidade. 0/30 é por episódio; 7/21 é por decisão. O próprio
[RESULTADOS.md](../RESULTADOS.md) explica por que não se deve comparar os dois
diretamente.

## Preciso de Ollama e MySQL para rodar?

Não para os testes: a suíte usa mocks e um embedder falso. Para o jogo, você
precisa do Ollama. Para o runner histórico e a análise, precisa do MySQL.
Veja [REPRODUCAO.md](../REPRODUCAO.md).

## Por que manter um resultado negativo?

Porque um experimento com pré-registro e controles que não confirma a hipótese
ainda é evidência. O valor do laboratório está no método e no que ele ensina,
não em uma demo de sucesso.
