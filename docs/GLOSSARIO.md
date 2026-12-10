# Glossário do Hanoi AI Lab

Termos usados no projeto, em linguagem simples.

| Termo | O que é |
|---|---|
| **LLM** | Modelo de linguagem que aprende padrões em textos e prevê o próximo token. |
| **Token** | Pedaço de texto (palavra, parte de palavra ou símbolo) que o modelo processa. |
| **Prompt** | Texto de entrada que instrui o modelo. |
| **Temperatura** | Quanto de aleatoriedade o modelo usa ao escolher o próximo token. |
| **Seed** | Número que fixa a aleatoriedade para a execução ser reproduzível. |
| **Contexto** | Informação extra entregue ao modelo junto com a pergunta. |
| **RAG** | Retrieval-Augmented Generation: buscar documentos antes de gerar a resposta. |
| **Chunk** | Pedaço de um documento usado na recuperação. |
| **Embedding** | Vetor de números que representa o significado aproximado de um texto. |
| **Similaridade de cosseno** | Medida de quão parecidos dois vetores são. |
| **BM25** | Algoritmo de busca lexical que valoriza palavras exatas e raras. |
| **Retrieval híbrido** | Combinação de busca por embedding com busca lexical (BM25). |
| **Multi-query** | Gerar várias versões da pergunta e fundir os resultados. |
| **Hierarchical / parent-child** | Buscar primeiro em resumos e depois nos documentos filhos. |
| **CRAG (corrective RAG)** | Verificar se o documento recuperado serve e, se não, buscar de novo. |
| **Validador determinístico** | Código que confere regras sem depender do modelo. |
| **ITT** | Intenção de tratar: conta todas as tentativas planejadas, inclusive falhas. |
| **IC de Wilson** | Intervalo de confiança para uma proporção, adequado a amostras pequenas. |
| **McNemar** | Teste estatístico para comparar dois métodos nas mesmas seeds. |
| **Pré-registro** | Definir hipótese, métrica e critério antes de rodar o experimento. |
| **Resultado negativo** | Experimento em que a hipótese não foi confirmada; ainda é evidência. |

> O laboratório existe para estudar esses conceitos na prática, não para provar
> que o modelo "pensa".
