# Auditoria geral — Hanoi AI Lab

> **Atualização (HEAD `30060bc`):** o "1 sucesso" e o "0/5" do 7B sem RAG são
> de modos diferentes (jogo com scaffold vs solução inteira); não são a mesma
> medida. As correções recentes já estão commitadas. Ver
> [RESULTADOS.md](../RESULTADOS.md).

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

## 3. Resultados medidos

### 3.1 Medição principal (3B, n=30)

| Condição | 3 discos | 4 discos |
|---|---:|---:|
| `rag-passo` (regra por passo) | 0/30 | 0/30 |
| `sem-contexto` | 0/30 | 0/30 |
| `irrelevante` | 0/30 | 0/30 |
| `sorteio` | 3/30 | 0/30 |

McNemar `rag-passo` vs controles: b=0, c=0, p=1,0. Nenhum ganho do RAG.

### 3.2 Recuperação

- Corpus antigo: 252/252 top-1 (todos os estados de 3 e 4 discos).
- Corpus v2: 7/7 nos 7 estados; variantes sem estado/legais também 7/7.
- Corpus v3 (documento por estado): 7/7 com filtro de estado; 5/7 só com
  embedding — o filtro é que garante.

Leitura: a recuperação nunca foi o gargalo. O cabeçalho da situação decide a
busca; é seleção por situação, não descoberta semântica.

### 3.3 Ablações de prompt (3B, 70 por braço)

| Braço | Acertos | S1/S3/S5 |
|---|---:|---|
| P (base) | 17/70 | 0/0/0 |
| A (topo explícito) | 27/70 | 0/0/0 |
| B (disco anotado) | 9/70 | 0/0/0 |
| C (trecho antigo) | 33/70 | 0/0/9 |
| D (trecho afirmativo) | 12/70 | 0/0/1 |
| G (moldura imperativa) | 21/70 | 0/0/1 |
| E (saída rotulada) | 24/70 | 0/0/1 |
| F (few-shot 2 discos) | 26/70 | 0/0/0 |
| BC (anotado + antigo) | 41/70 | 1/7/10 |
| BD (anotado + novo) | 28/70 | 1/2/0 |
| D_irr (irrelevante) | 25/70 | 0/0/0 |

Nenhum braço chega a 90%; S1 continua o ponto cego.

### 3.4 7B

- Instalado (4,7 GB) em CPU, 7,7 GB de RAM, sem GPU. Primeira resposta ~60 s.
- Experimento B (7 estados × 3 seeds): regras v2 7/21; exemplos 7/21;
  exemplos + contraste 5/21; recuperação 21/21.
- Sem RAG, 3 discos: no modo jogo (scaffold), resolveu 1 vez em 7 movimentos;
  no modo solução inteira, 0/5.
- Sem RAG, **4 discos: 7 movimentos e torre incompleta** — recitou a sequência
  de 3 discos. Evidência forte de memória, não raciocínio.

### 3.5 Modos que completam

- **RAG v3** (documento por estado, resposta resolvida): 7/7 na recuperação;
  jogo 1/1 em 7 movimentos. Mede cópia.
- **Solver determinístico** (Python decide): 1/1 em 7 movimentos. Não é RAG.
- **Cópia da solução** (demo): 5/5 em 7 movimentos. Também cópia.

## 4. Diagnóstico

1. O RAG entrega o conhecimento certo; o modelo não aplica a regra.
2. S1 (“disco 1 fica parado”) é o ponto cego: 0/10 em quase todos os braços.
3. O 7B tem viés pelo ciclo alfabético A→B→C→A e inverte o ciclo ímpar
   (C→A em vez de C→B).
4. Feedback genérico, seed fixa e 3 recusas não mudam a escolha.
5. Variar seed e usar chat com correção ajuda, mas não garante.
6. O acerto de 3 discos sem RAG é memória; 4 discos expõe isso.
7. Sem o Python escolher, não há garantia de 100%.

## 5. Correções de engenharia

- **P0 de hash:** `rag_v2.buscar` não filtrava pelo hash atual; versões antigas
  podiam ser recuperadas. Corrigido com `(documento, hash)` atual; 7 testes
  novos, 178 na suíte.
- Corpus antigo: “caso contrário” solto, “disco 4”, “primeira haste do ciclo”,
  negações, mistura de situações.
- Corpus v2: 8 documentos autocontidos, metadata por situação.
- Corpus v3: documento por estado exato, linha `JOGADA`, lista de proibidos.
- Validador: legalidade, ciclo, S1, direção do ciclo; feedback específico.
- Prompt: lista legal no fim, conclusão “a jogada é:”, chat com correção.
- Modelo trocado para 7B; 3B apagado.

## 6. Estado atual

- Opção 1: cópia da solução (5/5, 7 movimentos).
- Opção 2: RAG v3 (documento por estado, cópia) — 1/1 no teste.
- Opção 3: sem RAG, modo solução inteira (0/5); o modo jogo com scaffold
  resolveu 1 vez em 7 movimentos. 4 discos: recita 7 movimentos.
- Opção 4: solver determinístico (1/1, 7 movimentos).
- RAG v2 (regra abstrata) permanece no código para comparação; falha em S1.
- Repos: hanoi-eval até `e4512a5` na época; HEAD atual `e96f401`;
  estoque-ia até `3784475`. Correções recentes (hash, corpus, solver, v3)
  estão commitadas.

## 7. Lições para o LinkedIn

1. **RAG entrega conhecimento, não execução.** Recuperação 100% e decisão 0%
   no mesmo experimento.
2. **Medir recuperação e decisão separadamente** evita a conclusão errada de
   que “o RAG funciona” porque o trecho certo chegou.
3. **Controles importam:** contexto irrelevante e sorteio mostraram que o ganho
   não vinha do conhecimento.
4. **Modelo pequeno copia, não aplica.** A solução pronta no corpus acerta; a
   regra abstrata não.
5. **Memória ≠ raciocínio.** 3 discos “de cabeça” e 4 discos com 7 movimentos
   entregam a diferença.
6. **Resultado negativo com pré-registro vale mais que demo de 100%.** 0/30
   com McNemar p=1 é evidência; 5/5 copiando não é.
7. **Engenharia de RAG é engenharia de dados:** hash, versão, metadata,
   chunking, contexto enxuto, validador.
8. **Rotule a cópia.** RAG v2 (regra), v3 (resposta resolvida) e solver medem
   coisas diferentes.

## 8. O que eu faria diferente

- Separar retrieval e decisão desde o primeiro dia.
- Rodar 4 discos desde o início: é o teste que separa memória de regra.
- Não gastar tantas rodadas em prompt/corpus depois de S1 zerar; o gargalo era
  o modelo.
- Medir o 7B antes de concluir que o problema era o RAG.
- Commitar cada correção em vez de acumular mudanças locais.
