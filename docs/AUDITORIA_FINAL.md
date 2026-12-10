# Auditoria final — Hanoi AI Lab

> **Atualização (HEAD `e96f401`):** este documento foi escrito quando o HEAD
> era `e4512a5`. As correções de hash/solver/v3 já estão commitadas; a suíte
> tem 192 funções de teste, não 178. Onde houver divergência, vale
> [RESULTADOS.md](../RESULTADOS.md).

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
- `tests/`: 192 testes, incluindo 7 do filtro de hash.

## 3. Linha do tempo

### Fase 1 — Protocolo e medição principal (3B)

Pré-registro: seeds 5000–5029, n=30, T=0,5, 3 e 4 discos, ITT, Wilson,
McNemar exato pareado.

| Condição | 3 discos | 4 discos |
|---|---:|---:|
| `rag-passo` | 0/30 | 0/30 |
| `sem-contexto` | 0/30 | 0/30 |
| `irrelevante` | 0/30 | 0/30 |
| `sorteio` | 3/30 | 0/30 |

McNemar `rag-passo` vs controles: b=0, c=0, p=1,0. Nenhum ganho.

### Fase 2 — Recuperação e scaffold

- Recuperação: 252/252 top-1 (todos os estados de 3 e 4 discos).
- Prompt v6 com estado + lista legal (sem RAG): 10/10 a T=0 com 3B; 9/10 a
  0,5; 10/10 a 1,0.
- Cópia da solução no corpus: 5/5 em 7 movimentos.
- Leitura: o gargalo não era a recuperação; era a aplicação da regra.

### Fase 3 — Ablações (3B, 70 por braço)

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

Nenhum braço chega a 90%; S1 é o ponto cego.

### Fase 4 — 7B e o teste de memória

- 7B instalado (4,7 GB), CPU, 7,7 GB de RAM; primeira resposta ~60 s.
- Experimento B: regras 7/21; exemplos 7/21; contraste 5/21; recuperação 21/21.
- Sem RAG, 3 discos: resolveu 1 vez em 7 movimentos.
- Sem RAG, **4 discos: 7 movimentos e torre incompleta** — recitou a sequência
  de 3 discos. Memória, não raciocínio.

### Fase 5 — Corpus v2 e validações

- Corpus v2: 8 documentos autocontidos, metadata, top-1, 7/7.
- Hash P0: a busca não filtrava versão antiga; corrigido, 7 testes novos.
- Validações: legalidade, ciclo, S1, direção do ciclo.
- Resultado: o 7B repetia a jogada errada mesmo com feedback e seed variando;
  o jogo parava em 3 recusas.

### Fase 6 — O que deu certo

- **RAG v3:** documento por estado exato, com `JOGADA` e `proibido`; prompt
  termina em `JOGADA:`; 5 recusas em turnos de chat; seed varia.
  - Recuperação: 7/7 com filtro de estado (5/7 só com embedding).
  - Jogo: **1/1 em 7 movimentos**.
  - Natureza: cópia da jogada resolvida.
- **Solver determinístico:** o Python escolhe a jogada (ciclo/S1) e anima.
  - Jogo: **1/1 em 7 movimentos**.
  - Natureza: não é RAG; o Python decide.

## 4. Por que o RAG puro não deu

1. O modelo recupera a regra, mas não a converte em jogada.
2. S1 (“disco 1 fica parado”) é o ponto cego: 0/10 em quase todos os braços.
3. O 7B tem viés pelo ciclo alfabético A→B→C→A; inverte o ciclo ímpar
   (C→A em vez de C→B).
4. Feedback genérico, seed fixa e 3 recusas não mudam a escolha.
5. Sem o Python escolher, não há garantia de 100%.
6. O acerto de 3 discos sem RAG é memória; 4 discos expõe isso.

## 5. Correções de engenharia

- Corpus antigo: “caso contrário” solto, “disco 4”, “primeira haste do ciclo”,
  negações e mistura de situações.
- Corpus v2: documentos autocontidos, metadata por situação.
- Corpus v3: documento por estado, `JOGADA`, `proibido`.
- Hash: filtro por `(documento, hash)` atual.
- Prompt: lista legal no fim, conclusão “a jogada é:”, chat com correção.
- Modelo: 7B; 3B apagado.

## 6. Estado final

| Opção | O que faz | Resultado |
|---|---|---|
| 1 | cópia da solução no corpus | 5/5, 7 movimentos |
| 2 | RAG v3 por estado (cópia) | 1/1, 7 movimentos |
| 3 | sem RAG | 0/5; 4 discos recita 7 movimentos |
| 4 | solver determinístico | 1/1, 7 movimentos |

- Repos: `hanoi-eval` até `e4512a5` na época; HEAD atual `e96f401`;
  `estoque-ia` até `3784475`.
- Correções recentes (hash, corpus, solver, v3) estão commitadas no HEAD
  `e96f401`.
- `AUDITORIA_RAG_V2.md`, `AUDITORIA_GERAL.md` e este arquivo documentam a
  trilha.

## 7. Lições para o LinkedIn

1. **RAG entrega conhecimento, não execução.** Recuperação 100% e decisão 0%
   no mesmo experimento.
2. **Medir recuperação e decisão separadamente** evita concluir que “o RAG
   funciona” só porque o trecho certo chegou.
3. **Controles importam:** contexto irrelevante e sorteio mostraram que o ganho
   não vinha do conhecimento.
4. **Modelo pequeno copia, não aplica.** A solução pronta acerta; a regra
   abstrata não.
5. **Memória ≠ raciocínio.** 3 discos “de cabeça” e 4 discos com 7 movimentos
   entregam a diferença.
6. **Resultado negativo com pré-registro vale mais que demo de 100%.** 0/30
   com McNemar p=1 é evidência; 5/5 copiando não é.
7. **Engenharia de RAG é engenharia de dados:** hash, versão, metadata,
   chunking, contexto enxuto, validador.
8. **Rotule a cópia.** v2 (regra), v3 (resposta resolvida) e solver medem
   coisas diferentes.

## 8. Pendências

- Commitar e subir as mudanças locais (hash, corpus, solver, v3).
- Rodar o v3 em 7 estados × 3 seeds (21 chamadas) para confirmar além do 1/1.
- Construir corpus v3 para 4 discos, se for testar.
- Decidir se o modo 2 fica como v3 (cópia) ou se o v2 (regra) volta ao menu.

## 9. Anexo A — Pergunta, hipóteses e critérios

**Pergunta:** o RAG por passo melhora a decisão do LLM pequeno na Torre de
Hanói?

**H1:** `rag-passo` supera `sem-contexto` e `irrelevante`.
**H0:** não supera.

**Critério pré-registrado:** ≥24/30 em 3 discos e ≥15/30 em 4 discos, com
McNemar exato pareado p<0,05 contra os dois controles.

**Resultado:** 0/30 em ambos; b=0, c=0, p=1,0. H1 rejeitada. O estudo é um
resultado negativo, não uma falha de execução.

**Secundários:** recuperação top-1; blocos com lista legal; efeito de
temperatura; 3B vs 7B; cópia vs regra.

## 10. Anexo B — Taxonomia de falhas

| Falha | O que é | Exemplo |
|---|---|---|
| `fora_da_lista` | jogada ilegal | `A->C` com C tendo disco menor |
| `ciclo` | volta a estado já visto | `B->A` em S1 |
| `limite_tentativas` | 3 recusas no mesmo estado | modelo repete a mesma jogada |
| `torre_incompleta` | jogadas legais, mas não fecha | 4 discos em 7 movimentos |
| `timeout` | 7B em CPU/concorrência | 4 jogos ao mesmo tempo |
| `formato` | resposta sem um único `X->Y` | texto com vários movimentos |

Contagens: S1/S3/S5 = 0/10 em quase todos os braços do v9; o jogo para em
3 recusas; o 4-discos sem RAG para em 7 movimentos.

## 11. Anexo C — Análise da recuperação

- Corpus antigo: scores 0,89–0,94.
- Corpus v2: 0,82–0,86.
- Corpus v3: 0,80–0,84.
- v3 só com embedding: 5/7 top-1; com filtro de estado: 7/7.
- Variantes sem estado, sem legais e só situação no v2: 7/7 em todas.

Leitura: o cabeçalho da situação/estado decide a busca. Estado e legais não
mudam o top-1. É **seleção por chave**, não descoberta semântica. O embedding
é necessário para o rótulo “RAG”, mas o filtro é que garante a precisão.

## 12. Anexo D — O que cada modo mede

| Modo | Corpus | Quem decide | O que mede | Resultado |
|---|---|---|---|---|
| v2 | regra por situação | modelo | aplicação de regra | 0/30; S1 0/10 |
| v3 | jogada por estado | modelo copia | recuperação + cópia | 7/7; 1/1 no jogo |
| solver | nenhum | Python | algoritmo | 1/1, 7 movimentos |
| demo | solução pronta | modelo copia | cópia | 5/5, 7 movimentos |
| sem RAG | nenhum | modelo | memória/raciocínio | 0/5; 4 discos 7 movimentos |

**v3 é RAG?** Arquiteturalmente sim: há recuperação, contexto e geração. Mas o
documento contém a resposta resolvida do estado, então o modelo **copia**, não
aplica uma regra. Se “RAG puro” significa “recuperar conhecimento e o modelo
decidir”, o v3 não é puro; o v2 era, e falhou.

## 13. Anexo E — Ameaças à validade

- A medição principal tem n=30 e pré-registro; é a parte mais forte.
- O v9 tem 70 por braço; o experimento B tem 21; são exploratórios.
- O v3 tem 1/1 no jogo; não é uma taxa. Falta o teste de 21 chamadas.
- O corpus mudou depois da medição principal; os 0/30 valem para o corpus
  congelado `k70c83b90`.
- O 7B em CPU varia com carga e concorrência; timeouts não são falha do RAG.
- O validador é automático; não há avaliação humana das jogadas.
- O v3 é uma tabela de respostas por estado; não permite afirmar raciocínio.

## 14. Anexo F — Diário de decisões

1. **Medir com pré-registro** em vez de demo: permitiu concluir 0/30 com p=1.
2. **Separar recuperação de decisão:** mostrou 252/252 vs 0/30.
3. **Testar blocos com lista legal:** 10/10 a T=0; provou que o formato importa.
4. **Trocar 3B por 7B:** melhorou memória, não a aplicação; 7/21.
5. **Testar 4 discos sem RAG:** expôs a memorização (7 movimentos).
6. **Criar corpus v2:** clareza, metadata, hash; não resolveu S1.
7. **Adicionar validações S1/ciclo:** corretas, mas o modelo repete e para.
8. **Variar seed e usar chat:** não garantiu.
9. **Solver determinístico:** 100%, mas o Python decide.
10. **RAG v3 por estado:** 100% na cópia, não na aplicação.

## 15. Anexo G — Repositórios e commits

**hanoi-eval:** último commit `e4512a5` (“opcao de 3 ou 4 discos no jogo”).
Commits anteriores: `1e64fff` (7B), `f727af9` (resultado v9), `ed09d4f`
(jogo v2), `e70216d` (experimento B), `95dd0dd` (corpus B), `bce4795`
(avaliação v2), `f4489e4` (rag v2), `1c90e3d` (corpus v2).

**estoque-ia:** `3784475` (README 7B), `e4ae598` (modelo 7B).

**Local, sem commit:** `rag_v2.py` (hash), `rag_v2/corpus/regra_s0_s2_ciclo.md`,
`hanoiplay.py` (solver, v3, validações), `diagnostico_v2.py`, `rag_v3.py`,
`rag_v3/`, `tests/test_rag_v2_hash.py`, `experimento_v3.py`, auditorias.

## 16. Anexo H — Próximos passos

1. Commitar e subir as correções locais.
2. Rodar o v3 em 7 estados × 3 seeds (21 chamadas) e reportar a taxa.
3. Decidir o menu: v3 (cópia) como opção 2 e solver como opção 4; manter o v2
   documentado como o braço de regra que falhou.
4. Se quiser 4 discos no v3, criar o corpus por estado de 4 discos.
5. Atualizar o README com o resultado negativo e a distinção v2/v3/solver.

