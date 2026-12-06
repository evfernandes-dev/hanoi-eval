# Auditoria do RAG v2

Data: 2026-06-30. Escopo: `rag_v2.py`, `rag_v2/corpus/`, `_prompt_v2` e
`jogar_rag_v2` em `hanoiplay.py`, `avaliar_rag_v2.py`, `experimento_b.py`.
Não audita o validador nem o loop de decisão do Python.

## 1. O que é o RAG v2

Fluxo por jogada:

1. O Python calcula o estado, os movimentos legais e o último disco movido.
2. `rag_v2.buscar_situacao` monta uma consulta com a situação (S0/S1/S2),
   paridade, estado, legais e último disco.
3. Filtra os documentos cuja metadata `situacao` contém S0/S1/S2; prefere
   `tipo=regra` exato; calcula cosseno com `nomic-embed-text`; devolve top-1.
4. O prompt mostra estado (topo→base), último disco, a regra recuperada e a
   lista legal no fim.
5. O modelo responde; o Python valida, aplica, rejeita ciclo e permite 3
   recusas por estado; limite de 14 movimentos.

## 2. Corpus

| ID | Arquivo | Situação | Função |
|---|---|---|---|
| C-FUND | `fundamentos.md` | geral | regras físicas, notação, base→topo |
| C-SIT | `situacoes.md` | geral | S0/S1/S2 |
| R-S0-S2 | `regra_s0_s2_ciclo.md` | S0,S2 | ciclo do disco 1 |
| R-S1 | `regra_s1_disco1_parado.md` | S1 | disco 1 parado |
| C-PAR | `paridade.md` | S0,S2 | ciclo ímpar/par |
| C-TRA | `transicoes.md` | geral | S0→S1/S2 |
| C-ERR | `erros.md` | geral | erros comuns |
| C-FIM | `conclusao.md` | geral | término |

**Pontos fortes:** curto, autocontido, sem “caso contrário”, sem disco 4, sem
sequência de solução, com IDs e metadata.

**Defeitos:**

- `R-S0-S2` e `C-PAR` misturam ciclo ímpar e par. No jogo de 3 discos, metade
  do texto é ruído.
- `R-S1` descreve a regra em prosa (“o único movimento legal entre os dois
  pinos que não têm o disco 1”), mas a lista legal já dá a resposta; a regra
  não acrescenta operação concreta.
- `C-ERR`, `C-FUND` e `C-FIM` quase nunca são escolhidos porque a preferência
  é pelo documento exato da situação.
- Tudo é 3 discos (`discos: 3`); 4 discos não tem corpus.

