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

## 3. Recuperação

**Consulta:** “Situação S1: o disco 1 foi o último movido. Total de discos: 3
(ímpar). Último disco movido: disco 1. Estado atual: ... Movimentos legais: ...
Regra aplicável à situação S1.”

**Resultado medido** (`avaliar_rag_v2.py`, 7 estados):

- Antigo (`knowledge/`): 7/7, scores 0,89–0,94.
- Novo (`rag_v2/`): 7/7, scores 0,82–0,86.
- Variantes sem estado, sem legais e só situação: 7/7 em todas.

**Leitura:** o cabeçalho da situação decide a recuperação. Estado e legais não
mudam o top-1. A busca é **seleção por chave de situação**, não descoberta
semântica; o embedding é quase decorativo.

**Defeito P0:** `rag_v2.buscar` não filtra pelo hash atual dos documentos. O
`indexar` insere uma linha nova quando o documento muda, mas a busca lê todas
as linhas daquele modelo. Versões antigas do mesmo arquivo continuam
recuperáveis. O `rag.buscar` antigo faz esse filtro; o v2 não.

## 4. Prompt e loop

**Prompt:** estado, último disco, “Regra desta situação (aplique-a):”, texto
recuperado, lista legal no fim, “escolha um”.

**Loop:** 3 recusas por estado; recusa = movimento fora da lista ou retorno a
estado já visto; 14 movimentos no máximo; seed fixa por tentativa.

**Defeitos:**

- O modelo ignora a lista legal mesmo com ela no fim: no estado
  `A=[3] B=[2] C=[1]` escolheu `A->C` (ilegal) em vez de `B->A, C->A, C->B`.
- A rejeição é genérica (“use um movimento da lista legal”) e não diz qual
  movimento foi recusado nem por quê.
- A seed não muda entre recusas; a única variação vem do texto da rejeição.
- 3 recusas é pouco para um 7B lento; o jogo encerra a tentativa cedo.
- Em CPU, o 7B estoura timeout quando há mais de um jogo rodando; não é
  defeito do RAG, mas inviabiliza a demonstração concorrente.

## 5. Evidência experimental

| Experimento | Modelo | Resultado |
|---|---|---|
| `raga_v2` por estado (v9, corpus D) | 3B | 12/70; S1/S3/S5 = 0/10 |
| BC (regra antiga + disco anotado) | 3B | 41/70 |
| Recuperação v2 | — | 7/7 |
| Experimento B, braço A (rag_v2) | 7B | 7/21 (33%) |
| Experimento B, braço B (exemplos) | 7B | 7/21 |
| Experimento B, braço C (exemplos+contraste) | 7B | 5/21 |
| Sem RAG, 3 discos, jogo | 7B | resolveu 1 vez em 7 movimentos |
| Sem RAG, 4 discos, jogo | 7B | **7 movimentos, torre incompleta** |

O 4-discos sem RAG é a evidência mais forte: o modelo produziu exatamente os 7
movimentos de 3 discos e parou. É memória da sequência, não raciocínio.

Não há evidência controlada de que o corpus v2 melhore a decisão. O braço A do
experimento B (7B, 21 chamadas) ficou em 33%, com S1/S3/S5 zerados.

## 6. Defeitos priorizados

**P0**

1. Busca sem filtro de hash: risco de recuperar trecho antigo.
2. Nenhum ganho controlado do v2 sobre o v1; 7B em 7/21.
3. S1/S3/S5 continuam 0: a regra “disco 1 parado” não é aplicada.

**P1**

4. Seleção por situação depende de metadata calculada pelo Python; chamar de
   “RAG semântico” é impreciso.
5. `R-S0-S2`/`C-PAR` com dois ciclos confunde o 3B/7B em 3 discos.
6. A lista legal no fim não impede movimento ilegal.
7. Rejeição genérica, sem o movimento recusado, e seed fixa.
8. Sem corpus de 4 discos; opções 1/2 bloqueadas.

**P2**

9. Documentos gerais quase não usados.
10. Sem hash da versão do corpus registrado por partida.
11. Busca em Python sobre todas as linhas: ok em escala pequena, mas não escala.
12. Timeout do 7B em CPU sob concorrência.

## 7. Recomendações

1. **Corrigir o P0:** filtrar por `hash_documento` atual, como em `rag.buscar`.
2. **Rodar o teste controlado com 7B no corpus v2** (7 estados × 3 seeds =
   21) e reportar; o jogo é anedótico.
3. **Especializar o corpus em 3 discos:** um documento só com o ciclo ímpar,
   outro para o par, se houver 4 discos.
4. **Reescrever R-S1** como operação verificável: “identifique os dois pinos
   sem o disco 1; mova o topo menor para o topo maior ou para o vazio”.
5. **Feedback específico** na recusa (“o movimento A->C é ilegal porque...”) e
   variar a seed.
6. **Reposicionar o rótulo:** “seleção da regra por situação”, não “RAG
   semântico”.
7. **Decidir 4 discos:** criar corpus e testes ou manter bloqueado.

## 8. Veredito

O v2 é um corpus mais limpo e um seletor correto (7/7), mas **não é a correção
do problema**. A recuperação nunca foi o gargalo; a aplicação da regra
continua falhando, inclusive no 7B (7/21). Antes de qualquer nova mudança,
corrija o filtro de hash e rode o teste controlado com 7B. Sem isso, o v2 é
uma melhoria de organização, não de resultado.
