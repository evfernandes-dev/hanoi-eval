# Resultados canônicos

Agregados publicados. A fonte primária do experimento principal é o banco
MySQL (não incluído no repositório); a ablação v9 também tem JSON bruto em
[`experimento_v9/resultados.json`](experimento_v9/resultados.json).

## Unidade de análise

- **Episódio**: uma partida completa, do estado inicial até a torre em C ou
  falha. É o endpoint do experimento principal.
- **Decisão**: uma chamada ao modelo (um movimento). É o endpoint da ablação
  v9 e do experimento B.
- Uma taxa por episódio não é comparável a uma taxa por decisão: 7 decisões
  certas em 21 não são 7 partidas ganhas.

## Experimento principal (v7, 3B, T=0,5, n=30 por condição)

| Discos | Condição | Acertos | IC95% Wilson | Falhas dominantes |
|---:|---|---:|---|---|
| 3 | `rag-passo` | 0/30 | 0–11,4% | ciclo 102; fora da lista 24; repetido 16; limite 30 |
| 3 | `sem-contexto` | 0/30 | 0–11,4% | ciclo 155; limite 30 |
| 3 | `irrelevante` | 0/30 | 0–11,4% | ciclo 112; fora da lista 11; limite 30 |
| 3 | `sorteio` | 3/30 | 3,5–25,6% | ciclo 81; repetido 29; limite 26 |
| 4 | `rag-passo` | 0/30 | 0–11,4% | ciclo 27; fora da lista 69; repetido 6; limite 30 |
| 4 | `sem-contexto` | 0/30 | 0–11,4% | ciclo 150; limite 30 |
| 4 | `irrelevante` | 0/30 | 0–11,4% | ciclo 117; limite 30 |
| 4 | `sorteio` | 0/30 | 0–11,4% | ciclo 95; repetido 31; limite 29 |

As 240 tentativas são válidas; a taxa ITT coincide com a taxa válida. As
execuções #92, #94, #98 e #100 estão fora desta tabela (ver
[docs/EXPERIMENTOS.md](docs/EXPERIMENTOS.md)).

## Ablação v9 (3B, por decisão, 70 por braço)

| Braço | Fator | Acertos | % |
|---|---|---:|---:|
| BC | anotado + trecho antigo | 41/70 | 58,6% |
| C | trecho antigo | 33/70 | 47,1% |
| BD | anotado + trecho novo | 28/70 | 40,0% |
| A | topo explícito | 27/70 | 38,6% |
| F | few-shot 2 discos | 26/70 | 37,1% |
| D_irr | irrelevante | 25/70 | 35,7% |
| E | saída rotulada | 24/70 | 34,3% |
| G | moldura imperativa | 21/70 | 30,0% |
| P | base | 17/70 | 24,3% |
| D | trecho novo afirmativo | 12/70 | 17,1% |
| B | disco anotado | 9/70 | 12,9% |

O critério pré-registrado era o melhor braço ≥ 63/70 (90%); o melhor fez
41/70. O critério 2 (D > C em 20 pontos) falhou na direção oposta: D ficou
abaixo de C e abaixo do irrelevante.

## Controle positivo (v6, 3B, 3 discos)

| Condição | Unidade | Resultado |
|---|---|---|
| v6 procedural, no RAG, T=0,5 | episódios | 9/10 |
| v6 procedural, no RAG, T=0 | episódios | 10/10 |
| v6 procedural, no RAG, T=1,0 | episódios | 10/10 |

É um piloto de 10 episódios, com o loop de blocos; não é um braço do
protocolo principal. Mesmo assim, é o controle positivo que o v7 não tem.

## 7B

| O que | Unidade | Resultado |
|---|---|---|
| Experimento B (regras v2) | decisões | 7/21 |
| 4 discos, sem RAG | 1 episódio | 7 movimentos, incompleto |

O caso de 4 discos recitou a solução de 3 discos e parou: memória, não
raciocínio. É uma anedota de 1 episódio, não uma taxa. O 3 discos sem RAG do
7B aparece como “1 sucesso” nos audits e “0/5” na tabela do modo solução
inteira; são modos diferentes e não formam uma taxa comparável.

## O que os dados permitem concluir

- O 0/30 é do prompt v7, não o teto do modelo: o v6 fez 9/10 no mesmo 3B,
  com 3 discos e T=0,5.
- O 252/252 é uma classificação de três documentos de situação, com o rótulo
  da situação no cabeçalho da consulta; mede a fiação, não retrieval
  semântico.
- O 7/21 é por decisão; não há um braço 3B vs 7B no mesmo protocolo.
- No v9, o corpus novo (D) ficou abaixo do irrelevante (12 vs 25) e do antigo
  (33). A redação do corpus é um confundidor, não só a capacidade do modelo.
- O 3/30 do sorteio não é significativo contra 0/30 (Fisher unilateral
  ≈ 0,12); não é “RAG pior que aleatório”.

## Lacunas de dados

- As 240 linhas do experimento principal só estão no MySQL local; não há
  export no repositório. O `tools/exportar_resultados.py` gera os CSVs na sua
  máquina (veja [resultados/LEIAME.md](resultados/LEIAME.md)).
- O 3B foi apagado da máquina original; o digest está no banco, mas o modelo
  não está no repo.
- O [docs/PREREGISTRO_v9.md](docs/PREREGISTRO_v9.md) ainda tem “preenchido no commit”
  nos hashes do runner e do corpus.
- O v9 tem JSON bruto; o principal não.
