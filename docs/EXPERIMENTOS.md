# Protocolo e resultados detalhados

## Protocolo (congelado antes da medição)

- Modelo `qwen2.5:3b`, temperatura 0,5, seeds `5000..5029`, n=30 por condição.
- Corpus `k70c83b90` (3 regras gerais + 3 trechos de situação), prompt `v7`,
  texto irrelevante de 364 caracteres.
- Análise primária por intenção de tratar (ITT): denominador 30; tentativa sem
  linha ou com falha de infraestrutura conta como não acerto. O `resumir` do
  runner é apenas secundário.
- Critério: `rag-passo` ≥24/30 em 3 discos e ≥15/30 em 4 discos, e superior a
  `sem-contexto` e `irrelevante` no McNemar exato unilateral, pareado por seed,
  p<0,05.
- Corpus, prompt, seeds e critério não mudaram depois do início.

## Resultados (ITT, n=30)

Distintas = concatenação das respostas brutas não vazias por tentativa válida.

| Disco | Condição | ID | Acertos | IC95% Wilson | Distintas | Falhas principais |
|---:|---|---:|---:|---|---:|---|
| 3 | `rag-passo` | #97 | 0/30 | [0,0%; 11,4%] | 11 | ciclo 102, fora da lista 24, repetido 16, limite 30 |
| 3 | `sem-contexto` | #99 | 0/30 | [0,0%; 11,4%] | 8 | ciclo 155, limite 30 |
| 3 | `irrelevante` | #101 | 0/30 | [0,0%; 11,4%] | 12 | ciclo 112, fora da lista 11, limite 30 |
| 3 | `sorteio` | #95 | **3/30** | [3,5%; 25,6%] | 28 | ciclo 81, repetido 29, limite 26 |
| 4 | `rag-passo` | #102 | 0/30 | [0,0%; 11,4%] | 6 | ciclo 27, fora da lista 69, repetido 6, limite 30 |
| 4 | `sem-contexto` | #103 | 0/30 | [0,0%; 11,4%] | 8 | ciclo 150, limite 30 |
| 4 | `irrelevante` | #104 | 0/30 | [0,0%; 11,4%] | 13 | ciclo 117, limite 30 |
| 4 | `sorteio` | #96 | 0/30 | [0,0%; 11,4%] | 28 | ciclo 95, repetido 31, limite 29 |

"limite" é `limite_tentativas` (três tentativas por estado). Não houve
`timeout`, `erro_ollama`, `erro_embedding`, `contexto_vazio`, `formato_invalido`
nem `lance_ilegal`; as 240 tentativas são válidas e a taxa válida coincide com a
ITT.

## McNemar exato unilateral (pareado por seed)

| Disco | Comparação | b | c | p |
|---:|---|---:|---:|---:|
| 3 | `rag-passo` vs `sem-contexto` | 0 | 0 | 1,000 |
| 3 | `rag-passo` vs `irrelevante` | 0 | 0 | 1,000 |
| 4 | `rag-passo` vs `sem-contexto` | 0 | 0 | 1,000 |
| 4 | `rag-passo` vs `irrelevante` | 0 | 0 | 1,000 |

Sem pares discordantes, `p=1,0` nas quatro. O `sorteio` é descritivo e não entra
no McNemar.

## Execuções fora da análise

- Inválidas: #92 (23 de 30 tentativas registradas; sessão interrompida), #94
  (28 de 30 tentativas; MySQL caiu), #98 (3 de 30; processo morto), #100
  (1 de 30; processo e `llama-server` mortos).
- Fumaça e piloto (`repeticoes=1`): #85–#87 (seed 6100), #88–#91 (seed 6200) e
  #93 (seed 6300).
- Nenhuma linha foi apagada ou editada; as inválidas permanecem no banco.

## Leitura

A recuperação por situação acertava o trecho certo (57/57 em 3 discos e 195/195
em 4), mas o modelo não converteu o trecho em jogadas legais: ciclo e limite de
tentativas dominaram, e o sorteio foi a única condição a fechar 3 discos. As
três regras do corpus determinam a solução ótima; o resultado mede recuperação e
aplicação de regra, não raciocínio.

Detalhes operacionais: a medição levou ~3h36min de janela válida, com queda de
MySQL e dois cortes de sessão que geraram as execuções inválidas acima.
