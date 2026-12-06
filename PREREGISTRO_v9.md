# Pré-registro v9: hanoi-eval

Commit deste arquivo e do código ANTES de rodar. Resultado antes do commit não conta como confirmatório.

Experimento novo: não compara com os 0/30 do corpus k70c83b90 nem com o 10/10 do prompt v6.

## Perguntas

1. Qual fator de formato faz o qwen2.5:3b aplicar a regra: topo explícito, disco anotado, moldura imperativa, saída rotulada ou few-shot?
2. O trecho afirmativo novo resolve o problema do corpus antigo? Compare C (antigo) e D (novo).
3. O trecho contribui, ou o ganho é só do formato? Compare D com irrelevante de mesmo comprimento.

## Restrições

- Sem sequência de solução no corpus.
- O Python só formata estado, movimentos legais e último disco. Não escolhe, filtra nem sugere. A ordem dos legais é a do validador.
- `validator.py` independente julga cada jogada.
- qwen2.5:3b, 3 discos, T=0,5, seeds 1..10, uma chamada por estado.

## Desenho: um fator por braço

Base P: estado no formato antigo, sem trecho, moldura "Conhecimento disponível" (omitida sem trecho), saída `JOGADA:`, sem few-shot.

| Braço | Fator |
|---|---|
| P | base |
| A | topo explícito |
| B | disco anotado em todos os legais |
| C | trecho do corpus antigo (`knowledge/`) |
| D | trecho afirmativo novo (`experimento_v9/corpus/`) |
| G | D + moldura "Regra desta situação (aplique-a):" |
| E | saída rotulada (ULTIMO_DISCO, ..., JOGADA) |
| F | few-shot de 3 decisões de 2 discos, ordem embaralhada por seed |
| BC | B + C (interação anotação × trecho antigo) |
| BD | B + D (interação anotação × trecho novo) |
| D_irr | D com texto irrelevante de mesmo comprimento por estado |

## Métrica principal

Os 7 estados do caminho ótimo, antes de cada jogada, com o último disco movido correspondente. Para cada estado e seed, uma chamada; acerto = jogada igual à referência. 70 tentativas por braço.

Diagnóstico: taxa de cópia dos exemplos no F (resposta igual à jogada de um exemplo quando a referência é outra).

## Critérios (antes de rodar)

1. O melhor braço faz pelo menos 63/70 (90%).
2. D supera C em pelo menos 20 pontos percentuais, com p < 0,05 (McNemar exato pareado por estado+seed, unilateral).
3. D supera D_irr em pelo menos 30 pontos percentuais, com p < 0,05 (mesmo teste).
4. Holm para as três comparações primárias.
5. Episódios do melhor braço: pelo menos 8/10 (medido depois, com o mesmo loop de 3 tentativas por estado).

Leitura: se 1 passar e 2 ou 3 não, o ganho é de formato e o trecho não contribui; reportar assim. Se D não superar C, o corpus afirmativo não resolveu.

## Registro

| Item | Valor |
|---|---|
| Versão do Ollama | 0.40.21 |
| Modelo | qwen2.5:3b |
| Hash do runner | preenchido no commit |
| Hash de cada trecho | preenchido no commit |
| Corpus | experimento_v9/corpus (novo) + knowledge (antigo) |
| Commit deste arquivo | preenchido antes de rodar |

Desvios devem ser anotados com data e motivo.
