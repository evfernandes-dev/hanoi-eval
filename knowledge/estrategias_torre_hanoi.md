# Estratégias para resolver a Torre de Hanói

## Estrutura recursiva (visão geral)

Para mover n discos da haste ORIGEM para a haste DESTINO usando a haste
AUXILIAR:

1. Mova n-1 discos da ORIGEM para a AUXILIAR.
2. Mova o maior disco da ORIGEM para o DESTINO.
3. Mova os n-1 discos da AUXILIAR para o DESTINO.

Esta é uma descrição da composição, não uma lista de movimentos. Ela não
substitui a regra da situação atual para escolher o próximo movimento.

O maior disco se move uma única vez. Cada passo é um subproblema de Torre de
Hanói com os mesmos três papéis, mas aplicados a hastes diferentes.

## Os papéis mudam em cada subproblema

No passo 1, o destino do subproblema é a haste AUXILIAR do problema maior. No
passo 3, a origem do subproblema é a haste AUXILIAR do problema maior. Antes de
cada subproblema, identifique novamente quem é origem, quem é auxiliar e quem é
destino naquela etapa. Os papéis não são fixos entre os níveis da recursão.
