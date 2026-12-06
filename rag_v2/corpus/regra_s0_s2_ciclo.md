---
id: R-S0-S2
situacao: S0,S2
tipo: regra
discos: 3
---
# Regra S0 e S2: mover o disco 1 no ciclo

Aplica-se em S0 e S2.

Mova o disco 1 para o próximo pino do ciclo.
Total ímpar: A->C, C->B, B->A.
Total par: A->B, B->C, C->A.
Com 3 discos (ímpar), o ciclo é A->C, C->B, B->A.

O destino é sempre legal: o disco 1 é o menor e pode ir para qualquer pino. Não mova outro disco nesta jogada.
