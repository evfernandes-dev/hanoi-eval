"""Testes estatísticos exatos usando apenas a biblioteca padrão.

O laboratório não tem SciPy. O McNemar implementado aqui é o teste exato
unilateral para dados pareados: dado que uma seed discordante favorece a
condição A ou a condição B, ``b`` conta as seeds em que A acerta e B erra e
``c`` conta as seeds em que A erra e B acerta. Sob a hipótese nula, cada
discordância é igualmente provável; o p-valor unilateral para ``A > B`` é
``P(X >= b)`` com ``X ~ Binomial(b + c, 0,5)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from math import comb


def intervalo_wilson(acertos, total, z=1.96):
    """IC95% de Wilson em percentual."""
    if total <= 0:
        return 0.0, 0.0
    proporcao = acertos / total
    denominador = 1 + z * z / total
    centro = (proporcao + z * z / (2 * total)) / denominador
    margem = (
        z
        * math.sqrt(
            proporcao * (1 - proporcao) / total
            + z * z / (4 * total * total)
        )
        / denominador
    )
    return max(0.0, centro - margem) * 100, min(1.0, centro + margem) * 100


@dataclass(frozen=True)
class ResultadoMcNemar:
    """Resultado do McNemar exato: discordâncias e p-valor unilateral."""

    b: int
    c: int
    p: float


def mcnemar_exato(b, c):
    """p-valor exato unilateral ``P(X >= b)``, com ``X ~ Bin(b+c, 1/2)``.

    ``b`` é o número de pares em que o primeiro método acerta e o segundo
    erra; ``c`` é o contrário. Pares concordantes não entram. Com
    ``b + c == 0``, devolve 1,0.
    """
    if b < 0 or c < 0:
        raise ValueError("b e c devem ser não negativos")
    total = b + c
    if total == 0:
        return 1.0
    cauda = sum(comb(total, k) for k in range(b, total + 1))
    return cauda / (2**total)


def mcnemar_pareado(pares):
    """Conta as discordâncias de pares ``(primeiro, segundo)`` e testa A > B.

    Cada item de `pares` deve ser um par de booleanos (ou valores
    interpretáveis como bool). Devolve `ResultadoMcNemar`.
    """
    b = 0
    c = 0
    for primeiro, segundo in pares:
        primeiro = bool(primeiro)
        segundo = bool(segundo)
        if primeiro and not segundo:
            b += 1
        elif segundo and not primeiro:
            c += 1
    return ResultadoMcNemar(b=b, c=c, p=mcnemar_exato(b, c))
