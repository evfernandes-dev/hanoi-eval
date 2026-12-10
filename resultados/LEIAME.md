# Resultados exportados

Esta pasta guarda um retrato dos dados do MySQL em CSV.

Os dados brutos **não ficam no repositório** porque o banco é local e o
laboratório não publica o dump completo. Para gerar os CSVs na sua máquina:

```bash
python tools/exportar_resultados.py
```

O script grava:

- `execucoes.csv`: uma linha por execução (modelo, discos, modo, prompt,
  versão do RAG).
- `resultados.csv`: uma linha por decisão registrada (tentativa, seed,
  `resolveu`, status, movimentos, tempo e temperatura).

## Como ler

- `resolveu` é 0 ou 1.
- Em `rag-passo`, `sem-contexto` e `irrelevante`, cada linha é uma **decisão**
  (uma chamada ao modelo). A unidade do experimento principal é a **tentativa**
  (episódio); `analise.py` agrupa as linhas por tentativa e aplica a regra ITT.
- Em `sorteio`, a política não chama o modelo; as linhas continuam por decisão.
- O resumo canônico, com as unidades e os caveats, está em
  [`RESULTADOS.md`](../RESULTADOS.md).

## O que esperar

O experimento principal tem 8 execuções de 30 tentativas (3 e 4 discos, quatro
condições), 240 tentativas no total. As linhas brutas do banco incluem também
execuções inválidas e pilotos; o `analise.py` usa apenas os IDs informados.

Se o MySQL não estiver rodando, o exportador falha com erro de conexão.
Confira o `.env` e o serviço antes de rodar.
