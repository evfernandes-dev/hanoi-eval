# Hanoi AI Lab

Laboratório para observar como o `qwen2.5:3b` se comporta na Torre de Hanói com
**temperatura**, **RAG** e **regras em Python**: dar contexto e carregar o
estado entre jogadas ajuda um modelo de 3B a resolver o problema?

Sem LangChain, agentes, API ou interface. Só Python, Ollama e MySQL.

## Temperatura e modelo

A estratégia de blocos (estado + lista legal, uma jogada por chamada) foi a
única que respondeu bem. Varredura exploratória, 3 discos, n=10, seeds 7000–7009:

| Modelo | Temperatura | Acertos |
|---|---:|---:|
| qwen2.5:3b | 0,0 | **10/10** |
| qwen2.5:3b | 0,5 | **9/10** |
| qwen2.5:3b | 1,0 | **10/10** |
| llama3.2:1b | 0,5 | 0/10 |

![Temperatura e modelo](docs/temperatura.svg)

A temperatura não mudou o resultado nesta faixa; o tamanho do modelo, sim. O que
resolve é o andaime (estado e movimentos legais a cada chamada), não a amostragem.

## Histórico curto

| Protocolo | 3 discos (baseline / RAG / blocos) | 4 discos |
|---|---|---|
| v5b, n=10 | 0/10 / 2/10 / 0/10 | 0/10 / 0/10 / 0/10 |
| v6, n=5 | 0/5 / 0/5 / **4/5** | 0/5 / 0/5 / 0/5 |
| v7, n=30 (`rag-passo`) | 0/30 | 0/30 |

Resultados antigos com gabarito no corpus (`rag` 10/10 em 3 discos, #79/#80)
mediam cópia e ficam fora destes números.

## Limitações

- Um modelo de 3B, uma tarefa; 4 discos é o teste honesto, 3 discos é fácil.
- n=30 dá IC largo: 0/30 ainda admite até ~11% no limite superior.
- Sem controle positivo com modelo maior.
- O corpus entrega a regra que resolve; o teste não isola raciocínio.
- `--corpus` existe só para o `rag` legado; as condições v7 usam `knowledge/`.

## Arquivos

```
hanoi_eval.py     # CLI, prompts e chamadas ao Ollama
rag.py            # chunking, embeddings e busca por situação
validator.py      # parser + simulação determinística
loop_passos.py    # loop de um movimento por chamada + sorteio
analise.py        # análise ITT e McNemar (só MySQL)
relatorio.py      # gera o relatório HTML e os gráficos
database.py       # conexão e persistência
config.py         # modelo, temperatura, seeds e URLs
show_execucao.py  # imprime uma execução do banco
knowledge/        # 3 regras gerais + 3 trechos de situação
tests/            # 180 testes
docs/             # protocolo e resultados detalhados
```
