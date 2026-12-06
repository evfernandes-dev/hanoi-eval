# Hanoi AI Lab

Laboratório para observar como o `qwen2.5:3b` se comporta na Torre de Hanói com
**temperatura**, **RAG** e **regras em Python**: dar contexto e carregar o
estado entre jogadas ajuda um modelo de 3B a resolver o problema?

Sem LangChain, agentes, API ou interface. Só Python, Ollama e MySQL.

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
