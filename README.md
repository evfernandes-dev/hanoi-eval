# Hanoi AI Lab

Laboratório para observar como o `qwen2.5:3b` se comporta na Torre de Hanói com
**temperatura**, **RAG** e **regras em Python**: dar contexto e carregar o
estado entre jogadas ajuda um modelo de 3B a resolver o problema?

Sem LangChain, agentes, API ou interface. Só Python, Ollama e MySQL.

## Como rodar

Pré-requisitos: Python 3.10+, Ollama com `qwen2.5:3b` e `nomic-embed-text`,
MySQL 8.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Crie o banco `hanoi` e copie `.env.example` para `.env` (usuário e senha).

```bash
python hanoi_eval.py --estrategia baseline --discos 3 --repeticoes 10
python hanoi_eval.py --estrategia rag      --discos 3 --repeticoes 10
python hanoi_eval.py --estrategia blocos   --discos 3 --repeticoes 10
python hanoi_eval.py --estrategia sorteio  --discos 3 --repeticoes 10
```

`rag-passo` busca o trecho da situação a cada jogada (prompt `v7`). Os
controles usam o mesmo prompt: `sem-contexto` (sem trecho) e `irrelevante`
(texto fixo). Para medir como no protocolo: `--repeticoes 30 --seed-base 5000`.

```bash
python analise.py --execucoes 97,99,101,95 --discos 3 --n 30
python show_execucao.py 97
python relatorio.py            # gera relatorio.html e os gráficos
python -m unittest discover -s tests -t .
```

A temperatura e o modelo podem ser trocados na linha de comando:

```bash
python hanoi_eval.py --estrategia blocos --prompt-versao v6 --discos 3 \
  --repeticoes 10 --temperatura 0.0
python hanoi_eval.py --estrategia blocos --prompt-versao v6 --discos 3 \
  --repeticoes 10 --modelo llama3.2:1b
```

## Estratégias

| Estratégia | Chamadas | O que o modelo recebe |
|---|---|---|
| `baseline` | 1 | só o enunciado |
| `rag` | 1 | enunciado + trechos de `knowledge/` |
| `blocos` | 1 por jogada | estado + objetivo do bloco |
| `rag-passo` | 1 por jogada | estado + trecho da situação |
| `sorteio` | nenhuma | movimento legal ao acaso (controle) |

O validador ([validator.py](validator.py)) simula cada movimento e só marca
`resolveu` quando a torre inteira está em C. O modelo nunca é acreditado pela
própria resposta.

## Resultado da medição (2026-12-05) — negativo

Protocolo congelado antes: temperatura 0,5, seeds 5000–5029, n=30, corpus
`k70c83b90`, prompt `v7`. Critério: `rag-passo` ≥24/30 em 3 discos e ≥15/30 em
4, e superior aos controles (McNemar exato unilateral, p<0,05).

| Discos | rag-passo | sem-contexto | irrelevante | sorteio |
|---:|---:|---:|---:|---:|
| 3 | 0/30 | 0/30 | 0/30 | **3/30** |
| 4 | 0/30 | 0/30 | 0/30 | 0/30 |

![Acertos por condição](docs/resultado.svg)

Nenhum item do critério foi cumprido: o McNemar deu b=0, c=0, p=1,0 nas quatro
comparações, e o único acerto de 3 discos veio do sorteio. As tentativas com
modelo terminaram no limite de três tentativas por estado; as falhas dominantes
foram ciclo e escolha fora da lista legal (24 em 3D, 69 em 4D no `rag-passo`).
O modelo variou as respostas (6 a 13 distintas), mas não converteu a regra em
jogadas.

Conclusão: recuperar a regra certa não bastou. As três regras do corpus
determinam a solução ótima — o braço mede recuperação e aplicação de regra, não
"raciocínio".

Detalhes, falhas por status, execuções inválidas e McNemar:
[docs/EXPERIMENTOS.md](docs/EXPERIMENTOS.md).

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
