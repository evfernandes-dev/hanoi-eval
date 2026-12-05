# Hanoi AI Lab

Laboratório pequeno para investigar uma pergunta simples: **contexto externo (RAG) e decomposição de tarefas ajudam um LLM local a resolver a Torre de Hanói?**

O projeto usa apenas Python, Ollama, `qwen2.5:3b`, `nomic-embed-text` e MySQL. Não há LangChain, agentes, API REST nem interface gráfica.

## Estratégias

O laboratório compara três estratégias separadas. Os resultados de uma não são misturados com os das outras.

1. **`baseline`** — uma chamada ao modelo, sem contexto externo.
2. **`rag`** — uma chamada com os trechos mais relevantes de `knowledge/`. O corpus tem regras, estratégia recursiva, composição e um exemplo de resposta para 3 discos; o braço mede recuperação e reprodução.
3. **`blocos`** — decomposição determinística em três etapas (bloco 1, disco maior, bloco 2). O modelo escolhe **um movimento por chamada** dentro de cada etapa; o estado é carregado, o alvo do bloco é conferido e a tentativa para no primeiro erro.

O validador é Python puro e independente do modelo: ele simula cada movimento em três pinos e o laboratório só marca `resolveu` quando a torre inteira está em C, na ordem correta. O modelo nunca é acreditado pela própria resposta.

## Tecnologias

- Python 3.10+
- Ollama com `qwen2.5:3b` e `nomic-embed-text`
- MySQL 8
- `requests` e `mysql-connector-python`

## Como funciona

```
hanoi_eval.py  ->  monta o prompt e chama o Ollama
validator.py   ->  simula os movimentos e decide se resolveu
rag.py         ->  divide knowledge/, gera embeddings e busca por cosseno
database.py    ->  cria as tabelas e grava execuções/resultados
config.py      ->  modelo, discos, repetições, temperatura, seeds e URLs
show_execucao.py -> lê uma execução no MySQL e imprime os movimentos
```

Cada chamada ao modelo é registrada em `resultados`, inclusive timeout, modelo ausente e falha de conexão. O prompt, a resposta bruta, o estado final, a seed, a temperatura e os chunks recuperados ficam no banco.

## Como executar

Pré-requisitos: Python 3.10+, Ollama com os dois modelos e MySQL 8.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux/macOS
pip install -r requirements.txt
```

Crie o banco (exemplo com Docker; use sua própria senha):

```bash
docker run -d --name mysql-hanoi \
  -e MYSQL_ROOT_PASSWORD=change-me \
  -e MYSQL_DATABASE=hanoi \
  -p 3306:3306 mysql:8
```

Configure o `.env`:

```bash
copy .env.example .env          # Windows
cp .env.example .env            # Linux/macOS
```

Rode uma estratégia por vez:

```bash
python hanoi_eval.py --estrategia baseline --discos 3 --repeticoes 10
python hanoi_eval.py --estrategia rag      --discos 3 --repeticoes 10
python hanoi_eval.py --estrategia blocos   --discos 3 --repeticoes 10
```

Para 4 discos, troque `--discos 3` por `--discos 4`. O RAG indexa `knowledge/` na primeira execução.

Testes:

```bash
python -m unittest discover -s tests -t . -v
```

Para ver uma execução já gravada, sem rodar o modelo de novo:

```bash
python show_execucao.py 77
```

## Resultados históricos (antes da simplificação)

O banco preserva 47 execuções e 388 registros históricos (`v1` a `v4`, ids 1–47), além de cinco execuções de fumaça do código novo. O resumo honesto do laboratório anterior:

| Evidência | Resultado |
|---|---:|
| Registros de 4 discos | 173 |
| Acertos em 4 discos | **0** |
| Respostas válidas de v4a/v4b com o mesmo estado final errado `A=[] B=[3,2] C=[4,1]` | 14 de 19 válidos (v4a isolado: 10/13; 20 registros, 1 timeout) |
| Erros no lance 10 (“pino A vazio”) em v4a/v4b | 14 de 19 válidos (v4a isolado: 10/13) |
| Controle de cópia R4 em 3 discos | 10/10, uma única resposta (gabarito) |
| Single-shot `v2` em 3 discos, sem o R4 | 6/80 nominais, mas só **2 respostas distintas corretas** |
| `formato_invalido` no parser | 0 |

Recorte da tabela: execuções ids 1–47 (v1–v4). O conjunto v4a/v4b é formado pelas execuções 39, 40, 43, 44, 46 e 47: 20 registros, 19 válidos (1 timeout) e 14 com o erro do lance 10 e o mesmo estado final. Só o v4a tem 13 registros, 10 deles com esse erro/estado. As execuções #48–#52 são fumaça do prompt v5 e ficam fora deste recorte; com elas, os totais de status são 217 `lance_ilegal`, 87 `torre_incompleta`, 89 `ok` e 1 `timeout`. Os 173 registros de 4 discos também são do recorte ids ≤47; a fumaça #51 não entra.

Interpretação: o modelo consegue reproduzir a solução de 3 discos e às vezes o bloco 1 + o lance do meio, mas **repete o padrão do bloco 1** em vez de executar o bloco 2 com as hastes trocadas. O RAG antigo recuperava o conteúdo certo, mas o corpus tinha gabaritos literais; o modelo copiava o gabarito (R4 10/10), não raciocinava. O gargalo é composição/troca de papéis, não o parser.

Os números antigos **não são diretamente comparáveis** com os novos: o laboratório anterior usou temperaturas, seeds e corpora diferentes, e parte das execuções sofreu pseudo-replicação. O código novo usa temperatura 0,5, seeds fixas por execução (`--seed-base`), prompt `v5a` no desenvolvimento e `v5b` na medição, e um corpus sem gabaritos.

Detalhes em [docs/EXPERIMENTOS.md](docs/EXPERIMENTOS.md).

## Resultados recentes

### Protocolo v6

Qwen2.5 3B, temperatura 0,5, 5 tentativas por condição (execuções #71 a #76):

| Discos | baseline | RAG | blocos v6 |
|---:|---:|---:|---:|
| 3 | 0/5 | 0/5 | 4/5 |
| 4 | 0/5 | 0/5 | 0/5 |

### Protocolo v5b

10 tentativas por condição (execuções #60 a #65):

| Discos | baseline | RAG | blocos |
|---:|---:|---:|---:|
| 3 | 0/10 | 2/10 | 0/10 |
| 4 | 0/10 | 0/10 | 0/10 |

No RAG de 3 discos do v5b, foram 2 acertos em 10 tentativas, com apenas 4 respostas brutas distintas entre as 10 tentativas.

Amostra pequena, sem significância estatística.

### Execução #77 (separada)

A execução #77 é uma execução adicional, separada dos 4/5 do protocolo v6 (#73). Ela tem 3 discos, 10 movimentos aplicados (o mínimo é 7) e 3 escolhas rejeitadas por formarem ciclo.

Para visualizar: `python show_execucao.py 77`.

### Exemplo de 3 discos no corpus (#78–#81)

`knowledge/exemplo_3_discos.md` guarda um exemplo de pergunta e resposta para 3 discos. Com ele, o `rag` fez **10/10** em 3 discos (#79 e #80), sempre com a mesma sequência de 7 movimentos: o modelo reproduz o exemplo recuperado. Na #78, com o mesmo conteúdo em passos numerados, foram **0/5** — o formato do trecho decidiu o resultado.

O exemplo é filtrado quando a pergunta é de 4 discos (`rag.discos_do_trecho`). A #81 recuperou só regras e composição e ficou em **0/3**. Ou seja: o acerto de 3 discos é cópia do exemplo, não raciocínio; 4 discos continua sem solução. Para voltar ao corpus procedural, apague o arquivo.

### Nota sobre o RAG

Com regras gerais no contexto, o modelo errou: 0/5 em 3 discos na #72 e 2/10 na #61, com apenas 4 respostas distintas. O que funcionou foi recuperar a resposta pronta — na #33, com o corpus antigo, e agora nas #79/#80. Recuperar regra não basta; recuperar exemplo acerta, mas mede cópia.

### Aprendizado sobre a demonstração

Uma demonstração manual de 4 discos, feita fora do repositório com uma lista fixa de movimentos, parecia sucesso, mas não passou pelo Ollama, pelo Qwen nem pelo validador. Ela não é resultado do modelo.

> No PowerShell 5.1, acentos podem aparecer trocados no terminal. Use Windows Terminal ou `chcp 65001`; os textos no banco e nos arquivos estão em UTF-8.

## Estrutura

```
hanoi_eval.py        # execução das três estratégias
validator.py         # parser + simulação determinística
rag.py               # chunking, embeddings e busca por cosseno
database.py          # conexão e persistência
config.py            # configurações
show_execucao.py     # leitura de uma execução no terminal
knowledge/           # regras, estratégia recursiva e composição
docs/                # arquitetura, experimentos e estudos
tests/               # testes automatizados
```

## Limitações

- Um modelo pequeno (3B), uma tarefa e `n` pequeno (5–10) por condição.
- A temperatura 0,5 gera amostras diferentes, mas o n efetivo pode ser menor que 10; reporte respostas distintas.
- Não há controle positivo com modelo maior ou solver determinístico.
- 4 discos é o teste honesto; 3 discos é fácil e pode ser memorizado.
- O RAG atual inclui um exemplo de 3 discos; os acertos de 3 discos medem cópia do exemplo recuperado. Em 4 discos o exemplo é filtrado e o braço continua em 0.

## Documentação

- [docs/ARQUITETURA.md](docs/ARQUITETURA.md) — como o laboratório funciona.
- [docs/EXPERIMENTOS.md](docs/EXPERIMENTOS.md) — estratégias, métricas e resultados.
- [docs/ESTUDOS.md](docs/ESTUDOS.md) — conceitos para estudar e explicar o projeto.
