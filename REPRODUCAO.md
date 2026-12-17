# Reprodução

## Pré-requisitos

- Python 3.10+ e `pip install -r requirements.txt`.
- MySQL 8 com `.env` (`MYSQL_HOST`, `MYSQL_USER`, `MYSQL_PASSWORD`,
  `MYSQL_DATABASE`).
- Ollama com `qwen2.5:3b` (medido), `qwen2.5:7b` (jogo) e
  `nomic-embed-text`.
- O 3B foi apagado da máquina original; `ollama pull qwen2.5:3b` o restaura.

## Experimento principal (v7, 3B, 30 seeds)

PowerShell:

```powershell
$condicoes = "rag-passo","sem-contexto","irrelevante","sorteio"
foreach ($c in $condicoes) {
  foreach ($d in 3,4) {
    python hanoi_eval.py --estrategia $c --discos $d --repeticoes 30 --seed-base 5000 --modelo qwen2.5:3b
  }
}
```

O runner imprime o ID da execução por condição; guarde os IDs. A análise
primária é a ITT, feita por `analise.py`:

```bash
python analise.py --execucoes 97,99,101,95 --discos 3 --n 30
python analise.py --execucoes 102,103,104,96 --discos 4 --n 30
```

Use os IDs da sua execução, não os históricos. O `analise.py` exige uma
execução por condição e o mesmo `n` nominal.

## Controle positivo (v6, 3 discos)

```bash
python hanoi_eval.py --estrategia blocos --prompt-versao v6 --discos 3 --repeticoes 10 --modelo qwen2.5:3b
```

O piloto publicado é 9/10 a T=0,5; 10/10 a T=0 e a T=1,0. É um piloto de 10
episódios, não o protocolo principal.

## Ablação v9

```bash
python experimentos/experimento_v9.py --etapa autoteste
python experimentos/experimento_v9.py --etapa por-estado --seeds 10
```

O JSON bruto fica em `experimento_v9/resultados.json`.

## Jogo v4 (3 ou 4 discos, quatro estilos)

```bash
python rag_v4.py --verificar --discos 3
python rag_v4.py --verificar --discos 4 --estilo corretivo

python hanoiplay.py --modo v4 --estilo hibrido --discos 3 --temperatura 0.5
python hanoiplay.py --modo v4 --estilo multi_query --discos 4
python hanoiplay.py --modo v4 --estilo hierarquico --discos 4
python hanoiplay.py --modo v4 --estilo corretivo --discos 3
```

A verificação usa o Ollama só para os embeddings (`nomic-embed-text`); não
chama o modelo de chat. O corpus é sintético (27/81 estados) e o detalhe dos
estilos está em [docs/RAG_V4.md](docs/RAG_V4.md).

## Testes

```bash
python -m unittest discover -s tests -t .
```

O teste de integração é ignorado se o Ollama ou o MySQL estiver indisponível.

## O que esperar

Os agregados canônicos estão em [RESULTADOS.md](RESULTADOS.md). O
experimento principal deve reproduzir 0/30 nas três condições do LLM e 3/30
no sorteio em 3 discos; os 4 discos ficam 0/30 nas quatro condições.

## Limites

- As linhas brutas do experimento principal só estão no MySQL local; não há
  export no repositório. Rode `python tools/exportar_resultados.py` para gerar
  `resultados/execucoes.csv` e `resultados/resultados.csv`.
- O 3B foi apagado; o digest está no banco, não no repo.
- O `docs/PREREGISTRO_v9.md` não preencheu os hashes do runner/corpus.
- `config.py` usa `qwen2.5:7b` por padrão; o `--modelo qwen2.5:3b` não é
  opcional para reproduzir a tabela do 3B.
