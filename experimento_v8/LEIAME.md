# Experimento v8 — prompt, trecho e saída estruturada

## Objetivo

Separar o efeito do **prompt** do efeito do **trecho recuperado** no erro de
jogada do `qwen2.5:3b` em 3 discos. O RAG por passo recupera o trecho certo
(252/252), mas o modelo fez 0/30 em 3 e 4 discos; o mesmo modelo com o prompt
v6 (estado + lista legal, sem RAG) fez 10/10 em 3 discos a T=0.

## Braços (3 discos, T=0,5, seeds 1..10)

- **B0:** prompt v7 sem trecho, com estado e movimentos no formato atual
  (`A=[3,2,1]`, `A->B`).
- **B1:** estado com base/topo explícitos (`A: base 3, topo 2`; vazia =
  `vazia`) + cada movimento legal anotado com o disco (`A->B (disco 2)`) +
  trecho do corpus atual (`knowledge/`).
- **B2:** B1 + trecho afirmativo do corpus novo (`experimento_v8/corpus/`).
- **B3:** B2 + JSON schema no parâmetro `format` do Ollama, com os campos nesta
  ordem: `ultimo_disco` (integer), `disco_1_foi_o_ultimo` (boolean), `regra`
  (enum `disco_1_parado`/`mover_disco_1`), `origem` (A/B/C), `destino` (A/B/C).
  O enum de origem/destino não é restrito aos movimentos legais.
- **B4:** B3 + few-shot com três decisões isoladas de 2 discos (nunca a solução
  completa), cobrindo “disco 1 foi o último” e “outro disco foi o último” e
  variando as letras.

## Corpus novo

Três arquivos com os mesmos nomes do corpus de situação e o mesmo cabeçalho
usado por `rag.montar_texto_situacao`, mas com o corpo afirmativo (sem
negação):

- `experimento_v8/corpus/situacao_inicio.md`
- `experimento_v8/corpus/situacao_disco_1.md`
- `experimento_v8/corpus/situacao_outro_disco.md`

A busca usa `rag.buscar_situacao(..., pasta=experimento_v8/corpus)`; o corpus
`knowledge/` permanece congelado em `k70c83b90`.

## Medições

1. **Por estado (principal):** 7 estados antes de cada jogada do caminho ótimo
   (`S0..S6`, último disco: nenhum, 1, 2, 1, 3, 1, 2), 10 seeds cada = 70
   tentativas por braço. Compara a primeira jogada com a jogada ótima.
2. **Episódio:** loop completo (estado, legais, último disco; valida, aplica,
   detecta ciclo, até 3 tentativas por estado e 14 movimentos aplicados), 10
   episódios (seeds 1..10) para B0, melhor braço e controles.
3. **Controles:** o melhor braço com `TEXTO_IRRELEVANTE` e com sem-contexto,
   no mesmo prompt/formato, trocando apenas o bloco de conhecimento.

## Critério (registrado antes dos resultados)

- Melhor braço: **≥90% por estado (≥63/70)** e **≥8/10 episódios**.
- Contribuição do trecho: o braço com trecho correto precisa superar o
  controle irrelevante no **McNemar exato unilateral**, com **p<0,05** e
  **diferença ≥30 pontos percentuais**. O teste primário é por estado (70
  pares estado × seed); o episódio é apoio.

## Comandos (shell principal, com danger-full-access)

```powershell
# 1. Sanidade local, sem rede/banco
.\.venv\Scripts\python.exe experimentos/experimento_v8.py --etapa autoteste

# 2. Serviços, indexação dos dois corpus, digest e teste do format/ordem do B3
.\.venv\Scripts\python.exe experimentos/experimento_v8.py --etapa setup

# 3. Por estado (todos os braços; ~350 chamadas)
.\.venv\Scripts\python.exe experimentos/experimento_v8.py --etapa por-estado

# 4. Episódios de B0 e do melhor braço (e do melhor com trecho se o melhor for B0)
.\.venv\Scripts\python.exe experimentos/experimento_v8.py --etapa episodios

# 5. Controles do melhor braço com trecho (irrelevante e sem-contexto)
.\.venv\Scripts\python.exe experimentos/experimento_v8.py --etapa controles

# 6. McNemar, veredito e RESUMO.md
.\.venv\Scripts\python.exe experimentos/experimento_v8.py --etapa relatorio
```

Para rodar tudo de uma vez:

```powershell
.\.venv\Scripts\python.exe experimentos/experimento_v8.py --etapa todos
```

Os resultados parciais são gravados em `experimento_v8/resultados.json` após
cada estado/episódio; `--forcar` refaz etapas completas.

## Decisões operacionais

- **B3/B4:** o `setup` faz dois probes com o schema. Se o Ollama recusar
  `format` ou não mantiver a ordem/campos, B3/B4 são marcados como pulados no
  JSON e no resumo; B0/B1/B2 continuam.
- **Melhor braço:** maior acerto por estado; desempate por acerto nos estados
  em que o disco 1 foi o último (S1, S3, S5), depois menor tempo médio e, por
  fim, a ordem B0..B4.
- **Se o melhor geral for B0:** os controles são aplicados ao melhor braço com
  trecho, porque controlar B0 com texto irrelevante compararia o mesmo prompt
  consigo mesmo. O resumo registra essa escolha.
- **MySQL:** se estiver indisponível, a busca usa em memória os mesmos
  documentos, o mesmo `nomic-embed-text` e a mesma similaridade de cosseno; o
  modo fica em `meta.modo_busca`.
- **Sem commit/push.** `knowledge/`, `hanoi_eval.py`, `loop_passos.py` e
  `validator.py` não são alterados.

## Saídas

- `experimento_v8/resultados.json` — tentativas, prompts, respostas, tempos,
  recuperação, McNemar e veredito.
- `experimento_v8/RESUMO.md` — tabela por braço, por estado, episódios,
  McNemar, veredito, reprodução e git status.
