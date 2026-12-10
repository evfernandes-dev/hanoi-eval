# RAG v4: quatro estilos de recuperação no jogo

O `hanoiplay.py` agora deixa você escolher o estilo de RAG no terminal, junto
com o número de discos, a temperatura e as tentativas. O Python continua dono
do tabuleiro e do validador; o modelo só escolhe a jogada.

## Como jogar

```bash
python hanoiplay.py
```

O menu pergunta:

1. discos (3 ou 4)
2. estilo do RAG (v4 híbrido, multi-query, hierárquico ou corretivo; ou os
   modos antigos)
3. temperatura (0 a 1,5)
4. tentativas (1 a 5)

Também dá para ir direto:

```bash
python hanoiplay.py --modo v4 --estilo hibrido --discos 3 --temperatura 0.5
python hanoiplay.py --modo v4 --estilo multi_query --discos 4
python hanoiplay.py --modo v4 --estilo hierarquico --discos 3 --repeticoes 2
python hanoiplay.py --modo v4 --estilo corretivo --discos 3 --temperatura 0
```

`--modelo` troca o modelo do Ollama (o padrão é `qwen2.5:7b`).

## O corpus

O v4 monta um corpus sintético com **todos os 3^n estados legais** para 3 ou 4
discos (27 ou 81 documentos). Cada documento tem:

- o estado exato, no formato `A=[3,2,1] B=[] C=[]`;
- a jogada ótima até C, calculada por BFS (não pelo modelo);
- o motivo e a distância que falta.

Como no v3, o documento entrega a jogada pronta. O teste mede **recuperação +
cópia**, não aplicação de regra abstrata. O que muda entre os estilos é como o
documento é encontrado.

## Os quatro estilos

| Estilo | O que faz | O que aparece no histórico |
|---|---|---|
| `hibrido` | busca densa (embedding) + BM25, fundidas por score normalizado | `denso #9, lexical #1` |
| `multi_query` | quatro reescritas da pergunta, cada uma com busca híbrida, fundidas por RRF | `4 consultas, 5 docs` |
| `hierarquico` | roteia pelo grupo do maior disco (resumo) e busca híbrida só nos filhos | `rota R-A` |
| `corretivo` | busca densa, confere se o documento é do estado, e refaz a busca | `corrigido via lexical` |

### Por que os quatro usam BM25 no fundo

O `nomic-embed-text` confunde estados que são permutações de pinos. No teste
com os 7 estados do caminho ótimo de 3 discos, o documento exato ficou entre o
4º e o 19º lugar na busca densa: **0/7 top-1**. Em 4 discos ele chegou ao 76º
lugar. O BM25 com o token `a=[3,2]` (pino + conteúdo juntos) acerta **7/7** no
3 discos e **15/15** no 4 discos. Por isso o híbrido usa os dois, e o
multi-query/hierárquico usam a mesma fusão dentro de cada etapa. O corretivo
começa denso e cai para o lexical quando o verificador reprova.

Isso não é trapaça: é o resultado do domínio. Estado estruturado pede
correspondência exata; embedding sozinho não resolve. O laboratório mostra
onde cada peça ajuda.

### Híbrido

Uma consulta, duas listas. O BM25 e o cosseno são normalizados (min-max) e
somados com peso 0,85 para o lexical. A lista final é o ranking dessa soma. O
histórico mostra a posição do documento escolhido em cada lista.

### Multi-query

Quatro consultas geradas por template, todas preservando o estado:

1. estado + último disco + movimentos legais;
2. "Torre de Hanói com N discos. Estado: ... Qual é o próximo movimento?";
3. "Objetivo: todos os discos em C. Estado: ... Qual jogada reduz o caminho?";
4. "Documento do estado ... Qual é a JOGADA?".

Cada consulta recupera top-3 com a busca híbrida. Os quatro rankings são
fundidos por Reciprocal Rank Fusion (RRF, k=60).

As reescritas mantêm o estado literal de propósito. Uma paráfrase em linguagem
natural ("o disco 2 está no topo de A...") adicionava termos que faziam o BM25
preferir estados vizinhos e o documento da torre completa; o estado é a
entidade que precisa sobreviver à reescrita.

### Hierárquico

Nível 1: três resumos, um para cada posição do maior disco (A, B ou C).
Nível 2: os estados daquele grupo. A rota é pelo metadado do maior disco, então
o resumo está sempre certo por construção; a busca híbrida acontece só entre os
filhos (9 estados no 3 discos, 27 no 4 discos).

### Corretivo

1. busca densa top-1;
2. o verificador confere `doc.estado == estado atual`;
3. se falhou, busca lexical pelo estado exato;
4. se o lexical também falhar, usa a fusão híbrida.

O verificador é determinístico e usa o estado que o Python já conhece. Não é um
juiz LLM; é a checagem de groundedness que este domínio permite.

## O que olhar no terminal

Depois de cada lance, a linha do histórico mostra o documento e o caminho:

```
lance 3: A->C  ok [E-ABC · denso #12, lexical #1]
lance 5: B->A  ok [E-CBB · corrigido via lexical]
lance 2: C->B  ok [E-ABC · rota R-A]
lance 4: A->C  ok [E-ABB · 4 consultas, 6 docs]
```

Se o documento recuperado não for do estado atual, aparece `doc errado`. O
jogo não impede a jogada por causa disso; o validador só rejeita movimento
ilegal, disco repetido no lance anterior ou estado já visitado.

## Verificação rápida (sem chamar o modelo de chat)

```bash
python rag_v4.py --verificar --discos 3
python rag_v4.py --verificar --discos 4 --estilo corretivo
```

Isso confere o corpus (27/81 estados, jogadas legais, caminho ótimo de 7/15
lances) e mede o top-1 dos estilos no caminho. Com o `nomic-embed-text` local,
os quatro estilos deram 7/7 no caminho de 3 discos e 15/15 no de 4 discos. O
denso puro, medido à parte, ficou em 0/7 no caminho de 3 discos.

## Limites

- O corpus tem a resposta. O modelo copia; não há raciocínio abstrato aqui.
- O corpus é sintético e gerado por BFS. Não é o `knowledge/` nem o v3.
- O `qwen2.5:7b` é lento nesta máquina (CPU, ~100 s para carregar e dezenas de
  segundos por lance). O `llama3.2:1b` é rápido, mas pode recusar o prompt;
  para jogar, use o 7b.
- A fusão 0,85/0,15 foi escolhida para este corpus, não otimizada em teste
  separado. Se mudar o corpus, refaça a verificação.

## Arquivos

- `rag_v4.py` — corpus, BM25, embeddings, os quatro recuperadores e o prompt.
- `hanoiplay.py` — menu, tabuleiro e loop; `jogar_rag_v4`.
- `tests/test_rag_v4.py` — 18 testes de corpus, busca, prompt e validação.
