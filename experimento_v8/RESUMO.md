# Experimento v8 — resumo

## Critério (registrado antes dos resultados)

- **Acerto do melhor braço:** ≥90% por estado (≥63/70) e ≥8/10 episódios.
- **Contribuição do trecho:** o braço com trecho correto precisa superar o
  controle com texto irrelevante no McNemar exato unilateral, com p<0,05 e
  diferença ≥30 pontos percentuais.
- **Teste primário:** 7 estados × 10 seeds = 70 pares por braço; o episódio
  (10 seeds) é apoio.

## Status

Implementação concluída. A medição ainda não foi executada neste ambiente;
`experimento_v8/resultados.json` está com `status = pendente_execucao`.

Quando o runner for executado, este arquivo é substituído pelo resumo gerado
em `--etapa relatorio`, com:

- tabela por braço (por estado, episódios, falhas e tempo);
- acerto por estado (S0..S6);
- McNemar exato unilateral (b, c, p e diferença em p.p.);
- suporte/ordem do `format` do B3;
- recuperação do trecho nos dois corpus;
- veredito contra o critério e git status.

## Comandos

```powershell
.\.venv\Scripts\python.exe experimentos/experimento_v8.py --etapa autoteste
.\.venv\Scripts\python.exe experimentos/experimento_v8.py --etapa setup
.\.venv\Scripts\python.exe experimentos/experimento_v8.py --etapa por-estado
.\.venv\Scripts\python.exe experimentos/experimento_v8.py --etapa episodios
.\.venv\Scripts\python.exe experimentos/experimento_v8.py --etapa controles
.\.venv\Scripts\python.exe experimentos/experimento_v8.py --etapa relatorio
```

Ou tudo de uma vez:

```powershell
.\.venv\Scripts\python.exe experimentos/experimento_v8.py --etapa todos
```
