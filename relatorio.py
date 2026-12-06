"""Gera o relatório HTML e os gráficos SVG a partir do MySQL.

Uso:
    python relatorio.py

Saídas: relatorio.html, docs/resultado.svg e docs/temperatura.svg.
Só usa a biblioteca padrão e o mysql-connector que o projeto já usa.
"""

import argparse
import json
import sys
from pathlib import Path

import database

RAIZ = Path(__file__).resolve().parent
INICIAL = {"A": [3, 2, 1], "B": [], "C": []}

CONDICOES = ("rag-passo", "sem-contexto", "irrelevante", "sorteio")
ROTULOS = {
    "rag-passo": "rag-passo",
    "sem-contexto": "sem contexto",
    "irrelevante": "irrelevante",
    "sorteio": "sorteio",
}


def _consultar(conn, sql, parametros=()):
    cursor = conn.cursor()
    try:
        cursor.execute(sql, parametros)
        return cursor.fetchall()
    finally:
        cursor.close()


def resumo_execucao(conn, execucao_id):
    """Acertos ITT e contagem de status de uma execução."""
    linhas = _consultar(
        conn,
        """
        SELECT tentativa, resolveu, status
        FROM resultados WHERE execucao_id = %s ORDER BY id
        """,
        (execucao_id,),
    )
    meta = _consultar(
        conn, "SELECT modo, discos, repeticoes FROM execucoes WHERE id = %s", (execucao_id,)
    )[0]
    modo, discos, repeticoes = meta
    por_tentativa = {}
    status = {}
    for tentativa, resolveu, situacao in linhas:
        por_tentativa[tentativa] = por_tentativa.get(tentativa, False) or bool(resolveu)
        status[situacao] = status.get(situacao, 0) + 1
    acertos = sum(1 for valor in por_tentativa.values() if valor)
    return {
        "id": execucao_id,
        "modo": modo,
        "discos": discos,
        "n": repeticoes,
        "acertos": acertos,
        "taxa": 100.0 * acertos / repeticoes if repeticoes else 0.0,
        "status": status,
    }


def execucoes_medicao(conn):
    """As oito execuções do protocolo final (n=30, seeds 5000..5029)."""
    ids = _consultar(
        conn,
        """
        SELECT id FROM execucoes
        WHERE repeticoes = 30 AND modo IN (%s, %s, %s, %s) AND discos IN (3, 4)
        ORDER BY discos, id
        """,
        CONDICOES,
    )
    vistos = {}
    for (execucao_id,) in ids:
        resumo = resumo_execucao(conn, execucao_id)
        chave = (resumo["discos"], resumo["modo"])
        if chave not in vistos or execucao_id > vistos[chave]["id"]:
            vistos[chave] = resumo
    return [
        vistos[(discos, modo)]
        for discos in (3, 4)
        for modo in CONDICOES
        if (discos, modo) in vistos
    ]


def execucoes_temperatura(conn):
    """Execuções da varredura de temperatura e da comparação de modelos."""
    linhas = _consultar(
        conn,
        """
        SELECT e.id, e.modelo, r.temperatura
        FROM execucoes e JOIN resultados r ON r.execucao_id = e.id
        WHERE e.modo = 'blocos' AND e.repeticoes = 10 AND e.discos = 3
          AND r.seed BETWEEN 7000 AND 7009
        GROUP BY e.id, e.modelo, r.temperatura
        ORDER BY e.modelo, r.temperatura
        """,
    )
    return [
        (execucao_id, modelo, temperatura) for execucao_id, modelo, temperatura in linhas
    ]


def execucao_do_replay(conn):
    """Escolhe uma tentativa que resolveu a torre, com o menor número de decisões."""
    linhas = _consultar(
        conn,
        """
        SELECT r.execucao_id, r.tentativa,
               (SELECT COUNT(*) FROM resultados x
                 WHERE x.execucao_id = r.execucao_id
                   AND x.tentativa = r.tentativa) AS decisoes
        FROM resultados r
        JOIN execucoes e ON e.id = r.execucao_id
        WHERE r.resolveu = 1 AND e.discos = 3 AND e.id >= 95
        ORDER BY (e.modelo = 'sorteio'), decisoes, r.execucao_id
        LIMIT 1
        """,
    )
    if not linhas:
        return None
    execucao_id, tentativa, _ = linhas[0]
    passos = _consultar(
        conn,
        """
        SELECT resposta_bruta, status, estado_final
        FROM resultados
        WHERE execucao_id = %s AND tentativa = %s
        ORDER BY id
        """,
        (execucao_id, tentativa),
    )
    return {
        "execucao": execucao_id,
        "tentativa": tentativa,
        "passos": [
            {"resposta": resposta or "", "status": situacao, "estado": estado}
            for resposta, situacao, estado in passos
        ],
    }


def barras_svg(itens, largura=640, altura_barra=26, titulo=""):
    """SVG simples de barras horizontais. itens = [(rótulo, acertos, total, cor)]."""
    margem = 8
    rotulo = 150
    valor = 70
    topo = 34 if titulo else 8
    altura = topo + len(itens) * (altura_barra + 8) + margem
    partes = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{largura}" '
        f'height="{altura}" viewBox="0 0 {largura} {altura}" '
        'font-family="system-ui,Segoe UI,Roboto,sans-serif">',
        f'<rect width="{largura}" height="{altura}" rx="10" fill="#151517"/>',
    ]
    if titulo:
        partes.append(
            f'<text x="8" y="20" fill="#8a8a8a" font-size="13">{titulo}</text>'
        )
    for indice, (nome, acertos, total, cor) in enumerate(itens):
        y = topo + indice * (altura_barra + 8)
        fracao = acertos / total if total else 0
        largura_util = largura - rotulo - valor - 16
        partes.append(
            f'<text x="8" y="{y + 17}" fill="#c9c9c9" font-size="12">{nome}</text>'
        )
        partes.append(
            f'<rect x="{rotulo}" y="{y + 4}" width="{largura_util}" height="16" '
            'rx="4" fill="#2a2a2a"/>'
        )
        if fracao:
            partes.append(
                f'<rect x="{rotulo}" y="{y + 4}" width="{largura_util * fracao:.1f}" '
                f'height="16" rx="4" fill="{cor}"/>'
            )
        partes.append(
            f'<text x="{largura - 8}" y="{y + 17}" fill="#c9c9c9" font-size="12" '
            f'text-anchor="end">{acertos}/{total}</text>'
        )
    partes.append("</svg>")
    return "\n".join(partes)


def montar_svgs(medicao, temperatura):
    cores = {
        "rag-passo": "#e0a526",
        "sem-contexto": "#5b8def",
        "irrelevante": "#9b6bd6",
        "sorteio": "#3aa675",
    }
    itens = []
    for resumo in medicao:
        nome = f'{resumo["discos"]}d {ROTULOS.get(resumo["modo"], resumo["modo"])}'
        itens.append((nome, resumo["acertos"], resumo["n"], cores.get(resumo["modo"], "#888")))
    resultado = barras_svg(itens, titulo="acertos no protocolo final (n=30)")

    por_modelo = {}
    for execucao_id, modelo, temperatura_valor in temperatura:
        por_modelo[(modelo, temperatura_valor)] = execucao_id
    itens_temp = []
    for (modelo, temperatura_valor), execucao_id in sorted(por_modelo.items()):
        acertos, total = _acertos_execucao(execucao_id)
        nome = f"{modelo} T={temperatura_valor:g}"
        itens_temp.append((nome, acertos, total, "#e0a526"))
    temperatura_svg = barras_svg(itens_temp, titulo="temperatura e modelo (3 discos, n=10)")
    return resultado, temperatura_svg


_CONN = None


def _acertos_execucao(execucao_id):
    resumo = resumo_execucao(_CONN, execucao_id)
    return resumo["acertos"], resumo["n"]


def html_relatorio(medicao, replay):
    linhas = []
    for resumo in medicao:
        linhas.append(
            "<tr>"
            f'<td>{resumo["discos"]}</td>'
            f'<td>{ROTULOS.get(resumo["modo"], resumo["modo"])}</td>'
            f'<td>#{resumo["id"]}</td>'
            f'<td><b>{resumo["acertos"]}/{resumo["n"]}</b></td>'
            f'<td>{resumo["taxa"]:.0f}%</td>'
            "</tr>"
        )
    tabela = "\n".join(linhas)
    dados = json.dumps(replay, ensure_ascii=False) if replay else "null"
    return (
        PAGINA.replace("__TABELA__", tabela)
        .replace("__DADOS__", dados)
        .replace("__RESULTADO__", (RAIZ / "docs" / "resultado.svg").read_text("utf-8"))
        .replace("__TEMPERATURA__", (RAIZ / "docs" / "temperatura.svg").read_text("utf-8"))
    )


PAGINA = """<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hanoi AI Lab — resultados</title>
<style>
  :root { color-scheme: dark; --bg:#0e0e10; --card:#17171a; --borda:#2a2a2e;
          --texto:#ececec; --fraco:#9a9a9a; --destaque:#e0a526; --ok:#3aa675; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--texto);
         font:15px/1.55 system-ui,Segoe UI,Roboto,sans-serif; }
  main { max-width:860px; margin:0 auto; padding:32px 20px 64px; }
  h1 { font-size:1.6rem; margin:0 0 4px; }
  h2 { font-size:1.05rem; margin:32px 0 12px; }
  p.sub { color:var(--fraco); margin:0 0 24px; }
  .cartoes { display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr));
             gap:12px; margin:20px 0; }
  .cartao { background:var(--card); border:1px solid var(--borda);
            border-radius:10px; padding:14px 16px; }
  .cartao .num { font-size:1.7rem; font-weight:700; }
  .cartao .rot { color:var(--fraco); font-size:.8rem; }
  table { width:100%; border-collapse:collapse; background:var(--card);
          border:1px solid var(--borda); border-radius:10px; overflow:hidden; }
  th,td { padding:9px 12px; text-align:left; border-bottom:1px solid var(--borda); }
  th { color:var(--fraco); font-size:.78rem; text-transform:uppercase; letter-spacing:.05em; }
  tr:last-child td { border-bottom:0; }
  .grafico { background:var(--card); border:1px solid var(--borda);
             border-radius:10px; padding:8px; overflow:auto; }
  .nota { background:var(--card); border-left:3px solid var(--destaque);
          padding:12px 14px; border-radius:6px; color:var(--fraco); font-size:.9rem; }
  /* tabuleiro */
  .palco { display:grid; grid-template-columns:repeat(3,1fr); gap:16px;
           background:var(--card); border:1px solid var(--borda);
           border-radius:10px; padding:18px 16px 10px; }
  .pino { display:flex; flex-direction:column-reverse; align-items:center;
          min-height:150px; border-bottom:4px solid #3a3a3f; padding-bottom:4px; }
  .disco { height:16px; border-radius:4px; margin-top:3px; }
  .letra { color:var(--fraco); font-size:.75rem; margin-top:6px; text-align:center; }
  .controles { display:flex; align-items:center; gap:10px; margin-top:12px; flex-wrap:wrap; }
  button { background:#26262b; color:var(--texto); border:1px solid var(--borda);
           border-radius:6px; padding:7px 12px; cursor:pointer; font:inherit; }
  button:hover { border-color:#55555c; }
  #passo { color:var(--fraco); font-size:.86rem; }
  .status { font-size:.8rem; padding:2px 8px; border-radius:999px; background:#26262b; }
  .status.ok { color:var(--ok); }
  .status.erro { color:#e07070; }
</style>
</head>
<body>
<main>
  <h1>Hanoi AI Lab</h1>
  <p class="sub">Resultado da medição com qwen2.5:3b, Torre de Hanói, n=30 por condição.</p>

  <div class="cartoes">
    <div class="cartao"><div class="rot">3 discos, rag-passo</div><div class="num">0/30</div></div>
    <div class="cartao"><div class="rot">4 discos, rag-passo</div><div class="num">0/30</div></div>
    <div class="cartao"><div class="rot">3 discos, sorteio</div><div class="num">3/30</div></div>
    <div class="cartao"><div class="rot">4 discos, sorteio</div><div class="num">0/30</div></div>
  </div>

  <div class="nota">
    O RAG por passo não ajudou: 0/30 em 3 e 4 discos, e o sorteio foi a única
    condição a fechar uma torre. As tentativas com modelo morreram no limite de
    três tentativas por estado, dominadas por ciclo.
  </div>

  <h2>Protocolo final</h2>
  <table>
    <thead><tr><th>Discos</th><th>Condição</th><th>Execução</th><th>Acertos</th><th>Taxa</th></tr></thead>
    <tbody>__TABELA__</tbody>
  </table>

  <h2>Acertos por condição</h2>
  <div class="grafico">__RESULTADO__</div>

  <h2>Temperatura e modelo</h2>
  <div class="grafico">__TEMPERATURA__</div>
  <p class="sub">Varredura exploratória na estratégia de blocos, 3 discos, n=10 por condição.</p>

  <h2>Veja uma execução</h2>
  <p class="sub" id="legenda"></p>
  <div class="palco" id="palco"></div>
  <div class="controles">
    <button id="inicio">início</button>
    <button id="anterior">&larr;</button>
    <button id="proximo">&rarr;</button>
    <button id="fim">fim</button>
    <span id="passo"></span>
    <span id="status" class="status"></span>
  </div>
</main>
<script>
const dados = __DADOS__;
const palco = document.getElementById("palco");
const passo = document.getElementById("passo");
const statusEl = document.getElementById("status");
const inicial = {A:[3,2,1], B:[], C:[]};
let i = 0, timer = null;

function estadoEm(k) {
  if (!dados || k === 0) return inicial;
  try { return JSON.parse(dados.passos[k-1].estado); } catch (e) { return inicial; }
}

function largura(disco) { return 24 + disco * 16; }

function desenhar() {
  const estado = estadoEm(i);
  palco.innerHTML = "";
  for (const pino of ["A","B","C"]) {
    const coluna = document.createElement("div");
    const discos = document.createElement("div");
    discos.className = "pino";
    for (const disco of estado[pino]) {
      const el = document.createElement("div");
      el.className = "disco";
      el.style.width = largura(disco) + "px";
      el.style.background = disco % 2 ? "#e0a526" : "#5b8def";
      discos.appendChild(el);
    }
    coluna.appendChild(discos);
    const letra = document.createElement("div");
    letra.className = "letra";
    letra.textContent = pino;
    coluna.appendChild(letra);
    palco.appendChild(coluna);
  }
  passo.textContent = dados ? `${i} / ${dados.passos.length}` : "sem dados";
  if (i === 0) {
    statusEl.textContent = "início";
    statusEl.className = "status";
  } else {
    const p = dados.passos[i-1];
    statusEl.textContent = p.status;
    statusEl.className = "status " + (p.status === "ok" ? "ok" : "erro");
  }
}

function ir(k) {
  if (!dados) return;
  i = Math.max(0, Math.min(dados.passos.length, k));
  desenhar();
}

function tocar() {
  if (timer) { clearInterval(timer); timer = null; return; }
  timer = setInterval(() => {
    if (i >= dados.passos.length) { clearInterval(timer); timer = null; return; }
    ir(i + 1);
  }, 700);
}

document.getElementById("inicio").onclick = () => ir(0);
document.getElementById("anterior").onclick = () => ir(i - 1);
document.getElementById("proximo").onclick = () => ir(i + 1);
document.getElementById("fim").onclick = () => ir(dados ? dados.passos.length : 0);

if (dados) {
  document.getElementById("legenda").textContent =
    `Execução #${dados.execucao}, tentativa ${dados.tentativa}: ` +
    "cada passo mostra o estado depois da decisão; ciclo e lance ilegal não mudam o tabuleiro.";
}
desenhar();
</script>
</body>
</html>
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description="Gera relatório e gráficos do laboratório.")
    parser.add_argument("--saida", default=str(RAIZ / "relatorio.html"))
    args = parser.parse_args(argv)

    global _CONN
    try:
        _CONN = database.conectar()
    except Exception as erro:  # noqa: BLE001 - mensagem curta para o CLI
        print(f"ERRO: não foi possível conectar ao MySQL: {erro}")
        return 1
    try:
        medicao = execucoes_medicao(_CONN)
        temperatura = execucoes_temperatura(_CONN)
        replay = execucao_do_replay(_CONN)
        resultado_svg, temperatura_svg = montar_svgs(medicao, temperatura)
    finally:
        _CONN.close()
        _CONN = None

    docs = RAIZ / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "resultado.svg").write_text(resultado_svg, encoding="utf-8")
    (docs / "temperatura.svg").write_text(temperatura_svg, encoding="utf-8")
    pagina = html_relatorio(medicao, replay)
    Path(args.saida).write_text(pagina, encoding="utf-8")
    print(f"ok: {args.saida}, docs/resultado.svg, docs/temperatura.svg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
