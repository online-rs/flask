/* =========================================================
   CONFIGURAÇÃO — edite só este bloco
   ========================================================= */
const SITE = {
  nome: "Advogado Online",
  advogado: "Dr. Seu Nome",          // nome que aparece no rodapé
  oab: "OAB/UF 000.000",             // número da OAB
  whatsapp: "5551999999999",         // DDI + DDD + número, só dígitos
  email: "contato@seudominio.com.br",
  cidade: "Atendimento online em todo o Brasil",
};
/* ========================================================= */

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const brl = (v) => v.toLocaleString("pt-BR", { style: "currency", currency: "BRL" });
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const waLink = (msg) => `https://wa.me/${SITE.whatsapp}?text=${encodeURIComponent(msg)}`;

/* Preenche dados do escritório e links de WhatsApp */
function applyConfig() {
  $$("[data-cfg]").forEach((el) => { el.textContent = SITE[el.dataset.cfg] ?? el.textContent; });
  $$("[data-wa]").forEach((el) => {
    const msg = el.dataset.wa || `Olá! Vim pelo site ${SITE.nome} e gostaria de atendimento.`;
    el.href = waLink(msg); el.target = "_blank"; el.rel = "noopener";
  });
  $$("a[data-mail]").forEach((el) => { el.href = "mailto:" + SITE.email; el.textContent = SITE.email; });
  const y = $("#ano"); if (y) y.textContent = new Date().getFullYear();
}

/* ---------- Formulário de triagem → WhatsApp (nada é armazenado) ---------- */
function initTriagem() {
  const f = $("#triagem"); if (!f) return;
  f.addEventListener("submit", (e) => {
    e.preventDefault();
    const d = Object.fromEntries(new FormData(f));
    const msg =
      `Olá! Vim pelo site ${SITE.nome}.\n\n` +
      `*Assunto:* ${d.area}\n*Nome:* ${d.nome}\n*Cidade/UF:* ${d.cidade || "-"}\n` +
      `*Urgência:* ${d.urgencia}\n\n*Resumo:* ${d.resumo}`;
    window.open(waLink(msg), "_blank", "noopener");
  });
}

/* ---------- Datas (UTC, sem fuso) ---------- */
const parseD = (s) => { const [y, m, d] = s.split("-").map(Number); return new Date(Date.UTC(y, m - 1, d)); };
const addDays = (d, n) => new Date(d.getTime() + n * 864e5);
const addMonths = (d, n) => {
  const y = d.getUTCFullYear(), m = d.getUTCMonth() + n, day = d.getUTCDate();
  const last = new Date(Date.UTC(y, m + 1, 0)).getUTCDate();
  return new Date(Date.UTC(y, m, Math.min(day, last)));
};
const daysBetween = (a, b) => Math.round((b - a) / 864e5) + 1; // inclusivo
function fullYears(a, b) {
  let y = b.getUTCFullYear() - a.getUTCFullYear();
  if (addMonths(a, y * 12) > b) y--;
  return Math.max(0, y);
}
/* meses de período aquisitivo (fração >= 15 dias conta 1) */
function propMonths(start, end) {
  let n = 0, cur = start;
  while (addDays(addMonths(cur, 1), -1) <= end && n < 12) { n++; cur = addMonths(cur, 1); }
  if (n < 12 && cur <= end && daysBetween(cur, end) >= 15) n++;
  return Math.min(n, 12);
}
/* meses do ano civil para 13º (mês com >= 15 dias trabalhados conta 1) */
function months13(adm, end) {
  const y = end.getUTCFullYear(); let n = 0;
  for (let m = 0; m <= end.getUTCMonth(); m++) {
    const ini = new Date(Date.UTC(y, m, 1)), fim = new Date(Date.UTC(y, m + 1, 0));
    const a = adm > ini ? adm : ini, b = end < fim ? end : fim;
    if (b >= a && daysBetween(a, b) >= 15) n++;
  }
  return n;
}

/* ---------- Calculadora de rescisão (estimativa bruta) ---------- */
function calcRescisao(i) {
  const sal = i.salario, adm = parseD(i.admissao), dem = parseD(i.demissao);
  if (!(sal > 0) || dem < adm) return { erro: "Confira o salário e as datas (a saída deve ser depois da admissão)." };
  const anos = fullYears(adm, dem);
  const diasAvisoCheio = Math.min(30 + 3 * anos, 90);
  const linhas = [];
  const add = (t, v) => { if (v > 0) linhas.push([t, v]); };

  const iniMes = new Date(Date.UTC(dem.getUTCFullYear(), dem.getUTCMonth(), 1));
  const diasSaldo = Math.min(daysBetween(adm > iniMes ? adm : iniMes, dem), 30);
  add(`Saldo de salário (${diasSaldo} dias)`, (sal / 30) * diasSaldo);

  let diasAviso = 0;
  if (i.tipo === "sem_justa" && i.aviso === "indenizado") diasAviso = diasAvisoCheio;
  if (i.tipo === "acordo" && i.aviso === "indenizado") diasAviso = Math.floor(diasAvisoCheio / 2);
  if (i.tipo === "rescisao_indireta") diasAviso = diasAvisoCheio;
  const label = i.tipo === "acordo" ? "Aviso prévio indenizado (metade — art. 484-A CLT)" : "Aviso prévio indenizado";
  add(`${label} (${diasAviso} dias)`, (sal / 30) * diasAviso);

  // projeção do aviso indenizado no contrato (art. 487, §1º CLT)
  const fimProj = addDays(dem, diasAviso);
  const justa = i.tipo === "justa_causa";

  if (!justa) {
    const virou = fimProj.getUTCFullYear() > dem.getUTCFullYear();
    const m13 = months13(adm, virou ? new Date(Date.UTC(dem.getUTCFullYear(), 11, 31)) : fimProj);
    add(`13º salário proporcional (${m13}/12)`, (sal / 12) * m13);
    if (virou) {
      const m13b = months13(adm, fimProj);
      add(`13º proporcional — aviso projetado no ano seguinte (${m13b}/12)`, (sal / 12) * m13b);
    }
  }
  if (i.vencidas) {
    add("Férias vencidas", sal);
    add("1/3 sobre férias vencidas", sal / 3);
  }
  if (!justa) {
    const aniv = addMonths(adm, fullYears(adm, fimProj) * 12);
    const mf = propMonths(aniv, fimProj);
    const fp = (sal / 12) * mf;
    add(`Férias proporcionais (${mf}/12)`, fp);
    add("1/3 sobre férias proporcionais", fp / 3);
  }

  // FGTS
  const meses = Math.max(1, Math.round((dem - adm) / (864e5 * 30.44)));
  const saldoFgts = i.fgts > 0 ? i.fgts : sal * 0.08 * meses * (13 / 12);
  const pctMulta = i.tipo === "sem_justa" || i.tipo === "rescisao_indireta" ? 0.4 : i.tipo === "acordo" ? 0.2 : 0;
  add(`Multa do FGTS (${pctMulta * 100}%)${i.fgts > 0 ? "" : " — saldo estimado"}`, saldoFgts * pctMulta);

  const total = linhas.reduce((s, [, v]) => s + v, 0);
  const saque = { sem_justa: "100% do saldo", rescisao_indireta: "100% do saldo", acordo: "até 80% do saldo", pedido: "não pode sacar", justa_causa: "não pode sacar" }[i.tipo];
  const seguro = { sem_justa: "Sim, se cumprir os requisitos", rescisao_indireta: "Sim, se cumprir os requisitos", acordo: "Não", pedido: "Não", justa_causa: "Não" }[i.tipo];
  return { linhas, total, anos, diasAvisoCheio: ["pedido","justa_causa"].includes(i.tipo) ? 0 : diasAvisoCheio, saldoFgts, saque, seguro, estimado: !(i.fgts > 0) };
}

function initCalculadora() {
  const f = $("#calc"); if (!f) return;
  const out = $("#calc-out");
  const tipoSel = $("#tipo", f), avisoSel = $("#aviso", f);
  const syncAviso = () => {
    const t = tipoSel.value;
    avisoSel.disabled = !(t === "sem_justa" || t === "acordo");
    if (avisoSel.disabled) avisoSel.value = t === "rescisao_indireta" ? "indenizado" : "trabalhado";
  };
  tipoSel.addEventListener("change", syncAviso); syncAviso();

  f.addEventListener("submit", (e) => {
    e.preventDefault();
    const num = (v) => parseFloat(String(v).replace(/\./g, "").replace(",", ".")) || 0;
    const r = calcRescisao({
      salario: num(f.salario.value), admissao: f.admissao.value, demissao: f.demissao.value,
      tipo: tipoSel.value, aviso: avisoSel.value, vencidas: f.vencidas.checked, fgts: num(f.fgts.value),
    });
    if (r.erro) { out.innerHTML = `<div class="verdict bad"><strong>Atenção</strong>${esc(r.erro)}</div>`; return; }
    const rows = r.linhas.map(([t, v]) => `<tr><td>${esc(t)}</td><td>${brl(v)}</td></tr>`).join("");
    out.innerHTML = `
      <table>
        <thead><tr><th>Verba</th><th>Valor bruto</th></tr></thead>
        <tbody>${rows}
          <tr class="total"><td>Total estimado</td><td>${brl(r.total)}</td></tr>
          <tr class="info"><td>Tempo de casa (anos completos)</td><td>${r.anos}</td></tr>
          ${r.diasAvisoCheio ? `<tr class="info"><td>Aviso prévio proporcional (Lei 12.506/2011)</td><td>${r.diasAvisoCheio} dias</td></tr>` : ""}
          <tr class="info"><td>Saldo FGTS ${r.estimado ? "(estimado)" : "(informado)"}</td><td>${brl(r.saldoFgts)}</td></tr>
          <tr class="info"><td>Saque do FGTS</td><td>${r.saque}</td></tr>
          <tr class="info"><td>Seguro-desemprego</td><td>${r.seguro}</td></tr>
        </tbody>
      </table>
      <p class="hint">Valores brutos, sem descontos de INSS/IRRF e sem horas extras, adicionais ou comissões. É uma estimativa: horas extras, insalubridade, salário "por fora" e outras verbas podem aumentar bastante o valor real.</p>
      <div class="actions"><a class="btn wa" data-wa="Olá! Fiz o cálculo de rescisão no site (total estimado ${brl(r.total)}) e quero que um advogado confira meu caso.">Pedir revisão do cálculo</a>
      <button class="btn ghost" type="button" onclick="print()">Imprimir</button></div>`;
    applyConfig();
  });
}

/* ---------- Questionários "pode ser em cartório?" ---------- */
const QUIZ = {
  divorcio(d) {
    if (d.acordo !== "sim") return ["warn", "Divórcio judicial (litigioso)", "Sem acordo sobre o divórcio, partilha ou pensão, o caminho é o Judiciário. Ainda assim, muitas vezes é possível construir um acordo e converter em consensual."];
    if (d.gravidez === "sim") return ["warn", "Divórcio consensual judicial", "Com gestação em curso, em regra o divórcio precisa passar pelo Judiciário. Por ser consensual, costuma ser rápido."];
    if (d.filhos === "sim" && d.resolvido !== "sim") return ["warn", "Consensual — guarda e pensão primeiro", "Com filhos menores ou incapazes, o divórcio só vai ao cartório se guarda, convivência e pensão já estiverem resolvidas na Justiça. Dá para fazer tudo em um único processo judicial consensual, normalmente rápido."];
    return ["ok", "Pode ser feito em cartório (extrajudicial)", "Pelo que você informou, o divórcio pode ser feito por escritura pública no cartório de notas, com advogado. Costuma levar poucos dias depois de reunida a documentação. Pode ser feito online pelo e-Notariado."];
  },
  inventario(d) {
    if (d.acordo !== "sim") return ["warn", "Inventário judicial", "Se os herdeiros não concordam com a divisão, o inventário vai para o Judiciário. Uma negociação prévia pode viabilizar o acordo."];
    if (d.testamento === "sim" && d.registrado !== "sim") return ["warn", "Testamento precisa ser registrado antes", "Havendo testamento, ele precisa primeiro ser aberto e registrado judicialmente. Depois disso, com todos de acordo, o inventário pode seguir em cartório."];
    if (d.incapaz === "sim") return ["warn", "Possível em cartório, com requisitos extras", "Com herdeiro menor ou incapaz, a lei hoje admite o cartório em algumas situações (com divisão em partes ideais e manifestação do Ministério Público). Precisa de análise do caso."];
    return ["ok", "Pode ser feito em cartório (extrajudicial)", "Pelo que você informou, o inventário pode ser feito por escritura pública no cartório de notas, com advogado. É bem mais rápido que o judicial. Lembre do prazo de 2 meses para abrir o inventário: o atraso pode gerar multa no ITCMD, conforme o estado."];
  },
};
function initQuiz() {
  $$("form[data-quiz]").forEach((f) => {
    const out = $(f.dataset.out);
    f.addEventListener("submit", (e) => {
      e.preventDefault();
      const [cls, title, text] = QUIZ[f.dataset.quiz](Object.fromEntries(new FormData(f)));
      out.innerHTML = `<div class="verdict ${cls}"><strong>${title}</strong>${text}</div>
        <div class="actions"><a class="btn wa" data-wa="Olá! Fiz o teste no site e o resultado foi: ${title}. Quero atendimento.">Falar com advogado</a></div>`;
      applyConfig();
    });
  });
}

/* ---------- Checklists de documentos (salvos só no navegador) ---------- */
function initChecklists() {
  $$("[data-checklist]").forEach((box) => {
    const key = "chk:" + box.dataset.checklist;
    let saved = {}; try { saved = JSON.parse(localStorage.getItem(key) || "{}"); } catch {}
    const inputs = $$("input[type=checkbox]", box);
    const bar = $(".progress i", box), txt = $(".prog-txt", box);
    const update = () => {
      const n = inputs.filter((i) => i.checked).length;
      bar.style.width = (100 * n) / inputs.length + "%";
      txt.textContent = `${n} de ${inputs.length} documentos`;
      try { localStorage.setItem(key, JSON.stringify(Object.fromEntries(inputs.map((i, k) => [k, i.checked])))); } catch {}
    };
    inputs.forEach((i, k) => { i.checked = !!saved[k]; i.addEventListener("change", update); });
    update();
  });
}

applyConfig(); initTriagem(); initCalculadora(); initQuiz(); initChecklists();
