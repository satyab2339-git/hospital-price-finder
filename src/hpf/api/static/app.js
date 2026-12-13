const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const money = (v) => v == null ? "–" : "$" + Number(v).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2});
const history = [];
const session = Math.random().toString(36).slice(2);
let currentCode = null;

const EXAMPLES = [
  "How much is a knee MRI at Parkland with Aetna?",
  "Cheapest place for a screening colonoscopy if I pay cash?",
  "What would a CT scan of the head cost me at Baylor?",
  "Compare hip replacement prices for UnitedHealthcare",
];

function addMsg(role, text, extra = {}) {
  const d = document.createElement("div");
  d.className = "msg " + role;
  d.textContent = text;
  if (extra.citations?.length) {
    const c = document.createElement("div");
    c.className = "cites";
    c.textContent = "Sources: " + extra.citations.slice(0, 6).join("; ");
    d.appendChild(c);
  }
  if (extra.mode) {
    const m = document.createElement("div");
    m.className = "mode";
    m.textContent = extra.mode === "agent" ? "Answered by the AI assistant" : "Answered by direct lookup";
    d.appendChild(m);
  }
  $("#log").appendChild(d);
  $("#log").scrollTop = $("#log").scrollHeight;
  return d;
}

async function refreshQuota() {
  try {
    const u = await (await fetch("/api/usage")).json();
    $("#quota").textContent = u.agent ? `${u.remaining_today} of ${u.daily_limit} AI questions left today` : "AI assistant off: direct lookup";
  } catch {}
}

async function ask(text) {
  addMsg("user", text);
  const pending = addMsg("bot", "Looking that up…");
  $("#ask button").disabled = true;
  try {
    const r = await fetch("/api/chat", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({message: text, plan_id: $("#plan").value || null, session_id: session, history: history.slice(-8)})});
    const j = await r.json();
    pending.remove();
    if (!r.ok) throw new Error(j.detail || r.statusText);
    addMsg("bot", j.answer, j);
    history.push({role: "user", content: text}, {role: "assistant", content: j.answer});
  } catch (e) {
    pending.textContent = "Sorry, something went wrong: " + e.message;
  } finally {
    $("#ask button").disabled = false;
    refreshQuota();
  }
}

$("#ask").addEventListener("submit", (e) => {
  e.preventDefault();
  const t = $("#q").value.trim();
  if (t) { $("#q").value = ""; ask(t); }
});

EXAMPLES.forEach((t) => {
  const b = document.createElement("button");
  b.type = "button"; b.textContent = t; b.onclick = () => ask(t);
  $("#chips").appendChild(b);
});

async function loadPrices() {
  if (!currentCode) return;
  const payer = $("#payer").value;
  const url = `/api/prices?code=${encodeURIComponent(currentCode)}` + (payer ? `&payer=${encodeURIComponent(payer)}` : "");
  $("#table").innerHTML = "Loading…";
  const j = await (await fetch(url)).json();
  if (!j.results.length) { $("#table").textContent = j.note || "No prices found."; return; }
  const rows = j.results.map((r) => `<tr><td>${esc(r.hospital)}<div class="src">${esc(r.payer_citation || r.citation)}</div></td>
    <td class="num">${money(r.cash_price)}</td><td class="num">${money(r.gross_charge)}</td>
    ${payer ? `<td class="num">${money(r.payer_negotiated_median)}</td>` : ""}</tr>`).join("");
  $("#table").innerHTML = `<table><thead><tr><th>Hospital</th><th>Cash</th><th>List</th>${payer ? "<th>Insurer median</th>" : ""}</tr></thead><tbody>${rows}</tbody></table>`;
}

$("#find").addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = $("#fq").value.trim();
  if (q.length < 2) return;
  const j = await (await fetch(`/api/codes/search?q=${encodeURIComponent(q)}&k=5`)).json();
  $("#codes").innerHTML = "";
  j.matches.forEach((m, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = `${m.name} (${m.code_type} ${m.code})`;
    b.onclick = () => { document.querySelectorAll(".codes button").forEach((x) => x.classList.remove("on"));
                        b.classList.add("on"); currentCode = m.code; loadPrices(); };
    $("#codes").appendChild(b);
    if (i === 0) b.click();
  });
});
$("#payer").addEventListener("change", loadPrices);

(async () => {
  const plans = (await (await fetch("/api/plans")).json()).plans;
  plans.forEach((p) => $("#plan").insertAdjacentHTML("beforeend", `<option value="${esc(p.id)}">${esc(p.name)}</option>`));
  ["Aetna", "Blue Cross Blue Shield of Texas", "Cigna", "UnitedHealthcare", "Humana", "Baylor Scott & White Health Plan"]
    .forEach((p) => $("#payer").insertAdjacentHTML("beforeend", `<option>${esc(p)}</option>`));
  refreshQuota();
})();
