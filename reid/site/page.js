// One-page presentation: fills {{path|format}} placeholders from reid/results/*.json (via
// data/summaries.js), draws the summary charts, and switches between the Presentation and the
// Simulator tab. No numbers are typed in by hand.
(function () {
  "use strict";
  const S = window.SUMMARIES;
  const SIM = window.SIM;
  if (!S || !SIM) {
    document.getElementById("missing").hidden = false;
    document.getElementById("pres").hidden = true;
    return;
  }

  function get(path) {
    let v = S;
    for (const k of path.split("/")) {
      if (v == null) return undefined;
      v = Array.isArray(v) ? v[Number(k)] : v[k];
    }
    return v;
  }
  function fmt(v, f) {
    if (v === undefined || v === null) return null;
    if (f === "p") return v < 1e-4 ? "< 0.0001" : "= " + String(Number(v.toPrecision(2)));
    if (f !== undefined && typeof v === "number") return v.toFixed(Number(f));
    return String(v);
  }
  const missing = [];
  function fill(_, expr) {
    expr = expr.trim().replace(/&gt;/g, ">").replace(/&lt;/g, "<").replace(/&amp;/g, "&");
    if (expr.startsWith("diff:")) {
      const [, a, b] = expr.split(":");
      const va = get(a), vb = get(b);
      if (typeof va !== "number" || typeof vb !== "number") { missing.push(expr); return "??"; }
      return (va - vb).toFixed(1);
    }
    const [path, f] = expr.split("|");
    const out = fmt(get(path), f);
    if (out === null) { missing.push(expr); return "??"; }
    return out;
  }
  const stage = document.getElementById("pres");
  stage.innerHTML = stage.innerHTML.replace(/\{\{([^}]+)\}\}/g, fill);
  if (missing.length) console.error("missing numbers:", missing);

  // real examples from the highlight events (narration is built from the data in build_data.py)
  for (const el of document.querySelectorAll("[data-hl]")) {
    const h = SIM.highlights.find((x) => x.cat === Number(el.dataset.hl));
    el.textContent = h && h.narration.length ? h.narration[0] : "(no event in this category)";
  }

  // neighbour pairs table (slide 7b)
  const pt = document.getElementById("pairs-table");
  if (pt) {
    const rows = S.v3.settings.a.pairs;
    let html = "<table><tr><th>Neighbour pair mix-ups</th><th>V1</th><th>V2</th><th>V3</th></tr>";
    let t = [0, 0, 0];
    for (const p of rows) {
      html += `<tr><td>${p.pair}</td><td>${p.v1}</td><td>${p.v2}</td><td><b>${p.v3}</b></td></tr>`;
      t[0] += p.v1; t[1] += p.v2; t[2] += p.v3;
    }
    html += `<tr><td><b>Total</b></td><td>${t[0]}</td><td>${t[1]}</td><td><b>${t[2]}</b></td></tr></table>`;
    pt.innerHTML = html;
  }

  // ---------------------------------------------------------------- charts (SVG, drawn from the summaries)
  const C = { v1: "#eb6834", v2: "#1baf7a", v3: "#6250d6", last_seen: "#2a78d6", random: "#9a9893" };
  const NAMES = { v1: "V1", v2: "V2", v3: "V3", last_seen: "Last seen", random: "Random" };

  function barChart(el) {
    const a = S.v3.settings.a;
    const keys = ["random", "last_seen", "v1", "v2", "v3"];
    const groups = [["All re-entries", a.all], ["Hard re-entries", a.hard_v1]];
    const W = 700, H = 470, L = 60, B = 80, T = 30;
    const gw = (W - L - 20) / groups.length, bw = gw / (keys.length + 1.2);
    const y = (v) => T + (H - T - B) * (1 - v / 100);
    let s = `<svg class="chart" viewBox="0 0 ${W} ${H}" width="100%">`;
    for (const g of [0, 25, 50, 75, 100]) s += `<line x1="${L}" x2="${W - 10}" y1="${y(g)}" y2="${y(g)}" stroke="#e4e3df"/><text x="${L - 8}" y="${y(g) + 6}" font-size="17" text-anchor="end" fill="#52514e">${g}</text>`;
    groups.forEach(([name, d], gi) => {
      keys.forEach((k, i) => {
        const v = d[k].top1, x = L + gi * gw + (i + 0.6) * bw;
        s += `<rect x="${x}" y="${y(v)}" width="${bw * 0.86}" height="${y(0) - y(v)}" fill="${C[k]}" rx="3"/>`;
        s += `<text x="${x + bw * 0.43}" y="${y(v) - 7}" font-size="17" text-anchor="middle" font-weight="${k === "v3" ? 700 : 400}">${v.toFixed(1)}</text>`;
      });
      s += `<text x="${L + gi * gw + gw / 2}" y="${H - B + 32}" font-size="21" text-anchor="middle">${name}</text>`;
    });
    keys.forEach((k, i) => {
      s += `<rect x="${L + i * 128}" y="${H - 30}" width="18" height="18" fill="${C[k]}"/><text x="${L + i * 128 + 24}" y="${H - 15}" font-size="18">${NAMES[k]}</text>`;
    });
    s += `<text x="12" y="${T + 120}" font-size="18" transform="rotate(-90 12 ${T + 120})" text-anchor="middle" fill="#52514e">top-1 %</text></svg>`;
    el.innerHTML = s;
  }

  function awayChart(el) {
    const ta = S.v3.settings.a.by_time_away;
    const buckets = Object.keys(ta);
    const keys = ["last_seen", "v1", "v2", "v3"];
    const W = 700, H = 500, L = 60, B = 110, T = 30, R = 20;
    const x = (i) => L + 30 + i * ((W - L - R - 60) / (buckets.length - 1));
    const y = (v) => T + (H - T - B) * (1 - v / 100);
    let s = `<svg class="chart" viewBox="0 0 ${W} ${H}" width="100%">`;
    for (const g of [0, 25, 50, 75, 100]) s += `<line x1="${L}" x2="${W - R}" y1="${y(g)}" y2="${y(g)}" stroke="#e4e3df"/><text x="${L - 8}" y="${y(g) + 6}" font-size="17" text-anchor="end" fill="#52514e">${g}</text>`;
    buckets.forEach((b, i) => {
      s += `<text x="${x(i)}" y="${H - B + 30}" font-size="20" text-anchor="middle">${b}</text><text x="${x(i)}" y="${H - B + 52}" font-size="16" text-anchor="middle" fill="#52514e">n = ${ta[b].n}</text>`;
    });
    for (const k of keys) {
      const pts = buckets.map((b, i) => `${x(i)},${y(ta[b][k])}`).join(" ");
      s += `<polyline points="${pts}" fill="none" stroke="${C[k]}" stroke-width="${k === "v3" ? 5 : 3}"/>`;
      buckets.forEach((b, i) => { s += `<circle cx="${x(i)}" cy="${y(ta[b][k])}" r="6" fill="${C[k]}"/>`; });
    }
    const last = buckets.length - 1;
    keys.forEach((k, i) => {
      s += `<rect x="${L + i * 150}" y="${H - 22}" width="18" height="18" fill="${C[k]}"/><text x="${L + i * 150 + 24}" y="${H - 7}" font-size="18">${NAMES[k]}</text>`;
    });
    s += `<text x="${W - R}" y="${T - 8}" font-size="17" text-anchor="end" fill="#52514e">time away before coming back (top-1 %)</text></svg>`;
    el.innerHTML = s;
    void last;
  }
  barChart(document.getElementById("chart-bars"));
  awayChart(document.getElementById("chart-away"));

  // ---------------------------------------------------------------- tabs
  const frame = document.getElementById("simframe");
  const nav = document.getElementById("nav");
  let scrollY = 0;
  function setNavH() { document.documentElement.style.setProperty("--navh", nav.offsetHeight + "px"); }
  function showTab(tab, src) {
    const sim = tab === "sim";
    if (sim && !document.body.classList.contains("simmode")) scrollY = window.scrollY;
    document.body.classList.toggle("simmode", sim);
    for (const b of document.querySelectorAll(".tab")) b.classList.toggle("on", b.dataset.tab === tab);
    document.getElementById("pres").hidden = sim;
    document.getElementById("simtab").hidden = !sim;
    setNavH();
    if (sim) {
      const want = src || frame.dataset.src || "sim.html#mode=full";
      if (frame.dataset.src !== want) { frame.dataset.src = want; frame.src = want; }
      history.replaceState(null, "", want.includes("tour") ? "#simulator-tour" : "#simulator");
      setTimeout(() => frame.focus(), 50);
    } else {
      try { frame.contentWindow.SIMCHECK.state.playing = false; } catch (e) { /* simulator not loaded yet */ }
      history.replaceState(null, "", "#");
      window.scrollTo(0, scrollY);
    }
  }
  for (const b of document.querySelectorAll(".tab")) b.onclick = () => showTab(b.dataset.tab);
  for (const b of document.querySelectorAll("[data-open]")) b.onclick = () => { frame.dataset.src = ""; showTab("sim", b.dataset.open); };
  window.addEventListener("resize", setNavH);
  setNavH();
  if (location.hash === "#simulator") showTab("sim", "sim.html#mode=full");
  else if (location.hash === "#simulator-tour") showTab("sim", "sim.html#mode=tour");

  // ---------------------------------------------------------------- highlight the current section in the menu
  const links = Array.from(document.querySelectorAll("#toc a"));
  const secs = links.map((a) => document.querySelector(a.getAttribute("href")));
  function spy() {
    let cur = -1;
    secs.forEach((s, i) => { if (s && s.getBoundingClientRect().top < 140) cur = i; });
    links.forEach((a, i) => a.classList.toggle("on", i === cur));
  }
  window.addEventListener("scroll", spy, { passive: true });
  spy();
})();
