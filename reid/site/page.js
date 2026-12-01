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
    if (h && h.events.length) addWatch(el, h.cat);
  }
  // a "watch it" button that opens the highlights tour on that example
  function addWatch(el, cat) {
    const b = document.createElement("button");
    b.className = "exbtn";
    b.dataset.open = `sim.html#mode=tour&hl=${cat}`;
    b.textContent = "▶ Watch this example in the highlights tour";
    el.appendChild(document.createElement("br"));
    el.appendChild(b);
  }
  // buttons written in the page as <button class="exbtn" data-cat="N">: hide them if that highlight has no event
  for (const b of document.querySelectorAll(".exbtn[data-cat]")) {
    const h = SIM.highlights.find((x) => x.cat === Number(b.dataset.cat));
    if (!h || !h.events.length) b.remove();
    else b.dataset.open = `sim.html#mode=tour&hl=${b.dataset.cat}`;
  }

  // neighbour pairs table
  const pt = document.getElementById("pairs-table");
  if (pt) {
    const rows = S.v3.settings.a.pairs;
    let html = "<table><tr><th>Neighbours mixed up</th><th>V1</th><th>V2</th><th>V3</th></tr>";
    const t = [0, 0, 0];
    for (const p of rows) {
      html += `<tr><td>${p.pair}</td><td>${p.v1}</td><td>${p.v2}</td><td class="v3cell">${p.v3}</td></tr>`;
      t[0] += p.v1; t[1] += p.v2; t[2] += p.v3;
    }
    html += `<tr><td><b>Total</b></td><td><b>${t[0]}</b></td><td><b>${t[1]}</b></td><td class="v3cell">${t[2]}</td></tr></table>`;
    pt.innerHTML = html;
  }

  // ---------------------------------------------------------------- charts (SVG, drawn from the summaries)
  const C = { v1: "#eb6834", v2: "#1baf7a", v3: "#6250d6", last_seen: "#2a78d6", random: "#9a9893" };
  const NAMES = { v1: "V1", v2: "V2", v3: "V3", last_seen: "Last seen (simple rule)", random: "Random guess" };
  const INK2 = "#52514e", GRID = "#e4e3df";

  function legend(keys, x0, y0, step) {
    return keys.map((k, i) => `<rect x="${x0 + i * step}" y="${y0 - 14}" width="16" height="16" rx="3" fill="${C[k]}"/><text x="${x0 + i * step + 24}" y="${y0}" font-size="17" fill="#0b0b0b">${NAMES[k]}</text>`).join("");
  }

  function barChart(el) {
    const a = S.v3.settings.a;
    const keys = ["random", "last_seen", "v1", "v2", "v3"];
    const groups = [[`All re-entries (${a.events})`, a.all], [`Hard re-entries (${a.hard_v1.n})`, a.hard_v1]];
    const W = 1180, H = 430, L = 56, B = 56, T = 46;
    const gw = (W - L - 20) / groups.length, bw = Math.min(64, gw / (keys.length + 1.5));
    const y = (v) => T + (H - T - B) * (1 - v / 100);
    let s = `<svg class="chart" viewBox="0 0 ${W} ${H}" width="100%" role="img">`;
    s += legend(keys, L, 22, 220);
    for (const g of [0, 25, 50, 75, 100]) s += `<line x1="${L}" x2="${W - 10}" y1="${y(g)}" y2="${y(g)}" stroke="${GRID}"/><text x="${L - 10}" y="${y(g) + 6}" font-size="15" text-anchor="end" fill="${INK2}">${g}%</text>`;
    groups.forEach(([name, d], gi) => {
      const x0 = L + gi * gw + (gw - keys.length * bw * 1.15) / 2;
      keys.forEach((k, i) => {
        const v = d[k].top1, x = x0 + i * bw * 1.15, h = y(0) - y(v);
        s += `<path d="M${x},${y(0)} V${y(v) + 4} Q${x},${y(v)} ${x + 4},${y(v)} H${x + bw - 4} Q${x + bw},${y(v)} ${x + bw},${y(v) + 4} V${y(0)} Z" fill="${C[k]}"><title>${NAMES[k]}, ${name}: ${v.toFixed(1)} % right</title></path>`;
        s += `<text x="${x + bw / 2}" y="${y(v) - 8}" font-size="${k === "v3" ? 20 : 16}" text-anchor="middle" font-weight="${k === "v3" ? 800 : 500}" fill="#0b0b0b">${v.toFixed(1)}</text>`;
        void h;
      });
      s += `<text x="${L + gi * gw + gw / 2}" y="${H - B + 34}" font-size="19" font-weight="600" text-anchor="middle">${name}</text>`;
    });
    el.innerHTML = s + "</svg>";
  }

  function awayChart(el) {
    const ta = S.v3.settings.a.by_time_away;
    const buckets = Object.keys(ta);
    const keys = ["last_seen", "v1", "v2", "v3"];
    const W = 1180, H = 430, L = 56, B = 70, T = 46, R = 40;
    const x = (i) => L + 70 + i * ((W - L - R - 140) / (buckets.length - 1));
    const y = (v) => T + (H - T - B) * (1 - v / 100);
    let s = `<svg class="chart" viewBox="0 0 ${W} ${H}" width="100%" role="img">`;
    s += legend(keys, L, 22, 260);
    for (const g of [0, 25, 50, 75, 100]) s += `<line x1="${L}" x2="${W - R}" y1="${y(g)}" y2="${y(g)}" stroke="${GRID}"/><text x="${L - 10}" y="${y(g) + 6}" font-size="15" text-anchor="end" fill="${INK2}">${g}%</text>`;
    buckets.forEach((b, i) => {
      s += `<text x="${x(i)}" y="${H - B + 30}" font-size="19" font-weight="600" text-anchor="middle">away ${b}</text><text x="${x(i)}" y="${H - B + 54}" font-size="15" text-anchor="middle" fill="${INK2}">${ta[b].n} re-entries</text>`;
    });
    for (const k of keys) {
      const pts = buckets.map((b, i) => `${x(i)},${y(ta[b][k])}`).join(" ");
      s += `<polyline points="${pts}" fill="none" stroke="${C[k]}" stroke-width="${k === "v3" ? 4 : 2.5}" stroke-linejoin="round"/>`;
      buckets.forEach((b, i) => { s += `<circle cx="${x(i)}" cy="${y(ta[b][k])}" r="${k === "v3" ? 8 : 6}" fill="${C[k]}" stroke="#fff" stroke-width="2"><title>${NAMES[k]}, away ${b}: ${ta[b][k].toFixed(1)} % right</title></circle>`; });
      const lb = buckets.length - 1;
      s += `<text x="${x(lb) + 14}" y="${y(ta[buckets[lb]][k]) + 5}" font-size="15" font-weight="${k === "v3" ? 800 : 500}" fill="#0b0b0b">${ta[buckets[lb]][k].toFixed(0)}%</text>`;
    }
    el.innerHTML = s + "</svg>";
  }
  barChart(document.getElementById("chart-bars"));
  awayChart(document.getElementById("chart-away"));

  // ---------------------------------------------------------------- click a plot to see it big
  const lb = document.getElementById("lightbox");
  for (const img of document.querySelectorAll(".fig.zoom img")) {
    img.addEventListener("click", () => {
      lb.querySelector("img").src = img.src;
      const cap = img.closest("figure").querySelector(".figtitle");
      lb.querySelector(".lbcap").textContent = cap ? cap.textContent : "";
      lb.hidden = false;
    });
  }
  lb.addEventListener("click", () => { lb.hidden = true; });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") lb.hidden = true; });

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
