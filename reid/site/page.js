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

  // ---------------------------------------------------------------- V4.4 slides (fixed camera)
  C.v44 = "#c2255c"; NAMES.v44 = "V4.4";
  const esc = (t) => String(t).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

  // accuracy with 95 % confidence intervals: horizontal bars + whiskers
  function ciChart(el) {
    const all4 = S.v4.all, all44 = S.v44.test.all, ci = S.sim.ci;
    const rows = [
      ["random", all44.random.top1, all44.random.ci],
      ["last_seen", all44.last_seen.top1, ci.last_seen],
      ["v1", all4.v1.top1, ci.v1], ["v2", all4.v2.top1, ci.v2],
      ["v3", all44.v3.top1, ci.v3], ["v44", all44.v44.top1, ci.v44],
    ];
    const W = 1180, rh = 62, T = 20, L = 260, R = 120, H = T + rows.length * rh + 44;
    const x = (v) => L + (W - L - R) * v / 100;
    let s = `<svg class="chart" viewBox="0 0 ${W} ${H}" width="100%" role="img">`;
    for (const g of [0, 25, 50, 75, 100]) s += `<line x1="${x(g)}" x2="${x(g)}" y1="${T - 6}" y2="${H - 38}" stroke="${GRID}"/><text x="${x(g)}" y="${H - 12}" font-size="16" text-anchor="middle" fill="${INK2}">${g}%</text>`;
    rows.forEach(([k, v, c], i) => {
      const y = T + i * rh, bh = 38, main = k === "v44" || k === "v3";
      s += `<text x="${L - 16}" y="${y + bh / 2 + 7}" font-size="21" text-anchor="end" font-weight="${main ? 800 : 500}">${NAMES[k]}</text>`;
      s += `<rect x="${x(0)}" y="${y}" width="${x(v) - x(0)}" height="${bh}" rx="5" fill="${C[k]}" opacity="0.9"><title>${NAMES[k]}: ${v.toFixed(1)} % (95 % CI ${c[0]}–${c[1]})</title></rect>`;
      s += `<line x1="${x(c[0])}" x2="${x(c[1])}" y1="${y + bh / 2}" y2="${y + bh / 2}" stroke="#0b0b0b" stroke-width="3"/>`;
      s += `<line x1="${x(c[0])}" x2="${x(c[0])}" y1="${y + 8}" y2="${y + bh - 8}" stroke="#0b0b0b" stroke-width="3"/><line x1="${x(c[1])}" x2="${x(c[1])}" y1="${y + 8}" y2="${y + bh - 8}" stroke="#0b0b0b" stroke-width="3"/>`;
      s += `<text x="${x(c[1]) + 12}" y="${y + bh / 2 + 7}" font-size="${main ? 22 : 19}" font-weight="${main ? 800 : 600}">${v.toFixed(1)}%</text>`;
      s += `<text x="${x(c[1]) + 12}" y="${y + bh / 2 + 28}" font-size="14" fill="${INK2}">${c[0]}–${c[1]}</text>`;
    });
    el.innerHTML = s + "</svg>";
  }

  function away44Chart(el) {
    const ta = S.v44.test.by_time_away, buckets = Object.keys(ta), keys = ["last_seen", "v3", "v44"];
    const W = 1180, H = 430, L = 56, B = 70, T = 46, R = 40;
    const x = (i) => L + 70 + i * ((W - L - R - 140) / (buckets.length - 1));
    const y = (v) => T + (H - T - B) * (1 - v / 100);
    let s = `<svg class="chart" viewBox="0 0 ${W} ${H}" width="100%" role="img">` + legend(keys, L, 22, 300);
    for (const g of [0, 25, 50, 75, 100]) s += `<line x1="${L}" x2="${W - R}" y1="${y(g)}" y2="${y(g)}" stroke="${GRID}"/><text x="${L - 10}" y="${y(g) + 6}" font-size="15" text-anchor="end" fill="${INK2}">${g}%</text>`;
    buckets.forEach((b, i) => { s += `<text x="${x(i)}" y="${H - B + 30}" font-size="18" font-weight="600" text-anchor="middle">${esc(b)}</text><text x="${x(i)}" y="${H - B + 54}" font-size="15" text-anchor="middle" fill="${INK2}">${ta[b].n} re-entries</text>`; });
    for (const k of keys) {
      const w = k === "v44" ? 4 : k === "v3" ? 3 : 2;
      s += `<polyline points="${buckets.map((b, i) => `${x(i)},${y(ta[b][k])}`).join(" ")}" fill="none" stroke="${C[k]}" stroke-width="${w}" ${k === "v3" ? 'stroke-dasharray="9 6"' : ""} stroke-linejoin="round"/>`;
      buckets.forEach((b, i) => { s += `<circle cx="${x(i)}" cy="${y(ta[b][k])}" r="${k === "last_seen" ? 5 : 7}" fill="${C[k]}" stroke="#fff" stroke-width="2"><title>${NAMES[k]}, away ${esc(b)}: ${ta[b][k].toFixed(1)} % right</title></circle>`; });
    }
    buckets.forEach((b, i) => { s += `<text x="${x(i)}" y="${y(Math.max(ta[b].v3, ta[b].v44)) - 14}" font-size="15" font-weight="700" text-anchor="middle" fill="${C.v44}">${ta[b].v44.toFixed(0)}</text>`; });
    el.innerHTML = s + "</svg>";
  }

  function scenChart(el) {
    const want = ["neighbour pair", "crowded box", "long absence, many in reach", "same spot"];
    const rows = want.map((n) => S.v44.failures.table.find((r) => r.scenario === n)).filter(Boolean);
    const keys = ["v3", "v44"], W = 1180, H = 400, L = 56, B = 70, T = 46;
    const gw = (W - L - 20) / rows.length, bw = 90;
    const y = (v) => T + (H - T - B) * (1 - v / 100);
    let s = `<svg class="chart" viewBox="0 0 ${W} ${H}" width="100%" role="img">` + legend(keys, L, 22, 160);
    for (const g of [0, 25, 50, 75, 100]) s += `<line x1="${L}" x2="${W - 10}" y1="${y(g)}" y2="${y(g)}" stroke="${GRID}"/><text x="${L - 10}" y="${y(g) + 6}" font-size="15" text-anchor="end" fill="${INK2}">${g}%</text>`;
    rows.forEach((r, gi) => {
      const x0 = L + gi * gw + (gw - 2 * bw - 10) / 2;
      keys.forEach((k, i) => {
        const v = r[k].acc, x = x0 + i * (bw + 10);
        s += `<rect x="${x}" y="${y(v)}" width="${bw}" height="${y(0) - y(v)}" rx="4" fill="${C[k]}"><title>${NAMES[k]}, ${esc(r.scenario)}: ${v.toFixed(1)} %</title></rect>`;
        s += `<text x="${x + bw / 2}" y="${y(v) - 8}" font-size="19" font-weight="700" text-anchor="middle">${v.toFixed(1)}</text>`;
      });
      s += `<text x="${L + gi * gw + gw / 2}" y="${H - B + 30}" font-size="19" font-weight="600" text-anchor="middle">${esc(r.scenario)}</text><text x="${L + gi * gw + gw / 2}" y="${H - B + 54}" font-size="15" text-anchor="middle" fill="${INK2}">${r.n} re-entries</text>`;
    });
    el.innerHTML = s + "</svg>";
  }

  function companyChart(el) {
    const cm = S.company, rows = cm.rows, W = 1180, rh = 54, T = 10, L = 300, R = 380, H = T + rows.length * rh + 40;
    const mx = Math.max(2, ...rows.map((r) => r.lift));
    const x = (v) => L + (W - L - R) * v / mx;
    let s = `<svg class="chart" viewBox="0 0 ${W} ${H}" width="100%" role="img">`;
    s += `<line x1="${x(1)}" x2="${x(1)}" y1="${T - 4}" y2="${H - 32}" stroke="${INK2}" stroke-dasharray="6 5"/><text x="${x(1)}" y="${H - 10}" font-size="16" text-anchor="middle" fill="${INK2}">1× = as often as usual</text>`;
    rows.forEach((r, i) => {
      const y = T + i * rh, col = r.team === "home" ? "var(--home)" : "var(--away)";
      s += `<text x="${L - 16}" y="${y + 28}" font-size="21" text-anchor="end">${esc(r.name)} (${r.jersey}) <tspan font-size="15" fill="${INK2}">${r.team === "home" ? "Senegal" : "Netherlands"}</tspan></text>`;
      s += `<rect x="${x(0)}" y="${y + 6}" width="${x(r.lift) - x(0)}" height="32" rx="5" fill="${col}"/>`;
      s += `<text x="${x(r.lift) + 12}" y="${y + 30}" font-size="21" font-weight="700">${r.lift.toFixed(2)}×<tspan font-weight="400" fill="${INK2}"> · near him in ${(100 * r.share).toFixed(0)} % of frames</tspan></text>`;
    });
    el.innerHTML = s + "</svg>";
  }

  // ---------------------------------------------------------------- flowcharts (clean SVG)
  function box(x, y, w, h, cls, title, lines, extra) {
    let s = `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="12" class="${cls}"/>`;
    s += `<text x="${x + w / 2}" y="${y + 36}" class="t">${esc(title)}</text>`;
    lines.forEach((l, i) => { s += `<text x="${x + w / 2}" y="${y + 70 + i * 27}" class="s">${esc(l)}</text>`; });
    (extra || []).forEach((l, i) => { s += `<text x="${x + w / 2}" y="${y + 74 + lines.length * 27 + i * 27}" class="ex${l.startsWith("✓") || l.startsWith("→") ? " exk" : ""}">${esc(l)}</text>`; });
    return s;
  }
  const DEFS = `<defs><marker id="fa2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#52514e"/></marker></defs>`;
  function chain(items, w, h, gap, y, x0) {
    let s = "";
    items.forEach((it, i) => {
      const x = x0 + i * (w + gap);
      s += box(x, y, w, h, it[0], it[1], it[2], it[3]);
      if (i < items.length - 1) s += `<line x1="${x + w}" y1="${y + h / 2}" x2="${x + w + gap - 2}" y2="${y + h / 2}" class="arr2"/>`;
    });
    return s;
  }
  function trainFlow(el) {
    const items = [
      ["b-frame", "Training data", ["first 70 % of the", "half, on camera"]],
      ["b-step", "Team heatmaps", ["where he stands", "vs his team"]],
      ["b-step", "Roles", ["his lane and", "his line"]],
      ["b-step", "Partners", ["flank, line,", "direct opponent"]],
      ["b-step", "Company table", ["who is near whom,", "zone by zone"]],
      ["b-end", "Ready", ["used at every", "re-entry"]],
    ];
    el.innerHTML = `<svg viewBox="0 0 1500 170" class="flowchart">${DEFS}${chain(items, 222, 150, 33, 10, 5)}</svg>`;
  }
  function reentryFlow(el, ex) {
    const f = ex ? S.flow : null, h = ex ? 260 : 160;
    const c = f ? f.c : [];
    const list = (key, sign) => c.map((r) => `${r.name} ${sign && r[key] > 0 ? "+" : ""}${r[key].toFixed(2).replace("-", "−")}`);
    const best = (key) => c.slice().sort((a, b) => b[key] - a[key])[0];
    const row1 = [
      ["b-frame", "Player enters", ["a newcomer appears", "in the picture"], f && [`minute ${f.minute}`, f.team]],
      ["b-step", "Candidates", ["same team,", "currently out"], f && [`${f.n_cands} candidates:`].concat(c.map((r) => r.name))],
      ["b-q", "Quick match?", ["left < 2 s and", "inside the circle"], f && ["no: all away", `${Math.min(...c.map((r) => r.away)).toFixed(0)} s or more`]],
      ["b-step", "V3 score", ["closeness × team", "heatmap (log)"], f && list("v3").concat([`gap ${f.gap} < ${f.margin}`, "= near-tie"])],
      ["b-part", "Partner clue", ["votes of partners on", "screen, centred"], f && list("centred", true)],
    ];
    const row2 = [
      ["b-q", "Switches", ["time gate · agreement", "· crowd"], f && ["gate on (favourite", `${f.fav} left ${f.fav_away} s ago)`, `agreement ${f.agree.toFixed(1)}`, f.crowd]],
      ["b-step", "Total", ["V3 + small weight", "× partner clue"], f && list("total")],
      ["b-step", "Group naming", ["several newcomers?", "Hungarian matching"], f && ["alone: not needed"]],
      ["b-end", "Name", ["the highest", "total wins"], f && [`→ ${best("total").name}`, "✓ right", `(V3 said ${f.v3_said})`]],
    ];
    const w = 270, gap = 37, y2 = h + 70;
    let s = `<svg viewBox="0 0 1500 ${y2 + h + 10}" class="flowchart">${DEFS}`;
    s += chain(row1, w, h, gap, 10, 5);
    // down from the last box of row 1 to the first of row 2
    const xr = 5 + 4 * (w + gap) + w / 2;
    s += `<path d="M ${xr} ${10 + h} L ${xr} ${10 + h + 30} L ${5 + w / 2} ${10 + h + 30} L ${5 + w / 2} ${y2 - 2}" class="arr2"/>`;
    s += chain(row2, w, h, gap, y2, 5);
    if (!f) s += `<text x="${5 + 4 * (w + gap) + w / 2}" y="${y2 + 40}" class="s" text-anchor="middle">partners only act</text><text x="${5 + 4 * (w + gap) + w / 2}" y="${y2 + 68}" class="s">when the exit point</text><text x="${5 + 4 * (w + gap) + w / 2}" y="${y2 + 96}" class="s">can't decide</text>`;
    else s += `<text x="${5 + 4 * (w + gap)}" y="${y2 + 40}" class="s" style="text-anchor:start">Voters near the entry:</text>` +
      f.voters.split(", ").map((v, i) => `<text x="${5 + 4 * (w + gap)}" y="${y2 + 70 + i * 27}" class="s" style="text-anchor:start">${esc(v)}</text>`).join("") +
      `<text x="${5 + 4 * (w + gap)}" y="${y2 + 70 + 4 * 27 + 10}" class="s small2" style="text-anchor:start">scores are logs: nearer 0 = better</text>`;
    el.innerHTML = s + "</svg>";
  }
  // ---------------------------------------------------------------- the switches: "when do partners get a say?"
  function switchVisual(el) {
    const steps = [
      ["1", "Time gate", "Did V3's favourite leave 5 s or more ago?", "No → V3 decides alone"],
      ["2", "Near-tie", "Are V3's top two within 0.5?", "No → V3 decides alone"],
      ["3", "Agreement", "Do the 3 nearest partners point at the same player? (A partner only points if his lift is above 1.)", "None → V3 alone · 2 of 3 → half push · 3 of 3 → full push"],
      ["4", "Crowd", "In the penalty box, or 4+ players within 15 m?", "Yes → push halved"],
    ];
    el.innerHTML = `<div class="checks">${steps.map(([n, t, q, no]) => `<div class="chk"><div class="chkn">${n}</div><h4>${t}</h4><p>${q}</p><div class="chkno">${no}</div></div><div class="chka">→</div>`).join("")}
      <div class="chk end"><h4>Partners add a small push</h4><p>total = V3 score + push</p><p class="small">push = small weight × agreement × centred partner clue</p></div></div>`;
  }
  function switchTable(el, note) {
    const E = S.v5switch && S.v5switch.events;
    if (!E) { el.innerHTML = "<p>(V5 switch events not built)</p>"; return; }
    const mk = (x) => {
      const st = x.stops_at;
      const cell = (k, ok, txt) => (st != null && k > st ? `<td class="na">–</td>` : `<td class="${ok ? "y" : "n"}"><b>${ok ? "✓" : "✗"}</b> ${txt}</td>`);
      const ag = x.agreement, npt = ag.voters.filter((v) => v.points_at).length;
      const av = ag.value >= 1 ? "3 of 3: full push" : ag.value > 0 ? "2 of 3: half push" : npt < 2 ? `only ${npt === 1 ? "1 partner points" : "nobody points"}: no push` : "they disagree: no push";
      const vs = ag.voters.map((v) => (v.points_at ? `${esc(v.voter)} → ${esc(v.points_at)}` : `${esc(v.voter)} no opinion${v.best_lift != null && v.best_lift <= 1 ? ` (${v.best_lift.toFixed(2)} < 1)` : ""}`)).join(", ") || "no partner on screen";
      const cr = x.crowd;
      const res = st != null ? `V3 decides alone: <b>${esc(x.answer)}</b> ${x.ok ? "✓" : "✗"}` : `push: ${esc(x.v3_answer)} → <b>${esc(x.answer)}</b> ${x.ok ? "✓" : "✗"}`;
      const crowd = st != null ? `<td class="na">–</td>` : `<td class="${cr.crowded ? "y" : "n"}"><b>${cr.crowded ? "✓" : "✗"}</b> ${cr.near_15m} within 15 m${cr.in_box ? ", in the box" : ""}${cr.crowded ? " → halved" : ""}</td>`;
      return cell(1, x.gate.pass, `${esc(x.gate.favourite)} left ${x.gate.away_s} s ago`) + cell(2, x.near_tie.pass, `gap ${x.near_tie.gap.toFixed(2)}`) +
        cell(3, ag.value > 0, `${vs} → ${av}`) + crowd + `<td>${res}</td>`;
    };
    let h = `<table class="res swt"><tr><th>event</th><th>version</th><th>1 · time gate</th><th>2 · near-tie</th><th>3 · agreement</th><th>4 · crowd</th><th>result</th></tr>`;
    for (const e of E) {
      h += `<tr class="ev"><td rowspan="2"><b>${esc(e.title)}</b><br><span class="small">truth: ${esc(e.v5.truth)}</span></td><td><b>V5</b></td>${mk(e.v5)}</tr>`;
      h += `<tr class="old"><td>V4.4</td>${mk(e.v44)}</tr>`;
    }
    el.innerHTML = h + "</table>";
    const diff = E.filter((e) => e.v44.answer !== e.v5.answer || e.v44.stops_at !== e.v5.stops_at);
    const how = (x) => `${x.stops_at ? `stops at check ${x.stops_at}` : "passes all 4 checks"} and says ${esc(x.answer)} ${x.ok ? "✓" : "✗"}`;
    note.innerHTML = "The table shows V5's numbers, with V4.4's below for comparison. " + (diff.length
      ? diff.map((e) => `<b>${esc(e.title)}</b>: V4.4 ${how(e.v44)}; V5 ${how(e.v5)}, because its zone partners near the entry are fewer and don't agree.`).join(" ")
      : "V4.4 and V5 stop at the same check on all three events.") +
      " Agreement rule: V4.4 lets a partner who votes for 2+ candidates point at his highest lift even below 1; V5 only when it is above 1.";
  }

  // ---------------------------------------------------------------- V5 results
  function chartV5(el, cap) {
    if (!S.v5) { el.innerHTML = "<p>(V5 results not built)</p>"; return; }
    const A = S.v5.test.all, keys = ["random", "last_seen", "v3", "v44", "gk", "zone", "v5"];
    const NM = { random: "Random", last_seen: "Last seen", v3: "V3", v44: "V4.4", gk: "V4.4 + GK filter", zone: "V4.4 + zone partners", v5: "V5 (both)" };
    const CL = { random: "#9a9893", last_seen: "#2a78d6", v3: "#6250d6", v44: "#eda100", gk: "#7b2cbf", zone: "#0f8b8d", v5: "#c2255c" };
    const W = 1180, rh = 58, T = 20, L = 300, R = 150, H = T + keys.length * rh + 44;
    const x = (v) => L + (W - L - R) * v / 100;
    let s = `<svg class="chart" viewBox="0 0 ${W} ${H}" width="100%" role="img">`;
    for (const g of [0, 25, 50, 75, 100]) s += `<line x1="${x(g)}" x2="${x(g)}" y1="${T - 6}" y2="${H - 38}" stroke="${GRID}"/><text x="${x(g)}" y="${H - 12}" font-size="16" text-anchor="middle" fill="${INK2}">${g}%</text>`;
    keys.forEach((k, i) => {
      const y = T + i * rh, bh = 36, v = A[k].top1, c = A[k].ci, main = k === "v5" || k === "v44";
      s += `<text x="${L - 16}" y="${y + bh / 2 + 7}" font-size="20" text-anchor="end" font-weight="${main ? 800 : 500}">${NM[k]}</text>`;
      s += `<rect x="${x(0)}" y="${y}" width="${x(v) - x(0)}" height="${bh}" rx="5" fill="${CL[k]}" opacity="0.9"/>`;
      s += `<line x1="${x(c[0])}" x2="${x(c[1])}" y1="${y + bh / 2}" y2="${y + bh / 2}" stroke="#0b0b0b" stroke-width="3"/>`;
      s += `<text x="${x(c[1]) + 12}" y="${y + bh / 2 + 7}" font-size="${main ? 22 : 19}" font-weight="${main ? 800 : 600}">${v.toFixed(1)}%</text><text x="${x(c[1]) + 12}" y="${y + bh / 2 + 27}" font-size="14" fill="${INK2}">${c[0]}–${c[1]}</text>`;
    });
    el.innerHTML = s + "</svg>";
    const sig = S.v5.test.significance, g = S.v5.test.gk_filter;
    cap.innerHTML = `V5 ${A.v5.top1.toFixed(1)} % vs V4.4 ${A.v44.top1.toFixed(1)} %: right where V4.4 is wrong ${sig.v5_vs_v44.only_first_right} times, the other way ${sig.v5_vs_v44.only_second_right} (p ${fmt(sig.v5_vs_v44.p_value, "p")}), so not significant. ` +
      `The goalkeeper filter removed a far keeper at ${g.events_with_a_keeper_removed} re-entries, never the real player, and changed ${g.top1_changed} answers, all for the better. ` +
      `Zone partners alone changed nothing overall (${sig.zone_vs_v44.only_first_right} better, ${sig.zone_vs_v44.only_second_right} worse).`;
  }
  function chainedV5(el) {
    if (!S.v5) return;
    const c = S.v5.chained, a = c.v44, b = c.v5, ci = (x) => `${x[0]}–${x[1]}`;
    const d = (k) => `+${c[k].mean} <span class="small">(${c[k].ci[0]} to ${c[k].ci[1]}); better in ${c[k].segments_v5_better}, worse in ${c[k].segments_v44_better}</span>`;
    el.innerHTML = `<table class="res"><tr><th>measure (test, ${a.segments.length} segments of 2 min)</th><th>V4.4</th><th>V5</th><th>V5 − V4.4</th></tr>
      <tr><td>Chained top-1 (mean over segments)</td><td>${a.top1_mean} % <span class="small">(${ci(a.top1_ci)})</span></td><td><b>${b.top1_mean} %</b> <span class="small">(${ci(b.top1_ci)})</span></td><td>${d("diff_top1")}</td></tr>
      <tr><td>Identity accuracy (on-screen time with the right name)</td><td>${a.identity_mean} % <span class="small">(${ci(a.identity_ci)})</span></td><td><b>${b.identity_mean} %</b> <span class="small">(${ci(b.identity_ci)})</span></td><td>${d("diff_identity")}</td></tr>
      <tr><td>One long chain (luck-driven, for reference)</td><td>${a.one_chain.top1} %</td><td>${b.one_chain.top1} %</td><td></td></tr></table>`;
  }
  switchVisual(document.getElementById("switch-visual"));
  switchTable(document.getElementById("switch-table"), document.getElementById("switch-note"));
  chartV5(document.getElementById("chart-v5"), document.getElementById("v5-caption"));
  chainedV5(document.getElementById("chained-v5"));
  ciChart(document.getElementById("chart-ci"));
  away44Chart(document.getElementById("chart-away44"));
  scenChart(document.getElementById("chart-scen"));
  companyChart(document.getElementById("company-chart"));
  trainFlow(document.getElementById("flow-train"));
  reentryFlow(document.getElementById("flow-reentry"), false);
  reentryFlow(document.getElementById("flow-example"), true);

  // number the section labels in page order ("01 · …")
  let n = 0;
  for (const e of document.querySelectorAll(".eyebrow")) {
    const t = e.firstChild;
    if (t && t.nodeType === 3 && /^\d\d · /.test(t.textContent)) t.textContent = String(++n).padStart(2, "0") + t.textContent.slice(2);
  }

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
