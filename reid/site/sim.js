// Re-entry simulator: replays the half on a 2D pitch and explains every test re-entry with the
// numbers stored by build_data.py (which come from the V1/V2/V3 code). Nothing is re-decided here.
(function () {
  "use strict";
  const D = window.SIM;
  if (!D) {
    document.getElementById("missing").hidden = false;
    document.getElementById("main").hidden = true;
    document.getElementById("top").hidden = true;
    return;
  }

  if (window.self !== window.top) document.querySelector(".back").hidden = true; // inside the site's Simulator tab

  // ------------------------------------------------------------------ data helpers
  const R = D.roster;
  const NS = R.length;
  const FR = D.frames;
  const NF = FR.t.length;
  const EV = D.events;
  const FI = Object.fromEntries(D.fields.map((f, i) => [f, i]));
  const VERS = ["v1", "v2", "v3", "v44"];
  const VNAME = { v1: "V1", v2: "V2", v3: "V3", v44: "V4.4" };
  const VCOL = { v1: "#eb6834", v2: "#1baf7a", v3: "#6250d6", v44: "#c2255c" };
  const isRel = (v) => v === "v3" || v === "v44"; // V3 and V4.4 use the predicted point and the team heatmap
  const GATE_S = 5; // V4.4's time gate (reid/v41/core.py GATE_S)
  const TEAM = { home: "#2a78d6", away: "#eb6834" };
  const TEAMNAME = { home: "Senegal", away: "Netherlands" };
  const RULE = {
    only: "Only one candidate",
    qm_single: "Quick match: one fit",
    qm_closest: "Quick match: closest of 2+ fits",
    score: "Score (distance × heatmap)",
    group: "Group matching (Hungarian)",
  };
  const RULE_V1_SCORE = "Heatmap (quick match did not decide)";
  const tMin0 = 0, tMax = FR.t[NF - 1];
  const splitT = D.splitT;

  const nm = (s) => `${R[s].short} (${R[s].jersey})`;
  const clock = (t) => { const m = Math.floor(t / 60), s = Math.floor(t % 60); return `${m}:${String(s).padStart(2, "0")}`; };
  function cand(row) { const o = {}; for (const f of D.fields) o[f] = row[FI[f]]; return o; }
  function p44(e, s) { const r = (e.v.v44.p44 || []).find((x) => x[0] === s); return r ? { raw: r[1], centred: r[2], u: r[3], add: r[4], total: r[5], has: r[6], v3: r[7] } : null; }
  function cands(e, ver) {
    const rows = e.v[ver].cands.map(cand);
    if (ver === "v44" && (e.v.v44.rule === "score" || e.v.v44.rule === "group") && e.v.v44.p44) {
      for (const c of rows) c.p = p44(e, c.slot);
      return rows.sort((a, b) => ((b.p ? b.p.total : -1e9) - (a.p ? a.p.total : -1e9)) || (a.slot - b.slot));
    }
    if (ver === "v44") for (const c of rows) c.p = p44(e, c.slot);
    return rows.sort((a, b) => (b.prob - a.prob) || (a.slot - b.slot));
  }
  function frameAt(t) { // last frame index with time <= t
    let lo = 0, hi = NF - 1;
    if (t <= FR.t[0]) return 0;
    while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (FR.t[mid] <= t) lo = mid; else hi = mid - 1; }
    return lo;
  }
  function pos(i, s) { const p = FR.pos[i]; const x = p[2 * s], y = p[2 * s + 1]; return x === -9999 ? null : [x / 10, y / 10]; }
  function inCam(i, s) { return Math.floor(FR.in[i] / 2 ** s) % 2 === 1; }
  function stayAt(s, f) { // stay containing full frame f, or the last one before it
    const L = D.stays[s]; let lo = 0, hi = L.length - 1, ans = -1;
    while (lo <= hi) { const mid = (lo + hi) >> 1; if (L[mid][0] <= f) { ans = mid; lo = mid + 1; } else hi = mid - 1; }
    return ans < 0 ? null : L[ans];
  }
  const f1 = (v) => (v == null ? "–" : Math.abs(v) < 10 ? v.toFixed(1) : v.toFixed(0));
  const f2 = (v) => (v == null ? "–" : v > 0.95 && v < 1 ? v.toFixed(3) : v.toFixed(2));
  const g3 = (v) => (v == null ? "–" : Number(v).toPrecision(2));
  const pct = (v) => (v == null ? "–" : (100 * v).toFixed(0) + "%");
  const sg = (v, n) => (v == null ? "–" : (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(n || 2)); // signed, with a real minus

  // ------------------------------------------------------------------ state
  const st = {
    mode: "full", ver: "v44", view: "system", t: splitT, playing: false, speed: 1, cmp: false,
    sel: null, picked: null, stopAt: null, tour: 0, tourItems: [], tourKind: "v44", step: 0,
  };
  const $ = (id) => document.getElementById(id);
  const store = {
    get() { try { return JSON.parse(localStorage.getItem("reid-site-bookmarks") || "[]"); } catch (e) { return []; } },
    set(v) { try { localStorage.setItem("reid-site-bookmarks", JSON.stringify(v)); } catch (e) { /* storage blocked: bookmarks just won't persist */ } },
  };

  // ------------------------------------------------------------------ filters
  function bucketOk(e, spec) {
    if (spec === "all") return true;
    const [lo, hi] = spec.split("-").map(Number);
    return e.away != null && e.away >= lo && e.away < hi;
  }
  function filtered() {
    const r = $("f-rule").value, a = $("f-away").value, o = $("f-ok").value;
    const held = $("f-held").checked, grp = $("f-group").checked, v2v3 = $("f-v2v3").checked;
    return EV.filter((e) => {
      const d = e.v[st.ver];
      if (r !== "all" && d.rule !== r) return false;
      if (!bucketOk(e, a)) return false;
      if (o === "right" && !d.ok) return false;
      if (o === "wrong" && d.ok) return false;
      if (held && !e.held) return false;
      if (grp && e.group < 2) return false;
      if (v2v3 && !(!e.v.v2.ok && e.v.v3.ok)) return false;
      return true;
    });
  }
  let FILT = EV.slice();
  function refilter() {
    FILT = filtered();
    $("f-count").textContent = `${FILT.length} re-entries match`;
    drawScrub();
  }

  // ------------------------------------------------------------------ pitch drawing
  const cv = $("pitch"), ctx = cv.getContext("2d");
  let K = 1, CX = 0, CY = 0;
  const X = (x) => CX + x * K, Y = (y) => CY - y * K;
  function resize() {
    for (const c of [cv, $("scrub"), $("strip")]) {
      const r = c.getBoundingClientRect();
      c.width = Math.max(10, Math.round(r.width * devicePixelRatio));
      c.height = Math.max(10, Math.round(r.height * devicePixelRatio));
    }
    const W = cv.width, H = cv.height;
    K = Math.min((W - 40) / 112, (H - 40) / 75);
    CX = W / 2; CY = H / 2;
    draw(); drawScrub(); drawStrip();
  }
  function line(pts, color, w, dash) {
    ctx.beginPath(); ctx.strokeStyle = color; ctx.lineWidth = w; ctx.setLineDash(dash || []);
    pts.forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y))));
    ctx.stroke(); ctx.setLineDash([]);
  }
  function drawPitch() {
    ctx.fillStyle = "#f2f7ef"; ctx.fillRect(X(-52.5), Y(34), 105 * K, 68 * K);
    const c = "#b9b8b2", w = 1.5 * devicePixelRatio;
    line([[-52.5, -34], [52.5, -34], [52.5, 34], [-52.5, 34], [-52.5, -34]], c, w);
    line([[0, -34], [0, 34]], c, w);
    ctx.beginPath(); ctx.strokeStyle = c; ctx.arc(X(0), Y(0), 9.15 * K, 0, 2 * Math.PI); ctx.stroke();
    for (const s of [-1, 1]) {
      line([[s * 52.5, -20.16], [s * 36, -20.16], [s * 36, 20.16], [s * 52.5, 20.16]], c, w);
      line([[s * 52.5, -9.16], [s * 47, -9.16], [s * 47, 9.16], [s * 52.5, 9.16]], c, w);
    }
  }
  function dot(x, y, r, fill, stroke, sw, alpha) {
    ctx.globalAlpha = alpha == null ? 1 : alpha;
    ctx.beginPath(); ctx.arc(X(x), Y(y), r, 0, 2 * Math.PI);
    ctx.fillStyle = fill; ctx.fill();
    if (stroke) { ctx.lineWidth = sw; ctx.strokeStyle = stroke; ctx.stroke(); }
    ctx.globalAlpha = 1;
  }
  function label(x, y, text, color, size, align, alpha) {
    ctx.globalAlpha = alpha == null ? 1 : alpha;
    ctx.font = `${size * devicePixelRatio}px Segoe UI, sans-serif`;
    ctx.fillStyle = color; ctx.textAlign = align || "center"; ctx.textBaseline = "middle";
    ctx.fillText(text, x, y); ctx.globalAlpha = 1;
  }
  function star(x, y, r, fill) {
    ctx.beginPath();
    for (let i = 0; i < 10; i++) {
      const a = -Math.PI / 2 + (i * Math.PI) / 5, rr = i % 2 ? r * 0.45 : r;
      const px = X(x) + rr * Math.cos(a), py = Y(y) + rr * Math.sin(a);
      i ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
    }
    ctx.closePath(); ctx.fillStyle = fill; ctx.fill(); ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.stroke();
  }
  function arrow(x0, y0, x1, y1, color) {
    const a = Math.atan2(Y(y1) - Y(y0), X(x1) - X(x0)), h = 10 * devicePixelRatio;
    ctx.beginPath(); ctx.moveTo(X(x0), Y(y0)); ctx.lineTo(X(x1), Y(y1));
    ctx.strokeStyle = color; ctx.lineWidth = 2.5 * devicePixelRatio; ctx.stroke();
    ctx.beginPath(); ctx.moveTo(X(x1), Y(y1));
    ctx.lineTo(X(x1) - h * Math.cos(a - 0.4), Y(y1) - h * Math.sin(a - 0.4));
    ctx.lineTo(X(x1) - h * Math.cos(a + 0.4), Y(y1) - h * Math.sin(a + 0.4));
    ctx.closePath(); ctx.fillStyle = color; ctx.fill();
  }

  function overlayActive() {
    if (st.sel == null) return false;
    const e = EV[st.sel];
    return st.t >= e.t - 0.06 && st.t <= e.t + 6;
  }

  function drawHeat(e) {
    const H = D.heatmaps, ver = st.ver, rows = cands(e, ver).slice(0, 2);
    const rel = isRel(ver);
    const grids = rel ? H.rel : H.abs;
    const [ox, oy] = rel ? (e.centre || [0, 0]) : [0, 0];
    const colors = [[98, 80, 214], [235, 104, 52]];
    rows.forEach((c, k) => {
      const g = grids[c.slot];
      let mx = 0; for (const v of g) mx = Math.max(mx, v);
      if (!mx) return;
      for (let ix = 0; ix < H.nx; ix++) for (let iy = 0; iy < H.ny; iy++) {
        const v = g[ix * H.ny + iy] / mx;
        if (v < 0.08) continue;
        const x0 = -52.5 + ix * H.cell + ox, y0 = -34 + iy * H.cell + oy;
        ctx.fillStyle = `rgba(${colors[k].join(",")},${(0.42 * v).toFixed(3)})`;
        ctx.fillRect(X(x0), Y(y0 + H.cell), H.cell * K, H.cell * K);
      }
    });
  }

  function drawOverlay(e) {
    if (flowEv() === e) { drawFlow(e); return; }
    const ver = st.ver, d = e.v[ver], rows = cands(e, ver);
    if ($("ov-heat").checked) drawHeat(e);
    const show = $("ov-all").checked ? rows : rows.filter((c, i) => i < 3 || c.slot === e.truth || c.slot === d.guess);
    const P = D.params[ver];
    for (const c of rows) {
      if (c.ex == null) continue;
      const isT = c.slot === e.truth, isG = c.slot === d.guess;
      const col = isT ? "#0ca30c" : isG ? "#d03b3b" : "#52514e";
      const inShow = show.includes(c);
      if ($("ov-circles").checked && inShow && c.r != null) {
        const cx = c.px != null ? c.px : c.ex, cy = c.px != null ? c.py : c.ey;
        if (ver !== "v1" || (c.away != null && c.away <= P.T)) {
          ctx.beginPath(); ctx.arc(X(cx), Y(cy), c.r * K, 0, 2 * Math.PI);
          ctx.strokeStyle = col; ctx.lineWidth = (isT || isG ? 2.5 : 1.2) * devicePixelRatio;
          ctx.setLineDash(ver === "v1" ? [6, 5] : []); ctx.stroke(); ctx.setLineDash([]);
        }
        if (c.px != null && (Math.abs(c.px - c.ex) > 0.05 || Math.abs(c.py - c.ey) > 0.05)) {
          arrow(c.ex, c.ey, c.px, c.py, col);
          dot(c.px, c.py, 4 * devicePixelRatio, col);
        }
      }
      const s = 9 * devicePixelRatio;
      ctx.fillStyle = col; ctx.fillRect(X(c.ex) - s / 2, Y(c.ey) - s / 2, s, s);
      label(X(c.ex) + 8 * devicePixelRatio, Y(c.ey) - 10 * devicePixelRatio, `${R[c.slot].jersey} (${c.away == null ? "never" : f1(c.away) + "s"})${isG ? " " + VNAME[ver] : ""}`, col, 13, "left");
    }
    if (isRel(ver) && e.centre) {
      const [x, y] = e.centre, r = 8 * devicePixelRatio;
      ctx.strokeStyle = "#d03b3b"; ctx.lineWidth = 3 * devicePixelRatio;
      ctx.beginPath(); ctx.moveTo(X(x) - r, Y(y) - r); ctx.lineTo(X(x) + r, Y(y) + r); ctx.moveTo(X(x) + r, Y(y) - r); ctx.lineTo(X(x) - r, Y(y) + r); ctx.stroke();
      label(X(x) + 12 * devicePixelRatio, Y(y) + 12 * devicePixelRatio, "team centre", "#d03b3b", 13, "left");
    }
    star(e.x, e.y, 13 * devicePixelRatio, "#0b0b0b");
  }

  function draw() {
    const W = cv.width, H = cv.height;
    ctx.clearRect(0, 0, W, H);
    drawPitch();
    const i = frameAt(st.t), f = FR.f[i];
    const tri = FR.tri[i];
    ctx.beginPath(); ctx.moveTo(X(tri[0] / 10), Y(tri[1] / 10)); ctx.lineTo(X(tri[2] / 10), Y(tri[3] / 10)); ctx.lineTo(X(tri[4] / 10), Y(tri[5] / 10)); ctx.closePath();
    ctx.fillStyle = FR.held[i] ? "rgba(237,161,0,0.26)" : "rgba(237,161,0,0.14)"; ctx.fill();
    ctx.strokeStyle = "#c98500"; ctx.lineWidth = 1.5 * devicePixelRatio; ctx.stroke();

    const ovl = overlayActive();
    if (ovl && !flowEv()) drawOverlay(EV[st.sel]);

    // picked player's trail (last 10 s, truth positions)
    if (st.picked != null) {
      const j0 = frameAt(st.t - 10);
      ctx.beginPath(); let started = false;
      for (let j = j0; j <= i; j++) {
        const p = pos(j, st.picked); if (!p) continue;
        started ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1])); started = true;
      }
      ctx.strokeStyle = "rgba(11,11,11,0.55)"; ctx.lineWidth = 2.5 * devicePixelRatio; ctx.setLineDash([5, 4]); ctx.stroke(); ctx.setLineDash([]);
    }

    const r = 10 * devicePixelRatio;
    const fe = flowEv();
    for (let s = 0; s < NS; s++) {
      const inside = inCam(i, s);
      if (fe) { // flowchart mode: everyone small and grey; the players who matter are drawn big by drawFlow
        const p = st.view === "truth" || inside ? pos(i, s) : null;
        if (p) dot(p[0], p[1], r * 0.55, "#b9b8b2", null, 0, 0.6);
        continue;
      }
      const col = TEAM[R[s].team];
      const picked = s === st.picked;
      if (st.view === "truth") {
        const p = pos(i, s); if (!p) continue;
        dot(p[0], p[1], r, col, picked ? "#0b0b0b" : "#fff", picked ? 4 : 1.5, inside ? 1 : 0.28);
        label(X(p[0]), Y(p[1]), String(R[s].jersey), "#fff", 12, "center", inside ? 1 : 0.6);
      } else {
        const stay = stayAt(s, f);
        if (inside) {
          const p = pos(i, s); if (!p) continue;
          let name = s, wrong = false;
          if (stay && stay[2] >= 0 && stay[0] <= f && f <= stay[1]) {
            const g = EV[stay[2]].v[st.ver].guess;
            name = g; wrong = g !== s;
          }
          dot(p[0], p[1], r, col, wrong ? "#d03b3b" : picked ? "#0b0b0b" : "#fff", wrong || picked ? 4 : 1.5, 1);
          label(X(p[0]), Y(p[1]), String(R[name].jersey), "#fff", 12);
          if (wrong) label(X(p[0]), Y(p[1]) - 18 * devicePixelRatio, "wrong name", "#d03b3b", 11);
        } else if (stay && stay[3] !== -9999 && stay[1] < f) {
          dot(stay[3] / 10, stay[4] / 10, r * 0.75, col, picked ? "#0b0b0b" : null, 3, 0.22);
          label(X(stay[3] / 10), Y(stay[4] / 10), String(R[s].jersey), "#0b0b0b", 10, "center", 0.45);
        }
      }
    }
    if (fe) drawFlow(fe);
    $("held-badge").hidden = !FR.held[i];
    $("clock").textContent = `${clock(st.t)}${st.t < splitT ? " · training part" : " · test part"}`;
    updateCounter();
  }

  function updateCounter() {
    let n = 0, k = 0, k3 = 0;
    for (const e of EV) { if (e.t > st.t + 1e-6) break; n++; if (e.v[st.ver].ok) k++; if (e.v.v3.ok) k3++; }
    $("counter").innerHTML = n
      ? `Re-entries so far: <b>${n}</b> · ${VNAME[st.ver]} right: <b>${k}</b> (${((100 * k) / n).toFixed(1)} %)${st.cmp && st.ver !== "v3" ? ` · V3: <b>${k3}</b> (${((100 * k3) / n).toFixed(1)} %)` : ""}`
      : `Test part starts at ${clock(splitT)}`;
  }

  // ------------------------------------------------------------------ timeline
  const sc = $("scrub"), sx = sc.getContext("2d");
  const tLo = () => ($("show-train").checked ? tMin0 : splitT);
  function tToX(t) { return ((t - tLo()) / (tMax - tLo())) * sc.width; }
  function drawScrub() {
    const W = sc.width, H = sc.height;
    sx.clearRect(0, 0, W, H);
    sx.fillStyle = "#f3f2ef"; sx.fillRect(0, 0, W, H);
    if ($("show-train").checked) { sx.fillStyle = "#e8f1fc"; sx.fillRect(0, 0, tToX(splitT), H); }
    for (const e of FILT) {
      sx.fillStyle = e.v[st.ver].ok ? "#0ca30c" : "#d03b3b";
      sx.fillRect(tToX(e.t) - 1, e.v[st.ver].ok ? H * 0.45 : H * 0.15, 2 * devicePixelRatio, H * 0.4);
    }
    sx.fillStyle = "#0b0b0b"; sx.fillRect(tToX(st.t) - 1.5, 0, 3 * devicePixelRatio, H);
  }
  function scrubTo(ev) {
    const r = sc.getBoundingClientRect();
    const t = tLo() + ((ev.clientX - r.left) / r.width) * (tMax - tLo());
    st.t = Math.max(tLo(), Math.min(tMax, t)); st.stopAt = null;
    draw(); drawScrub();
  }
  let dragging = false;
  sc.addEventListener("mousedown", (e) => { dragging = true; scrubTo(e); });
  window.addEventListener("mousemove", (e) => { if (dragging) scrubTo(e); });
  window.addEventListener("mouseup", () => { dragging = false; });

  // ------------------------------------------------------------------ player strip
  function drawStrip() {
    const c = $("strip"), g = c.getContext("2d"), W = c.width, H = c.height;
    g.clearRect(0, 0, W, H); g.fillStyle = "#f3f2ef"; g.fillRect(0, 0, W, H);
    if (st.picked == null) { g.fillStyle = "#8a8984"; g.font = `${12 * devicePixelRatio}px Segoe UI`; g.fillText("pick a player to see his stays in the camera", 8, H / 2 + 4); return; }
    const fT = (f) => (f / D.nFramesFull) * W;
    g.fillStyle = "#9ec5f4";
    for (const [a, b] of D.stays[st.picked]) g.fillRect(fT(a), H * 0.3, Math.max(1, fT(b) - fT(a)), H * 0.4);
    g.fillStyle = "#52514e"; g.fillRect(fT(D.splitFrame), 0, 1.5, H);
    for (const e of EV) if (e.truth === st.picked) { g.fillStyle = e.v[st.ver].ok ? "#0ca30c" : "#d03b3b"; g.fillRect(fT(e.f) - 1, 0, 3, H * 0.3); }
    const fNow = FR.f[frameAt(st.t)];
    g.fillStyle = "#0b0b0b"; g.fillRect(fT(fNow) - 1, 0, 2, H);
  }
  function listPlayerEvents() {
    const box = $("player-evs"); box.innerHTML = "";
    if (st.picked == null) return;
    for (const e of EV.filter((x) => x.truth === st.picked)) {
      const b = document.createElement("button");
      b.className = e.v[st.ver].ok ? "r" : "w";
      b.textContent = `${clock(e.t)} ${e.v[st.ver].ok ? "✓" : "✗"}`;
      b.title = `away ${f1(e.away)} s, ${RULE[e.v[st.ver].rule]}`;
      b.onclick = () => jumpTo(e.id);
      box.appendChild(b);
    }
  }

  // ------------------------------------------------------------------ short explanation (V1–V3, Advanced)
  function sentence(e, ver) {
    const d = e.v[ver], rows = cands(e, ver), P = D.params[ver];
    const row = (s) => rows.find((c) => c.slot === s);
    const pt = isRel(ver) ? "predicted point" : "exit point";
    if (ver === "v44" && (d.rule === "score" || d.rule === "group")) return decision44(e);
    let s = "";
    if (d.rule === "only") {
      s = `Only one ${TEAMNAME[e.team]} player was outside the camera: ${nm(d.guess)}. It must be him.`;
    } else if (d.rule === "qm_single") {
      const c = row(d.guess), qr = Math.min(3 + P.speed * c.away, 25);
      s = `${nm(d.guess)} left ${f1(c.away)} s ago, ${f1(c.d)} m from the entry: inside his quick-match circle of ${f1(qr)} m. Nobody else fits, so the quick match names him.`;
    } else if (d.rule === "qm_closest") {
      const fits = rows.filter((c) => c.fit).sort((a, b) => a.d - b.d);
      s = `${fits.length} players fit the quick match: ${fits.map((c) => `${nm(c.slot)} at ${f1(c.d)} m`).join(", ")}. The closest ${pt} wins: ${nm(fits[0].slot)}.`;
    } else if (d.rule === "group") {
      s = `${e.group} teammates came in on the same frame. On his own, the best answer was ${nm(d.own)}, but the group matching gave ${nm(d.own)} to another newcomer, so this one is named ${nm(d.guess)}.`;
    } else if (ver === "v1") {
      const [a, b] = rows;
      s = `The quick match did not decide, so V1 asks the heatmap only: ${nm(a.slot)} ${g3(a.heat)}${b ? `, ${nm(b.slot)} ${g3(b.heat)}` : ""}. V1 says ${nm(a.slot)}.`;
    } else {
      const [a, b] = rows;
      s = `${nm(a.slot)}'s ${pt} is ${f1(a.d)} m from the entry (closeness ${f2(a.close)})${b ? `; ${nm(b.slot)}'s is ${f1(b.d)} m (closeness ${f2(b.close)})` : ""}. With his usual place in the team (w = ${f2(a.w)}), ${VNAME[ver]} says ${nm(a.slot)}.`;
    }
    return s;
  }
  function ruleName(e, ver) { const r = e.v[ver].rule; return ver === "v1" && r === "score" ? RULE_V1_SCORE : RULE[r]; }

  // the full numbers table, in Advanced
  function explain() {
    const box = $("explain");
    if (st.sel == null) { box.innerHTML = `<p class="hint">Stop at a re-entry to see the numbers.</p>`; $("vcards").innerHTML = ""; return; }
    const e = EV[st.sel], ver = st.ver, d = e.v[ver];
    const rows = cands(e, ver);
    const cols = ver === "v1"
      ? [["away s", (c) => f1(c.away)], ["dist m", (c) => f1(c.d)], ["QM circle m", (c) => (c.away != null && c.away <= 3 ? f1(c.r) : "–")], ["QM fit", (c) => (c.fit ? "✓" : "")], ["heat", (c) => g3(c.heat)], ["prob", (c) => pct(c.prob)]]
      : ver === "v44"
      ? [["away s", (c) => f1(c.away)], ["speed m/s", (c) => (c.vx == null ? "–" : f1(Math.hypot(c.vx, c.vy)))], ["dist m", (c) => f1(c.d)], ["circle r", (c) => f1(c.r)], ["close", (c) => f2(c.close)], ["rel. heat", (c) => g3(c.heat)], ["V3 (log)", (c) => (c.p ? sg(c.p.v3) : "–")], ["partners +", (c) => (c.p ? sg(c.p.add, 3) : "–")], ["total", (c) => (c.p ? sg(c.p.total) : "–")], ["QM fit", (c) => (c.fit ? "✓" : "")]]
      : [["away s", (c) => f1(c.away)], ...(ver === "v3" ? [["speed m/s", (c) => (c.vx == null ? "–" : f1(Math.hypot(c.vx, c.vy)))]] : []), ["dist m", (c) => f1(c.d)], ["circle r", (c) => f1(c.r)], ["close", (c) => f2(c.close)], [ver === "v3" ? "rel. heat" : "heat", (c) => g3(c.heat)], ["w", (c) => f2(c.w)], ["score", (c) => g3(c.score)], ["prob", (c) => pct(c.prob)], ["QM fit", (c) => (c.fit ? "✓" : "")]];
    let t = `<table class="cands"><tr><th>player</th>${cols.map(([h]) => `<th>${h}</th>`).join("")}</tr>`;
    for (const c of rows) {
      const cls = [c.slot === e.truth ? "truth" : "", c.slot === d.guess ? "guess" : "", c.slot === d.guess && !d.ok ? "wrong" : ""].join(" ");
      t += `<tr class="${cls}"><td>${nm(c.slot)}${c.slot === e.truth ? " ✔truth" : ""}</td>${cols.map(([, fn]) => `<td>${fn(c)}</td>`).join("")}</tr>`;
    }
    box.innerHTML = `<div class="rule">${VNAME[ver]} · rule used: ${ruleName(e, ver)}</div>${t}</table>
      <p class="hint">Candidates = ${TEAMNAME[e.team]} players outside the camera. close = closeness (1 = centre of his circle); heat = heatmap value at the entry; w = how much the heatmap counts; prob = scores shared out to 100 %.${ver === "v44" ? " V3 (log) nearer 0 = better; partners + = what the partner clue adds; total = V3 + partners." : ""}</p>`;
    vcards(e);
  }

  // ------------------------------------------------------------------ V4.4 flowchart mode
  // Same boxes as the presentation's flow chart. Every number comes from build_data.py (reid/v44/model.py).
  const SC = ["#7b2cbf", "#0f8b8d", "#b5651d"]; // colours of the (at most 3) candidates shown big
  const FLOW = [
    ["Player enters", "a newcomer appears"],
    ["Candidates", "same team, currently out"],
    ["Quick match", "left < 2 s and inside the circle?"],
    ["V3 score", "closeness × usual place"],
    ["Partner clue", "partners on screen vote"],
    ["Switches", "time gate · agreement · crowd"],
    ["Total", "V3 + small weight × clue"],
    ["Group naming", "several newcomers?"],
    ["Name", "the highest total wins"],
  ];
  function topCands(e) {
    let rows = cands(e, "v44").slice(0, 3);
    if (!rows.some((c) => c.slot === e.truth)) {
      const t = cands(e, "v44").find((c) => c.slot === e.truth);
      if (t) rows = rows.slice(0, Math.min(2, rows.length)).concat([t]);
    }
    return rows;
  }
  const isQM = (d) => d.rule === "only" || d.rule === "qm_single" || d.rule === "qm_closest";
  const qmR = (away) => Math.min(D.params.v44.qm_base + D.params.v44.speed * away, D.params.v44.qm_cap);
  const nmS = (s) => R[s].short;
  function decision44(e) {
    const d = e.v.v44, sw = d.sw, rows = cands(e, "v44"), top = rows[0];
    if (!sw.gateOpen) return `V3's favourite, ${nm(sw.favourite)}, left only ${f1(sw.favAway)} s ago (less than ${GATE_S} s), so the partners stay quiet and V3's evidence decides: ${nm(d.own)}.`;
    if (!sw.nearTie) return `V3 is sure enough (gap ${f2(sw.gap)} > ${sw.margin}), so the partners are not asked: ${nm(d.own)}.`;
    if (!sw.active) return `No partner is on screen near the entry, so nothing is added: ${nm(d.own)}.`;
    const flipped = d.own !== sw.v3own;
    return flipped ? `The partners flip V3's near-tie from ${nm(sw.v3own)} to ${nm(top.slot)}.` : `The partners agree with V3: ${nm(top.slot)}.`;
  }
  // voters (on-screen partners) of the shown candidates, as {p, d, votes: [[cand, vote, lift, share]]}
  function voterList(e, top) {
    const by = {};
    for (const [p, c, dd, , vote, lift, share, usual] of e.v.v44.voters || []) {
      if (!top.some((q) => q.slot === c)) continue;
      (by[p] = by[p] || { p, d: dd, votes: [] }).votes.push([c, vote, lift, share, usual]);
    }
    return Object.values(by).sort((a, b) => a.d - b.d);
  }
  function siblings(e) { return EV.filter((x) => x.f === e.f && x.team === e.team && x.id !== e.id); }

  // each step: box lines (filled with this event's numbers), one plain sentence, and whether it applies
  function flowSteps(e) {
    const d = e.v.v44, sw = d.sw, rows = cands(e, "v44"), top = topCands(e), P = D.params.v44;
    const qm = isQM(d), n = rows.length;
    const skipQM = "not needed: the quick match decided";
    const S = [];
    // 1
    S.push({ box: [clock(e.t), TEAMNAME[e.team], e.group > 1 ? `${e.group} at once` : "alone"],
      say: `A ${TEAMNAME[e.team]} player comes into the picture at ${clock(e.t)}. The system does not know who he is yet.` });
    // 2
    S.push({ box: [`${n} out:`, ...top.map((c) => nmS(c.slot)), ...(n > top.length ? [`+ ${n - top.length} more`] : [])],
      say: d.rule === "only" ? `Only one ${TEAMNAME[e.team]} player is outside the camera, so it must be him.`
        : `${n} ${TEAMNAME[e.team]} players are outside the camera, so it is one of them. The ${top.length} most likely are drawn big.` });
    // 3
    const fits = rows.filter((c) => c.fit).sort((a, b) => a.d - b.d);
    const quick = rows.filter((c) => c.away != null && c.away <= P.T).sort((a, b) => a.away - b.away);
    if (d.rule === "only") S.push({ box: ["only one: not needed"], say: "Only one candidate: no check needed.", skip: true });
    else if (fits.length) S.push({ box: ["yes", ...fits.slice(0, 2).map((c) => `${nmS(c.slot)} ${f1(c.away)} s, ${f1(c.d)} m`)],
      say: fits.length === 1
        ? `${nmS(fits[0].slot)} left ${f1(fits[0].away)} s ago and his predicted spot is ${f1(fits[0].d)} m away, inside his ${f1(qmR(fits[0].away))} m circle: quick match, done.`
        : `${fits.length} players fit the quick match; the closest, ${nmS(fits[0].slot)} (${f1(fits[0].d)} m), wins.` });
    else if (quick.length) { const c = quick[0]; S.push({ box: ["no", `${nmS(c.slot)} ${f1(c.d)} m > ${f1(qmR(c.away))} m`],
      say: `${nmS(c.slot)} left only ${f1(c.away)} s ago, but ${f1(c.d)} m away: outside his ${f1(qmR(c.away))} m circle. No quick match.` }); }
    else { const mn = Math.min(...rows.map((c) => (c.away == null ? 1e9 : c.away))); S.push({ box: ["no", `all away ${f1(mn)} s or more`],
      say: `Nobody left less than ${P.T} s ago (the quickest left ${f1(mn)} s ago), so no quick match: go to the score.` }); }
    // 4
    if (qm) S.push({ box: [skipQM], say: "Not needed: the quick match already named him.", skip: true });
    else S.push({ box: [...top.map((c) => `${nmS(c.slot)} ${c.p ? sg(c.p.v3) : "–"}`), `gap ${f2(sw.gap)} ${sw.nearTie ? "≤" : ">"} ${sw.margin}`],
      say: `V3 scores each one (closeness × usual place in the team; nearer 0 = better). ${nmS(sw.favourite)} leads by ${f2(sw.gap)}: ${sw.nearTie ? `a near-tie (≤ ${sw.margin}), so the partners may help` : `clear (more than ${sw.margin}), so the partners are not needed`}.` });
    // 5
    const vl = voterList(e, top);
    if (qm) S.push({ box: [skipQM], say: "Not needed: the quick match already named him.", skip: true });
    else if (!vl.length) S.push({ box: ["no partner on screen"], say: `No partner of these players is on screen within ${P.dist} m of the entry, so there is no clue.` });
    else {
      const best = top.filter((c) => c.p).sort((a, b) => b.p.centred - a.p.centred)[0];
      const flat = top.every((c) => !c.p || Math.abs(c.p.centred) < 0.005);
      S.push({ box: top.map((c) => `${nmS(c.slot)} ${c.p ? sg(c.p.centred) : "–"}`),
        say: `Only the candidates' structural partners vote (${vl.length} on screen near the entry, drawn big): "he usually stands next to me here". Other nearby players are grey and don't vote. ` +
          (flat ? "The votes do not separate the candidates (all 0.00)." : `Most support: ${nmS(best.slot)} (${sg(best.p.centred)}, centred so only differences count).`) });
    }
    // 6
    const adds = sw.active && sw.agree > 0 && vl.length > 0; // the clue really changes the totals
    if (qm) S.push({ box: [skipQM], say: "Not needed: the quick match already named him.", skip: true });
    else {
      const why = !sw.gateOpen ? `the time gate is off (${nmS(sw.favourite)} left only ${f1(sw.favAway)} s ago)`
        : !sw.nearTie ? "V3 is not in a near-tie" : !vl.length ? "no partner is on screen" : !(sw.agree > 0) ? "the nearest partners disagree" : "";
      const C4 = checks4(e);
      S.push({ box: C4.map((c) => `${c.n} ${c.short} ${c.mark}`),
        say: adds ? "The switches allow it: the partner clue is used." : `The partner clue adds nothing: ${why}.`, badges: true });
    }
    // 7
    if (qm) S.push({ box: [skipQM], say: "Not needed: the quick match already named him.", skip: true });
    else {
      const w = top.filter((c) => c.p).sort((a, b) => b.p.total - a.p.total)[0];
      S.push({ box: top.map((c) => `${nmS(c.slot)} ${c.p ? sg(c.p.total) : "–"}`),
        say: adds ? `Total = V3 score + weight × agreement × clue. ${nmS(w.slot)} has the highest total (${sg(w.p.total)}).`
          : `Nothing is added, so total = V3 score. ${nmS(w.slot)} is highest (${sg(w.p.total)}).` });
    }
    // 8
    if (e.group < 2) S.push({ box: ["alone: not needed"], say: "He came in alone: no group naming needed.", skip: true });
    else {
      const sib = siblings(e).map((x) => nmS(x.v.v44.guess));
      S.push({ box: [`${e.group} came in`, d.own !== d.guess ? `own ${nmS(d.own)} → ${nmS(d.guess)}` : `keeps ${nmS(d.guess)}`],
        say: `${e.group} teammates came in on the same frame, so they are named together and no name is used twice (the others: ${sib.join(", ")}). ` +
          (d.own !== d.guess ? `On his own he would be ${nmS(d.own)}; the matching gives him ${nmS(d.guess)}.` : `His own best answer, ${nmS(d.guess)}, is kept.`) });
    }
    // 9
    const v3 = e.v.v3;
    S.push({ box: [`→ ${nmS(d.guess)}`, d.ok ? "✓ right" : `✗ it was ${nmS(e.truth)}`, ...(st.cmp ? [`V3: ${nmS(v3.guess)} ${v3.ok ? "✓" : "✗"}`] : [])],
      say: `V4.4 names him ${nmS(d.guess)}. The truth is ${nmS(e.truth)}: ${d.ok ? "right" : "wrong"}.` + (st.cmp ? ` V3 said ${nmS(v3.guess)} (${v3.ok ? "right" : "wrong"}).` : "") });
    return S;
  }

  function flowEv() { // the paused re-entry the flowchart is about (V4.4 only)
    if (st.sel == null || st.playing || st.ver !== "v44") return null;
    const e = EV[st.sel];
    return Math.abs(st.t - e.t) < 0.1 ? e : null;
  }
  function headline(e) {
    const d = e.v[st.ver];
    let h = `<div class="hl">${clock(e.t)} · ${TEAMNAME[e.team]} · ${VNAME[st.ver]} said ${nmS(d.guess)} <span class="${d.ok ? "ok" : "bad"}">${d.ok ? "✓" : "✗"}</span></div>`;
    if (!d.ok) h += `<div class="hl2">It was ${nmS(e.truth)}.</div>`;
    if (st.cmp && st.ver !== "v3") h += `<div class="hl2 cmp">V3 said ${nmS(e.v.v3.guess)} <span class="${e.v.v3.ok ? "ok" : "bad"}">${e.v.v3.ok ? "✓" : "✗"}</span></div>`;
    return h;
  }
  // the 4 checks of "when do partners get a say?", in order; checks after the one that stops are not reached
  function checks4(e) {
    const sw = e.v.v44.sw, n3 = sw.near3 || [];
    const pts = n3.map(([p, d, pt, best, lift, vote, nv]) => (pt >= 0 ? `${nmS(p)} → ${nmS(pt)}${lift != null ? ` (${lift.toFixed(2)}×)` : ""}`
      : `${nmS(p)} no opinion${lift != null && lift <= 1 ? ` (${lift.toFixed(2)} < 1)` : ""}`));
    const agTxt = sw.agree >= 1 ? "3 of 3 agree: full push" : sw.agree > 0 ? "2 of 3 agree: half push" : n3.length ? "no agreement: no push" : "no partner on screen: no push";
    const out = [
      { n: "1", short: "gate", title: "Time gate", ok: sw.gateOpen, why: `${nmS(sw.favourite)} (V3's favourite) left ${f1(sw.favAway)} s ago (${sw.gateOpen ? "≥" : "<"} ${GATE_S} s)${sw.gateOpen ? "" : ": V3 decides alone"}` },
      { n: "2", short: "tie", title: "Near-tie", ok: sw.nearTie, why: `V3's top two are ${f2(sw.gap)} apart (${sw.nearTie ? "≤" : ">"} ${sw.margin})${sw.nearTie ? "" : ": V3 decides alone"}` },
      { n: "3", short: "agree", title: "Agreement", ok: sw.agree > 0, why: `${pts.join(", ") || "nobody votes"} → ${agTxt}` },
      { n: "4", short: "crowd", title: "Crowd", ok: sw.crowded, crowd: true,
        why: `${sw.crowdN} players within 15 m${sw.inBox ? ", in the penalty box" : ", not in the box"} → ${sw.crowded ? `push × ${sw.crowdF}` : "full push"}` },
    ];
    let stop = false;
    for (const c of out) {
      c.reached = !stop;
      c.mark = !c.reached ? "–" : c.ok ? "✓" : "✗";
      if (!c.crowd && !c.ok) stop = true;
    }
    return out;
  }
  function checklistHtml(e) {
    const C4 = checks4(e), stop = C4.find((c) => !c.crowd && c.reached && !c.ok);
    return `<ol class="ck">${C4.map((c) => `<li class="${!c.reached ? "na" : c.ok ? "y" : "n"}"><b class="mk">${c.mark}</b> <b>${c.title}</b>: ${c.reached ? c.why : "not reached"}</li>`).join("")}</ol>
      <div class="ckres">${stop ? "→ V3 decides alone: total = V3 score" : "→ Partners add a small push: total = V3 score + push"}</div>`;
  }
  function shareTxt(lift, share, usual) {
    return `${lift == null ? "–" : lift.toFixed(2) + "×"}${share == null ? "" : ` · near him ${(100 * share).toFixed(0)} %${usual == null ? "" : ` vs usually ${(100 * usual).toFixed(0)} %`}`}`;
  }

  // the side panel: one headline, one sentence per step
  function renderStory() {
    const box = $("story"), strip = $("flow");
    const fe = flowEv();
    $("flow-badges").hidden = true;
    if (st.sel == null || !(Math.abs(st.t - EV[st.sel].t) < 6)) {
      strip.hidden = true;
      box.innerHTML = `<p class="hint big">Press play, or <b>re-entry ⏭</b>. The simulator stops at each re-entry; then press <b>Next step ▶</b> to follow the flowchart.</p>`;
      return;
    }
    const e = EV[st.sel];
    if (!fe) {
      strip.hidden = true;
      box.innerHTML = headline(e) + (st.ver === "v44" ? "" : `<p class="say">${sentence(e, st.ver)}</p><p class="hint">The flowchart is for V4.4 (Advanced → Version).</p>`);
      return;
    }
    const S = flowSteps(e), k = st.step;
    // strip under the pitch
    strip.hidden = false;
    strip.innerHTML = FLOW.map(([t, g], i) => {
      const cls = i + 1 === k ? "cur" : i + 1 < k ? "done" : "todo";
      const lines = i + 1 <= k ? S[i].box : [g];
      return `${i ? '<div class="farr">→</div>' : ""}<div class="fbox ${cls}${S[i].skip && i + 1 <= k ? " skip" : ""}" data-k="${i + 1}"><div class="ft">${t}</div>${lines.map((l) => `<div class="fl">${l}</div>`).join("")}</div>`;
    }).join("");
    for (const b of strip.querySelectorAll(".fbox")) b.onclick = () => setStep(Number(b.dataset.k));
    // side panel
    let h = headline(e);
    if (k === 0) h += `<p class="say">The players who matter are drawn big; everyone else is faded. Press <b>Next step ▶</b> (N) to go through the flowchart one box at a time.</p>`;
    else {
      h += `<div class="stitle">Step ${k} of 9 · ${FLOW[k - 1][0]}</div><p class="say">${S[k - 1].say}</p>`;
      if (k === 5 && !S[4].skip) {
        const vl = voterList(e, topCands(e)), z = e.v.v44.sw.zone;
        if (vl.length) h += `<ul class="vlist">${vl.map((v) => `<li><b>${nmS(v.p)}</b> (${f1(v.d)} m): ${v.votes.map(([c, vote, lift, share, usual]) => `for <span style="color:${SC[topCands(e).findIndex((q) => q.slot === c)]}">${nmS(c)}</span> ${shareTxt(lift, share, usual)}`).join("; ")}</li>`).join("")}</ul>
          <p class="hint">Only these partners vote (V4.4: each candidate's structural partners; in V5: his zone partners). Company table for the entry's zone (column ${z[0]} of ${z[2]}, row ${z[1]} of ${z[3]}). For example "near him 90 % vs usually 80 %" ≈ 1.1×: often near him, but almost as often near anyone, so a weak vote.</p>`;
      }
      if (k === 6 && S[5].badges) { h += checklistHtml(e); $("flow-badges").innerHTML = checklistHtml(e); $("flow-badges").hidden = false; }
    }
    h += `<div class="sbtns"><button id="s-prev" ${k === 0 ? "disabled" : ""}>◀ back</button>${k < 9 ? `<button id="s-next" class="stepbtn">Next step ▶</button>` : `<button id="s-again">↺ start again</button>`}</div>`;
    box.innerHTML = h;
    $("s-prev").onclick = () => setStep(k - 1);
    if ($("s-next")) $("s-next").onclick = () => setStep(k + 1);
    if ($("s-again")) $("s-again").onclick = () => setStep(0);
  }
  function refreshSide() { renderStory(); explain(); syncStrip(); }
  let stripShown = false;
  function syncStrip() { // the pitch must be re-measured when the flowchart strip appears or goes
    const now = !$("flow").hidden;
    if (now !== stripShown) { stripShown = now; requestAnimationFrame(resize); }
  }
  function setStep(k) { st.step = Math.max(0, Math.min(9, k)); renderStory(); syncStrip(); draw(); }

  // ------------------------------------------------------------------ flowchart drawing on the pitch
  function tag(x, y, text, color, size, align) { // bold text with a white halo, readable on a projector
    const dp = devicePixelRatio;
    ctx.font = `700 ${size * dp}px Segoe UI, sans-serif`; ctx.textAlign = align || "center"; ctx.textBaseline = "middle";
    ctx.lineWidth = 5 * dp; ctx.strokeStyle = "rgba(255,255,255,0.92)"; ctx.lineJoin = "round"; ctx.strokeText(text, x, y);
    ctx.fillStyle = color; ctx.fillText(text, x, y);
  }
  function sq(c, col, s) { ctx.fillStyle = col; ctx.fillRect(X(c.ex) - s / 2, Y(c.ey) - s / 2, s, s); ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.strokeRect(X(c.ex) - s / 2, Y(c.ey) - s / 2, s, s); }
  function drawFlow(e) {
    const d = e.v.v44, top = topCands(e), k = st.step, dp = devicePixelRatio, rows = cands(e, "v44");
    const colOf = (c) => SC[top.indexOf(c)];
    const pred = (c) => (c.px != null ? [c.px, c.py] : [c.ex, c.ey]);
    const exitTag = (c, j, extra) => tag(X(c.ex) + 12 * dp, Y(c.ey) - 16 * dp, `${nmS(c.slot)}${extra ? " " + extra : ""}`, SC[j], 18, "left");
    const runArrow = (c, j) => { const [px, py] = pred(c); if (Math.hypot(px - c.ex, py - c.ey) > 0.05) arrow(c.ex, c.ey, px, py, SC[j]); dot(px, py, 6 * dp, SC[j], "#fff", 2); };
    const voters = (withVotes) => {
      const at = Object.fromEntries((e.partners || []).map(([p, x, y]) => [p, [x, y]]));
      for (const v of voterList(e, top)) {
        const xy = at[v.p]; if (!xy) continue;
        const pos = v.votes.some((q) => q[1] > 0);
        line([xy, [e.x, e.y]], "#3d3c39", (pos ? 3.5 : 1.8) * dp, pos ? [] : [6, 5]);
        dot(xy[0], xy[1], 13 * dp, TEAM[R[v.p].team], "#0b0b0b", 3); label(X(xy[0]), Y(xy[1]), String(R[v.p].jersey), "#fff", 13);
        tag(X(xy[0]), Y(xy[1]) + 24 * dp, nmS(v.p), "#0b0b0b", 16);
        if (withVotes) v.votes.forEach(([c, vote], i) => tag(X(xy[0]), Y(xy[1]) + (44 + 19 * i) * dp, `${nmS(c)} ${sg(vote)}`, SC[top.findIndex((q) => q.slot === c)], 14));
      }
    };
    if (k === 0) { // overview: only the players who matter
      top.forEach((c, j) => {
        if (c.ex == null) return;
        const [px, py] = pred(c);
        if (c.r != null) { ctx.beginPath(); ctx.arc(X(px), Y(py), c.r * K, 0, 2 * Math.PI); ctx.strokeStyle = SC[j]; ctx.lineWidth = 2.5 * dp; ctx.stroke(); }
        runArrow(c, j); sq(c, SC[j], 14 * dp); exitTag(c, j, st.cmp && c.slot === e.v.v3.guess ? "(V3's pick)" : "");
      });
      if (d.sw.active) voters(false);
    } else if (k === 1) {
      tag(X(e.x), Y(e.y) - 34 * dp, `Who is this? (${TEAMNAME[e.team]})`, "#0b0b0b", 22);
    } else if (k === 2) {
      for (const c of rows) {
        if (c.ex == null) continue;
        const j = top.indexOf(c);
        if (j < 0) { sq(c, "#8a8984", 9 * dp); tag(X(c.ex) + 9 * dp, Y(c.ey) - 11 * dp, nmS(c.slot), "#8a8984", 13, "left"); }
      }
      top.forEach((c, j) => { if (c.ex != null) { sq(c, SC[j], 15 * dp); exitTag(c, j, c.away == null ? "" : `· out ${f1(c.away)} s`); } });
    } else if (k === 3) {
      top.forEach((c, j) => {
        if (c.ex == null) return;
        sq(c, SC[j], 14 * dp);
        if (c.away != null && c.away <= D.params.v44.T) {
          const [px, py] = pred(c), r = qmR(c.away);
          runArrow(c, j);
          ctx.beginPath(); ctx.arc(X(px), Y(py), r * K, 0, 2 * Math.PI); ctx.strokeStyle = SC[j]; ctx.lineWidth = 3 * dp; ctx.setLineDash([8, 6]); ctx.stroke(); ctx.setLineDash([]);
          exitTag(c, j, `${f1(c.away)} s ✓ · ${f1(c.d)} m ${c.fit ? "≤" : ">"} ${f1(r)} m ${c.fit ? "✓" : "✗"}`);
        } else exitTag(c, j, `left ${c.away == null ? "–" : f1(c.away)} s ago ✗ (> ${D.params.v44.T} s)`);
      });
    } else if (k === 4 || k === 7) {
      const best = Math.max(...top.map((c) => (c.p ? (k === 4 ? c.p.v3 : c.p.total) : -1e9)));
      top.forEach((c, j) => {
        if (c.ex == null) return;
        const [px, py] = pred(c);
        if (k === 4) {
          if (c.r != null) { ctx.beginPath(); ctx.arc(X(px), Y(py), c.r * K, 0, 2 * Math.PI); ctx.strokeStyle = SC[j]; ctx.lineWidth = 2.5 * dp; ctx.stroke(); }
          runArrow(c, j);
          line([[px, py], [e.x, e.y]], SC[j], 1.8 * dp, [5, 5]);
          tag((X(px) + X(e.x)) / 2, (Y(py) + Y(e.y)) / 2 - 12 * dp, `${f1(c.d)} m`, SC[j], 16);
        }
        sq(c, SC[j], 14 * dp);
        const v = c.p ? (k === 4 ? c.p.v3 : c.p.total) : null;
        exitTag(c, j, v == null ? "" : sg(v));
        if (k === 7 && v != null) { // small bar: length relative to the best total (exp of the gap)
          const L = 90 * dp * Math.exp(v - best), bx = X(c.ex) + 12 * dp, by = Y(c.ey) + 2 * dp;
          ctx.fillStyle = "#e4e3df"; ctx.fillRect(bx, by, 90 * dp, 12 * dp);
          ctx.fillStyle = SC[j]; ctx.fillRect(bx, by, L, 12 * dp);
        }
      });
    } else if (k === 5) {
      top.forEach((c, j) => { if (c.ex != null) { sq(c, SC[j], 14 * dp); exitTag(c, j, c.p ? `clue ${sg(c.p.centred)}` : ""); } });
      ctx.beginPath(); ctx.arc(X(e.x), Y(e.y), D.params.v44.dist * K, 0, 2 * Math.PI); ctx.strokeStyle = "rgba(194,37,92,0.55)"; ctx.setLineDash([6, 6]); ctx.lineWidth = 1.5 * dp; ctx.stroke(); ctx.setLineDash([]);
      voters(false); // the votes themselves are listed in the side panel
    } else if (k === 6) {
      top.forEach((c, j) => { if (c.ex != null) { sq(c, SC[j], 12 * dp); exitTag(c, j, ""); } });
    } else if (k === 8) {
      for (const x of siblings(e)) { star(x.x, x.y, 13 * dp, "#52514e"); tag(X(x.x), Y(x.y) - 26 * dp, `${nmS(x.v.v44.guess)} ${x.v.v44.ok ? "✓" : "✗"}`, "#52514e", 17); }
      if (e.group > 1) tag(X(e.x), Y(e.y) - 34 * dp, `this one: ${nmS(d.guess)}`, "#0b0b0b", 20);
    } else if (k === 9) {
      const t = rows.find((c) => c.slot === e.truth);
      if (!d.ok && t && t.ex != null) { sq(t, "#0ca30c", 15 * dp); tag(X(t.ex) + 12 * dp, Y(t.ey) - 16 * dp, `${nmS(t.slot)}: the real player`, "#0ca30c", 18, "left"); }
      tag(X(e.x), Y(e.y) - 36 * dp, `V4.4: ${nmS(d.guess)} ${d.ok ? "✓" : "✗"}`, d.ok ? "#0ca30c" : "#d03b3b", 26);
      if (st.cmp) tag(X(e.x), Y(e.y) + 36 * dp, `V3: ${nmS(e.v.v3.guess)} ${e.v.v3.ok ? "✓" : "✗"}`, VCOL.v3, 20);
    }
    star(e.x, e.y, (k === 1 ? 20 : 16) * dp, "#0b0b0b");
  }


  // ------------------------------------------------------------------ navigation
  function jumpTo(id, opts) {
    const e = EV[id];
    st.sel = id; st.playing = false; st.stopAt = null; st.step = 0;
    st.t = e.t;
    if (opts && opts.pick) { st.picked = e.truth; $("player").value = String(e.truth); listPlayerEvents(); }
    syncButtons(); draw(); drawScrub(); drawStrip(); refreshSide();
  }
  function step(dir, pred) {
    const list = FILT.filter((e) => (pred ? pred(e) : true));
    const cur = st.t;
    const e = dir > 0 ? list.find((x) => x.t > cur + 1e-3) : [...list].reverse().find((x) => x.t < cur - 1e-3);
    if (e) jumpTo(e.id);
  }

  // ------------------------------------------------------------------ playback
  let last = null;
  function advance(dt) {
    if (!st.playing) return;
    const t0 = st.t;
    let t1 = Math.min(tMax, t0 + dt * st.speed);
    if (st.stopAt != null && t0 < st.stopAt && t1 >= st.stopAt) {
      t1 = st.stopAt; st.playing = false; st.stopAt = null;
      if (st.mode === "tour" && st.sel != null) st.step = 1;
      st.t = t1; refreshSide();
    } else if ($("autopause").checked && st.mode === "full") {
      const e = FILT.find((x) => x.t > t0 && x.t <= t1);
      if (e) { t1 = e.t; st.playing = false; st.sel = e.id; st.step = 0; st.t = t1; refreshSide(); }
    }
    if (t1 >= tMax) st.playing = false;
    st.t = t1;
    const win = st.sel != null && Math.abs(st.t - EV[st.sel].t) < 6;
    if (win !== st.win) { st.win = win; renderStory(); syncStrip(); }
    syncButtons(); draw(); drawScrub(); drawStrip();
  }
  function tick(now) {
    if (last == null) last = now;
    const dt = Math.min(0.1, (now - last) / 1000); last = now;
    advance(dt);
    requestAnimationFrame(tick);
  }
  function togglePlay() { st.playing = !st.playing; st.step = 0; if (st.playing && st.t >= tMax) st.t = tLo(); syncButtons(); renderStory(); syncStrip(); draw(); }

  // ------------------------------------------------------------------ tour
  function buildTour() {
    st.tourItems = [];
    for (const b of document.querySelectorAll("#tour-kind button")) b.classList.toggle("on", b.dataset.kind === st.tourKind);
    $("tour-list-sum").textContent = st.tourKind === "v44" ? "All 6 examples + My highlights" : "All highlights + My highlights";
    if (st.tourKind === "v44") for (const x of D.tour44) st.tourItems.push({ x, id: x.event });
    else for (const h of D.highlights) {
      if (!h.events.length) st.tourItems.push({ h, k: 0, id: null });
      h.events.forEach((id, k) => st.tourItems.push({ h, k, id }));
    }
    for (const b of store.get()) st.tourItems.push({ mine: b, id: b.sel });
    const ol = $("tour-list"); ol.innerHTML = "";
    st.tourItems.forEach((it, i) => {
      if (it.mine) return;
      const li = document.createElement("li");
      if (it.x) { li.textContent = it.x.title.replace(/^\d+\. /, ""); li.onclick = () => startTour(i); ol.appendChild(li); return; }
      li.textContent = `${it.h.title}${it.h.events.length > 1 ? ` (${it.k + 1}/${it.h.events.length})` : ""}${it.id == null ? " – none found" : ""}`;
      li.onclick = () => startTour(i);
      ol.appendChild(li);
    });
    renderMyList();
  }
  function renderMyList() {
    const ul = $("my-list"); ul.innerHTML = "";
    const bms = store.get();
    if (!bms.length) { ul.innerHTML = `<li class="hint">No bookmarks yet. In Full match, press ☆ bookmark.</li>`; return; }
    bms.forEach((b, j) => {
      const li = document.createElement("li");
      li.innerHTML = `${clock(b.t)} · ${b.label} <button title="remove">✕</button>`;
      li.onclick = (ev) => {
        if (ev.target.tagName === "BUTTON") { const all = store.get(); all.splice(j, 1); store.set(all); buildTour(); return; }
        const i = st.tourItems.findIndex((it) => it.mine && it.mine.t === b.t && it.mine.label === b.label);
        startTour(i);
      };
      ul.appendChild(li);
    });
  }
  function vcards(e) {
    $("vcards").innerHTML = VERS.map((v) => {
      const d = e.v[v], rows = v === "v44" ? d.top3.map((s) => ({ slot: s, prob: null })) : cands(e, v).slice(0, 3);
      return `<div class="vcard ${d.ok ? "ok" : "bad"} ${v === st.ver ? "on" : ""}" data-v="${v}">
        <h4 style="color:${VCOL[v]}">${VNAME[v]} ${d.ok ? "✓ right" : "✗ wrong"}</h4>
        <div>says <b>${nm(d.guess)}</b></div><div class="hint">${ruleName(e, v)}</div>
        <ol>${rows.map((c) => `<li class="${c.slot === e.truth ? "ok" : ""}">${R[c.slot].short}${c.prob == null ? "" : " " + pct(c.prob)}</li>`).join("")}</ol></div>`;
    }).join("");
    for (const c of document.querySelectorAll(".vcard")) c.onclick = () => setVer(c.dataset.v);
  }
  function startTour(i) {
    if (i < 0 || i >= st.tourItems.length) return;
    st.tour = i;
    const it = st.tourItems[i];
    const total = st.tourItems.length;
    $("tour-bar").style.width = `${(100 * (i + 1)) / total}%`;
    $("tour-pos").textContent = `${i + 1} / ${total}`;
    [...$("tour-list").children].forEach((li, j) => li.classList.toggle("on", j === i));
    if (it.mine) {
      $("tour-title").textContent = `My highlight: ${it.mine.label}`;
      $("tour-narr").textContent = `Bookmarked at ${clock(it.mine.t)} (${VNAME[it.mine.ver] || ""}).`;
      if (it.mine.ver) setVer(it.mine.ver, true);
      $("vcards").innerHTML = it.id != null ? "" : "";
      if (it.id != null) vcards(EV[it.id]);
      play(it.mine.t, it.id);
      return;
    }
    if (it.x) {
      $("tour-title").textContent = it.x.title;
      $("tour-narr").textContent = it.x.narration;
      setVer("v44", true);
      if (it.id == null) { $("vcards").innerHTML = ""; st.sel = null; refreshSide(); draw(); return; }
      vcards(EV[it.id]);
      play(EV[it.id].t, it.id);
      return;
    }
    $("tour-title").textContent = `${it.h.cat}. ${it.h.title}`;
    if (it.id == null) {
      $("tour-narr").innerHTML = `<span class="missing-note">No real test event fits this category, so none is shown. ${it.h.missing || ""}</span>`;
      $("vcards").innerHTML = ""; st.sel = null; refreshSide(); draw(); return;
    }
    let narr = it.h.narration[it.k];
    if (it.h.note) narr += ` (Note: ${it.h.note})`;
    $("tour-narr").textContent = narr;
    vcards(EV[it.id]);
    play(EV[it.id].t, it.id);
  }
  function play(tStop, id) {
    const e = id != null ? EV[id] : null;
    st.sel = id; st.step = 0;
    if (e) st.picked = e.truth;
    $("player").value = st.picked == null ? "" : String(st.picked);
    st.view = "truth";
    st.t = Math.max(tMin0, tStop - 5);
    if (st.t < splitT) $("show-train").checked = true;
    st.stopAt = tStop; st.speed = 1; $("speed").value = "1"; st.playing = true;
    syncButtons(); listPlayerEvents(); refreshSide(); draw(); drawScrub(); drawStrip();
  }

  // ------------------------------------------------------------------ controls
  function setVer(v, quiet) {
    st.ver = v;
    syncButtons(); refilter(); listPlayerEvents(); draw(); drawStrip(); refreshSide();
  }
  function setMode(m) {
    st.mode = m;
    $("tour-side").hidden = m !== "tour";
    history.replaceState(null, "", "#mode=" + m + (m === "tour" && st.tourKind === "old" ? "&old=1" : ""));
    if (m === "tour") { buildTour(); startTour(st.tour || 0); }
    else { st.stopAt = null; refilter(); }
    syncButtons();
  }
  function syncButtons() {
    for (const b of document.querySelectorAll(".tab")) b.classList.toggle("on", b.dataset.mode === st.mode);
    for (const b of document.querySelectorAll("#ver-seg button")) b.classList.toggle("on", b.dataset.ver === st.ver);
    for (const b of document.querySelectorAll("#view-seg button")) b.classList.toggle("on", b.dataset.view === st.view);
    $("play").textContent = st.playing ? "⏸" : "▶";
    $("cmp-v3").checked = st.cmp;
    $("legend").textContent = flowEv()
      ? "★ = the newcomer · squares = candidates' exit points · big dots = partners on screen · grey = everyone else"
      : st.view === "truth"
      ? "Truth: every player where he really is. Bright = in the camera. Blue = Senegal, orange = Netherlands."
      : "What the system sees: numbers = the names it gave (red ring = wrong name).";
  }

  for (const b of document.querySelectorAll(".tab")) b.onclick = () => setMode(b.dataset.mode);
  for (const b of document.querySelectorAll("#ver-seg button")) b.onclick = () => setVer(b.dataset.ver);
  for (const b of document.querySelectorAll("#view-seg button")) b.onclick = () => { st.view = b.dataset.view; syncButtons(); draw(); };
  for (const id of ["ov-circles", "ov-all", "ov-heat"]) $(id).onchange = draw;
  $("cmp-v3").onchange = () => { st.cmp = $("cmp-v3").checked; updateCounter(); renderStory(); draw(); };
  for (const id of ["f-rule", "f-away", "f-ok", "f-held", "f-group", "f-v2v3"]) $(id).onchange = refilter;
  $("show-train").onchange = () => { if (!$("show-train").checked && st.t < splitT) st.t = splitT; drawScrub(); draw(); };
  $("play").onclick = togglePlay;
  $("speed").onchange = () => { st.speed = Number($("speed").value); };
  $("prev-ev").onclick = () => step(-1);
  $("next-ev").onclick = () => step(1);
  $("next-err").onclick = () => step(1, (e) => !e.v[st.ver].ok);
  $("tour-prev").onclick = () => startTour(st.tour - 1);
  $("tour-next").onclick = () => startTour(st.tour + 1);
  $("tour-replay").onclick = () => startTour(st.tour);
  for (const b of document.querySelectorAll("#tour-kind button")) b.onclick = () => { st.tourKind = b.dataset.kind; st.tour = 0; setMode("tour"); };
  $("bookmark").onclick = () => {
    const all = store.get();
    const e = st.sel != null ? EV[st.sel] : null;
    const near = e && Math.abs(e.t - st.t) < 6;
    all.push({ t: near ? e.t : st.t, sel: near ? e.id : null, ver: st.ver, label: near ? `${nm(e.truth)} re-entry (${VNAME[st.ver]} ${e.v[st.ver].ok ? "right" : "wrong"})` : `moment at ${clock(st.t)}` });
    store.set(all);
    $("bookmark").textContent = "★ saved";
    setTimeout(() => { $("bookmark").textContent = "☆ bookmark"; }, 1200);
  };
  const sel = $("player");
  R.forEach((p) => { const o = document.createElement("option"); o.value = p.slot; o.textContent = `${p.jersey} ${p.short} (${TEAMNAME[p.team]}, ${p.pos})`; sel.appendChild(o); });
  sel.onchange = () => { st.picked = sel.value === "" ? null : Number(sel.value); refilter(); listPlayerEvents(); drawStrip(); draw(); };
  cv.addEventListener("click", (ev) => { // click a player to pick him
    const r = cv.getBoundingClientRect();
    const mx = (ev.clientX - r.left) * devicePixelRatio, my = (ev.clientY - r.top) * devicePixelRatio;
    const i = frameAt(st.t); let best = null, bd = 18 * devicePixelRatio;
    for (let s = 0; s < NS; s++) { const p = pos(i, s); if (!p) continue; if (st.view === "system" && !inCam(i, s)) continue; const dd = Math.hypot(X(p[0]) - mx, Y(p[1]) - my); if (dd < bd) { bd = dd; best = s; } }
    if (best != null) { st.picked = best; sel.value = String(best); refilter(); listPlayerEvents(); drawStrip(); draw(); }
  });
  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") return;
    if (e.key === " ") { togglePlay(); e.preventDefault(); }
    else if (e.key === "ArrowRight") { st.mode === "tour" ? startTour(st.tour + 1) : step(1); e.preventDefault(); }
    else if (e.key === "ArrowLeft") { st.mode === "tour" ? startTour(st.tour - 1) : step(-1); e.preventDefault(); }
    else if (e.key === "m" || e.key === "M") step(1, (x) => !x.v[st.ver].ok);
    else if (e.key === "b" || e.key === "B") $("bookmark").click();
    else if (e.key === "1" || e.key === "2" || e.key === "3") setVer("v" + e.key);
    else if (e.key === "4") setVer("v44");
    else if ((e.key === "n" || e.key === "N") && flowEv()) setStep(st.step + 1);
    else if (e.key === "Backspace" && flowEv()) { setStep(st.step - 1); e.preventDefault(); }
    else if (e.key === "Escape" && flowEv()) setStep(0);
    else if (e.key === "t" || e.key === "T") { st.view = st.view === "truth" ? "system" : "truth"; syncButtons(); draw(); }
  });
  window.addEventListener("resize", resize);

  // debugging / checks (used by the spot checks; never changes the data)
  window.SIMCHECK = {
    accuracy: () => Object.fromEntries(VERS.map((v) => [v, +((100 * EV.filter((e) => e.v[v].ok).length) / EV.length).toFixed(1)])),
    sentence: (id, v) => sentence(EV[id], v),
    jumpTo, setVer, setMode, startTour, setStep, flowSteps: (id) => flowSteps(EV[id]), state: st,
    advance: (sec) => { for (let k = 0; k < sec * 20; k++) advance(0.05); return [st.playing, st.t, st.sel]; },
  };

  // ------------------------------------------------------------------ start
  // #mode=tour&hl=6 opens the tour on highlight category 6 (used by the page's "watch" buttons)
  function applyHash() {
    const m = /mode=(\w+)/.exec(location.hash), h = /hl=(\d+)/.exec(location.hash);
    if (m && m[1] === "tour") {
      st.tourKind = h || /old=1/.test(location.hash) ? "old" : "v44";
      st.tour = 0;
      if (h) {
        buildTour();
        const i = st.tourItems.findIndex((it) => it.h && it.h.cat === Number(h[1]) && it.id != null);
        st.tour = Math.max(0, i);
      }
      setMode("tour");
    } else setMode("full");
  }
  syncButtons(); refilter(); resize(); refreshSide();
  applyHash();
  window.addEventListener("hashchange", applyHash);
  requestAnimationFrame(tick);
})();
