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
    mode: "full", ver: "v3", view: "system", t: splitT, playing: false, speed: 1,
    sel: null, picked: null, stopAt: null, tour: 0, tourItems: [], tourKind: "v44", step: 0, stepSel: null,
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
    if (st.step > 0 && st.stepSel === e.id && st.ver === "v44") { drawSteps(e); return; }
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
    if (ovl) drawOverlay(EV[st.sel]);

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
    for (let s = 0; s < NS; s++) {
      const inside = inCam(i, s);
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
    $("held-badge").hidden = !FR.held[i];
    $("clock").textContent = `${clock(st.t)}${st.t < splitT ? " · training part" : " · test part"}`;
    updateCounter();
  }

  function updateCounter() {
    let n = 0, k = 0;
    for (const e of EV) { if (e.t > st.t + 1e-6) break; n++; if (e.v[st.ver].ok) k++; }
    $("counter").innerHTML = n
      ? `Re-entries so far: <b>${n}</b> · ${VNAME[st.ver]} right: <b>${k}</b> (${((100 * k) / n).toFixed(1)} %)`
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

  // ------------------------------------------------------------------ explanation
  function sentence(e, ver) {
    const d = e.v[ver], rows = cands(e, ver), P = D.params[ver];
    const row = (s) => rows.find((c) => c.slot === s);
    const pt = isRel(ver) ? "predicted point" : "exit point";
    if (ver === "v44" && d.rule === "score") return decision44(e);
    let s = "";
    if (d.rule === "only") {
      s = `Only one ${TEAMNAME[e.team]} player was outside the camera: ${nm(d.guess)}. It must be him.`;
    } else if (d.rule === "qm_single") {
      const c = row(d.guess), qr = Math.min(3 + P.speed * c.away, 25);
      s = `${nm(d.guess)} left ${f1(c.away)} s ago, ${f1(c.d)} m from the entry: inside his quick-match circle of ${f1(qr)} m (3 m + ${P.speed} m/s × ${f1(c.away)} s), and he left less than ${P.T} s ago. Nobody else fits, so the quick match names him.`;
    } else if (d.rule === "qm_closest") {
      const fits = rows.filter((c) => c.fit).sort((a, b) => a.d - b.d);
      s = `${fits.length} players fit the quick match (left less than ${P.T} s ago, close to the entry): ${fits.map((c) => `${nm(c.slot)} at ${f1(c.d)} m`).join(", ")}. The closest ${pt} wins: ${nm(fits[0].slot)}.`;
    } else if (d.rule === "group") {
      s = `${e.group} teammates came in on the same frame. On his own, the best answer was ${nm(d.own)}, but the group matching gave ${nm(d.own)} to another newcomer who fits him better, so this one is named ${nm(d.guess)} (no name is used twice).`;
    } else if (ver === "v1") {
      const [a, b] = rows;
      const fits = rows.filter((c) => c.fit).length;
      s = `The quick match did not decide (${fits === 0 ? "nobody" : fits + " players"} fit${fits === 1 ? "s" : ""}). V1 then asks the heatmap only: "who is usually seen here?". ${nm(a.slot)}'s heatmap value at the entry is ${g3(a.heat)}${b ? `, ${nm(b.slot)}'s is ${g3(b.heat)}` : ""}. So V1 says ${nm(a.slot)}, whatever the distance (${nm(a.slot)} left ${f1(a.d)} m away${b ? `, ${nm(b.slot)} ${f1(b.d)} m` : ""}).`;
    } else {
      const [a, b] = rows;
      const run = isRel(ver) && a.vx != null && Math.hypot(a.vx, a.vy) > 0.5 ? ` running at ${f1(Math.hypot(a.vx, a.vy))} m/s` : "";
      s = `${nm(a.slot)} left ${a.away == null ? "(never seen)" : f1(a.away) + " s ago"}${run}; his ${pt} is ${f1(a.d)} m from the entry, ${a.d <= a.r ? "inside" : "outside"} his ${f1(a.r)} m circle, so his closeness is ${f2(a.close)}.`;
      if (b) s += ` ${nm(b.slot)}'s ${pt} is ${f1(b.d)} m away (closeness ${f2(b.close)}).`;
      const closest = rows.reduce((m, c) => ((c.close ?? -1) > (m.close ?? -1) ? c : m), rows[0]);
      const hm = isRel(ver) ? "relative heatmap (his usual place in the team)" : "heatmap (where he is usually seen)";
      if (closest.slot === a.slot) {
        s += a.w < 0.1
          ? ` The heatmap barely counts after ${f1(a.away)} s (w = ${f2(a.w)}), so distance decides: ${nm(a.slot)}.`
          : ` He is also the closest; the ${hm} counts with w = ${f2(a.w)} (${g3(a.heat)}${b ? ` vs ${g3(b.heat)}` : ""}) and does not change that: ${nm(a.slot)}.`;
      } else {
        s += ` ${nm(closest.slot)} is closer (closeness ${f2(closest.close)}), but the ${hm} tips it: ${g3(a.heat)} for ${nm(a.slot)} vs ${g3(closest.heat)} for ${nm(closest.slot)}, with weight w = ${f2(a.w)}. So: ${nm(a.slot)}.`;
      }
    }
    return s + ` Truth: ${nm(e.truth)}, so ${VNAME[ver]} is ${d.ok ? "right" : "wrong"}.`;
  }
  function ruleName(e, ver) { const r = e.v[ver].rule; return ver === "v1" && r === "score" ? RULE_V1_SCORE : RULE[r]; }

  function explain() {
    const box = $("explain");
    if (st.step > 0 && st.stepSel === st.sel && st.sel != null && st.ver === "v44") { box.innerHTML = ""; renderSteps(); return; }
    $("steps").hidden = true;
    if (st.sel == null) { box.innerHTML = `<p class="hint">Play, or use "re-entry ⏭" / "next mistake", or click a mark on the timeline. At each re-entry the decision is explained here.</p>`; return; }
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
    t += "</table>";
    const allv = VERS.map((v) => `<span class="${e.v[v].ok ? "ok" : "bad"}">${VNAME[v]}: ${nm(e.v[v].guess)} ${e.v[v].ok ? "✓" : "✗"}</span>`).join("") +
      `<span class="${e.lastSeenOk ? "ok" : "bad"}">Last seen ${e.lastSeenOk ? "✓" : "✗"}</span>`;
    box.innerHTML = `
      <h3>Re-entry at ${clock(e.t)} · ${TEAMNAME[e.team]}${e.held ? ' · <span class="badge held">frozen camera</span>' : ""}${e.group > 1 ? ` · group of ${e.group}` : ""}</h3>
      <div class="verdict">${VNAME[ver]} said ${nm(d.guess)}: <span class="${d.ok ? "ok" : "bad"}">${d.ok ? "RIGHT" : "WRONG"}</span>${d.ok ? "" : ` (it was ${nm(e.truth)})`}</div>
      <div class="rule">Rule used: ${ruleName(e, ver)}</div> <span class="hint">time away of the true player: ${f1(e.away)} s</span>
      <div class="sentence">${sentence(e, ver)}</div>
      ${ver === "v44" ? `<button id="step-open" class="stepbtn">Explain step by step ▶</button>` : `<button id="step-v44" class="stepbtn ghost">See how V4.4 decides this ▶</button>`}
      <div class="allv">${allv}</div>
      ${t}
      <p class="hint">Candidates = ${TEAMNAME[e.team]} players outside the camera, sorted by ${ver === "v1" ? "heatmap value" : ver === "v44" ? "V4.4 total" : "score"}.${ver === "v44" ? " V3 (log) = V3's score as a log (nearer 0 = better); partners + = what the partner clue adds; total = V3 + partners." : ""} close = closeness (1 = at the centre of his circle). heat = heatmap value at the entry${ver === "v3" ? ", measured relative to the team centre" : ""}. w = how much the heatmap counts. prob = score shared out so all candidates add up to 100 %.${ver !== "v1" ? " When the quick match decides, the score is not used." : ""}</p>`;
    const so = $("step-open"); if (so) so.onclick = openSteps;
    const sv = $("step-v44"); if (sv) sv.onclick = () => { setVer("v44"); openSteps(); };
  }

  // ------------------------------------------------------------------ V4.4 step by step
  // Uses only the numbers build_data.py stored from reid/v44/model.py (p44, voters, sw, spots).
  const SC = ["#7b2cbf", "#0f8b8d", "#b5651d"]; // colours of the (at most 3) candidates shown
  function topCands(e) {
    let rows = cands(e, "v44").slice(0, 3);
    if (!rows.some((c) => c.slot === e.truth)) {
      const t = cands(e, "v44").find((c) => c.slot === e.truth);
      if (t) rows = rows.slice(0, Math.min(2, rows.length)).concat([t]);
    }
    return rows;
  }
  function decision44(e) {
    const d = e.v.v44, sw = d.sw, rows = cands(e, "v44"), top = rows[0];
    if (!sw.gateOpen) return `V3's favourite, ${nm(sw.favourite)}, left only ${f1(sw.favAway)} s ago (less than ${GATE_S} s), so the time gate keeps the partners quiet: nothing is added and V3's evidence decides. V4.4 says ${nm(d.own)}.`;
    if (!sw.nearTie) return `V3 is sure enough: its gap between first and second is ${f2(sw.gap)} (more than ${sw.margin}), so the partners are not asked. V4.4 says the same as V3: ${nm(d.own)}.`;
    if (!sw.active) return `No partner of these candidates is on screen near the entry, so nothing is added. V4.4 says ${nm(d.own)}.`;
    const ups = rows.filter((c) => c.p && Math.abs(c.p.add) >= 0.005).slice(0, 3).map((c) => `${R[c.slot].short} ${sg(c.p.add, 2)}`).join(", ");
    const flipped = d.own !== sw.v3own;
    let s = `V3 had a near-tie (gap ${f2(sw.gap)} ≤ ${sw.margin}) and its favourite left ${f1(sw.favAway)} s ago, so the partners are asked. They add: ${ups || "almost nothing"}. `;
    s += flipped ? `That flips V3's answer (${nm(sw.v3own)}) to ${nm(top.slot)}, whose total is now highest (${sg(top.p.total)}).` : `V3's answer stays: ${nm(top.slot)} (total ${sg(top.p.total)}).`;
    if (d.rule === "group") s += ` Then the group matching gave this newcomer ${nm(d.guess)}.`;
    return s;
  }
  function openSteps() {
    if (st.sel == null) return;
    st.playing = false; st.stopAt = null; st.step = 1; st.stepSel = st.sel;
    st.t = EV[st.sel].t; // stay exactly on the re-entry
    syncButtons(); explain(); draw();
  }
  function closeSteps() { st.step = 0; st.stepSel = null; $("steps").hidden = true; explain(); draw(); }
  const STEPT = ["", "1 · What we know from training", "2 · What we measure now", "3 · What the partners say", "4 · Decision"];
  function badge(on, text) { return `<span class="sbadge ${on ? "on" : "off"}">${on ? "ON" : "OFF"} · ${text}</span>`; }
  function renderSteps() {
    const e = EV[st.sel], d = e.v.v44, sw = d.sw, top = topCands(e), box = $("steps");
    box.hidden = false;
    const name = (s) => R[s].short;
    const cd = (c) => `<span class="cdot" style="--c:${SC[top.indexOf(c)]}"></span>${nm(c.slot)}${c.slot === e.truth ? " ✔" : ""}`;
    let html = `<div class="shead"><h3>Re-entry at ${clock(e.t)} · ${TEAMNAME[e.team]} · step ${st.step} of 4</h3>
      <p class="snote">Showing the top ${top.length} candidates (✔ = the real player, shown only to check).</p></div>`;
    const sec = (k, body) => (k > st.step ? "" : `<div class="sstep ${k === st.step ? "cur" : "done"}"><h4>${STEPT[k]}</h4>${k === st.step ? body : ""}</div>`);
    // 1. training
    const roleRows = top.map((c) => {
      const ro = D.roles[c.slot] || {};
      const prt = [...(ro.flank || []), ...(ro.line || [])].map(name).join(", ") || "–";
      const opp = (ro.opponents || []).map(name).join(", ") || "–";
      return `<tr><td>${cd(c)}</td><td>${ro.role || "–"}</td><td>${prt}</td><td>${opp}</td></tr>`;
    }).join("");
    html += sec(1, `<table class="cands st"><tr><th>player</th><th>role (line, lane)</th><th>usual partners</th><th>direct opponents</th></tr>${roleRows}</table>
      <p class="snote">◆ on the pitch = each player's usual spot in his team's shape, placed around where his team is now (✕ = team centre). Learned from the training part only.</p>`);
    // 2. measure
    const mRows = top.map((c) => `<tr><td>${cd(c)}</td><td>${f1(c.away)}</td><td>${f1(c.d)}</td><td>${f1(c.r)}</td><td>${f2(c.close)}</td><td>${c.p ? sg(c.p.v3) : "–"}</td></tr>`).join("");
    html += sec(2, `<table class="cands st"><tr><th>player</th><th>away s</th><th>distance m</th><th>circle m</th><th>closeness</th><th>V3 score</th></tr>${mRows}</table>
      <p class="snote">Square = exit point, arrow = where his running takes him (predicted spot), circle = how far he could have got. Distance = predicted spot → entry ★. V3 score = closeness combined with his usual place in the team (a log: nearer 0 = better).</p>`);
    // 3. partners
    const vs = (d.voters || []).filter((v) => top.some((c) => c.slot === v[1]));
    const byVoter = {};
    for (const [p, c, dd, , vote] of vs) (byVoter[p] = byVoter[p] || { d: dd, list: [] }).list.push(`${name(c)} ${sg(vote)}`);
    const vlist = Object.entries(byVoter).map(([p, o]) => `<li><b>${nm(Number(p))}</b>, ${f1(o.d)} m away: ${o.list.join(" · ")}</li>`).join("") || "<li>no partner of these players is on screen near the entry</li>";
    const cRows = top.map((c) => `<tr><td>${cd(c)}</td><td>${c.p ? sg(c.p.raw) : "–"}</td><td>${c.p ? sg(c.p.centred) : "–"}</td></tr>`).join("");
    html += sec(3, `<div class="sbadges">${badge(sw.gateOpen, `time gate: ${name(sw.favourite)} left ${f1(sw.favAway)} s ago (${sw.gateOpen ? "≥" : "<"} ${GATE_S} s)`)}
      ${badge(sw.nearTie, `near-tie: V3 gap ${f2(sw.gap)} (${sw.nearTie ? "≤" : ">"} ${sw.margin})`)}
      ${badge(sw.agree > 0, `agreement ${f2(sw.agree)}`)}
      ${badge(sw.crowded, sw.crowded ? `crowded: votes × ${sw.crowdFactor}` : "crowd: not crowded")}</div>
      <ul class="vlist">${vlist}</ul>
      <table class="cands st"><tr><th>player</th><th>partner clue</th><th>centred</th></tr>${cRows}</table>
      <p class="snote">Lines = on-screen partners within ${D.params.v44.dist} m of the entry (dashed circle). Each votes "he usually stands next to me here" (+, thick line) or not (−, dashed). Centred = minus the average, so only differences between candidates count. The clue is used only when the time gate and the near-tie are both ON.</p>`);
    // 4. decision
    const qm = d.rule !== "score" && d.rule !== "group";
    const dRows = top.map((c) => `<tr class="${c.slot === d.guess ? "guess" : ""}"><td>${cd(c)}</td><td>${c.p ? sg(c.p.v3) : "–"}</td><td>${c.p ? sg(c.p.add, 3) : "–"}</td><td><b>${c.p ? sg(c.p.total) : "–"}</b></td></tr>`).join("");
    html += sec(4, `${qm ? "" : `<table class="cands st"><tr><th>player</th><th>V3 score</th><th>+ partners</th><th>= total</th></tr>${dRows}</table>`}
      <div class="verdict">V4.4 says ${nm(d.guess)}: <span class="${d.ok ? "ok" : "bad"}">${d.ok ? "✓ RIGHT" : "✗ WRONG"}</span>${d.ok ? "" : ` (it was ${nm(e.truth)})`}</div>
      <div class="sentence">${sentence(e, "v44").replace(/ Truth: .*$/, "")}</div>
      ${qm ? "" : `<p class="snote">+ partners = weight u × agreement × centred clue. The weight u grows with time away, up to ${D.params.v44.u_max}.</p>`}`);
    html += `<div class="sbtns"><button id="s-prev" ${st.step === 1 ? "disabled" : ""}>◀ back</button>${st.step < 4 ? `<button id="s-next" class="stepbtn">Next step ▶</button>` : ""}<button id="s-close">✕ close</button></div>`;
    box.innerHTML = html;
    $("s-prev").onclick = () => { st.step = Math.max(1, st.step - 1); renderSteps(); draw(); };
    if ($("s-next")) $("s-next").onclick = () => { st.step = Math.min(4, st.step + 1); renderSteps(); draw(); };
    $("s-close").onclick = closeSteps;
    box.scrollIntoView({ block: "start" }); // the side panel may be scrolled down (tour cards above)
  }
  function diamond(x, y, r, col) {
    ctx.beginPath(); ctx.moveTo(X(x), Y(y) - r); ctx.lineTo(X(x) + r, Y(y)); ctx.lineTo(X(x), Y(y) + r); ctx.lineTo(X(x) - r, Y(y)); ctx.closePath();
    ctx.fillStyle = col; ctx.fill(); ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.stroke();
  }
  function cross(x, y, col) {
    const r = 8 * devicePixelRatio;
    ctx.strokeStyle = col; ctx.lineWidth = 3 * devicePixelRatio;
    ctx.beginPath(); ctx.moveTo(X(x) - r, Y(y) - r); ctx.lineTo(X(x) + r, Y(y) + r); ctx.moveTo(X(x) + r, Y(y) - r); ctx.lineTo(X(x) - r, Y(y) + r); ctx.stroke();
  }
  function drawSteps(e) {
    const d = e.v.v44, top = topCands(e), k = st.step, dp = devicePixelRatio;
    if (k === 1) {
      if (e.centre) { cross(e.centre[0], e.centre[1], "#52514e"); label(X(e.centre[0]) + 12 * dp, Y(e.centre[1]) + 14 * dp, "team centre", "#52514e", 14, "left"); }
      top.forEach((c, j) => {
        const sp = (d.spots || []).find((q) => q[0] === c.slot); if (!sp) return;
        if (e.centre) line([e.centre, [sp[1], sp[2]]], SC[j], 2 * dp, [6, 5]);
        diamond(sp[1], sp[2], 13 * dp, SC[j]);
        label(X(sp[1]) + 16 * dp, Y(sp[2]), `${R[c.slot].jersey} ${R[c.slot].short}: usual spot`, SC[j], 15, "left");
      });
    } else if (k === 2) {
      top.forEach((c, j) => {
        if (c.ex == null) return;
        const px = c.px != null ? c.px : c.ex, py = c.px != null ? c.py : c.ey;
        if (c.r != null) { ctx.beginPath(); ctx.arc(X(px), Y(py), c.r * K, 0, 2 * Math.PI); ctx.strokeStyle = SC[j]; ctx.lineWidth = 2.5 * dp; ctx.stroke(); }
        if (Math.hypot(px - c.ex, py - c.ey) > 0.05) arrow(c.ex, c.ey, px, py, SC[j]);
        dot(px, py, 5 * dp, SC[j]);
        line([[px, py], [e.x, e.y]], SC[j], 1.5 * dp, [4, 4]);
        const s = 11 * dp; ctx.fillStyle = SC[j]; ctx.fillRect(X(c.ex) - s / 2, Y(c.ey) - s / 2, s, s);
        label(X(c.ex) + 10 * dp, Y(c.ey) - 12 * dp, `${R[c.slot].jersey}: left ${f1(c.away)} s ago`, SC[j], 15, "left");
        label((X(px) + X(e.x)) / 2, (Y(py) + Y(e.y)) / 2 - 10 * dp, `${f1(c.d)} m`, SC[j], 15);
      });
    } else if (k === 3) {
      const at = Object.fromEntries((e.partners || []).map(([p, x, y]) => [p, [x, y]]));
      ctx.beginPath(); ctx.arc(X(e.x), Y(e.y), D.params.v44.dist * K, 0, 2 * Math.PI); ctx.strokeStyle = "rgba(194,37,92,0.55)"; ctx.setLineDash([6, 6]); ctx.lineWidth = 1.5 * dp; ctx.stroke(); ctx.setLineDash([]);
      const seen = new Set();
      for (const [p, c, , , vote] of d.voters || []) {
        const j = top.findIndex((q) => q.slot === c); if (j < 0 || !at[p]) continue;
        line([at[p], [e.x, e.y]], SC[j], (vote > 0 ? 4 : 1.5) * dp, vote > 0 ? [] : [5, 5]);
      }
      for (const [p] of d.voters || []) {
        if (seen.has(p) || !at[p]) continue; seen.add(p);
        const [x, y] = at[p];
        dot(x, y, 12 * dp, TEAM[R[p].team], "#0b0b0b", 3); label(X(x), Y(y), String(R[p].jersey), "#fff", 13);
        label(X(x), Y(y) + 22 * dp, R[p].short, "#0b0b0b", 14);
      }
    } else {
      top.forEach((c, j) => { if (c.ex != null) { const s = 11 * dp; ctx.fillStyle = SC[j]; ctx.fillRect(X(c.ex) - s / 2, Y(c.ey) - s / 2, s, s); label(X(c.ex) + 10 * dp, Y(c.ey) - 12 * dp, `${R[c.slot].jersey} ${R[c.slot].short}`, SC[j], 15, "left"); } });
      label(X(e.x), Y(e.y) - 32 * dp, `V4.4: ${R[d.guess].short} ${d.ok ? "✓" : "✗"}`, d.ok ? "#0ca30c" : "#d03b3b", 24);
    }
    star(e.x, e.y, 15 * dp, "#0b0b0b");
  }


  // ------------------------------------------------------------------ navigation
  function jumpTo(id, opts) {
    const e = EV[id];
    st.sel = id; st.playing = false; st.stopAt = null; st.step = 0;
    st.t = e.t;
    if (opts && opts.pick) { st.picked = e.truth; $("player").value = String(e.truth); listPlayerEvents(); }
    syncButtons(); draw(); drawScrub(); drawStrip(); explain();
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
      explain();
    } else if ($("autopause").checked && st.mode === "full") {
      const e = FILT.find((x) => x.t > t0 && x.t <= t1);
      if (e) { t1 = e.t; st.playing = false; st.sel = e.id; explain(); }
    }
    if (t1 >= tMax) st.playing = false;
    st.t = t1;
    syncButtons(); draw(); drawScrub(); drawStrip();
  }
  function tick(now) {
    if (last == null) last = now;
    const dt = Math.min(0.1, (now - last) / 1000); last = now;
    advance(dt);
    requestAnimationFrame(tick);
  }
  function togglePlay() { st.playing = !st.playing; if (st.playing && st.step) { st.step = 0; explain(); } if (st.playing && st.t >= tMax) st.t = tLo(); syncButtons(); }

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
      if (it.id == null) { $("vcards").innerHTML = ""; st.sel = null; explain(); draw(); return; }
      vcards(EV[it.id]);
      play(EV[it.id].t, it.id);
      return;
    }
    $("tour-title").textContent = `${it.h.cat}. ${it.h.title}`;
    if (it.id == null) {
      $("tour-narr").innerHTML = `<span class="missing-note">No real test event fits this category, so none is shown. ${it.h.missing || ""}</span>`;
      $("vcards").innerHTML = ""; st.sel = null; explain(); draw(); return;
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
    $("ov-circles").checked = true; $("ov-heat").checked = true;
    st.t = Math.max(tMin0, tStop - 5);
    if (st.t < splitT) $("show-train").checked = true;
    st.stopAt = tStop; st.speed = 1; $("speed").value = "1"; st.playing = true;
    syncButtons(); listPlayerEvents(); explain(); draw(); drawScrub(); drawStrip();
  }

  // ------------------------------------------------------------------ controls
  function setVer(v, quiet) {
    st.ver = v;
    syncButtons(); refilter(); listPlayerEvents(); draw(); drawStrip(); explain();
    if (!quiet && st.mode === "tour" && st.sel != null) vcards(EV[st.sel]);
  }
  function setMode(m) {
    st.mode = m;
    $("full-side").hidden = m !== "full";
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
    $("legend").textContent = st.view === "truth"
      ? "Truth: every player at his real position; bright = inside the camera, faded = outside. Blue = Senegal, orange = Netherlands."
      : "What the system sees: players inside the camera, numbered with the name the system gave them (red ring = wrong name); faded = where an out player was last seen.";
  }

  for (const b of document.querySelectorAll(".tab")) b.onclick = () => setMode(b.dataset.mode);
  for (const b of document.querySelectorAll("#ver-seg button")) b.onclick = () => setVer(b.dataset.ver);
  for (const b of document.querySelectorAll("#view-seg button")) b.onclick = () => { st.view = b.dataset.view; syncButtons(); draw(); };
  for (const id of ["ov-circles", "ov-all", "ov-heat"]) $(id).onchange = draw;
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
    else if ((e.key === "n" || e.key === "N") && st.step && st.step < 4) $("s-next").click();
    else if (e.key === "Escape" && st.step) closeSteps();
    else if (e.key === "t" || e.key === "T") { st.view = st.view === "truth" ? "system" : "truth"; syncButtons(); draw(); }
  });
  window.addEventListener("resize", resize);

  // debugging / checks (used by the spot checks; never changes the data)
  window.SIMCHECK = {
    accuracy: () => Object.fromEntries(VERS.map((v) => [v, +((100 * EV.filter((e) => e.v[v].ok).length) / EV.length).toFixed(1)])),
    sentence: (id, v) => sentence(EV[id], v),
    jumpTo, setVer, setMode, startTour, openSteps, state: st,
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
  syncButtons(); refilter(); resize(); explain();
  applyHash();
  window.addEventListener("hashchange", applyHash);
  requestAnimationFrame(tick);
})();
