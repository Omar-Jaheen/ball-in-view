/// <reference types="vite/client" />

import {
  fetchEvents,
  fetchExportRows,
  fetchExportSummary,
  fetchFrames,
  fetchMatch,
  fetchMatches,
  fetchReidOverlay,
} from "./api";
import { badgeParts, ReidIndex, tally, type ReidLabel } from "./reidOverlay";
import {
  appSide,
  camLabel,
  CheckTally,
  compare,
  nearestSourceIndex,
  recordInitials,
  type ExportRow,
  type InitialEntry,
  type ExportSlot,
} from "./exportCheck";
import {
  cameraDirectionToBall,
  cameraTriangleForBall,
  pointInTriangle,
} from "./geometry";
import { interpolateTrackingFrame, smoothDirection } from "./interpolation";
import {
  createPlaybackState,
  seekPlayback,
  setPlaybackSpeed,
  togglePlayback,
  type PlaybackState,
} from "./playback";
import type {
  MatchDetail,
  MatchEvent,
  MatchSummary,
  Point,
  TrackingFrame,
  TrackingPlayer,
} from "./types";
import "./style.css";

const app = document.querySelector<HTMLElement>("#app");
if (!app) throw new Error("App root element is missing.");

app.innerHTML = `
  <div class="shell">
    <header class="topbar">
      <a class="brand" href="#" aria-label="Ball in View home">
        <span class="brand-mark" aria-hidden="true"><i></i><i></i><i></i></span>
        <span><strong>BALL IN VIEW</strong><small>PLAYER &amp; BALL TRACKING</small></span>
      </a>
      <div class="topbar-right">
        <span class="local-pill"><span></span> LOCAL DATA</span>
        <button id="theme-toggle" class="theme-toggle" type="button" aria-label="Switch to light mode" aria-pressed="false">
          <span id="theme-toggle-icon" class="theme-toggle-icon" aria-hidden="true">☼</span><span id="theme-label">LIGHT MODE</span>
        </button>
        <span class="edition">ANALYSIS DESK&nbsp; / &nbsp;01</span>
      </div>
    </header>

    <main>
      <section class="intro">
        <div>
          <p class="eyebrow"><span class="eyebrow-line"></span> TRACKING ARCHIVE / MATCH REPLAY</p>
          <h1>Every movement,<br /><em>in the shape of the game.</em></h1>
          <p class="intro-copy">Explore match tracking frame by frame. Follow players and the ball, review key events, and study movement on the pitch.</p>
        </div>
        <div class="match-picker">
          <label for="match-select">SELECT MATCH <span id="match-count">MATCH INDEX</span></label>
          <div class="select-wrap">
            <select id="match-select" aria-label="Select a match">
              <option value="">Loading matches…</option>
            </select>
            <span class="select-chevron" aria-hidden="true">⌄</span>
          </div>
          <div class="picker-context-row">
            <p id="match-context" class="picker-context" role="status" aria-live="polite">Connecting to local match data…</p>
            <button id="retry-matches" class="retry-button" type="button" hidden>RETRY</button>
          </div>
        </div>
      </section>

      <section id="notice" class="notice" role="status" aria-live="polite" hidden></section>

      <section class="workspace" aria-label="Match visualization">
        <div class="match-heading">
          <div>
            <p class="eyebrow" id="match-date">NO MATCH LOADED</p>
            <h2 id="match-title">Choose a match to begin</h2>
            <p class="venue-line" id="venue-line">Actual tracking is loaded only after selection.</p>
          </div>
          <div class="match-state"><span class="state-light"></span><span id="load-state">AWAITING SELECTION</span></div>
        </div>

        <div class="pitch-row">
        <div class="pitch-card">
          <div class="pitch-meta">
            <div class="team-label home-label"><span id="home-swatch" class="team-swatch home-swatch"></span><span id="home-name">HOME</span><small>HOME</small></div>
            <div class="pitch-center-label"><span class="live-dot"></span><span id="pitch-caption">TRACKING FIELD · METRES</span></div>
            <div class="team-label away-label"><small>AWAY</small><span id="away-name">AWAY</span><span id="away-swatch" class="team-swatch away-swatch"></span></div>
          </div>
          <div id="pitch-stage" class="pitch-stage">
            <div class="empty-pitch">
              <span class="empty-pitch-icon">↗</span>
              <strong>THE FIELD IS YOURS</strong>
              <span>Select a match to load its real tracking stream.</span>
            </div>
          </div>
          <div class="pitch-footer">
            <span><b class="legend-ball"></b> BALL</span>
            <span><b class="legend-player home-legend"></b> HOME</span>
            <span><b class="legend-player away-legend"></b> AWAY</span>
            <span><b class="legend-glow"></b> INSIDE TRIANGLE</span>
            <span class="triangle-note">CAMERA VIEW &nbsp;·&nbsp; 60° FIELD</span>
          </div>
          <div class="reid-bar">
            <button id="reid-toggle" class="retry-button reid-toggle" type="button" aria-pressed="false">RE-ID OVERLAY · OFF</button>
            <span id="reid-status" class="reid-status" role="status" aria-live="polite" hidden></span>
          </div>
        </div>
        <aside id="export-panel" class="export-panel" aria-label="Export check">
          <div class="export-head">
            <span class="clock-label">EXPORT CHECK</span>
            <span id="export-range" class="export-range">—</span>
          </div>
          <p id="export-status" class="export-status">Select a match to look for its camera export.</p>
          <div id="export-body" hidden>
            <label class="export-label" for="export-player">PLAYER (EXPORT SLOT)</label>
            <div class="select-wrap export-select-wrap">
              <select id="export-player" aria-label="Choose an exported player"></select>
              <span class="select-chevron" aria-hidden="true">⌄</span>
            </div>
            <p class="export-frame-line">SOURCE FRAME <strong id="export-frame">—</strong> <span id="export-frame-note"></span></p>
            <table class="export-table">
              <thead><tr><th></th><th>FROM FILE</th><th>FROM APP</th><th></th></tr></thead>
              <tbody>
                <tr><th>x</th><td id="ef-x">—</td><td id="ea-x">—</td><td id="ok-pos" rowspan="2" class="export-ok">·</td></tr>
                <tr><th>y</th><td id="ef-y">—</td><td id="ea-y">—</td></tr>
                <tr><th>synthetic cam</th><td id="ef-cam">—</td><td id="ea-cam">—</td><td id="ok-cam" class="export-ok">·</td></tr>
                <tr><th>pos_source</th><td id="ef-src">—</td><td>—</td><td></td></tr>
                <tr><th>app ID</th><td id="ef-pid">—</td><td id="ea-pid">—</td><td></td></tr>
                <tr><th>time (ms)</th><td id="ef-time">—</td><td id="ea-time">—</td><td></td></tr>
                <tr class="export-initial"><th>initial ID</th><td id="ef-init-id">—</td><td id="ea-init-id">—</td><td id="ok-init-id" class="export-ok">·</td></tr>
                <tr class="export-initial"><th>initial x, y</th><td id="ef-init-pos">—</td><td id="ea-init-pos">—</td><td id="ok-init-pos" class="export-ok">·</td></tr>
              </tbody>
            </table>
            <p class="export-tally"><span id="export-tally">0 frames checked · 0 mismatches</span></p>
            <div class="export-actions">
              <button id="export-next-mismatch" class="retry-button" type="button">NEXT MISMATCH</button>
              <button id="export-reset" class="retry-button" type="button">RESET</button>
            </div>
            <p id="export-jump-note" class="export-note"></p>
            <p class="export-note">Values on the left are read from <code>exports/&lt;match&gt;/arrays.npz</code>. The app side uses the app's own geometry on the nearest un-interpolated source frame. ✓ position = within 1 cm.</p>
          </div>
        </aside>
        </div>

        <div class="playback-card">
          <div class="playback-top">
            <div class="clock-block">
              <span class="clock-label">MATCH CLOCK</span>
              <strong id="clock-time">--:--</strong>
              <span id="clock-period" class="period-tag">—</span>
            </div>
            <div class="play-controls">
              <button id="play-button" class="play-button" type="button" disabled aria-label="Play">
                <span id="play-icon" aria-hidden="true">▶</span><span id="play-label">PLAY</span>
              </button>
              <label class="speed-control">SPEED
                <select id="speed-select" aria-label="Playback speed">
                  <option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option><option value="4">4×</option>
                </select>
              </label>
            </div>
            <div class="frame-stats">
              <span class="clock-label">FRAME</span>
              <strong id="frame-number">—</strong>
              <span id="buffer-label" class="buffer-label">WAITING FOR DATA</span>
            </div>
          </div>
          <div class="timeline-wrap">
            <div class="timeline-ends"><span id="timeline-start">—</span><span id="timeline-end">—</span></div>
            <div id="event-track" class="event-track" aria-label="Match events"></div>
            <input id="timeline" class="timeline-slider" type="range" min="0" max="1" step="1" value="0" disabled aria-label="Seek match timeline" />
            <div class="timeline-caption"><span><span class="event-key"></span> ALIGNED EVENTS</span><span id="timeline-status">TRACKING TIME / VIDEO CLOCK</span></div>
          </div>
          <div class="tracking-status">
            <span id="ball-status"><i class="status-dot"></i> BALL DATA WAITING</span>
            <span id="position-count">PLAYERS —</span>
            <span id="event-count">EVENTS —</span>
            <span id="direction-status">MOVEMENT DIRECTION —</span>
          </div>
        </div>
      </section>

      <footer class="page-footer">
        <span>BALL IN VIEW <b>·</b> MATCH ANALYSIS &amp; REPLAY</span>
        <span>POSITIONS FROM SOURCE TRACKING <b>·</b> SMOOTH DISPLAY BETWEEN SAMPLES</span>
      </footer>
    </main>
  </div>
`;

const $ = <T extends HTMLElement>(id: string) => {
  const element = document.getElementById(id);
  if (!element) throw new Error(`Missing UI element: ${id}`);
  return element as T;
};

const matchSelect = $("match-select") as HTMLSelectElement;
const notice = $("notice");
const pitchStage = $("pitch-stage");
const playButton = $("play-button") as HTMLButtonElement;
const timeline = $("timeline") as HTMLInputElement;
const speedSelect = $("speed-select") as HTMLSelectElement;
const themeToggle = $("theme-toggle") as HTMLButtonElement;
const retryMatchesButton = $("retry-matches") as HTMLButtonElement;
const PLAYER_ENTRY_GLOW_MS = 3000;
const THEME_STORAGE_KEY = "world-cup-match-lab-theme";
const REID_STORAGE_KEY = "ball-in-view-reid-overlay";
const reidToggle = $("reid-toggle") as HTMLButtonElement;

type Theme = "dark" | "light";

function getInitialTheme(): Theme {
  const savedTheme = window.localStorage.getItem(THEME_STORAGE_KEY);
  if (savedTheme === "light" || savedTheme === "dark") return savedTheme;
  return window.matchMedia("(prefers-color-scheme: light)").matches
    ? "light"
    : "dark";
}

function applyTheme(theme: Theme): void {
  document.documentElement.dataset.theme = theme;
  const isLight = theme === "light";
  themeToggle.setAttribute("aria-pressed", String(isLight));
  themeToggle.setAttribute(
    "aria-label",
    `Switch to ${isLight ? "dark" : "light"} mode`,
  );
  $("theme-label").textContent = `${isLight ? "DARK" : "LIGHT"} MODE`;
  $("theme-toggle-icon").textContent = isLight ? "◐" : "☼";
  const themeColor = document.querySelector<HTMLMetaElement>(
    'meta[name="theme-color"]',
  );
  if (themeColor) themeColor.content = isLight ? "#f2f6f7" : "#101a22";
}

let matches: MatchSummary[] = [];
let detail: MatchDetail | null = null;
let events: MatchEvent[] = [];
let frames: TrackingFrame[] = [];
let frameIndex = 0;
let chunkEof = false;
let frameRequestId = 0;
let seekTimer: number | undefined;
let animationFrameId: number | undefined;
let animationLastTimestamp: number | undefined;
let playbackTimeMs = 0;
let prefetchingFrames = false;
let lastBallPosition: Point | null = null;
let lastBallDirection: Point | null = null;
let displayedCameraDirection: Point | null = null;
let directionUpdatedAt: number | null = null;
let playback: PlaybackState = createPlaybackState();
let reidIndex: ReidIndex | null = null;
let reidRequestId = 0;
let reidMessage = "Select a match to load its re-ID predictions.";
let reidEnabled = readReidPreference();

function escapeHtml(value: unknown): string {
  return String(value ?? "").replace(/[&<>"']/g, (character) => {
    const entities: Record<string, string> = {
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    };
    return entities[character] ?? character;
  });
}

function setNotice(
  message: string,
  tone: "info" | "error" | "success" = "info",
): void {
  notice.hidden = !message;
  notice.className = `notice ${tone}`;
  notice.textContent = message;
}

function clearTimer(): void {
  if (animationFrameId !== undefined)
    window.cancelAnimationFrame(animationFrameId);
  animationFrameId = undefined;
  animationLastTimestamp = undefined;
}

function setPlaying(playing: boolean): void {
  playback = { ...playback, playing };
  clearTimer();
  playButton.disabled = !detail || frames.length === 0;
  $("play-icon").textContent = playing ? "Ⅱ" : "▶";
  $("play-label").textContent = playing ? "PAUSE" : "PLAY";
  playButton.setAttribute("aria-label", playing ? "Pause" : "Play");
  if (playing) scheduleNextFrame();
}

function formatClock(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds))
    return "--:--";
  const total = Math.max(0, Math.floor(seconds));
  const minutes = Math.floor(total / 60);
  return `${String(minutes).padStart(2, "0")}:${String(total % 60).padStart(2, "0")}`;
}

function periodName(period: number | null): string {
  if (period === 1) return "1ST HALF";
  if (period === 2) return "2ND HALF";
  if (period === 3) return "EXTRA 1";
  if (period === 4) return "EXTRA 2";
  if (period === 5) return "PENALTIES";
  return period ? `PERIOD ${period}` : "—";
}

function formatDate(value: string | null): string {
  if (!value) return "MATCH DATA";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value.slice(0, 10);
  return new Intl.DateTimeFormat("en", {
    day: "2-digit",
    month: "short",
    year: "numeric",
  }).format(date);
}

function teamColor(
  team: MatchDetail["teams"][number],
  fallback: string,
): string {
  const source = team.kitColor;
  const text = team.kitTextColor;
  const brightness = (color: string) => {
    const hex = color.slice(1);
    return (
      (parseInt(hex.slice(0, 2), 16) * 299 +
        parseInt(hex.slice(2, 4), 16) * 587 +
        parseInt(hex.slice(4, 6), 16) * 114) /
      1000
    );
  };
  if (!source || !/^#[0-9a-f]{6}$/i.test(source)) return fallback;
  if (brightness(source) > 205) {
    if (text && /^#[0-9a-f]{6}$/i.test(text) && brightness(text) < 155)
      return text;
    return fallback;
  }
  return source;
}

function svgPoint(point: Point, pitch: MatchDetail["pitch"]): Point {
  const scale = 10;
  return {
    x: (point.x + pitch.length / 2) * scale,
    y: (pitch.width / 2 - point.y) * scale,
  };
}

function pitchSvg(frame: TrackingFrame, current: MatchDetail): string {
  const pitch = current.pitch;
  const width = pitch.length * 10;
  const height = pitch.width * 10;
  const homeTeam = current.teams.find((team) => team.side === "home")!;
  const awayTeam = current.teams.find((team) => team.side === "away")!;
  const homeColor = teamColor(homeTeam, "#f08c56");
  const awayColor = teamColor(awayTeam, "#55c8e8");
  const ballPosition = frame.ball ?? lastBallPosition;
  const cameraDirection = ballPosition
    ? (displayedCameraDirection ?? cameraDirectionToBall(ballPosition, pitch))
    : null;
  const triangle =
    ballPosition && cameraDirection
      ? cameraTriangleForBall(ballPosition, cameraDirection, pitch)
      : null;
  const trianglePoints = triangle
    ? triangle
        .map((point) => {
          const mapped = svgPoint(point, pitch);
          return `${mapped.x.toFixed(2)},${mapped.y.toFixed(2)}`;
        })
        .join(" ")
    : "";
  const boxWidth = Math.min(40.3, pitch.width * 0.75) * 10;
  const boxDepth = Math.min(16.5, pitch.length / 4) * 10;
  const goalBoxWidth = Math.min(18.32, pitch.width * 0.46) * 10;
  const goalBoxDepth = Math.min(5.5, pitch.length / 10) * 10;
  const boxTop = (height - boxWidth) / 2;
  const goalBoxTop = (height - goalBoxWidth) / 2;
  const spots = 11 * 10;

  const drawPlayer = (player: TrackingPlayer, color: string, side: "home" | "away"): string => {
    if (!player.position) return "";
    const selected = exportSelection !== null && exportSelection.team === side && exportSelection.jersey === player.jersey;
    const mapped = svgPoint(player.position, pitch);
    const inside = triangle
      ? pointInTriangle(player.position, triangle)
      : false;
    const timeSinceCameraEntry =
      player.cameraEntryTimeMs === null
        ? PLAYER_ENTRY_GLOW_MS
        : frame.timeMs - player.cameraEntryTimeMs;
    const entryGlowOpacity = Math.max(
      0,
      Math.min(1, 1 - timeSinceCameraEntry / PLAYER_ENTRY_GLOW_MS),
    );
    const classes = triangle
      ? inside
        ? "player-marker player-inside"
        : "player-marker player-outside"
      : "player-marker player-neutral";
    const reid = reidEnabled && reidIndex ? reidIndex.lookup(player.playerId, frame.frameIndex) : null;
    return `
      <g class="${classes}" transform="translate(${mapped.x.toFixed(2)} ${mapped.y.toFixed(2)})" style="--team-color:${color}">
        <title>${escapeHtml(player.name)} · #${escapeHtml(player.jersey)} · ID ${player.playerId} · ${inside ? "inside" : "outside"} camera range</title>
        ${entryGlowOpacity > 0 ? `<circle class="player-entry-ring" r="25" opacity="${entryGlowOpacity.toFixed(2)}"></circle>` : ""}
        ${inside ? '<circle class="player-aura" r="21"></circle>' : ""}
        ${selected ? '<circle class="player-export-ring" r="31"></circle>' : ""}
        <circle class="player-disc" r="16"></circle>
        <text class="player-number" y="0.8">${escapeHtml(player.jersey)}</text>
        ${reid ? reidBadge(player.playerId, reid) : `<rect class="player-id-badge" x="${-(26 + String(player.playerId).length * 4)}" y="-45" width="${52 + String(player.playerId).length * 8}" height="22" rx="6"></rect>
        <text class="player-id-label" y="-29">ID ${player.playerId}</text>`}
      </g>`;
  };
  const homePlayers = frame.homePlayers
    .map((player) => drawPlayer(player, homeColor, "home"))
    .join("");
  const awayPlayers = frame.awayPlayers
    .map((player) => drawPlayer(player, awayColor, "away"))
    .join("");
  const ball = frame.ball ? svgPoint(frame.ball, pitch) : null;
  const lastBall =
    !frame.ball && lastBallPosition ? svgPoint(lastBallPosition, pitch) : null;
  const centerX = width / 2;
  const centerY = height / 2;
  const homeBoxX = current.homeTeamStartLeft === false ? width - boxDepth : 0;
  const awayBoxX = current.homeTeamStartLeft === false ? 0 : width - boxDepth;
  const homeGoalX =
    current.homeTeamStartLeft === false ? width - goalBoxDepth : 0;
  const awayGoalX =
    current.homeTeamStartLeft === false ? 0 : width - goalBoxDepth;

  return `
    <svg class="pitch-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="Top-down tracking for ${escapeHtml(homeTeam.name)} versus ${escapeHtml(awayTeam.name)}">
      <defs>
        <linearGradient id="grass" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#1b674d"/><stop offset="1" stop-color="#14583f"/></linearGradient>
        <filter id="player-glow" x="-150%" y="-150%" width="400%" height="400%"><feGaussianBlur stdDeviation="3.8" result="blur"/><feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
        <filter id="ball-glow" x="-150%" y="-150%" width="400%" height="400%"><feGaussianBlur stdDeviation="4" result="blur"/><feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
      </defs>
      <rect x="0" y="0" width="${width}" height="${height}" fill="url(#grass)"/>
      ${Array.from({ length: 10 }, (_, index) => {
        const stripeWidth = width / 10;
        return `<rect class="grass-stripe ${index % 2 ? "stripe-dark" : ""}" x="${(index * stripeWidth).toFixed(2)}" y="0" width="${stripeWidth.toFixed(2)}" height="${height}"/>`;
      }).join("")}
      <g class="pitch-lines">
        <rect x="8" y="8" width="${width - 16}" height="${height - 16}" rx="2"/>
        <line x1="${centerX}" y1="8" x2="${centerX}" y2="${height - 8}"/>
        <circle cx="${centerX}" cy="${centerY}" r="91.5"/>
        <circle class="center-spot" cx="${centerX}" cy="${centerY}" r="3"/>
        <rect x="${homeBoxX}" y="${boxTop}" width="${boxDepth}" height="${boxWidth}"/>
        <rect x="${awayBoxX}" y="${boxTop}" width="${boxDepth}" height="${boxWidth}"/>
        <rect x="${homeGoalX}" y="${goalBoxTop}" width="${goalBoxDepth}" height="${goalBoxWidth}"/>
        <rect x="${awayGoalX}" y="${goalBoxTop}" width="${goalBoxDepth}" height="${goalBoxWidth}"/>
        <circle class="center-spot" cx="${current.homeTeamStartLeft === false ? width - spots : spots}" cy="${centerY}" r="3"/>
        <circle class="center-spot" cx="${current.homeTeamStartLeft === false ? spots : width - spots}" cy="${centerY}" r="3"/>
      </g>
      ${triangle ? `<polygon class="direction-triangle${frame.ball ? "" : " direction-triangle-stale"}" points="${trianglePoints}"><title>Symmetric camera view with a 60-degree field of view${frame.ball ? "" : ", held at last tracked ball position during a source gap"}</title></polygon>` : ""}
      <g class="players">${homePlayers}${awayPlayers}</g>
      ${ball ? `<g class="ball-marker" transform="translate(${ball.x.toFixed(2)} ${ball.y.toFixed(2)})"><circle class="ball-halo" r="11"/><circle class="ball-core" r="5.3"/><circle class="ball-center" r="1.5"/></g>` : ""}
      ${lastBall ? `<g class="ball-marker ball-stale" transform="translate(${lastBall.x.toFixed(2)} ${lastBall.y.toFixed(2)})"><circle class="ball-halo" r="11"/><circle class="ball-core" r="5.3"/><circle class="ball-center" r="1.5"/></g>` : ""}
    </svg>`;
}

function readReidPreference(): boolean {
  try {
    return window.localStorage.getItem(REID_STORAGE_KEY) === "on";
  } catch {
    return false;
  }
}

/** Badge "37 → #8 ✓": display ID, predicted real ID, and whether it matches the true real ID. */
function reidBadge(playerId: number, hit: ReidLabel): string {
  const parts = badgeParts(playerId, hit);
  const width = 30 + (parts.text.length + 2) * 9;
  const title = hit.label < 0
    ? `real ID not decided yet (true ${hit.truth})`
    : `predicted real ID ${hit.label} · true ${hit.truth}${hit.given ? " · known from kick-off" : ""}`;
  return `<g class="reid-badge reid-${parts.state}"><title>${escapeHtml(title)}</title>
        <rect class="player-id-badge" x="${-width / 2}" y="-45" width="${width}" height="22" rx="6"></rect>
        <text class="player-id-label" y="-29">${escapeHtml(parts.text)} <tspan class="reid-mark">${parts.mark}</tspan></text></g>`;
}

function updateReidControls(frame: TrackingFrame | null): void {
  reidToggle.textContent = `RE-ID OVERLAY · ${reidEnabled ? "ON" : "OFF"}`;
  reidToggle.setAttribute("aria-pressed", String(reidEnabled));
  const status = $("reid-status");
  status.hidden = !reidEnabled;
  if (!reidEnabled) return;
  if (!reidIndex) {
    status.textContent = reidMessage;
    return;
  }
  const data = reidIndex.data;
  const live = frame
    ? tally([...frame.homePlayers, ...frame.awayPlayers].map((player) => reidIndex!.lookup(player.playerId, frame.frameIndex)))
    : null;
  const now = live ? `IN VIEW NOW ${live.correct}/${live.inView} CORRECT · ` : "";
  status.textContent =
    `${now}${data.method.toUpperCase()} + TEAM RE-ANCHORING · CHAINED (LIVE) · TRAINED ON ${data.trainMatches.join(" + ")} · ` +
    `MATCH RE-ENTRY TOP-1 ${data.summary.top1Pct.toFixed(1)}% OF ${data.summary.reEntries.toLocaleString()}`;
}

function rerenderPaused(): void {
  if (frames.length && detail && !playback.playing) renderFrame(frames[Math.min(frameIndex, frames.length - 1)]);
  else updateReidControls(null);
}

async function loadReidOverlay(matchId: string): Promise<void> {
  const requestId = ++reidRequestId; // its own counter: seeking must not drop the overlay
  const result = await fetchReidOverlay(matchId);
  if (requestId !== reidRequestId) return;
  if (result.available) {
    reidIndex = new ReidIndex(result.data);
  } else {
    reidIndex = null;
    reidMessage = result.command
      ? `NO RE-ID PREDICTIONS FOR THIS MATCH · CREATE THEM WITH: ${result.command}`
      : result.message;
  }
  rerenderPaused();
}

function renderFrame(frame: TrackingFrame): void {
  if (!detail) return;
  if (frame.ball) lastBallPosition = frame.ball;
  if (frame.ballDirection) lastBallDirection = frame.ballDirection;
  if (frame.ball && !lastBallDirection) {
    for (
      let index = frameIndex + 1;
      index < Math.min(frames.length, frameIndex + 61);
      index += 1
    ) {
      const following = frames[index];
      if (following.ballDirection) {
        lastBallDirection = following.ballDirection;
        break;
      }
      if (!following.ball) continue;
      const dx = following.ball.x - frame.ball.x;
      const dy = following.ball.y - frame.ball.y;
      const distance = Math.hypot(dx, dy);
      if (distance > 0.08) {
        lastBallDirection = { x: dx / distance, y: dy / distance };
        break;
      }
    }
  }
  const targetDirection = frame.ball
    ? cameraDirectionToBall(frame.ball, detail.pitch)
    : null;
  if (targetDirection) {
    const now = performance.now();
    const elapsed =
      directionUpdatedAt === null
        ? 0
        : Math.min(Math.max(0, now - directionUpdatedAt), 100);
    const blend = displayedCameraDirection ? 1 - Math.exp(-elapsed / 240) : 1;
    displayedCameraDirection = displayedCameraDirection
      ? smoothDirection(displayedCameraDirection, targetDirection, blend)
      : targetDirection;
    directionUpdatedAt = now;
  }
  playbackTimeMs = frame.timeMs;
  pitchStage.innerHTML = pitchSvg(
    {
      ...frame,
      ballDirection: displayedCameraDirection ?? targetDirection,
    },
    detail,
  );
  $("clock-time").textContent = formatClock(frame.periodGameClockTime);
  $("clock-period").textContent = periodName(frame.period);
  $("frame-number").textContent =
    frame.frameNum === null ? "—" : String(frame.frameNum);
  $("buffer-label").textContent =
    `${frames.length.toLocaleString()} FRAMES BUFFERED`;
  $("ball-status").innerHTML = frame.ball
    ? '<i class="status-dot active"></i> BALL TRACKED'
    : '<i class="status-dot missing"></i> BALL UNAVAILABLE · LAST POSITION SHOWN';
  const displayedDirection = frame.ballDirection ?? lastBallDirection;
  $("direction-status").textContent = displayedDirection
    ? `MOVEMENT ${Math.round((Math.atan2(displayedDirection.y, displayedDirection.x) * 180) / Math.PI)}°`
    : "MOVEMENT DIRECTION —";
  const homeValid = frame.homePlayers.filter(
    (player) => player.position,
  ).length;
  const awayValid = frame.awayPlayers.filter(
    (player) => player.position,
  ).length;
  $("position-count").textContent =
    `PLAYERS ${homeValid + awayValid} / ${frame.homePlayers.length + frame.awayPlayers.length}`;
  playback = { ...playback, timeMs: frame.timeMs };
  if (document.activeElement !== timeline)
    timeline.value = String(frame.timeMs);
  updateTimelineProgress(frame.timeMs);
  updateExportPanel(frame.timeMs);
  updateReidControls(frame);
}

function updateTimelineProgress(timeMs: number): void {
  if (
    !detail ||
    detail.timelineStartMs === null ||
    detail.timelineEndMs === null ||
    detail.timelineEndMs <= detail.timelineStartMs
  )
    return;
  const duration = detail.timelineEndMs - detail.timelineStartMs;
  const percent =
    duration > 0
      ? Math.max(
          0,
          Math.min(100, ((timeMs - detail.timelineStartMs) / duration) * 100),
        )
      : 0;
  timeline.style.setProperty("--progress", `${percent}%`);
}

function renderEventMarkers(): void {
  const track = $("event-track");
  const current = detail;
  if (
    !current ||
    current.timelineStartMs === null ||
    current.timelineEndMs === null ||
    current.timelineEndMs <= current.timelineStartMs
  ) {
    track.innerHTML = "";
    return;
  }
  const start = current.timelineStartMs;
  const end = current.timelineEndMs;
  const span = end - start;
  const visibleEvents = events.filter(
    (event) => event.timeMs >= start && event.timeMs <= end,
  );
  track.innerHTML = visibleEvents
    .map((event) => {
      const left = ((event.timeMs - start) / span) * 100;
      const label = [event.label, event.team, event.player]
        .filter(Boolean)
        .join(" · ");
      return `<button type="button" class="event-marker" style="left:${left.toFixed(3)}%" data-time="${event.timeMs}" title="${escapeHtml(label)}" aria-label="Seek to ${escapeHtml(label)} at ${formatClock((event.timeMs - start) / 1000)}"><span></span></button>`;
    })
    .join("");
  $("event-count").textContent = `EVENTS ${visibleEvents.length}`;
  track
    .querySelectorAll<HTMLButtonElement>(".event-marker")
    .forEach((marker) => {
      marker.addEventListener(
        "click",
        () => void seekTo(Number(marker.dataset.time)),
      );
    });
}

function updateMatchHeader(match: MatchDetail): void {
  $("match-date").textContent =
    `${formatDate(match.date)}  /  MATCH ${match.id}`;
  $("match-title").textContent =
    `${match.teams[0].name}  —  ${match.teams[1].name}`;
  $("venue-line").textContent =
    match.stadium ?? "Match tracking loaded from the selected dataset.";
  $("home-name").textContent =
    match.teams[0].shortName || match.teams[0].name.toUpperCase();
  $("away-name").textContent =
    match.teams[1].shortName || match.teams[1].name.toUpperCase();
  $("home-swatch").setAttribute(
    "style",
    `--team-color:${teamColor(match.teams[0], "#f08c56")}`,
  );
  $("away-swatch").setAttribute(
    "style",
    `--team-color:${teamColor(match.teams[1], "#55c8e8")}`,
  );
  $("load-state").textContent = "TRACKING READY";
  $("pitch-caption").textContent =
    `TRACKING FIELD · ${match.pitch.length} × ${match.pitch.width} M`;

  if (
    match.timelineStartMs === null ||
    match.timelineEndMs === null ||
    match.timelineEndMs <= match.timelineStartMs
  ) {
    throw new Error(
      "Match metadata has no valid period time bounds. The timeline cannot be aligned to tracking.",
    );
  }
  timeline.min = String(match.timelineStartMs);
  timeline.max = String(match.timelineEndMs);
  timeline.step = "33.333";
  timeline.disabled = false;
  $("timeline-start").textContent = formatClock(0);
  $("timeline-end").textContent = formatClock(
    (match.timelineEndMs - match.timelineStartMs) / 1000,
  );
  $("timeline-status").textContent = "SOURCE VIDEO TIME · EVENT STARTS ALIGNED";
}

function setLoadingState(message: string): void {
  $("load-state").textContent = message.toUpperCase();
}

function showPitchMessage(title: string, message: string): void {
  pitchStage.innerHTML = `<div class="empty-pitch"><span class="empty-pitch-icon">!</span><strong>${escapeHtml(title)}</strong><span>${escapeHtml(message)}</span></div>`;
}

async function loadSelectedMatch(matchId: string): Promise<void> {
  const thisRequest = ++frameRequestId;
  clearTimer();
  playback = createPlaybackState();
  detail = null;
  frames = [];
  events = [];
  frameIndex = 0;
  chunkEof = false;
  prefetchingFrames = false;
  lastBallPosition = null;
  lastBallDirection = null;
  displayedCameraDirection = null;
  directionUpdatedAt = null;
  playButton.disabled = true;
  timeline.disabled = true;
  $("event-track").innerHTML = "";
  $("event-count").textContent = "EVENTS —";
  $("buffer-label").textContent = "LOADING SOURCE";
  resetExportPanel("Looking for a camera export…");
  reidIndex = null;
  reidMessage = "Looking for re-ID predictions…";
  updateReidControls(null);
  void loadReidOverlay(matchId);
  setNotice("");

  const summary = matches.find((match) => match.id === matchId);
  if (!summary) return;
  setLoadingState("READING MATCH METADATA");
  showPitchMessage(
    "LOADING SELECTED MATCH",
    "Opening only this match’s tracking stream.",
  );
  try {
    const match = await fetchMatch(matchId);
    if (thisRequest !== frameRequestId) return;
    if (!match.trackingAvailable) {
      throw new Error(
        `Tracking data for match ${matchId} is unavailable. Restore ${matchId}.jsonl.bz2 in the Tracking Data folder or supplied ZIP archives.`,
      );
    }
    if (match.timelineStartMs === null || match.timelineEndMs === null) {
      throw new Error(
        "The selected match has no usable timing bounds in its metadata; no timeline was guessed.",
      );
    }
    detail = match;
    void loadExportSummary(matchId, thisRequest);
    let selectedDetail = match;
    updateMatchHeader(match);
    setLoadingState("STREAMING MATCH DATA");
    const [batch, markerResult] = await Promise.all([
      fetchFrames(matchId, match.timelineStartMs, 600, 0),
      match.eventsAvailable
        ? fetchEvents(matchId)
            .then((value) => ({ value, error: null as string | null }))
            .catch((error: unknown) => ({
              value: [] as MatchEvent[],
              error:
                error instanceof Error
                  ? `Event timeline unavailable: ${error.message}`
                  : "Event timeline unavailable.",
            }))
        : Promise.resolve({
            value: [] as MatchEvent[],
            error: "No event file was found.",
          }),
    ]);
    if (thisRequest !== frameRequestId) return;
    frames = batch.frames;
    appInitials = new Map();
    appInitialsTo = recordInitials(appInitials, frames, null);
    chunkEof = batch.eof;
    if (frames.length && selectedDetail.timelineStartMs !== frames[0].timeMs) {
      // Metadata seconds are rounded; use the actual first frame as the
      // timeline origin so a seek to zero cannot skip that source frame.
      selectedDetail = { ...selectedDetail, timelineStartMs: frames[0].timeMs };
      detail = selectedDetail;
      updateMatchHeader(selectedDetail);
    }
    events = markerResult.value;
    renderEventMarkers();
    if (markerResult.error) setNotice(markerResult.error, "info");
    if (!frames.length) {
      throw new Error(
        "The selected tracking file contains no usable frames at the declared match start. Check the BZip2 JSONL file.",
      );
    }
    $("load-state").textContent = "TRACKING READY";
    $("match-context").textContent =
      `${match.teams[0].name} vs ${match.teams[1].name} · ${frames.length} actual frames buffered`;
    playback = seekPlayback(
      createPlaybackState(frames[0].timeMs),
      frames[0].timeMs,
      selectedDetail.timelineStartMs!,
      selectedDetail.timelineEndMs!,
    );
    frameIndex = 0;
    renderFrame(frames[frameIndex]);
    playButton.disabled = false;
    timeline.disabled = false;
    if (!markerResult.error) {
      setNotice(
        "Selected match loaded from the supplied tracking data. Valid positions are smoothly interpolated; tracking gaps are shown without inventing positions.",
        "success",
      );
    }
  } catch (error) {
    if (thisRequest !== frameRequestId) return;
    setLoadingState("DATA UNAVAILABLE");
    showPitchMessage(
      "MATCH DATA UNAVAILABLE",
      error instanceof Error
        ? error.message
        : "The local dataset could not be read.",
    );
    setNotice(
      error instanceof Error
        ? error.message
        : "The local dataset could not be read.",
      "error",
    );
    $("match-context").textContent =
      "Check the local data service and supplied files.";
  }
}

async function seekTo(timeMs: number): Promise<void> {
  if (!detail || !matchSelect.value) return;
  clearTimer();
  playback = { ...playback, playing: false };
  $("play-icon").textContent = "▶";
  $("play-label").textContent = "PLAY";
  playButton.setAttribute("aria-label", "Play");
  const clamped = seekPlayback(
    playback,
    timeMs,
    detail.timelineStartMs!,
    detail.timelineEndMs!,
  );
  playback = clamped;
  playbackTimeMs = clamped.timeMs;
  lastBallPosition = null;
  lastBallDirection = null;
  displayedCameraDirection = null;
  directionUpdatedAt = null;
  timeline.value = String(clamped.timeMs);
  updateTimelineProgress(clamped.timeMs);
  $("clock-time").textContent = formatClock(
    (clamped.timeMs - detail.timelineStartMs!) / 1000,
  );
  setLoadingState("SEEKING SOURCE STREAM");
  const thisRequest = ++frameRequestId;
  try {
    const batch = await fetchFrames(detail.id, clamped.timeMs, 600);
    if (thisRequest !== frameRequestId) return;
    if (!batch.frames.length) {
      throw new Error(
        "No source frame was found at or after this timeline position.",
      );
    }
    frames = batch.frames;
    frameIndex = 0;
    chunkEof = batch.eof;
    prefetchingFrames = false;
    if (appInitialsTo !== null) appInitialsTo = recordInitials(appInitials, frames, appInitialsTo);
    $("load-state").textContent = "TRACKING READY";
    renderFrame(frames[frameIndex]);
    setNotice("");
  } catch (error) {
    if (thisRequest !== frameRequestId) return;
    setLoadingState("SEEK UNAVAILABLE");
    setNotice(
      error instanceof Error
        ? error.message
        : "Could not seek in the selected tracking stream.",
      "error",
    );
  }
}

async function fetchFollowingFrames(): Promise<boolean> {
  if (!detail || !frames.length || chunkEof) return false;
  const thisRequest = frameRequestId;
  const lastFrame = frames[frames.length - 1];
  const batch = await fetchFrames(
    detail.id,
    lastFrame.timeMs,
    600,
    lastFrame.frameIndex + 1,
  );
  if (thisRequest !== frameRequestId) return false;
  if (!batch.frames.length) {
    chunkEof = true;
    return false;
  }
  frames = [...frames, ...batch.frames];
  if (appInitialsTo !== null) appInitialsTo = recordInitials(appInitials, batch.frames, appInitialsTo);
  chunkEof = batch.eof;
  return true;
}

function scheduleNextFrame(): void {
  if (!playback.playing || !frames.length || !detail) return;
  animationFrameId = window.requestAnimationFrame((timestamp) => {
    if (!playback.playing || !frames.length) return;
    const elapsed =
      animationLastTimestamp === undefined
        ? 0
        : Math.min(timestamp - animationLastTimestamp, 100);
    animationLastTimestamp = timestamp;

    const lastBufferedFrame = frames[frames.length - 1];
    if (
      frameIndex >= frames.length - 1 &&
      chunkEof &&
      playbackTimeMs >= lastBufferedFrame.timeMs
    ) {
      playbackTimeMs = lastBufferedFrame.timeMs;
      renderFrame(lastBufferedFrame);
      setPlaying(false);
      setLoadingState("END OF TRACKING");
      return;
    }

    const targetTimeMs = playbackTimeMs + elapsed * playback.speed;
    if (targetTimeMs > lastBufferedFrame.timeMs && !chunkEof) {
      playbackTimeMs = lastBufferedFrame.timeMs;
      if (!prefetchingFrames) {
        prefetchingFrames = true;
        void fetchFollowingFrames()
          .catch((error: unknown) => {
            setPlaying(false);
            setLoadingState("STREAM ERROR");
            setNotice(
              error instanceof Error
                ? error.message
                : "Could not continue reading this tracking stream.",
              "error",
            );
          })
          .finally(() => {
            prefetchingFrames = false;
          });
      }
    } else {
      playbackTimeMs = Math.min(targetTimeMs, lastBufferedFrame.timeMs);
    }

    while (
      frameIndex + 1 < frames.length &&
      frames[frameIndex + 1].timeMs <= playbackTimeMs
    ) {
      frameIndex += 1;
    }
    const current = frames[frameIndex];
    const next = frames[frameIndex + 1];
    renderFrame(
      next && playbackTimeMs > current.timeMs
        ? interpolateTrackingFrame(current, next, playbackTimeMs)
        : current,
    );

    if (frames.length - frameIndex <= 60 && !chunkEof && !prefetchingFrames) {
      prefetchingFrames = true;
      void fetchFollowingFrames()
        .catch((error: unknown) => {
          setPlaying(false);
          setLoadingState("STREAM ERROR");
          setNotice(
            error instanceof Error
              ? error.message
              : "Could not continue reading this tracking stream.",
            "error",
          );
        })
        .finally(() => {
          prefetchingFrames = false;
        });
    }
    if (playback.playing) scheduleNextFrame();
  });
}

// ---------------------------------------------------------------------------
// Export check panel: compares exports/<match>/ values with the app's own data.
// ---------------------------------------------------------------------------
const exportPlayerSelect = $("export-player") as HTMLSelectElement;
const EXPORT_BATCH = 2400;
let exportSlots: ExportSlot[] = [];
let exportSelection: ExportSlot | null = null;
let exportMatchId: string | null = null;
let exportBounds: [number, number] | null = null;
let exportRows = new Map<number, ExportRow>();
let exportFetch: Promise<void> | null = null;
let exportGeneration = 0;
const exportTally = new CheckTally();
let appInitials = new Map<string, InitialEntry>();
let appInitialsTo: number | null = null;

function updateInitialRows(): void {
  if (!exportSelection) return;
  const fileId = exportSelection.initialAppPlayerId;
  const fileX = exportSelection.initialX;
  const fileY = exportSelection.initialY;
  $("ef-init-id").textContent = fileId === null ? "—" : String(fileId);
  $("ef-init-pos").textContent = fileX === null || fileY === null ? "—" : `${fileX.toFixed(2)}, ${fileY.toFixed(2)}`;
  const app = appInitials.get(`${exportSelection.team}:${exportSelection.jersey}`);
  if (!app) {
    $("ea-init-id").textContent = "n/a (not seen from start)";
    $("ea-init-pos").textContent = "n/a";
    setOk("ok-init-id", null);
    setOk("ok-init-pos", null);
    return;
  }
  $("ea-init-id").textContent = String(app.appPlayerId);
  $("ea-init-pos").textContent = app.position ? `${app.position.x.toFixed(2)}, ${app.position.y.toFixed(2)}` : "—";
  setOk("ok-init-id", fileId === app.appPlayerId);
  setOk(
    "ok-init-pos",
    app.position && fileX !== null && fileY !== null
      ? Math.abs(app.position.x - fileX) <= 0.01 && Math.abs(app.position.y - fileY) <= 0.01
      : !app.position && fileX === null && fileY === null,
  );
}

function formatMetres(value: number | null | undefined): string {
  return value === null || value === undefined ? "—" : value.toFixed(3);
}

function setOk(id: string, ok: boolean | null): void {
  const cell = $(id);
  cell.textContent = ok === null ? "·" : ok ? "✓" : "✗";
  cell.className = `export-ok${ok === null ? "" : ok ? " is-ok" : " is-bad"}`;
}

function updateTallyText(): void {
  const tally = $("export-tally");
  tally.textContent = `${exportTally.checked.toLocaleString()} frames checked · ${exportTally.mismatches.toLocaleString()} mismatches`;
  tally.className = exportTally.mismatches ? "has-mismatch" : "";
}

function resetExportPanel(message: string, command: string | null = null): void {
  exportGeneration += 1;
  exportSlots = [];
  exportSelection = null;
  exportMatchId = null;
  exportBounds = null;
  exportRows = new Map();
  exportFetch = null;
  exportTally.reset();
  $("export-body").hidden = true;
  $("export-range").textContent = "—";
  const status = $("export-status");
  status.hidden = false;
  status.innerHTML =
    escapeHtml(message) +
    (command ? `<span class="export-command-label">Create it with:</span><code class="export-command">${escapeHtml(command)}</code>` : "");
}

function clearExportCells(note = ""): void {
  for (const id of ["ef-x", "ef-y", "ef-cam", "ef-src", "ef-pid", "ef-time", "ea-x", "ea-y", "ea-cam", "ea-pid", "ea-time"])
    $(id).textContent = "—";
  setOk("ok-pos", null);
  setOk("ok-cam", null);
  $("export-frame-note").textContent = note;
  updateInitialRows();
}

async function loadExportSummary(matchId: string, requestId: number): Promise<void> {
  const result = await fetchExportSummary(matchId);
  if (requestId !== frameRequestId) return;
  if (!result.available) {
    resetExportPanel(result.message.split(" Create it with:")[0], result.command);
    return;
  }
  exportMatchId = matchId;
  exportSlots = result.slots;
  exportBounds =
    result.firstFrameIndex === null || result.lastFrameIndex === null
      ? null
      : [result.firstFrameIndex, result.lastFrameIndex];
  const period = result.range?.period;
  $("export-range").textContent =
    `${period ? `PERIOD ${period}` : "ALL"} · FRAMES ${result.firstFrameIndex ?? "—"}–${result.lastFrameIndex ?? "—"}`;
  const groups = (["home", "away"] as const).map((team) => {
    const slots = exportSlots.filter((slot) => slot.team === team);
    if (!slots.length) return "";
    const options = slots
      .map(
        (slot) =>
          `<option value="${slot.slot}">s${slot.slot} · #${escapeHtml(slot.jersey)} ${escapeHtml(slot.name)}${slot.starter ? "" : " (sub)"}${
            slot.cameraReentries !== null ? ` · ${slot.cameraReentries} re-entries` : ""
          }</option>`,
      )
      .join("");
    return `<optgroup label="${escapeHtml(slots[0].teamName)} (${team})">${options}</optgroup>`;
  });
  exportPlayerSelect.innerHTML = `<option value="">Choose a player…</option>${groups.join("")}`;
  $("export-status").hidden = true;
  $("export-body").hidden = false;
  clearExportCells();
  updateTallyText();
}

function ensureExportRows(sourceIndex: number): Promise<void> {
  if (exportFetch) return exportFetch;
  if (!exportSelection || !exportMatchId) return Promise.resolve();
  const generation = exportGeneration;
  const slot = exportSelection.slot;
  const fromIndex = Math.max(0, sourceIndex - 200);
  exportFetch = fetchExportRows(exportMatchId, slot, fromIndex, EXPORT_BATCH)
    .then((rows) => {
      if (generation !== exportGeneration) return;
      if (exportRows.size > 20000) exportRows = new Map();
      for (const row of rows) exportRows.set(row.frameIndex, row);
    })
    .catch((error: unknown) => {
      $("export-jump-note").textContent = error instanceof Error ? error.message : "Could not read the export.";
    })
    .finally(() => {
      if (generation === exportGeneration) exportFetch = null;
    });
  return exportFetch;
}

function checkSourceFrame(index: number): {
  row: ExportRow | undefined;
  result: ReturnType<typeof compare> | null;
  app: ReturnType<typeof appSide> | null;
} {
  if (!detail || !exportSelection) return { row: undefined, result: null, app: null };
  const row = exportRows.get(frames[index].frameIndex);
  if (!row) return { row, result: null, app: null };
  const app = appSide(frames, index, exportSelection.team, exportSelection.jersey, detail.pitch);
  return { row, result: compare(row, app), app };
}

function updateExportPanel(timeMs: number): void {
  if (!exportSelection || !detail || !frames.length) return;
  const index = nearestSourceIndex(frames, frameIndex, timeMs);
  const source = frames[index];
  $("export-frame").textContent = String(source.frameIndex);
  if (exportBounds && (source.frameIndex < exportBounds[0] || source.frameIndex > exportBounds[1])) {
    clearExportCells("outside the exported range");
    return;
  }
  const { row, result, app } = checkSourceFrame(index);
  if (!row || !result || !app) {
    clearExportCells("loading export rows…");
    if (!exportFetch) void ensureExportRows(source.frameIndex).then(() => updateExportPanel(playbackTimeMs || source.timeMs));
    return;
  }
  $("export-frame-note").textContent =
    `${source.timeMs === timeMs ? "shown exactly" : "nearest source frame to the interpolated view"}${app.held ? " · camera held (ball gap)" : ""}`;
  $("ef-x").textContent = formatMetres(row.x);
  $("ef-y").textContent = formatMetres(row.y);
  $("ef-cam").textContent = row.onPitch ? row.inSyntheticCamLabel : "not on pitch";
  $("ef-src").textContent = row.posSource ?? "—";
  $("ef-pid").textContent = row.appPlayerId === null ? "—" : String(row.appPlayerId);
  $("ef-time").textContent = row.timeMs.toFixed(3);
  $("ea-x").textContent = formatMetres(app.player?.position?.x);
  $("ea-y").textContent = formatMetres(app.player?.position?.y);
  $("ea-cam").textContent = app.player
    ? app.cam === -1 && !app.ballKnown
      ? "n/a (seek into ball gap)"
      : camLabel(app.cam)
    : "not on pitch";
  $("ea-pid").textContent = app.player ? String(app.player.playerId) : "—";
  $("ea-time").textContent = source.timeMs.toFixed(3);
  setOk("ok-pos", result.positionOk);
  setOk("ok-cam", result.camOk);
  updateInitialRows();
  exportTally.record(source.frameIndex, result);
  updateTallyText();
}

async function jumpToNextMismatch(): Promise<void> {
  const note = $("export-jump-note");
  if (!exportSelection || !detail || !frames.length) return;
  setPlaying(false);
  const start = nearestSourceIndex(frames, frameIndex, playbackTimeMs) + 1;
  for (let index = start; index < frames.length; index += 1) {
    if (exportBounds && frames[index].frameIndex > exportBounds[1]) break;
    let check = checkSourceFrame(index);
    if (!check.row) {
      await ensureExportRows(frames[index].frameIndex);
      check = checkSourceFrame(index);
      if (!check.row) continue; // player absent from the export at this frame
    }
    if (check.result && (check.result.positionOk === false || check.result.camOk === false)) {
      frameIndex = index;
      playbackTimeMs = frames[index].timeMs;
      renderFrame(frames[index]);
      note.textContent = `Jumped to mismatch at source frame ${frames[index].frameIndex}.`;
      return;
    }
  }
  note.textContent = `No mismatch in the buffered source frames after this one (checked up to frame ${frames[frames.length - 1].frameIndex}).`;
}

exportPlayerSelect.addEventListener("change", () => {
  exportGeneration += 1;
  exportFetch = null;
  exportRows = new Map();
  exportTally.reset();
  updateTallyText();
  $("export-jump-note").textContent = "";
  const slot = Number(exportPlayerSelect.value);
  exportSelection = exportPlayerSelect.value === "" ? null : (exportSlots.find((item) => item.slot === slot) ?? null);
  clearExportCells();
  if (frames.length && detail && !playback.playing) renderFrame(frames[Math.min(frameIndex, frames.length - 1)]);
});

$("export-next-mismatch").addEventListener("click", () => void jumpToNextMismatch());
$("export-reset").addEventListener("click", () => {
  exportTally.reset();
  updateTallyText();
  $("export-jump-note").textContent = "";
});

matchSelect.addEventListener("change", () => {
  if (matchSelect.value) void loadSelectedMatch(matchSelect.value);
});

playButton.addEventListener("click", () => {
  if (!detail || !frames.length) return;
  playback = togglePlayback(playback);
  setPlaying(playback.playing);
});

speedSelect.addEventListener("change", () => {
  playback = setPlaybackSpeed(playback, Number(speedSelect.value));
  if (playback.playing) {
    clearTimer();
    scheduleNextFrame();
  }
});

timeline.addEventListener("input", () => {
  if (!detail) return;
  if (playback.playing) setPlaying(false);
  const timeMs = Number(timeline.value);
  playback = seekPlayback(
    playback,
    timeMs,
    detail.timelineStartMs!,
    detail.timelineEndMs!,
  );
  $("clock-time").textContent = formatClock(
    (timeMs - detail.timelineStartMs!) / 1000,
  );
  updateTimelineProgress(timeMs);
  if (seekTimer !== undefined) window.clearTimeout(seekTimer);
  seekTimer = window.setTimeout(() => void seekTo(timeMs), 180);
});

timeline.addEventListener("change", () => {
  if (!detail) return;
  if (seekTimer !== undefined) window.clearTimeout(seekTimer);
  void seekTo(Number(timeline.value));
});

themeToggle.addEventListener("click", () => {
  const nextTheme: Theme =
    document.documentElement.dataset.theme === "light" ? "dark" : "light";
  window.localStorage.setItem(THEME_STORAGE_KEY, nextTheme);
  applyTheme(nextTheme);
});

applyTheme(getInitialTheme());

reidToggle.addEventListener("click", () => {
  reidEnabled = !reidEnabled;
  try {
    window.localStorage.setItem(REID_STORAGE_KEY, reidEnabled ? "on" : "off");
  } catch {
    // storage blocked: the toggle still works for this visit
  }
  rerenderPaused();
});
updateReidControls(null);

async function boot(): Promise<void> {
  matchSelect.disabled = true;
  retryMatchesButton.hidden = true;
  $("match-context").textContent = "Connecting to local match data…";
  $("load-state").textContent = "LOADING MATCH LIST";
  setNotice("");
  try {
    matches = await fetchMatches();
    if (!matches.length) {
      setNotice(
        "No match data was found. Check the configured data folder or set SOCCER_DATA_DIR to your dataset location.",
        "error",
      );
      $("load-state").textContent = "DATA NOT FOUND";
      $("match-context").textContent =
        "No matches were returned by the local data service.";
      matchSelect.innerHTML = '<option value="">No matches available</option>';
      return;
    }
    matchSelect.innerHTML = `<option value="">Choose a match…</option>${matches
      .map((match, index) => {
        const date = match.date ? formatDate(match.date) : "DATE UNKNOWN";
        const missing = match.trackingAvailable ? "" : " · TRACKING MISSING";
        return `<option value="${escapeHtml(match.id)}">${String(index + 1).padStart(2, "0")} · ${escapeHtml(match.homeTeam)} vs ${escapeHtml(match.awayTeam)} · ${escapeHtml(date)}${missing}</option>`;
      })
      .join("")}`;
    matchSelect.disabled = false;
    const tracked = matches.filter((match) => match.trackingAvailable).length;
    $("match-count").textContent =
      `${String(matches.length).padStart(2, "0")} MATCHES`;
    $("match-context").textContent =
      `${matches.length} matches indexed · ${tracked} with tracking files`;
    $("load-state").textContent = "SELECT A MATCH";
    $("match-date").textContent = `${matches.length} MATCHES INDEXED`;
    retryMatchesButton.hidden = true;
  } catch (error) {
    $("load-state").textContent = "DATA SERVICE OFFLINE";
    matchSelect.disabled = true;
    matchSelect.innerHTML = '<option value="">Match list unavailable</option>';
    $("match-context").textContent =
      error instanceof Error ? error.message : "Cannot load match list.";
    retryMatchesButton.hidden = false;
    setNotice(
      error instanceof Error ? error.message : "Cannot load match list.",
      "error",
    );
  }
}

retryMatchesButton.addEventListener("click", () => void boot());

void boot();
