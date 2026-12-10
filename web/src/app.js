import { renderArena } from "./arena.js";
import { renderArenaTable, renderLineChart, renderValueTimeline } from "./charts.js";

const state = {
  manifest: null,
  traceCache: new Map(),
  trace: null,
  activeTraceId: null,
  frameIdx: 0,
  playing: false,
  speed: 1,
  showXray: true,
  showScores: true,
  rafId: null,
  lastTickMs: 0,
  metricsTb: null,
  delaySweep: null,
  arenaEval: null,
};

const $ = (id) => document.getElementById(id);

async function fetchJson(url) {
  const res = await fetch(url, { cache: "no-store" });
  if (!res.ok) throw new Error(`HTTP ${res.status} for ${url}`);
  return res.json();
}

function setupTabs() {
  const tabs = [...document.querySelectorAll('[role="tab"]')];
  const activate = (tab, moveFocus = false) => {
    for (const t of tabs) {
      const selected = t === tab;
      t.setAttribute("aria-selected", String(selected));
      const panel = $(t.dataset.panel);
      if (panel) panel.hidden = !selected;
    }
    if (moveFocus) tab.focus();
  };

  tabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => activate(tab));
    tab.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight") {
        e.preventDefault();
        activate(tabs[(idx + 1) % tabs.length], true);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        activate(tabs[(idx - 1 + tabs.length) % tabs.length], true);
      }
    });
  });
}

function renderMatchPicker() {
  const host = $("match-picker");
  host.innerHTML = "";
  for (const item of state.manifest.traces) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `match-btn${item.id === state.activeTraceId ? " active" : ""}`;
    const outcomeTag =
      item.tag === "failure-case"
        ? `<span class="tag tag-failure">FAILURE CASE</span>`
        : item.outcome === "win"
          ? `<span class="tag tag-win">WIN</span>`
          : `<span class="tag tag-loss">${(item.outcome || "END").toUpperCase()}</span>`;
    btn.innerHTML = `
      <div class="match-btn-top">
        <span>${item.title}</span>
        ${outcomeTag}
      </div>
      <div class="match-btn-sub">${item.summary || ""}</div>
    `;
    btn.addEventListener("click", () => loadTrace(item.id));
    host.appendChild(btn);
  }
}

async function loadTrace(traceId) {
  const entry = state.manifest.traces.find((t) => t.id === traceId);
  if (!entry) return;
  stopPlayback();
  state.activeTraceId = traceId;
  renderMatchPicker();

  if (!state.traceCache.has(traceId)) {
    $("commentary-badge").textContent = "LOADING";
    $("commentary-text").textContent = `Fetching ${entry.file}…`;
    const data = await fetchJson(entry.file);
    state.traceCache.set(traceId, data);
  }

  state.trace = state.traceCache.get(traceId);
  state.frameIdx = 0;

  const meta = state.trace.meta;
  $("pill-params").textContent = `${(meta.agent.params / 1e6).toFixed(2)}M Params`;
  $("pill-macs").textContent = `${(meta.agent.macs_typical / 1e6).toFixed(2)}M MACs/step`;

  $("commentary-badge").textContent = (meta.tag || "TRACE").toUpperCase();
  $("commentary-text").textContent = meta.notes || entry.summary || meta.title;
  $("hud-ai-name").textContent = meta.agent.name;
  $("hud-opp-name").textContent = meta.opponent.name;
  $("hud-outcome").textContent = (meta.outcome || "--").toUpperCase();
  $("hud-hz").textContent = `${meta.agent.hz} Hz (k=${meta.agent.k})`;

  const slider = $("frame-slider");
  slider.max = String(Math.max(0, state.trace.frames.length - 1));
  slider.value = "0";

  renderCurrentFrame();
  renderRepresentativeIO();
}

function renderCurrentFrame() {
  if (!state.trace || !state.trace.frames.length) return;
  const frames = state.trace.frames;
  const idx = Math.max(0, Math.min(frames.length - 1, state.frameIdx));
  state.frameIdx = idx;
  const f = frames[idx];
  const g = f.g || {};
  const meta = state.trace.meta;

  // HUD
  const aiMax = Math.max(1, g.own_max_hp || 1000);
  const oppMax = Math.max(1, g.other_max_hp || 1000);
  $("hud-ai-hp").textContent = `${g.own_hp ?? "--"} / ${g.own_max_hp ?? "--"} HP`;
  $("hud-opp-hp").textContent = `${g.other_hp ?? "--"} / ${g.other_max_hp ?? "--"} HP`;
  $("bar-ai-hp").style.inlineSize = `${Math.max(0, Math.min(100, ((g.own_hp || 0) / aiMax) * 100))}%`;
  $("bar-opp-hp").style.inlineSize = `${Math.max(0, Math.min(100, ((g.other_hp || 0) / oppMax) * 100))}%`;
  $("hud-gauge").textContent = `${Math.round((g.gauge || 0) * 100)}%`;
  $("hud-hand-cnt").textContent = String(g.hand_left ?? 0);
  $("hud-folder-cnt").textContent = String(g.folder_left ?? 0);
  $("hud-phase").textContent = f.phase === "screen" ? "CUSTOM SCREEN" : "REAL-TIME FIGHT";
  $("hud-clock").textContent = `${(g.t ?? 0).toFixed(1)}s`;
  $("hud-turn").textContent = `Turn ${g.turn ?? 1} · Delay ${meta.agent.delay_ms}ms (${meta.agent.delay_ticks}t)`;

  // Arena Canvas
  renderArena($("arena-canvas"), f, { showXray: state.showXray, showScores: state.showScores });

  // Scrubber & Value Timeline
  $("frame-counter").textContent = `Frame ${idx + 1} / ${frames.length}`;
  $("frame-slider").value = String(idx);
  renderValueTimeline($("value-timeline"), frames, idx, (seekIdx) => {
    stopPlayback();
    state.frameIdx = seekIdx;
    renderCurrentFrame();
  });

  // Policy Decision panel
  $("chosen-action").textContent = f.action_label || "--";
  $("value-now").textContent = (f.value ?? 0).toFixed(3);
  $("legal-cnt").textContent = String(f.legal_count ?? 0);
  $("policy-entropy").textContent = `H = ${(f.entropy ?? 0).toFixed(2)}`;

  const probHost = $("prob-list");
  probHost.innerHTML = "";
  for (const act of f.top_actions || []) {
    const row = document.createElement("div");
    row.className = `prob-row${act.id === f.action ? " is-chosen" : ""}`;
    row.innerHTML = `
      <span class="prob-name">${act.label}</span>
      <div class="mini-track"><div class="mini-fill" style="inline-size:${(act.p * 100).toFixed(1)}%"></div></div>
      <span class="prob-pct">${(act.p * 100).toFixed(1)}%</span>
    `;
    probHost.appendChild(row);
  }

  // Attention Pool Set Breakdown
  const attnHost = $("set-attn-bars");
  attnHost.innerHTML = "";
  const sortedSets = Object.entries(f.set_attn || {}).sort((a, b) => b[1] - a[1]);
  for (const [name, share] of sortedSets) {
    if (share < 0.004) continue;
    const row = document.createElement("div");
    row.className = "prob-row";
    row.innerHTML = `
      <span class="prob-name">${name}</span>
      <div class="mini-track"><div class="mini-fill attn-fill" style="inline-size:${Math.min(100, share * 100).toFixed(1)}%"></div></div>
      <span class="prob-pct">${(share * 100).toFixed(1)}%</span>
    `;
    attnHost.appendChild(row);
  }

  // Hand or Custom Screen Chips with 3x3 Functional Fingerprints
  const handHost = $("hand-grid");
  handHost.innerHTML = "";
  const isScreen = f.phase === "screen";
  $("hand-card-title").textContent = isScreen ? "Custom Screen Slots (Pointer Head)" : "Active Hand & Chip Fingerprints";
  $("hand-subtitle").textContent = isScreen ? `${(f.slots || []).length} slots` : `${(f.hand || []).length} queued`;

  const cards = isScreen ? (f.slots || []).filter((s) => s.slot < 10) : f.hand || [];
  if (!cards.length) {
    handHost.innerHTML = `<p class="muted" style="margin:0;">No chips queued in hand at this tick (using Buster / movement).</p>`;
  } else {
    cards.forEach((c, i) => {
      const card = document.createElement("div");
      const picked = isScreen && c.slot === f.action;
      card.className = `chip-card${picked ? " is-picked" : ""}`;
      const fpCells = (c.fp || Array(9).fill(0))
        .map((hit) => `<span class="fp-cell${hit ? " hit" : ""}"></span>`)
        .join("");
      const badge = isScreen ? `P=${Math.round((c.p || 0) * 100)}%` : `Attn ${Math.round((c.a || 0) * 100)}%`;
      card.innerHTML = `
        <div class="chip-top">
          <span>${isScreen ? `S${c.slot + 1}` : `#${i + 1}`} ${c.elem} [${c.code}]</span>
          <span class="chip-dmg">${c.dmg || 0}</span>
        </div>
        <div class="chip-bottom">
          <div class="fp-grid" title="3×3 functional hit footprint ahead of agent">${fpCells}</div>
          <span class="mono muted">${badge}</span>
        </div>
      `;
      handHost.appendChild(card);
    });
  }
}

function renderExperiments() {
  const tb = state.metricsTb;
  const kpiHost = $("exp-kpis");
  kpiHost.innerHTML = "";

  if (tb && tb.runs) {
    const runNames = Object.keys(tb.runs);
    const primary = tb.runs["exe6-base"] || tb.runs[runNames[0]];
    const lat = primary.latest || {};
    const totalDec = runNames.reduce((acc, n) => acc + (tb.runs[n].latest?.decisions || 0), 0);
    const peakElo = Math.max(...runNames.map((n) => tb.runs[n].latest?.["elo/learner"] || 0));
    const peakSps = Math.max(...runNames.map((n) => tb.runs[n].latest?.sps_decisions || 0));
    const kpis = [
      { label: "Peak League Elo", val: peakElo > 0 ? peakElo.toFixed(1) : "--", sub: `${runNames.length} training stages tracked` },
      { label: "Total RL Decisions", val: totalDec > 0 ? `${(totalDec / 1e6).toFixed(1)}M` : "--", sub: "Across Stage 1–3 on RTX 4060" },
      { label: "RTX 4060 Throughput", val: peakSps > 0 ? `${Math.round(peakSps)}/s` : "--", sub: "Headless decisions/sec (laptop GPU)" },
      { label: "Value Explained Var", val: lat["ppo/explained_variance"] ? lat["ppo/explained_variance"].toFixed(3) : "--", sub: `${primary.name} @ update ${primary.max_update}` },
      { label: "HP Curriculum", val: lat.hp_level ? `${Math.round(lat.hp_level)} HP` : "--", sub: "Weak-to-strong 250 → 1000 HP ramp" },
    ];
    for (const k of kpis) {
      const card = document.createElement("div");
      card.className = "kpi-card";
      card.innerHTML = `
        <span class="kpi-label">${k.label}</span>
        <span class="kpi-val">${k.val}</span>
        <span class="kpi-sub">${k.sub}</span>
      `;
      kpiHost.appendChild(card);
    }

    // Elo chart across runs
    const eloSeries = runNames.map((name) => ({
      label: name,
      points: tb.runs[name].series["elo/learner"] || [],
    }));
    renderLineChart($("chart-elo"), eloSeries, { xLabel: "PPO Update", yFmt: (v) => v.toFixed(0) });

    // Bot winrates for primary run
    const bots = ["still", "mover", "masher", "shooter", "dodger"];
    const botSeries = bots.map((b) => ({
      label: b,
      points: primary.series[`league/winrate_${b}`] || [],
    }));
    renderLineChart($("chart-bots"), botSeries, {
      xLabel: `PPO Update (${primary.name})`,
      yFmt: (v) => `${Math.round(v * 100)}%`,
      yMinForce: 0,
      yMaxForce: 1,
    });

    // PPO diagnostics
    const ppoSeries = [
      { label: "explained_var", points: primary.series["ppo/explained_variance"] || [], color: "#34d399" },
      { label: "judged_rate", points: primary.series.judged || [], color: "#fbbf24" },
    ];
    renderLineChart($("chart-ppo"), ppoSeries, {
      xLabel: `PPO Update (${primary.name})`,
      yFmt: (v) => v.toFixed(2),
      yMinForce: 0,
      yMaxForce: 1,
    });
  }

  // Delay sweep stress chart
  if (state.delaySweep && state.delaySweep.models) {
    const dsSeries = state.delaySweep.models.map((m) => ({
      label: m.name,
      points: m.sweep.map((r) => [r.delay_ms, r.winrate]),
    }));
    renderLineChart($("chart-delay"), dsSeries, {
      xLabel: "Reaction Delay (ms · 60 ticks = 1000ms)",
      xFmt: (v) => `${Math.round(v)}ms`,
      yFmt: (v) => `${Math.round(v * 100)}%`,
      yMinForce: 0,
      yMaxForce: 1,
      showDots: true,
    });
  }

  renderArenaTable($("arena-content"), $("arena-status"), state.arenaEval);
}

function renderRepresentativeIO() {
  if (!state.trace) return;
  const sf = state.trace.sample_io?.fight;
  const ss = state.trace.sample_io?.screen;
  const host = $("io-summary");
  host.innerHTML = "";

  if (sf) {
    const box = document.createElement("div");
    box.className = "io-box";
    box.innerHTML = `
      <strong>Fight Decision Input (t=${sf.g.t}s, delay=${sf.g.delay} ticks)</strong>
      <div class="mono">HP: AI ${sf.g.own_hp}/${sf.g.own_max_hp} vs Opp ${sf.g.other_hp}/${sf.g.other_max_hp} · Objects: ${sf.objects.length} · Hand: ${sf.hand.length} chips</div>
      <strong>Neural Policy Output</strong>
      <div class="mono">Chosen: ${sf.action_label} · Value V(s)=${sf.value} · Entropy=${sf.entropy}</div>
      <div class="mono muted">Top-3: ${(sf.top_actions || []).slice(0, 3).map((a) => `${a.label} (${(a.p * 100).toFixed(1)}%)`).join(" | ")}</div>
    `;
    host.appendChild(box);
  }

  if (ss) {
    const box = document.createElement("div");
    box.className = "io-box";
    box.innerHTML = `
      <strong>Custom Screen Input (Turn ${ss.g.turn})</strong>
      <div class="mono">12 Pointer Slots (10 chip slots + OK + Special) · Folder remaining: ${ss.g.folder_left}</div>
      <strong>Pointer Head Output</strong>
      <div class="mono">Chosen: ${ss.action_label} · Slots Attention Share: ${((ss.set_attn?.slots || 0) * 100).toFixed(1)}% · Value V(s)=${ss.value}</div>
    `;
    host.appendChild(box);
  }

  $("io-raw-json").textContent = JSON.stringify({ meta: state.trace.meta, sample_io: state.trace.sample_io }, null, 2);
}

function startPlayback() {
  if (!state.trace || state.playing) return;
  if (state.frameIdx >= state.trace.frames.length - 1) state.frameIdx = 0;
  state.playing = true;
  $("btn-play").textContent = "⏸ Pause";
  state.lastTickMs = performance.now();

  const loop = (now) => {
    if (!state.playing) return;
    const baseFps = 12; // Smooth human-readable tactical speed
    const stepMs = 1000 / (baseFps * state.speed);
    if (now - state.lastTickMs >= stepMs) {
      state.lastTickMs = now;
      if (state.frameIdx < state.trace.frames.length - 1) {
        state.frameIdx += 1;
        renderCurrentFrame();
      } else {
        stopPlayback();
        return;
      }
    }
    state.rafId = requestAnimationFrame(loop);
  };
  state.rafId = requestAnimationFrame(loop);
}

function stopPlayback() {
  state.playing = false;
  $("btn-play").textContent = "▶ Play";
  if (state.rafId) {
    cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }
}

function wireControls() {
  $("btn-play").addEventListener("click", () => (state.playing ? stopPlayback() : startPlayback()));
  $("btn-prev").addEventListener("click", () => {
    stopPlayback();
    state.frameIdx = Math.max(0, state.frameIdx - 1);
    renderCurrentFrame();
  });
  $("btn-next").addEventListener("click", () => {
    stopPlayback();
    if (state.trace) {
      state.frameIdx = Math.min(state.trace.frames.length - 1, state.frameIdx + 1);
      renderCurrentFrame();
    }
  });
  $("speed-select").addEventListener("change", (e) => {
    state.speed = Number(e.target.value) || 1;
  });
  $("toggle-xray").addEventListener("change", (e) => {
    state.showXray = e.target.checked;
    renderCurrentFrame();
  });
  $("toggle-values").addEventListener("change", (e) => {
    state.showScores = e.target.checked;
    renderCurrentFrame();
  });
  $("frame-slider").addEventListener("input", (e) => {
    stopPlayback();
    state.frameIdx = Number(e.target.value) || 0;
    renderCurrentFrame();
  });

  window.addEventListener("keydown", (e) => {
    if (e.target && ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
    if (e.code === "Space") {
      e.preventDefault();
      state.playing ? stopPlayback() : startPlayback();
    } else if (e.key === "ArrowRight") {
      stopPlayback();
      if (state.trace) {
        state.frameIdx = Math.min(state.trace.frames.length - 1, state.frameIdx + 1);
        renderCurrentFrame();
      }
    } else if (e.key === "ArrowLeft") {
      stopPlayback();
      state.frameIdx = Math.max(0, state.frameIdx - 1);
      renderCurrentFrame();
    } else if (e.key.toLowerCase() === "x") {
      state.showXray = !state.showXray;
      $("toggle-xray").checked = state.showXray;
      renderCurrentFrame();
    }
  });
}

async function init() {
  setupTabs();
  wireControls();

  state.manifest = await fetchJson("public/data/manifest.json");
  if (state.manifest.repo_url) $("repo-link").href = state.manifest.repo_url;

  const [tb, ds, arena] = await Promise.all([
    state.manifest.metrics_tb ? fetchJson(state.manifest.metrics_tb).catch(() => null) : null,
    state.manifest.delay_sweep ? fetchJson(state.manifest.delay_sweep).catch(() => null) : null,
    state.manifest.arena_eval ? fetchJson(state.manifest.arena_eval).catch(() => null) : null,
  ]);
  state.metricsTb = tb;
  state.delaySweep = ds;
  state.arenaEval = arena;
  renderExperiments();

  if (state.manifest.traces && state.manifest.traces.length > 0) {
    await loadTrace(state.manifest.traces[0].id);
  }
}

init().catch((err) => {
  $("commentary-badge").textContent = "ERROR";
  $("commentary-text").textContent = `Failed to load Studio data: ${err.message}`;
  console.error(err);
});
