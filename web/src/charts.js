/**
 * Lightweight zero-dependency SVG charts for Value timeline, TensorBoard curves,
 * Reaction-Delay stress curves, and Bradley-Terry Elo leaderboard.
 */

const PALETTE = ["#38bdf8", "#a78bfa", "#34d399", "#fbbf24", "#fb7185", "#f97316"];

function svgEl(tag, attrs = {}, text = "") {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  if (text) el.textContent = text;
  return el;
}

/**
 * Interactive clickable Value Function timeline synced to playback frame index.
 */
export function renderValueTimeline(host, frames, currentIdx, onSeek) {
  host.innerHTML = "";
  if (!frames || frames.length === 0) return;

  const w = 800;
  const h = 76;
  const padL = 36;
  const padR = 12;
  const padT = 10;
  const padB = 14;
  const iw = w - padL - padR;
  const ih = h - padT - padB;

  const vals = frames.map((f) => f.value ?? 0);
  const minV = Math.min(-0.15, ...vals);
  const maxV = Math.max(0.15, ...vals);
  const spanV = Math.max(0.1, maxV - minV);

  const xOf = (i) => padL + (frames.length === 1 ? 0 : (i / (frames.length - 1)) * iw);
  const yOf = (v) => padT + ih - ((v - minV) / spanV) * ih;

  const svg = svgEl("svg", { viewBox: `0 0 ${w} ${h}`, width: "100%", height: h });

  // Screen phase bands
  frames.forEach((f, i) => {
    if (f.phase === "screen") {
      const x = xOf(i);
      const bw = Math.max(2, iw / frames.length);
      svg.appendChild(svgEl("rect", { x, y: padT, width: bw, height: ih, fill: "rgba(167, 139, 250, 0.22)" }));
    }
  });

  // Zero baseline
  const y0 = yOf(0);
  svg.appendChild(
    svgEl("line", { x1: padL, y1: y0, x2: w - padR, y2: y0, stroke: "rgba(148,163,184,0.3)", "stroke-dasharray": "4 4" })
  );
  svg.appendChild(svgEl("text", { x: 4, y: y0 + 3, fill: "#64748b", "font-size": 9, "font-family": "monospace" }, "0.0"));
  svg.appendChild(svgEl("text", { x: 4, y: padT + 7, fill: "#64748b", "font-size": 9, "font-family": "monospace" }, maxV.toFixed(1)));

  // Value polyline
  const pts = vals.map((v, i) => `${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
  svg.appendChild(svgEl("polyline", { points: pts, fill: "none", stroke: "#38bdf8", "stroke-width": 2 }));

  // Current playhead
  const cx = xOf(currentIdx);
  const cy = yOf(vals[currentIdx] ?? 0);
  svg.appendChild(svgEl("line", { x1: cx, y1: padT, x2: cx, y2: h - padB, stroke: "#fbbf24", "stroke-width": 1.6 }));
  svg.appendChild(svgEl("circle", { cx, cy, r: 4, fill: "#fbbf24", stroke: "#060b14", "stroke-width": 1.5 }));

  const seekFromEvent = (ev) => {
    const rect = svg.getBoundingClientRect();
    const rel = ((ev.clientX - rect.left) / rect.width) * w;
    const norm = Math.max(0, Math.min(1, (rel - padL) / iw));
    onSeek(Math.round(norm * (frames.length - 1)));
  };
  svg.addEventListener("pointerdown", seekFromEvent);
  host.appendChild(svg);
}

/**
 * Multi-series responsive SVG line chart.
 * seriesList: [{ label, points: [[x, y], ...], color? }]
 */
export function renderLineChart(host, seriesList, opts = {}) {
  host.innerHTML = "";
  const valid = (seriesList || []).filter((s) => s.points && s.points.length > 0);
  if (!valid.length) {
    host.innerHTML = `<p class="muted" style="padding:1.5rem 0;">No metric points available yet.</p>`;
    return;
  }

  const {
    xLabel = "Update",
    yFmt = (v) => v.toFixed(2),
    xFmt = (v) => String(Math.round(v)),
    yMinForce = null,
    yMaxForce = null,
    showDots = false,
  } = opts;

  const w = 540;
  const h = 235;
  const padL = 52;
  const padR = 16;
  const padT = 26;
  const padB = 34;
  const iw = w - padL - padR;
  const ih = h - padT - padB;

  const allX = valid.flatMap((s) => s.points.map((p) => p[0]));
  const allY = valid.flatMap((s) => s.points.map((p) => p[1]));
  const minX = Math.min(...allX);
  const maxX = Math.max(minX + 1, ...allX);
  let minY = yMinForce !== null ? yMinForce : Math.min(...allY);
  let maxY = yMaxForce !== null ? yMaxForce : Math.max(...allY);
  if (Math.abs(maxY - minY) < 1e-6) {
    minY -= 0.5;
    maxY += 0.5;
  }

  const xOf = (x) => padL + ((x - minX) / (maxX - minX)) * iw;
  const yOf = (y) => padT + ih - ((y - minY) / (maxY - minY)) * ih;

  const svg = svgEl("svg", { viewBox: `0 0 ${w} ${h}`, width: "100%", height: "auto" });

  // Horizontal gridlines (4 ticks)
  for (let i = 0; i <= 4; i++) {
    const val = minY + ((maxY - minY) * i) / 4;
    const y = yOf(val);
    svg.appendChild(svgEl("line", { x1: padL, y1: y, x2: w - padR, y2: y, stroke: "#1e293b", "stroke-width": 1 }));
    svg.appendChild(
      svgEl("text", { x: padL - 7, y: y + 3, fill: "#8ea3c2", "font-size": 10, "font-family": "monospace", "text-anchor": "end" }, yFmt(val))
    );
  }

  // X ticks
  for (let i = 0; i <= 4; i++) {
    const val = minX + ((maxX - minX) * i) / 4;
    const x = xOf(val);
    svg.appendChild(
      svgEl("text", { x, y: h - 14, fill: "#8ea3c2", "font-size": 10, "font-family": "monospace", "text-anchor": "middle" }, xFmt(val))
    );
  }
  svg.appendChild(
    svgEl("text", { x: padL + iw / 2, y: h - 2, fill: "#64748b", "font-size": 9.5, "text-anchor": "middle" }, xLabel)
  );

  // Legend row at top
  let lx = padL;
  valid.forEach((s, idx) => {
    const col = s.color || PALETTE[idx % PALETTE.length];
    svg.appendChild(svgEl("rect", { x: lx, y: 7, width: 10, height: 4, rx: 2, fill: col }));
    const labelText = `${s.label} (${yFmt(s.points[s.points.length - 1][1])})`;
    svg.appendChild(
      svgEl("text", { x: lx + 14, y: 12, fill: "#cbd5e1", "font-size": 10, "font-family": "monospace" }, labelText)
    );
    lx += Math.min(180, labelText.length * 6.5 + 24);
  });

  // Series paths
  valid.forEach((s, idx) => {
    const col = s.color || PALETTE[idx % PALETTE.length];
    const pts = s.points.map(([x, y]) => `${xOf(x).toFixed(1)},${yOf(y).toFixed(1)}`).join(" ");
    svg.appendChild(svgEl("polyline", { points: pts, fill: "none", stroke: col, "stroke-width": 2.2 }));
    if (showDots || s.points.length <= 12) {
      for (const [x, y] of s.points) {
        const dot = svgEl("circle", { cx: xOf(x), cy: yOf(y), r: 4, fill: col, stroke: "#080d18", "stroke-width": 1.5 });
        const title = svgEl("title", {}, `${s.label}: x=${xFmt(x)}, y=${yFmt(y)}`);
        dot.appendChild(title);
        svg.appendChild(dot);
      }
    }
  });

  host.appendChild(svg);
}

export function renderArenaTable(host, statusEl, arenaData) {
  host.innerHTML = "";
  if (!arenaData || !arenaData.leaderboard) {
    statusEl.textContent = "Run ./scripts/ainetto.sh metrics arena after training completes";
    host.innerHTML = `
      <p class="muted">
        Run mirrored duplicate arena evaluation to populate the head-to-head Bradley-Terry Elo leaderboard and winrate matrix here automatically.
      </p>`;
    return;
  }

  const cfg = arenaData.config || {};
  statusEl.textContent = `HP=${cfg.hp} · delay=${cfg.delay_ticks} ticks (${Math.round((cfg.delay_ticks || 6) * 1000 / 60)}ms) · ${cfg.rounds_per_pair}× mirrored deals`;

  const table = document.createElement("table");
  table.className = "data-table mono";
  table.innerHTML = `
    <thead>
      <tr>
        <th>Rank</th>
        <th>Competitor</th>
        <th>Type</th>
        <th>Elo</th>
        <th>Update</th>
        <th>Cadence</th>
      </tr>
    </thead>
    <tbody>
      ${arenaData.leaderboard
        .map(
          (row, idx) => `
        <tr>
          <td>#${idx + 1}</td>
          <td><strong>${row.name}</strong></td>
          <td>${row.scripted ? "Scripted Bot" : "RL Policy"}</td>
          <td style="color:${row.scripted ? "#8ea3c2" : "#38bdf8"};font-weight:700;">${row.elo.toFixed(1)}</td>
          <td>${row.update ?? "—"}</td>
          <td>${row.k ? `${(60 / row.k).toFixed(0)} Hz (k=${row.k})` : "—"}</td>
        </tr>`
        )
        .join("")}
    </tbody>`;
  host.appendChild(table);

  if (arenaData.matrix && arenaData.leaderboard.length > 1) {
    const names = arenaData.leaderboard.map((r) => r.name);
    const title = document.createElement("h3");
    title.textContent = "Head-to-Head Mirrored Winrate Matrix (Row vs Column)";
    host.appendChild(title);

    const mTable = document.createElement("table");
    mTable.className = "data-table mono";
    const headCols = names.map((n) => `<th>${n.replace(/^bot:/, "")}</th>`).join("");
    const bodyRows = names
      .map((me) => {
        const cells = names
          .map((opp) => {
            if (me === opp) return `<td style="color:#475569;">—</td>`;
            const c = arenaData.matrix[me]?.[opp];
            if (!c) return `<td style="color:#475569;">—</td>`;
            const pct = Math.round(c.winrate * 100);
            const bg =
              pct >= 70
                ? "rgba(52,211,153,0.18)"
                : pct <= 35
                  ? "rgba(248,113,113,0.18)"
                  : "rgba(148,163,184,0.08)";
            const fg = pct >= 70 ? "#34d399" : pct <= 35 ? "#f87171" : "#e2e8f0";
            return `<td style="background:${bg};color:${fg};font-weight:600;" title="${me} vs ${opp}: ${c.wins}W-${c.draws}D-${c.losses}L (avg HP gain ${c.avg_hp_gain >= 0 ? "+" : ""}${c.avg_hp_gain})">${pct}%</td>`;
          })
          .join("");
        return `<tr><td><strong>${me}</strong></td>${cells}</tr>`;
      })
      .join("");
    mTable.innerHTML = `<thead><tr><th>Player \\ Opp</th>${headCols}</tr></thead><tbody>${bodyRows}</tbody>`;
    host.appendChild(mTable);
  }
}
