/**
 * High-DPI Canvas renderer for the 6x3 tactical grid-card arena + Transformer Attention X-Ray.
 * Renders purely abstract tactical geometry from headless saito_gym observations (zero copyrighted assets).
 */

const BIT_OWN = 1;
const BIT_STOLEN = 2;
const BIT_CRACKED = 4;
const BIT_HOLE = 8;
const BIT_HIGHLIGHT = 16;
const BIT_OWN_BODY = 32;
const BIT_ENEMY_BODY = 64;
const BIT_BLOCKER = 128;
const BIT_OWN_ATK = 256;
const BIT_ENEMY_ATK = 512;

function roundRectPath(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, r);
}

function heatColor(t) {
  const clamped = Math.max(0, Math.min(1, t));
  // Amber (#fbbf24) -> Hot Magenta (#e879f9)
  const r = Math.round(251 + (232 - 251) * clamped);
  const g = Math.round(191 + (121 - 191) * clamped);
  const b = Math.round(36 + (249 - 36) * clamped);
  return { r, g, b };
}

export function renderArena(canvas, frame, opts = {}) {
  const { showXray = true, showScores = true } = opts;
  const ctx = canvas.getContext("2d");
  if (!ctx || !frame) return;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const logicalW = 900;
  const logicalH = 460;
  if (canvas.width !== logicalW * dpr || canvas.height !== logicalH * dpr) {
    canvas.width = logicalW * dpr;
    canvas.height = logicalH * dpr;
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  // Background tactical backdrop
  ctx.fillStyle = "#060b14";
  ctx.fillRect(0, 0, logicalW, logicalH);

  // Subtle background grid lines
  ctx.strokeStyle = "rgba(56, 189, 248, 0.045)";
  ctx.lineWidth = 1;
  for (let gx = 0; gx <= logicalW; gx += 36) {
    ctx.beginPath();
    ctx.moveTo(gx, 0);
    ctx.lineTo(gx, logicalH);
    ctx.stroke();
  }
  for (let gy = 0; gy <= logicalH; gy += 36) {
    ctx.beginPath();
    ctx.moveTo(0, gy);
    ctx.lineTo(logicalW, gy);
    ctx.stroke();
  }

  // Board geometry (6 cols x 3 rows)
  const cols = 6;
  const rows = 3;
  const padX = 48;
  const padTop = 54;
  const padBottom = 42;
  const gap = 10;
  const boardW = logicalW - padX * 2;
  const boardH = logicalH - padTop - padBottom;
  const cellW = (boardW - gap * (cols - 1)) / cols;
  const cellH = (boardH - gap * (rows - 1)) / rows;

  const cellRect = (c, r) => ({
    x: padX + c * (cellW + gap),
    y: padTop + r * (cellH + gap),
    w: cellW,
    h: cellH,
    cx: padX + c * (cellW + gap) + cellW / 2,
    cy: padTop + r * (cellH + gap) + cellH / 2,
  });

  // Side banners above the grid
  ctx.font = "600 11px JetBrains Mono, monospace";
  ctx.textBaseline = "middle";
  ctx.fillStyle = "rgba(56, 189, 248, 0.85)";
  ctx.textAlign = "left";
  ctx.fillText("AI TERRITORY (LEFT · COLS 0–2)", padX, 26);

  ctx.fillStyle = "rgba(251, 113, 133, 0.85)";
  ctx.textAlign = "right";
  ctx.fillText("OPPONENT TERRITORY (RIGHT · COLS 3–5)", logicalW - padX, 26);

  // Center divider indicator
  const midX = padX + 3 * cellW + 2.5 * gap;
  ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
  ctx.setLineDash([4, 5]);
  ctx.beginPath();
  ctx.moveTo(midX, padTop - 10);
  ctx.lineTo(midX, padTop + boardH + 10);
  ctx.stroke();
  ctx.setLineDash([]);

  const pm = frame.pm || [];
  const heatmap = frame.heatmap || [];

  // 1. Draw 18 panels
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const idx = r * cols + c;
      const bits = pm[idx] || 0;
      const box = cellRect(c, r);
      const isOwn = (bits & BIT_OWN) !== 0;
      const isStolen = (bits & BIT_STOLEN) !== 0;
      const isCracked = (bits & BIT_CRACKED) !== 0;
      const isHole = (bits & BIT_HOLE) !== 0;
      const isHighlight = (bits & BIT_HIGHLIGHT) !== 0;
      const ownAtk = (bits & BIT_OWN_ATK) !== 0;
      const enemyAtk = (bits & BIT_ENEMY_ATK) !== 0;
      const blocker = (bits & BIT_BLOCKER) !== 0;

      // Panel base fill
      roundRectPath(ctx, box.x, box.y, box.w, box.h, 10);
      if (isHole) {
        ctx.fillStyle = "#03060c";
        ctx.fill();
        ctx.strokeStyle = "rgba(100, 116, 139, 0.35)";
        ctx.lineWidth = 1.5;
        ctx.stroke();
      } else {
        const grad = ctx.createLinearGradient(box.x, box.y, box.x, box.y + box.h);
        if (isOwn) {
          grad.addColorStop(0, "rgba(14, 55, 96, 0.85)");
          grad.addColorStop(1, "rgba(10, 32, 62, 0.92)");
        } else {
          grad.addColorStop(0, "rgba(92, 22, 42, 0.82)");
          grad.addColorStop(1, "rgba(56, 14, 28, 0.92)");
        }
        ctx.fillStyle = grad;
        ctx.fill();

        ctx.strokeStyle = isOwn ? "rgba(56, 189, 248, 0.42)" : "rgba(251, 113, 133, 0.42)";
        ctx.lineWidth = isStolen ? 2.5 : 1.5;
        if (isStolen) ctx.setLineDash([6, 4]);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Cracked fracture overlay
      if (isCracked && !isHole) {
        ctx.strokeStyle = "rgba(226, 232, 240, 0.55)";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(box.x + box.w * 0.2, box.y + box.h * 0.25);
        ctx.lineTo(box.x + box.w * 0.48, box.y + box.h * 0.52);
        ctx.lineTo(box.x + box.w * 0.35, box.y + box.h * 0.8);
        ctx.moveTo(box.x + box.w * 0.48, box.y + box.h * 0.52);
        ctx.lineTo(box.x + box.w * 0.78, box.y + box.h * 0.4);
        ctx.stroke();
      }

      // Telegraph highlight
      if (isHighlight) {
        roundRectPath(ctx, box.x + 3, box.y + 3, box.w - 6, box.h - 6, 7);
        ctx.strokeStyle = "rgba(251, 191, 36, 0.85)";
        ctx.lineWidth = 2;
        ctx.stroke();
      }

      // Attack hitzone flashes
      if (ownAtk) {
        roundRectPath(ctx, box.x + 2, box.y + 2, box.w - 4, box.h - 4, 8);
        ctx.fillStyle = "rgba(56, 189, 248, 0.26)";
        ctx.fill();
        ctx.strokeStyle = "rgba(125, 211, 252, 0.9)";
        ctx.lineWidth = 2;
        ctx.stroke();
      }
      if (enemyAtk) {
        roundRectPath(ctx, box.x + 2, box.y + 2, box.w - 4, box.h - 4, 8);
        ctx.fillStyle = "rgba(251, 191, 36, 0.28)";
        ctx.fill();
        ctx.strokeStyle = "rgba(251, 146, 60, 0.95)";
        ctx.lineWidth = 2.2;
        ctx.stroke();
      }

      // Blocker marker
      if (blocker) {
        roundRectPath(ctx, box.cx - 18, box.cy - 18, 36, 36, 6);
        ctx.fillStyle = "rgba(148, 163, 184, 0.35)";
        ctx.fill();
        ctx.strokeStyle = "#cbd5e1";
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }

      // 2. Transformer Attention X-Ray Heatmap Overlay
      const att = heatmap[idx] || 0;
      if (showXray && att > 0.06) {
        const { r: hr, g: hg, b: hb } = heatColor(att);
        const rad = ctx.createRadialGradient(box.cx, box.cy, 6, box.cx, box.cy, box.w * 0.68);
        rad.addColorStop(0, `rgba(${hr}, ${hg}, ${hb}, ${0.15 + att * 0.45})`);
        rad.addColorStop(1, `rgba(${hr}, ${hg}, ${hb}, ${0.03 + att * 0.12})`);
        roundRectPath(ctx, box.x + 1, box.y + 1, box.w - 2, box.h - 2, 9);
        ctx.fillStyle = rad;
        ctx.fill();

        if (att >= 0.45) {
          ctx.strokeStyle = `rgba(${hr}, ${hg}, ${hb}, ${0.4 + att * 0.55})`;
          ctx.lineWidth = 2;
          ctx.stroke();
        }
      }

      // Panel coordinate & attention score corner label
      ctx.font = "500 10px JetBrains Mono, monospace";
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillStyle = "rgba(148, 163, 184, 0.45)";
      ctx.fillText(`${c},${r}`, box.x + 8, box.y + 7);

      if (showXray && showScores && att >= 0.08) {
        ctx.textAlign = "right";
        ctx.fillStyle = att >= 0.6 ? "#fdf4ff" : "rgba(251, 191, 36, 0.9)";
        ctx.font = att >= 0.6 ? "700 11px JetBrains Mono, monospace" : "600 10px JetBrains Mono, monospace";
        ctx.fillText(`⚡${Math.round(att * 100)}%`, box.x + box.w - 7, box.y + 7);
      }

      if (isHole) {
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillStyle = "rgba(148, 163, 184, 0.5)";
        ctx.font = "700 11px JetBrains Mono, monospace";
        ctx.fillText("HOLE", box.cx, box.cy);
      }
    }
  }

  // 3. Draw Visible Objects (players, actors, attacks/projectiles)
  const objects = frame.objects || [];
  let drewOwnPlayer = false;
  let drewOppPlayer = false;

  for (const obj of objects) {
    if (obj.x < 0 || obj.x >= cols || obj.y < 0 || obj.y >= rows) continue;
    const box = cellRect(obj.x, obj.y);
    const ox = box.cx + Math.max(-0.4, Math.min(0.4, obj.dx || 0)) * (cellW * 0.5);
    const oy = box.cy + Math.max(-0.35, Math.min(0.35, obj.dy || 0)) * (cellH * 0.45);

    // Draw movement vector if future panel differs
    if (obj.p && obj.fx >= 0 && obj.fx < cols && obj.fy >= 0 && obj.fy < rows && (obj.fx !== obj.x || obj.fy !== obj.y)) {
      const dest = cellRect(obj.fx, obj.fy);
      ctx.strokeStyle = obj.p === 1 ? "rgba(56, 189, 248, 0.7)" : "rgba(251, 113, 133, 0.7)";
      ctx.lineWidth = 2;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(ox, oy);
      ctx.lineTo(dest.cx, dest.cy);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    if (obj.p === 1) {
      drewOwnPlayer = true;
      drawFighter(ctx, ox, oy, "#38bdf8", "#0c4a6e", "AI", obj.hp, obj.bar);
    } else if (obj.p === 2) {
      drewOppPlayer = true;
      drawFighter(ctx, ox, oy, "#fb7185", "#881337", "OPP", obj.hp, obj.bar);
    } else if (obj.kind === "attack") {
      drawProjectile(ctx, ox, oy, obj.side === "own" ? "#38bdf8" : "#fbbf24", obj.dmg);
    } else if (obj.kind === "actor") {
      // Summoned obstacle/object
      ctx.fillStyle = obj.side === "own" ? "rgba(56, 189, 248, 0.35)" : "rgba(251, 113, 133, 0.35)";
      ctx.strokeStyle = obj.side === "own" ? "#7dd3fc" : "#fda4af";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(ox, oy, 13, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }

  // Fallback body markers from panel flags if player object briefly blinked
  if (!drewOwnPlayer || !drewOppPlayer) {
    for (let idx = 0; idx < 18; idx++) {
      const bits = pm[idx] || 0;
      const box = cellRect(idx % 6, Math.floor(idx / 6));
      if (!drewOwnPlayer && (bits & BIT_OWN_BODY)) {
        drawFighter(ctx, box.cx, box.cy, "#38bdf8", "#0c4a6e", "AI", frame.g?.own_hp || 0, 0);
      }
      if (!drewOppPlayer && (bits & BIT_ENEMY_BODY)) {
        drawFighter(ctx, box.cx, box.cy, "#fb7185", "#881337", "OPP", frame.g?.other_hp || 0, 0);
      }
    }
  }

  // Footer status inside canvas
  ctx.font = "600 11px JetBrains Mono, monospace";
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillStyle = "#94a3b8";
  const actLabel = frame.action_label || "--";
  ctx.fillText(`DECISION #${frame.step}  ·  ACTION: ${actLabel}  ·  V(s) = ${(frame.value ?? 0).toFixed(3)}`, padX, logicalH - 18);

  if (showXray) {
    ctx.textAlign = "right";
    ctx.fillStyle = "#e879f9";
    ctx.fillText("X-RAY: TRANSFORMER POOL ATTENTION ACTIVE", logicalW - padX, logicalH - 18);
  }

  // 4. Custom Screen Overlay when selecting chips/forms
  if (frame.phase === "screen") {
    drawCustomScreenOverlay(ctx, logicalW, logicalH, frame);
  }
}

function drawFighter(ctx, x, y, stroke, fill, tag, hp, hasBarrier) {
  ctx.save();
  if (hasBarrier) {
    ctx.beginPath();
    ctx.arc(x, y, 31, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(52, 211, 153, 0.85)";
    ctx.lineWidth = 2.5;
    ctx.stroke();
  }

  // Outer glow
  const glow = ctx.createRadialGradient(x, y, 6, x, y, 32);
  glow.addColorStop(0, stroke + "66");
  glow.addColorStop(1, stroke + "00");
  ctx.fillStyle = glow;
  ctx.beginPath();
  ctx.arc(x, y, 32, 0, Math.PI * 2);
  ctx.fill();

  // Tactical diamond / hex body
  ctx.beginPath();
  if (tag === "AI") {
    ctx.moveTo(x, y - 22);
    ctx.lineTo(x + 22, y);
    ctx.lineTo(x, y + 22);
    ctx.lineTo(x - 22, y);
  } else {
    for (let i = 0; i < 6; i++) {
      const a = (Math.PI / 3) * i - Math.PI / 6;
      const px = x + Math.cos(a) * 22;
      const py = y + Math.sin(a) * 22;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
  }
  ctx.closePath();
  ctx.fillStyle = fill;
  ctx.fill();
  ctx.strokeStyle = stroke;
  ctx.lineWidth = 2.6;
  ctx.stroke();

  ctx.fillStyle = "#f8fafc";
  ctx.font = "800 11px JetBrains Mono, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(tag, x, y - 3);

  if (hp > 0) {
    ctx.font = "600 9.5px JetBrains Mono, monospace";
    ctx.fillStyle = stroke;
    ctx.fillText(String(hp), x, y + 10);
  }
  ctx.restore();
}

function drawProjectile(ctx, x, y, color, dmg) {
  ctx.save();
  ctx.beginPath();
  ctx.arc(x, y, 12, 0, Math.PI * 2);
  ctx.fillStyle = color + "44";
  ctx.fill();
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(x, y, 4.5, 0, Math.PI * 2);
  ctx.fillStyle = "#fff";
  ctx.fill();

  if (dmg > 0) {
    ctx.font = "700 10px JetBrains Mono, monospace";
    ctx.fillStyle = "#fef3c7";
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText(`${dmg}`, x, y - 14);
  }
  ctx.restore();
}

function drawCustomScreenOverlay(ctx, w, h, frame) {
  ctx.save();
  ctx.fillStyle = "rgba(6, 11, 20, 0.78)";
  ctx.fillRect(0, 0, w, h);

  const boxW = 700;
  const boxH = 310;
  const bx = (w - boxW) / 2;
  const by = (h - boxH) / 2;

  roundRectPath(ctx, bx, by, boxW, boxH, 14);
  ctx.fillStyle = "#0f1729";
  ctx.fill();
  ctx.strokeStyle = "rgba(167, 139, 250, 0.65)";
  ctx.lineWidth = 2;
  ctx.stroke();

  ctx.fillStyle = "#e2e8f0";
  ctx.font = "700 14px Inter, system-ui, sans-serif";
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillText("CUSTOM SCREEN · POINTER HEAD CHIP SELECTION", bx + 22, by + 18);

  ctx.fillStyle = "#a78bfa";
  ctx.font = "700 12px JetBrains Mono, monospace";
  ctx.textAlign = "right";
  ctx.fillText(`PICKED → ${frame.action_label}`, bx + boxW - 22, by + 19);

  const slots = frame.slots || [];
  const cols = 4;
  const sw = 152;
  const sh = 74;
  const sx0 = bx + 22;
  const sy0 = by + 52;
  const sgapX = 16;
  const sgapY = 14;

  slots.slice(0, 12).forEach((sl, idx) => {
    const col = idx % cols;
    const row = Math.floor(idx / cols);
    const x = sx0 + col * (sw + sgapX);
    const y = sy0 + row * (sh + sgapY);
    const isChosen = sl.slot === frame.action;
    const prob = sl.p || 0;

    roundRectPath(ctx, x, y, sw, sh, 9);
    ctx.fillStyle = isChosen ? "rgba(56, 189, 248, 0.22)" : sl.legal ? "#162238" : "rgba(15, 23, 41, 0.6)";
    ctx.fill();
    ctx.strokeStyle = isChosen ? "#38bdf8" : sl.legal ? "#334155" : "#1e293b";
    ctx.lineWidth = isChosen ? 2.2 : 1;
    ctx.stroke();

    const name = sl.slot === 10 ? "OK (CONFIRM)" : sl.slot === 11 ? "SPECIAL" : `CHIP_${sl.slot + 1} [${sl.code}]`;
    ctx.fillStyle = isChosen ? "#7dd3fc" : sl.legal ? "#f1f5f9" : "#64748b";
    ctx.font = "700 11px JetBrains Mono, monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(name, x + 10, y + 9);

    if (sl.slot < 10) {
      ctx.fillStyle = "#fbbf24";
      ctx.font = "600 10.5px JetBrains Mono, monospace";
      ctx.fillText(`${sl.elem} · ${sl.dmg} DMG`, x + 10, y + 27);
    }

    // Pointer probability bar
    ctx.fillStyle = "#09101e";
    ctx.fillRect(x + 10, y + 52, sw - 54, 8);
    ctx.fillStyle = isChosen ? "#38bdf8" : "#a78bfa";
    ctx.fillRect(x + 10, y + 52, Math.max(2, (sw - 54) * prob), 8);

    ctx.fillStyle = "#cbd5e1";
    ctx.textAlign = "right";
    ctx.font = "600 10px JetBrains Mono, monospace";
    ctx.fillText(`${Math.round(prob * 100)}%`, x + sw - 8, y + 50);
  });

  ctx.restore();
}
