import React, { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Upload,
  Play,
  Pause,
  RotateCcw,
  SlidersHorizontal,
  Image as ImageIcon,
  Sparkles,
  Download,
  Film,
  ChevronDown,
} from "lucide-react";
import "./styles.css";

const DEFAULT_IMAGE = "/default-portrait.webp";
const VIDEO_FPS = 30;
const VIDEO_SIZES = {
  vertical: { width: 1080, height: 1920 }, // YouTube Shorts / Reels
  landscape: { width: 1920, height: 1080 },
};
const END_HOLD_MS = 2000; // how long the finished drawing stays on screen
const WORK_SIZE = 900; // longest side of the image used for tracing
const PEN_LIFT = 8; // short pause between two curves
const DEFAULT_THRESHOLD = 105; // "Edge sensitivity" (higher = fewer details)
const DEFAULT_MIN_LENGTH = 14; // "Shortest curve" in pixels (higher = cleaner)
const GOLD_SHADES = ["#e8a860", "#f2bd72", "#cf8f55", "#f7cf8a"];
const BLUE_SHADES = ["#2fb4e9", "#1e93d6"];
const EMPTY_ART = { curves: [], ends: [], total: 0, width: 0, height: 0, segStarts: [], segments: 0 };
const FIELD_STYLE = {
  width: "100%",
  margin: "6px 0 14px",
  padding: "8px 10px",
  borderRadius: 6,
  border: "1px solid #26344d",
  background: "#0d1422",
  color: "#dbe7f7",
  fontSize: 12,
  boxSizing: "border-box",
};

/* ---------- Video export settings ---------- */

// Bitrate for a 1080x1920 frame. Smaller frames get a proportionally smaller bitrate.
const VIDEO_BITRATE = 6_000_000;
// Frames waiting inside the encoder. Each one is a full picture in memory,
// so the export loop waits whenever the encoder falls behind.
const ENCODER_QUEUE_LIMIT = 4;
// H.264 High / Main / Baseline, level 4.0 (enough for 1080x1920 at 30 fps).
const H264_CODECS = ["avc1.640028", "avc1.4d0028", "avc1.420028"];
// Writes the encoded frames into a real .mp4 file. It is loaded the first time
// you export, so there is nothing to install. To bundle it instead, run
// `npm i mp4-muxer` and replace the import() inside loadMuxer() with
// import("mp4-muxer").
const MUXER_URL = "https://cdn.jsdelivr.net/npm/mp4-muxer@5/+esm";
// Used only when WebCodecs is missing and we have to record in real time.
const RECORDER_MIME_TYPES = [
  "video/mp4;codecs=avc1.640028",
  "video/mp4;codecs=avc1",
  "video/mp4",
  "video/webm;codecs=vp9",
  "video/webm;codecs=vp8",
  "video/webm",
];

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error("Image could not be loaded"));
    image.src = src;
  });
}

/* ---------- 1. Find thin edges (Canny edge detection) ---------- */

function blur(source, width, height) {
  const kernel = [1, 4, 6, 4, 1];
  const temp = new Float32Array(width * height);
  const output = new Float32Array(width * height);

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let sum = 0;
      for (let k = -2; k <= 2; k++) {
        sum += source[y * width + clamp(x + k, 0, width - 1)] * kernel[k + 2];
      }
      temp[y * width + x] = sum / 16;
    }
  }
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let sum = 0;
      for (let k = -2; k <= 2; k++) {
        sum += temp[clamp(y + k, 0, height - 1) * width + x] * kernel[k + 2];
      }
      output[y * width + x] = sum / 16;
    }
  }
  return output;
}

function detectEdges(gray, width, height, high) {
  const smooth = blur(gray, width, height);
  const magnitude = new Float32Array(width * height);
  const direction = new Uint8Array(width * height);

  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const i = y * width + x;
      const gx =
        -smooth[i - width - 1] + smooth[i - width + 1] -
        2 * smooth[i - 1] + 2 * smooth[i + 1] -
        smooth[i + width - 1] + smooth[i + width + 1];
      const gy =
        -smooth[i - width - 1] - 2 * smooth[i - width] - smooth[i - width + 1] +
        smooth[i + width - 1] + 2 * smooth[i + width] + smooth[i + width + 1];

      magnitude[i] = Math.hypot(gx, gy);
      let angle = (Math.atan2(gy, gx) * 180) / Math.PI;
      if (angle < 0) angle += 180;
      direction[i] = angle < 22.5 || angle >= 157.5 ? 0 : angle < 67.5 ? 1 : angle < 112.5 ? 2 : 3;
    }
  }

  // Keep only the sharpest pixel across each edge.
  const low = high * 0.4;
  const offsets = [1, width + 1, width, width - 1];
  const candidate = new Uint8Array(width * height);
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const i = y * width + x;
      const value = magnitude[i];
      if (value < low) continue;
      const step = offsets[direction[i]];
      if (value > magnitude[i - step] && value >= magnitude[i + step]) {
        candidate[i] = value >= high ? 2 : 1;
      }
    }
  }

  // Keep weak edges only when they are connected to strong ones.
  const edge = new Uint8Array(width * height);
  const stack = [];
  for (let i = 0; i < candidate.length; i++) {
    if (candidate[i] === 2) {
      edge[i] = 1;
      stack.push(i);
    }
  }
  while (stack.length) {
    const i = stack.pop();
    for (const step of [-width - 1, -width, -width + 1, -1, 1, width - 1, width, width + 1]) {
      const j = i + step;
      if (candidate[j] && !edge[j]) {
        edge[j] = 1;
        stack.push(j);
      }
    }
  }
  return edge;
}

/* ---------- 2. Connect edge pixels into long curves ---------- */

const NEIGHBOURS = [[1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]];

function linkPixels(edge, width, height) {
  const visited = new Uint8Array(width * height);

  const walk = (start) => {
    const path = [];
    let i = start;
    let dx = 0;
    let dy = 0;
    for (;;) {
      let best = -1;
      let bestScore = -Infinity;
      let bestStep = null;
      for (const step of NEIGHBOURS) {
        const j = i + step[1] * width + step[0];
        if (!edge[j] || visited[j]) continue;
        const length = Math.hypot(step[0], step[1]);
        // Prefer to carry straight on, then the closest pixel.
        const score = (step[0] * dx + step[1] * dy) / length - length * 0.5;
        if (score > bestScore) {
          best = j;
          bestScore = score;
          bestStep = step;
        }
      }
      if (best < 0) return path;
      visited[best] = 1;
      path.push([best % width, Math.floor(best / width)]);
      dx = dx * 0.6 + bestStep[0] * 0.4;
      dy = dy * 0.6 + bestStep[1] * 0.4;
      i = best;
    }
  };

  const countNeighbours = (i) =>
    NEIGHBOURS.reduce((n, [x, y]) => n + edge[i + y * width + x], 0);

  const chains = [];
  // First pass starts at line ends, second pass picks up closed loops.
  for (const endsOnly of [true, false]) {
    for (let i = 0; i < edge.length; i++) {
      if (!edge[i] || visited[i] || (endsOnly && countNeighbours(i) !== 1)) continue;
      visited[i] = 1;
      const forward = walk(i);
      const backward = walk(i).reverse();
      chains.push([...backward, [i % width, Math.floor(i / width)], ...forward]);
    }
  }
  return chains;
}

// Join pieces that almost touch and continue in the same direction.
function joinChains(chains, gap = 3) {
  chains.sort((a, b) => b.length - a.length);
  const cell = gap + 1;
  const grid = new Map();
  const used = new Uint8Array(chains.length);

  chains.forEach((chain, id) => {
    for (const atStart of [true, false]) {
      const [x, y] = atStart ? chain[0] : chain[chain.length - 1];
      const key = `${Math.floor(x / cell)},${Math.floor(y / cell)}`;
      if (!grid.has(key)) grid.set(key, []);
      grid.get(key).push({ id, atStart });
    }
  });

  const extend = (chain) => {
    for (;;) {
      const tail = chain[chain.length - 1];
      const before = chain[Math.max(0, chain.length - 6)];
      const hx = tail[0] - before[0];
      const hy = tail[1] - before[1];
      const cx = Math.floor(tail[0] / cell);
      const cy = Math.floor(tail[1] / cell);
      let best = null;
      let bestScore = Infinity;

      for (let gx = cx - 1; gx <= cx + 1; gx++) {
        for (let gy = cy - 1; gy <= cy + 1; gy++) {
          for (const { id, atStart } of grid.get(`${gx},${gy}`) || []) {
            if (used[id]) continue;
            const other = atStart ? chains[id] : [...chains[id]].reverse();
            const distance = Math.hypot(other[0][0] - tail[0], other[0][1] - tail[1]);
            if (distance > gap) continue;
            const ahead = other[Math.min(other.length - 1, 5)];
            const nx = ahead[0] - tail[0];
            const ny = ahead[1] - tail[1];
            const cos = (hx * nx + hy * ny) / (Math.hypot(hx, hy) * Math.hypot(nx, ny) || 1);
            const score = distance - cos * 2;
            if (cos > 0.2 && score < bestScore) {
              best = { id, points: other };
              bestScore = score;
            }
          }
        }
      }
      if (!best) return chain;
      used[best.id] = 1;
      for (const point of best.points) chain.push(point);
    }
  };

  const joined = [];
  chains.forEach((chain, id) => {
    if (used[id]) return;
    used[id] = 1;
    const line = extend([...chain]).reverse();
    joined.push(extend(line));
  });
  return joined;
}

/* ---------- 3. Smooth, colour and order the curves ---------- */

function smoothCurve(points) {
  const first = points[0];
  const last = points[points.length - 1];
  const closed = points.length > 8 && Math.hypot(first[0] - last[0], first[1] - last[1]) <= 3;
  let result = points;

  for (let pass = 0; pass < 3; pass++) {
    const count = result.length;
    result = result.map((p, i) => {
      if (!closed && (i === 0 || i === count - 1)) return p;
      const a = result[(i - 1 + count) % count];
      const b = result[(i + 1) % count];
      return [(a[0] + 2 * p[0] + b[0]) / 4, (a[1] + 2 * p[1] + b[1]) / 4];
    });
  }
  return closed ? [...result, result[0]] : result;
}

// Ramer-Douglas-Peucker: fewer points, same shape.
function simplify(points, tolerance = 0.6) {
  const keep = new Uint8Array(points.length);
  keep[0] = keep[points.length - 1] = 1;
  const stack = [[0, points.length - 1]];

  while (stack.length) {
    const [from, to] = stack.pop();
    const [ax, ay] = points[from];
    const dx = points[to][0] - ax;
    const dy = points[to][1] - ay;
    const length = Math.hypot(dx, dy);
    let furthest = -1;
    let max = tolerance;
    for (let i = from + 1; i < to; i++) {
      const px = points[i][0] - ax;
      const py = points[i][1] - ay;
      const distance = length ? Math.abs(dy * px - dx * py) / length : Math.hypot(px, py);
      if (distance > max) {
        furthest = i;
        max = distance;
      }
    }
    if (furthest > 0) {
      keep[furthest] = 1;
      stack.push([from, furthest], [furthest, to]);
    }
  }
  return points.filter((_, i) => keep[i]);
}

function curveLength(points) {
  let total = 0;
  for (let i = 1; i < points.length; i++) {
    total += Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]);
  }
  return total;
}

function rgbToHsl(r, g, b) {
  r /= 255;
  g /= 255;
  b /= 255;
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  const l = (max + min) / 2;
  const d = max - min;
  if (!d) return [0, 0, l];
  const s = d / (1 - Math.abs(2 * l - 1));
  const h = max === r ? ((g - b) / d + 6) % 6 : max === g ? (b - r) / d + 2 : (r - g) / d + 4;
  return [h * 60, s, l];
}

// Look at the original picture around a curve to choose its colour.
function pickColours(points, rgba, width, height, index) {
  const step = Math.max(1, Math.floor(points.length / 30));
  let samples = 0;
  let blueSamples = 0;
  let red = 0;
  let green = 0;
  let blue = 0;

  for (let k = 0; k < points.length; k += step) {
    const x = Math.round(points[k][0]);
    const y = Math.round(points[k][1]);
    let bluePixels = 0;
    let vivid = [0, 0, 0];
    let vividScore = -1;

    for (let dy = -2; dy <= 2; dy++) {
      for (let dx = -2; dx <= 2; dx++) {
        const p = (clamp(y + dy, 0, height - 1) * width + clamp(x + dx, 0, width - 1)) * 4;
        const r = rgba[p];
        const g = rgba[p + 1];
        const b = rgba[p + 2];
        const max = Math.max(r, g, b);
        const min = Math.min(r, g, b);
        if (max === b && max > 70 && (max - min) / max > 0.35 && b - r > 40) bluePixels++;
        const score = max - min + max * 0.25; // favour colourful, bright pixels
        if (score > vividScore) {
          vivid = [r, g, b];
          vividScore = score;
        }
      }
    }
    if (bluePixels >= 5) blueSamples++;
    red += vivid[0];
    green += vivid[1];
    blue += vivid[2];
    samples++;
  }

  const [h, s, l] = rgbToHsl(red / samples, green / samples, blue / samples);
  const saturation = s < 0.12 ? s : Math.min(1, s * 1.25);
  const shades = blueSamples / samples > 0.4 ? BLUE_SHADES : GOLD_SHADES;

  return {
    gold: shades[index % shades.length],
    photo: `hsl(${h.toFixed(0)} ${(saturation * 100).toFixed(0)}% ${(clamp(l, 0.52, 0.82) * 100).toFixed(0)}%)`,
  };
}

// The pen always moves on to the nearest unfinished curve, like a hand drawing.
function orderCurves(curves, width) {
  const remaining = [...curves];
  const ordered = [];
  let pen = [width / 2, 0];

  while (remaining.length) {
    let bestIndex = 0;
    let bestDistance = Infinity;
    let reverse = false;
    for (let i = 0; i < remaining.length; i++) {
      const points = remaining[i].points;
      const start = points[0];
      const end = points[points.length - 1];
      const toStart = (start[0] - pen[0]) ** 2 + (start[1] - pen[1]) ** 2;
      const toEnd = (end[0] - pen[0]) ** 2 + (end[1] - pen[1]) ** 2;
      if (toStart < bestDistance) {
        bestIndex = i;
        bestDistance = toStart;
        reverse = false;
      }
      if (toEnd < bestDistance) {
        bestIndex = i;
        bestDistance = toEnd;
        reverse = true;
      }
    }
    const curve = remaining[bestIndex];
    remaining[bestIndex] = remaining[remaining.length - 1];
    remaining.pop();
    if (reverse) curve.points.reverse();
    ordered.push(curve);
    pen = curve.points[curve.points.length - 1];
  }
  return ordered;
}

async function extractCurves(src, threshold, minLength) {
  const image = await loadImage(src);
  const scale = Math.min(2, WORK_SIZE / Math.max(image.naturalWidth, image.naturalHeight));
  const width = Math.max(8, Math.round(image.naturalWidth * scale));
  const height = Math.max(8, Math.round(image.naturalHeight * scale));

  const offscreen = document.createElement("canvas");
  offscreen.width = width;
  offscreen.height = height;
  const context = offscreen.getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("Canvas context unavailable");

  context.fillStyle = "#fff"; // transparent areas become white
  context.fillRect(0, 0, width, height);
  context.drawImage(image, 0, 0, width, height);
  const rgba = context.getImageData(0, 0, width, height).data;
  const gray = new Float32Array(width * height);
  for (let i = 0; i < gray.length; i++) {
    const p = i * 4;
    gray[i] = 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
  }

  const edge = detectEdges(gray, width, height, threshold);
  const found = joinChains(linkPixels(edge, width, height))
    .filter((chain) => chain.length >= minLength)
    .map((chain, index) => {
      const smooth = smoothCurve(chain);
      const points = simplify(smooth);
      return { points, length: curveLength(points), ...pickColours(smooth, rgba, width, height, index) };
    })
    .filter((curve) => curve.points.length >= 2 && curve.length > 0);

  const curves = orderCurves(found, width);
  const ends = [];
  const segStarts = []; // number of equations before each curve
  let total = 0;
  let segments = 0;
  for (const curve of curves) {
    total += curve.length + PEN_LIFT;
    ends.push(total);
    segStarts.push(segments);
    segments += curve.points.length - 1;

    // Distance along the curve at every point: tells which line segment
    // (equation) the pen is on while it draws.
    const along = new Float32Array(curve.points.length);
    for (let i = 1; i < curve.points.length; i++) {
      along[i] = along[i - 1] + Math.hypot(
        curve.points[i][0] - curve.points[i - 1][0],
        curve.points[i][1] - curve.points[i - 1][1]
      );
    }
    curve.along = along;
  }

  return { curves, ends, total, width, height, segStarts, segments };
}

/* ---------- 4. Draw one curve at a time ---------- */

// Which curve is the pen on, and how far along it?
function locate(art, amount) {
  if (amount >= 1) return { index: art.curves.length, part: 0 };
  const target = clamp(amount, 0, 1) * art.total;
  let low = 0;
  let high = art.curves.length - 1;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (art.ends[middle] > target) high = middle;
    else low = middle + 1;
  }
  const start = low ? art.ends[low - 1] : 0;
  return { index: low, part: Math.min(target - start, art.curves[low]?.length || 0) };
}

/* ---------- Equations: every curve is a chain of straight pieces,
 * and every piece is one parametric equation, 0 ≤ t ≤ 1. ---------- */

// How many equations the pen has started drawing.
function countEquations(art, amount) {
  if (!art.curves.length) return 0;
  const { index, part } = locate(art, amount);
  if (index >= art.curves.length) return art.segments;
  const along = art.curves[index].along;
  let low = 0;
  let high = along.length - 1; // the last point starts no segment
  while (low < high) {
    const middle = (low + high) >> 1;
    if (along[middle] < part) low = middle + 1;
    else high = middle;
  }
  return art.segStarts[index] + low;
}

// The curve and the two end points of equation number n (counting from 0).
function equationAt(art, n) {
  let low = 0;
  let high = art.curves.length - 1;
  while (low < high) {
    const middle = (low + high + 1) >> 1;
    if (art.segStarts[middle] <= n) low = middle;
    else high = middle - 1;
  }
  const curve = art.curves[low];
  const k = n - art.segStarts[low];
  return { curve, from: curve.points[k], to: curve.points[k + 1] };
}

// Strokes a curve up to maxLength and returns where the pen tip is.
function strokeCurve(ctx, points, maxLength = Infinity) {
  let remaining = maxLength;
  let tip = points[0];
  ctx.beginPath();
  ctx.moveTo(tip[0], tip[1]);
  for (let i = 1; i < points.length && remaining > 0; i++) {
    const [ax, ay] = points[i - 1];
    const [bx, by] = points[i];
    const segment = Math.hypot(bx - ax, by - ay);
    const f = segment > remaining ? remaining / segment : 1;
    tip = [ax + (bx - ax) * f, ay + (by - ay) * f];
    ctx.lineTo(tip[0], tip[1]);
    remaining -= segment;
  }
  ctx.stroke();
  return tip;
}

function drawCaption(ctx, text, width, space) {
  const size = Math.round(width * (width > 1200 ? 0.032 : 0.058));
  ctx.font = `700 ${size}px system-ui, sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillStyle = "#ffc93c";

  const lines = [""];
  for (const word of text.split(/\s+/)) {
    const next = `${lines[lines.length - 1]} ${word}`.trim();
    if (ctx.measureText(next).width > width * 0.88 && lines[lines.length - 1]) lines.push(word);
    else lines[lines.length - 1] = next;
  }
  lines.forEach((line, i) => {
    ctx.fillText(line, width / 2, space * 0.65 + (i - (lines.length - 1) / 2) * size * 1.25);
  });
}

/*
 * Used by both the on-page preview and the video export.
 * Finished curves are kept on a hidden "ink" canvas, so each frame is fast.
 */
function createPlotter() {
  const ink = document.createElement("canvas");
  const inkContext = ink.getContext("2d");
  let state = {};

  return (ctx, width, height, art, amount, { colourMode = "gold", caption = "" } = {}) => {
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, width, height);
    if (!art.curves.length) return;

    const { index, part } = locate(art, amount);
    const captionSpace = caption ? height * 0.18 : 0;
    const pad = Math.min(width, height) * 0.05;
    const scale = Math.min(
      (width - pad * 2) / art.width,
      (height - captionSpace - pad * 2) / art.height
    );
    const ox = (width - art.width * scale) / 2;
    const oy = captionSpace + (height - captionSpace - art.height * scale) / 2;
    const setPen = (target) => {
      target.setTransform(scale, 0, 0, scale, ox, oy);
      target.lineCap = "round";
      target.lineJoin = "round";
      target.lineWidth = Math.max(1.2, Math.min(width, height) / 500) / scale;
    };

    const stale =
      state.art !== art || state.width !== width || state.height !== height ||
      state.colourMode !== colourMode || state.captionSpace !== captionSpace || index < state.done;
    if (stale) {
      ink.width = width; // resizing also clears the canvas
      ink.height = height;
      state = { art, width, height, colourMode, captionSpace, done: 0 };
    }

    setPen(inkContext);
    while (state.done < index) {
      const curve = art.curves[state.done++];
      inkContext.strokeStyle = curve[colourMode];
      strokeCurve(inkContext, curve.points);
    }
    ctx.drawImage(ink, 0, 0);

    // The one curve being drawn right now, with a glowing pen tip.
    if (index < art.curves.length && amount > 0) {
      const curve = art.curves[index];
      setPen(ctx);
      ctx.strokeStyle = curve[colourMode];
      const [x, y] = strokeCurve(ctx, curve.points, part);
      ctx.beginPath();
      ctx.arc(x, y, (Math.min(width, height) / 220) / scale, 0, Math.PI * 2);
      ctx.fillStyle = "#fff";
      ctx.shadowColor = curve[colourMode];
      ctx.shadowBlur = 14;
      ctx.fill();
      ctx.shadowBlur = 0;
    }

    ctx.setTransform(1, 0, 0, 1, 0, 0);
    if (caption) drawCaption(ctx, caption, width, captionSpace);
  };
}

/* ---------- 5. Video export ----------
 *
 * Why the old export saved only a few seconds on phones:
 * it recorded the canvas live with MediaRecorder, so the length of the file
 * was decided by how many frames the phone's encoder actually received in
 * real time. A phone has to draw a 1080x1920 picture, redraw the preview,
 * re-render React and hardware-encode at 10 Mbps all at once. As soon as it
 * (or the browser's power saving / screen dimming) falls behind, frames stop
 * arriving and the recording simply ends at the last frame it got.
 *
 * The new export does not depend on speed. Every frame is drawn on its own
 * clock and handed to the H.264 encoder (WebCodecs) with an exact timestamp
 * (frame 0 = 0 s, frame 1 = 1/30 s, ...), then written into an .mp4. A slow
 * phone only takes longer to finish; the video is always the full length.
 * Browsers without WebCodecs use a lower-load MediaRecorder fallback.
 * The fallback is real-time by nature, so an interrupted recording is rejected
 * instead of being presented as a successfully exported short video.
 */

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const evenSize = (value) => Math.max(2, Math.round(value / 2) * 2);

function looksLikePhone() {
  if (typeof navigator === "undefined") return false;
  const ua = navigator.userAgent || "";
  return (
    /Android|iPhone|iPad|iPod|Mobile/i.test(ua) ||
    (/Macintosh/i.test(ua) && (navigator.maxTouchPoints || 0) > 1) // iPad asking for the desktop site
  );
}

function triggerDownload(url, filename) {
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.rel = "noopener";
  link.style.display = "none";
  document.body.appendChild(link);
  link.click();
  link.remove();
}

// Keeps the screen on while exporting. Returns a function that lets go again.
async function keepScreenAwake() {
  let lock = null;
  let released = false;

  const acquire = async () => {
    if (released || lock || !("wakeLock" in navigator) || document.hidden) return;
    try {
      const sentinel = await navigator.wakeLock.request("screen");
      if (released) {
        sentinel.release().catch(() => {});
        return;
      }
      lock = sentinel;
      lock.addEventListener("release", () => {
        lock = null;
      }, { once: true });
    } catch {
      // Wake Lock is best-effort; not every browser or device allows it.
    }
  };
  const onVisible = () => {
    if (!document.hidden) acquire();
  };

  document.addEventListener("visibilitychange", onVisible);
  await acquire();

  return async () => {
    released = true;
    document.removeEventListener("visibilitychange", onVisible);
    if (lock) {
      try {
        await lock.release();
      } catch {
        // already released
      }
      lock = null;
    }
  };
}

let muxerPromise = null;
function loadMuxer() {
  if (!muxerPromise) {
    muxerPromise = import(/* @vite-ignore */ /* webpackIgnore: true */ MUXER_URL).catch((error) => {
      muxerPromise = null; // allow a retry on the next export
      throw error;
    });
  }
  return muxerPromise;
}

// Finds an H.264 setup this device can really encode. Tries the full size
// first, then about two thirds of it (720x1280) for weaker devices.
async function pickEncoderConfig(width, height) {
  for (const scale of [1, 2 / 3]) {
    const w = evenSize(width * scale);
    const h = evenSize(height * scale);
    for (const codec of H264_CODECS) {
      const config = {
        codec,
        width: w,
        height: h,
        bitrate: Math.round((VIDEO_BITRATE * w * h) / (1080 * 1920)),
        framerate: VIDEO_FPS,
      };
      try {
        const { supported } = await VideoEncoder.isConfigSupported(config);
        if (supported) return config;
      } catch {
        // try the next combination
      }
    }
  }
  return null;
}

// Preferred export: exact length, any phone speed. Returns an MP4 Blob.
async function encodeWithWebCodecs({
  art, colourMode, caption, duration, width, height, onProgress, shouldStop,
}) {
  if (typeof VideoEncoder === "undefined" || typeof VideoFrame === "undefined") {
    throw new Error("WebCodecs is not available in this browser");
  }
  const config = await pickEncoderConfig(width, height);
  if (!config) throw new Error("No supported H.264 encoder on this device");
  const { Muxer, ArrayBufferTarget } = await loadMuxer();

  const canvas = document.createElement("canvas");
  canvas.width = config.width;
  canvas.height = config.height;
  const ctx = canvas.getContext("2d", { alpha: false });
  if (!ctx) throw new Error("Could not create the video canvas");

  const muxer = new Muxer({
    target: new ArrayBufferTarget(),
    video: { codec: "avc", width: config.width, height: config.height },
    fastStart: "in-memory", // puts the index first so phone galleries show the length at once
  });

  let encoderError = null;
  const encoder = new VideoEncoder({
    output: (chunk, meta) => muxer.addVideoChunk(chunk, meta),
    error: (error) => {
      encoderError = error;
    },
  });
  encoder.configure(config);

  const plot = createPlotter();
  const drawFrames = Math.max(1, Math.round(duration * VIDEO_FPS));
  const totalFrames = drawFrames + Math.round((END_HOLD_MS / 1000) * VIDEO_FPS);
  const frameMicros = 1_000_000 / VIDEO_FPS;

  try {
    for (let i = 0; i < totalFrames; i++) {
      if (shouldStop()) throw Object.assign(new Error("Export cancelled"), { code: "cancelled" });
      if (encoderError) throw encoderError;

      // Do not pile up full-size pictures in memory if the encoder is slower than us.
      while (encoder.encodeQueueSize > ENCODER_QUEUE_LIMIT) {
        if (encoderError) throw encoderError;
        if (shouldStop()) throw Object.assign(new Error("Export cancelled"), { code: "cancelled" });
        await sleep(2);
      }

      plot(ctx, config.width, config.height, art, Math.min(1, i / drawFrames), { colourMode, caption });

      const frame = new VideoFrame(canvas, {
        timestamp: Math.round(i * frameMicros),
        duration: Math.round(frameMicros),
      });
      try {
        encoder.encode(frame, { keyFrame: i % (VIDEO_FPS * 2) === 0 });
      } finally {
        frame.close();
      }

      if (i % 8 === 0) {
        onProgress(i / totalFrames, Math.min(1, i / drawFrames));
        await sleep(0); // let the page breathe
      }
    }

    await encoder.flush();
    if (encoderError) throw encoderError;
    muxer.finalize();
  } finally {
    if (encoder.state !== "closed") {
      try {
        encoder.close();
      } catch {
        // already closed
      }
    }
  }

  onProgress(1, 1);
  return new Blob([muxer.target.buffer], { type: "video/mp4" });
}

// Fallback for browsers without WebCodecs: record the canvas live.
// This is the old method, with a lighter load for phones.
// Read the encoded file's own duration. This catches a mobile browser that
// silently produces a short file even though the recording UI reached 100%.
async function assertMinimumVideoDuration(blob, minimumSeconds) {
  const url = URL.createObjectURL(blob);
  const video = document.createElement("video");
  video.preload = "metadata";
  video.muted = true;
  video.playsInline = true;

  try {
    const actualDuration = await new Promise((resolve, reject) => {
      video.onloadedmetadata = () => resolve(video.duration);
      video.onerror = () => reject(Object.assign(
        new Error("The exported video could not be read by the browser."),
        { code: "invalid-video" }
      ));
      video.src = url;
      video.load();
    });

    // Some browsers do not report a finite duration for a Blob preview. In that
    // case rely on the recorder's completion checks instead of guessing.
    if (Number.isFinite(actualDuration) && actualDuration < minimumSeconds - 0.75) {
      throw Object.assign(
        new Error(`The encoded video is only ${actualDuration.toFixed(2)} seconds long.`),
        { code: "video-too-short", actualDuration, expectedDuration: minimumSeconds }
      );
    }
    return actualDuration;
  } finally {
    video.pause();
    video.removeAttribute("src");
    video.load();
    URL.revokeObjectURL(url);
  }
}

function recordRealtime({
  art, colourMode, caption, duration, width, height, bitrate, fps = VIDEO_FPS, onProgress, shouldStop,
}) {
  return new Promise((resolve, reject) => {
    if (!HTMLCanvasElement.prototype.captureStream || typeof window.MediaRecorder === "undefined") {
      reject(Object.assign(new Error("Recording is not supported"), { code: "unsupported" }));
      return;
    }

    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    // Some phone browsers only capture canvases that are part of the page.
    Object.assign(canvas.style, {
      position: "fixed",
      right: "0",
      bottom: "0",
      width: "2px",
      height: "2px",
      opacity: "0.01",
      pointerEvents: "none",
      zIndex: "-1",
    });
    document.body.appendChild(canvas);
    const ctx = canvas.getContext("2d", { alpha: false });
    if (!ctx) {
      canvas.remove();
      reject(new Error("Could not create the video canvas"));
      return;
    }

    const plot = createPlotter();
    const totalMs = Math.max(1, duration * 1000 + END_HOLD_MS);
    const chunks = [];
    let stream = null;
    let recorder = null;
    let rafId = null;
    let settled = false;
    let paused = false;
    let finishing = false; // true once WE asked the recorder to stop
    let activeElapsed = 0;
    let runStartedAt = 0;
    let lastReport = 0;

    const render = (amount) => plot(ctx, width, height, art, amount, { colourMode, caption });

    const cleanup = () => {
      if (rafId !== null) cancelAnimationFrame(rafId);
      rafId = null;
      document.removeEventListener("visibilitychange", onVisibilityChange);
      if (stream) stream.getTracks().forEach((track) => track.stop());
      canvas.remove();
    };

    const fail = (error) => {
      if (settled) return;
      settled = true;
      cleanup();
      if (recorder && recorder.state !== "inactive") {
        try { recorder.stop(); } catch { /* already stopped */ }
      }
      reject(error);
    };

    const tick = (now) => {
      if (settled || paused || document.hidden) return;
      if (shouldStop()) {
        fail(Object.assign(new Error("Export cancelled"), { code: "cancelled" }));
        return;
      }

      const elapsed = activeElapsed + Math.max(0, now - runStartedAt);
      render(clamp(elapsed / (duration * 1000), 0, 1));

      if (now - lastReport > 250) {
        onProgress(clamp(elapsed / totalMs, 0, 1), clamp(elapsed / (duration * 1000), 0, 1));
        lastReport = now;
      }

      if (elapsed < totalMs) {
        rafId = requestAnimationFrame(tick);
      } else {
        rafId = null;
        finishing = true;
        onProgress(1, 1);
        if (recorder && recorder.state !== "inactive") recorder.stop();
      }
    };

    function onVisibilityChange() {
      if (document.hidden) {
        if (!paused && !settled) {
          activeElapsed += performance.now() - runStartedAt;
          paused = true;
          if (rafId !== null) cancelAnimationFrame(rafId);
          rafId = null;
          if (recorder?.state === "recording") {
            try { recorder.pause(); } catch { /* best-effort pause */ }
          }
        }
      } else if (paused && !settled) {
        paused = false;
        runStartedAt = performance.now();
        if (recorder?.state === "paused") {
          try { recorder.resume(); } catch { /* best-effort resume */ }
        }
        rafId = requestAnimationFrame(tick);
      }
    }

    try {
      render(0); // paint frame zero before the stream opens
      stream = canvas.captureStream(fps);

      const supportedMime = RECORDER_MIME_TYPES.find((type) => {
        try {
          return typeof MediaRecorder.isTypeSupported === "function" && MediaRecorder.isTypeSupported(type);
        } catch {
          return false;
        }
      });
      const options = { videoBitsPerSecond: bitrate };
      if (supportedMime) options.mimeType = supportedMime;
      recorder = new MediaRecorder(stream, options);

      recorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) chunks.push(event.data);
      };
      recorder.onerror = () => {
        fail(new Error("The browser encountered an error while recording."));
      };
      recorder.onstop = () => {
        if (settled) return;
        settled = true;
        cleanup();
        const mimeType = recorder.mimeType || supportedMime || "video/webm";
        const blob = new Blob(chunks, { type: mimeType });
        if (!blob.size) {
          reject(Object.assign(new Error("Empty video"), { code: "empty" }));
          return;
        }
        // Never offer a truncated clip as a successful export. Mobile browsers
        // can stop MediaRecorder when the page is suspended or the encoder fails.
        const elapsed = activeElapsed + (paused ? 0 : Math.max(0, performance.now() - runStartedAt));
        const complete = finishing && elapsed >= totalMs - 300;

        if (!complete) {
          reject(Object.assign(
            new Error("The phone/browser stopped recording before the full animation was captured."),
            { code: "recording-interrupted", elapsedMs: elapsed, expectedMs: totalMs }
          ));
          return;
        }

        resolve({ blob, mimeType, endedEarly: false });
      };

      document.addEventListener("visibilitychange", onVisibilityChange);
      // Avoid fragmented MP4/WebM chunks on mobile Safari. The browser emits
      // one completed Blob when stop() is called.
      recorder.start();
      activeElapsed = 0;
      runStartedAt = performance.now();
      rafId = requestAnimationFrame(tick);
    } catch (error) {
      fail(error);
    }
  });
}

/* One row of the equation window, written like
 *   x(t) = 0.853 + (0.862 − 0.853)t
 *   y(t) = -0.996 · 0 ≤ t ≤ 1
 * A side that does not change is written as a plain number. */
const formatNumber = (value) => (Math.abs(value) < 0.0005 ? 0 : value).toFixed(3);

function formatSide(name, start, end) {
  const a = formatNumber(start);
  const b = formatNumber(end);
  if (a === b) return `${name}(t) = ${a}`;
  return `${name}(t) = ${a} + (${b} − ${a.startsWith("-") ? `(${a})` : a})t`;
}

const Equation = memo(function Equation({ from, to, colour, index, width, height }) {
  const toX = (x) => (x / width) * 2 - 1;
  const toY = (y) => 1 - (y / height) * 2;

  return (
    <div className="equation-row">
      <span className="eq-icon" style={{ background: colour }} />
      <div className="eq-copy">
        <div className="eq-main">{formatSide("x", toX(from[0]), toX(to[0]))}</div>
        <div className="eq-sub">
          {formatSide("y", toY(from[1]), toY(to[1]))} <span>· 0 ≤ t ≤ 1</span>
        </div>
      </div>
      <span className="eq-index">{String(index + 1).padStart(3, "0")}</span>
    </div>
  );
});

function App() {
  const canvasRef = useRef(null);
  const fileRef = useRef(null);
  const rafRef = useRef(null);
  const animationStartRef = useRef(0);
  const exportingRef = useRef(false);
  const cancelExportRef = useRef(false);
  const videoUrlRef = useRef(null);
  const videoBlobRef = useRef(null);
  const videoFilenameRef = useRef(null);
  const plotterRef = useRef(null);
  const jobRef = useRef(0);

  const [imageSrc, setImageSrc] = useState(DEFAULT_IMAGE);
  const [imageName, setImageName] = useState("ornate-portrait.webp");
  const [threshold, setThreshold] = useState(DEFAULT_THRESHOLD);
  const [minLength, setMinLength] = useState(DEFAULT_MIN_LENGTH);
  const [duration, setDuration] = useState(30);
  const [colourMode, setColourMode] = useState("gold");
  const [videoShape, setVideoShape] = useState("vertical");
  const [caption, setCaption] = useState("");
  const [art, setArt] = useState(EMPTY_ART);
  const [progress, setProgress] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [exportMode, setExportMode] = useState("encode"); // "encode" (frame by frame) or "record" (real time)
  const [exportPercent, setExportPercent] = useState(0);
  const [videoReady, setVideoReady] = useState(false);
  const [videoNote, setVideoNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [showSettings, setShowSettings] = useState(true);
  const [error, setError] = useState("");

  const clearReadyVideo = useCallback(() => {
    if (videoUrlRef.current) {
      URL.revokeObjectURL(videoUrlRef.current);
      videoUrlRef.current = null;
      videoBlobRef.current = null;
      videoFilenameRef.current = null;
    }
    setVideoReady(false);
    setVideoNote("");
  }, []);

  useEffect(() => {
    return () => {
      cancelExportRef.current = true; // stops a video export that is still running
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
      if (videoUrlRef.current) URL.revokeObjectURL(videoUrlRef.current);
    };
  }, []);

  const process = useCallback(async (src, t, m) => {
    if (exportingRef.current) return;
    const job = ++jobRef.current;
    clearReadyVideo();
    setBusy(true);
    setError("");
    setPlaying(false);
    setProgress(0);
    if (rafRef.current) cancelAnimationFrame(rafRef.current);

    try {
      await new Promise((resolve) => setTimeout(resolve, 30)); // let the spinner appear
      const result = await extractCurves(src, t, m);
      if (job !== jobRef.current) return; // a newer image replaced this one
      setArt(result);
      if (!result.curves.length) {
        setError("No clear edges found. Try lowering the edge sensitivity.");
      }
    } catch (err) {
      console.error(err);
      if (job !== jobRef.current) return;
      setArt(EMPTY_ART);
      setError("Could not read this image. Please choose a JPG, PNG or WebP image.");
    } finally {
      if (job === jobRef.current) setBusy(false);
    }
  }, [clearReadyVideo]);

  useEffect(() => {
    process(DEFAULT_IMAGE, DEFAULT_THRESHOLD, DEFAULT_MIN_LENGTH);
    // Load the bundled starter portrait once on mount.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const draw = useCallback((amount) => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const pixelWidth = Math.max(1, Math.round(rect.width * dpr));
    const pixelHeight = Math.max(1, Math.round(rect.height * dpr));

    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
      canvas.width = pixelWidth;
      canvas.height = pixelHeight;
    }

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    if (!plotterRef.current) plotterRef.current = createPlotter();
    plotterRef.current(ctx, pixelWidth, pixelHeight, art, amount, { colourMode });
  }, [art, colourMode]);

  useEffect(() => {
    draw(progress);
  }, [draw, progress]);

  useEffect(() => {
    const onResize = () => draw(progress);
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, [draw, progress]);

  const startAnimation = useCallback((fromProgress = 0) => {
    if (!art.curves.length || exportingRef.current) return;
    if (rafRef.current) cancelAnimationFrame(rafRef.current);
    const from = fromProgress >= 1 ? 0 : fromProgress;
    setPlaying(true);
    animationStartRef.current = performance.now() - from * duration * 1000;

    const tick = (now) => {
      const next = clamp(
        (now - animationStartRef.current) / (duration * 1000),
        0,
        1
      );
      setProgress(next);
      if (next < 1) {
        rafRef.current = requestAnimationFrame(tick);
      } else {
        rafRef.current = null;
        setPlaying(false);
      }
    };

    rafRef.current = requestAnimationFrame(tick);
  }, [art, duration]);

  const pause = () => {
    if (rafRef.current) cancelAnimationFrame(rafRef.current);
    rafRef.current = null;
    setPlaying(false);
  };

  const restart = () => {
    if (exportingRef.current) return;
    pause();
    setProgress(0);
    startAnimation(0);
  };

  const handleUpload = (event) => {
    const file = event.target.files?.[0];
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setError("Please select an image file.");
      event.target.value = "";
      return;
    }

    const previousSrc = imageSrc;
    const url = URL.createObjectURL(file);
    setImageSrc(url);
    setImageName(file.name);
    process(url, threshold, minLength);
    if (previousSrc.startsWith("blob:")) URL.revokeObjectURL(previousSrc);
    event.target.value = "";
  };

  const visibleCurves = art.curves.length ? locate(art, progress).index : 0;
  const visibleEquations = countEquations(art, progress);
  const displayed = useMemo(() => {
    const rows = [];
    const oldest = Math.max(0, visibleEquations - 8);
    for (let n = visibleEquations - 1; n >= oldest; n--) {
      rows.push({ n, ...equationAt(art, n) });
    }
    return rows;
  }, [art, visibleEquations]);

  const downloadCanvas = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const link = document.createElement("a");
    link.download = "curve-portrait.png";
    link.href = canvas.toDataURL("image/png");
    link.click();
  };

  const saveReadyVideo = async () => {
    const blob = videoBlobRef.current;
    const url = videoUrlRef.current;
    if (!blob || !url) return;

    const filename = videoFilenameRef.current || "curve-drawing.mp4";

    // Mobile browsers do not consistently honour <a download> for Blob URLs.
    // A real user-triggered share action is more reliable on iOS and Android.
    if (
      looksLikePhone() &&
      typeof navigator !== "undefined" &&
      typeof navigator.share === "function" &&
      typeof File !== "undefined"
    ) {
      try {
        const file = new File([blob], filename, { type: blob.type || "video/mp4" });
        if (!navigator.canShare || navigator.canShare({ files: [file] })) {
          await navigator.share({
            files: [file],
            title: "Curve drawing",
            text: "The completed mathematical portrait animation",
          });
          return;
        }
      } catch (shareError) {
        // The user closing the native share sheet is not an export failure.
        if (shareError?.name === "AbortError") return;
        console.warn("Native video sharing was unavailable; using browser download.", shareError);
      }
    }

    // Keep this inside the button click handler so mobile browsers retain
    // the user's activation permission for the download/open action.
    triggerDownload(url, filename);
  };

  /*
   * Export only the graph animation.
   * The source portrait panel and equation list are deliberately not drawn
   * on the export canvas, so they cannot appear in the downloaded video.
   *
   * 1) Preferred: draw every frame on a fixed clock, encode it to H.264 with
   *    WebCodecs and write an .mp4. The result always has the full length,
   *    no matter how slow the phone is.
   * 2) Fallback (no WebCodecs): record the canvas live with MediaRecorder.
   */
  const downloadAnimation = async () => {
    if (!art.curves.length || exportingRef.current) return;

    clearReadyVideo();
    setError("");
    pause();
    setProgress(0);
    setExportPercent(0);
    setExportMode("encode");
    exportingRef.current = true;
    cancelExportRef.current = false;
    setExporting(true);
    setPlaying(true);

    const { width, height } = VIDEO_SIZES[videoShape];
    const shared = {
      art,
      colourMode,
      caption: caption.trim(),
      duration,
      shouldStop: () => cancelExportRef.current,
    };

    let lastReport = 0;
    const onProgress = (done, drawn) => {
      const now = performance.now();
      if (done < 1 && now - lastReport < 200) return; // keep React updates cheap
      lastReport = now;
      setExportPercent(Math.round(done * 100));
      setProgress(drawn);
    };

    const releaseScreen = await keepScreenAwake();
    try {
      let result;
      try {
        const blob = await encodeWithWebCodecs({ ...shared, width, height, onProgress });
        await assertMinimumVideoDuration(blob, duration + END_HOLD_MS / 1000);
        result = { blob, mimeType: "video/mp4", endedEarly: false };
      } catch (err) {
        if (cancelExportRef.current) return;
        console.warn("Frame-by-frame export is not available here, recording in real time instead:", err);

        lastReport = 0;
        setExportMode("record");
        setExportPercent(0);
        setProgress(0);

        // Real-time fallback is expensive on phones. Use 720x1280 at 24 fps
        // instead of trying to capture a full-resolution 30 fps canvas.
        const phone = looksLikePhone();
        const scale = phone ? 2 / 3 : 1;
        result = await recordRealtime({
          ...shared,
          width: evenSize(width * scale),
          height: evenSize(height * scale),
          bitrate: phone ? 2_500_000 : 8_000_000,
          fps: phone ? 24 : VIDEO_FPS,
          onProgress,
        });
        await assertMinimumVideoDuration(result.blob, duration + END_HOLD_MS / 1000);
      }
      if (cancelExportRef.current) return;

      setProgress(1);
      const url = URL.createObjectURL(result.blob);
      videoUrlRef.current = url;
      videoBlobRef.current = result.blob;
      const extension = result.mimeType.toLowerCase().includes("mp4") ? "mp4" : "webm";
      videoFilenameRef.current = `curve-drawing.${extension}`;
      setVideoNote(
        looksLikePhone()
          ? "Your complete video is ready. Tap Save video and choose Save Video or Save to Files in the phone's share sheet."
          : "Your complete video is ready. Tap Save video to download it."
      );
      setVideoReady(true);
    } catch (err) {
      if (cancelExportRef.current) return;
      console.error("Animation export failed:", err);
      if (err?.code === "unsupported") {
        setError("Video recording is not supported by this browser. Try an up-to-date Chrome, Edge, Firefox or Safari browser.");
      } else if (err?.code === "empty") {
        setError("The browser created an empty video. Please try another browser.");
      } else if (err?.code === "recording-interrupted") {
        const seconds = Math.max(0, Math.round((err.elapsedMs || 0) / 1000));
        setError(
          `Your phone stopped the live recording after about ${seconds} seconds, so the incomplete clip was not saved. Keep this page open and the screen awake, then try again in Chrome or an updated Safari.`
        );
      } else if (err?.code === "video-too-short") {
        setError(
          `The browser produced a ${err.actualDuration.toFixed(1)}-second file instead of the complete animation. It was not saved. Try again with the page in the foreground, or use a newer browser.`
        );
      } else if (err?.code === "invalid-video") {
        setError("The browser created a video file that it cannot read. Please try a newer Chrome or Safari browser.");
      } else {
        setError("Could not create the video. Please try again.");
      }
    } finally {
      await releaseScreen();
      exportingRef.current = false;
      setExporting(false);
      setPlaying(false);
    }
  };

  const encoding = exporting && exportMode === "encode";

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="#">
          <span className="brand-mark">∿</span>
          <span>TRACE<span className="brand-slash">/</span>EQUATION</span>
        </a>

        <div className="top-meta">
          <span className="live-dot" /> MATHEMATICAL PORTRAIT ENGINE
          <span className="version">BETA 01</span>
        </div>

        <button
          className="upload-btn"
          onClick={() => fileRef.current?.click()}
          disabled={exporting}
        >
          <Upload size={15} /> Upload portrait
        </button>
        <input
          ref={fileRef}
          type="file"
          accept="image/*"
          hidden
          disabled={exporting}
          onChange={handleUpload}
        />
      </header>

      <section className="intro">
        <div className="eyebrow"><Sparkles size={13} /> IMAGE → PARAMETRIC CURVES</div>
        <h1>For Lokkhi, with <em>love.</em></h1>
        <p>A mathematical portrait gift, made with love by Avik.</p>
      </section>

      <section className="workspace">
        <div className="graph-panel">
          <div className="panel-head">
            <div>
              <span className="panel-kicker">01 / GRAPHING PLANE</span>
              <h2>Live plotter</h2>
            </div>
            <div className="graph-status">
              <span className="live-dot" />
              {busy ? "ANALYZING" : exporting ? (encoding ? "ENCODING" : "RECORDING") : playing ? "DRAWING" : progress >= 1 ? "COMPLETE" : "STANDBY"}
            </div>
          </div>

          <div className="canvas-wrap">
            <canvas ref={canvasRef} />
            {!art.curves.length && !busy && <div className="canvas-empty">Upload a portrait to begin</div>}
            {art.curves.length > 0 && !busy && !playing && !exporting && progress === 0 && (
              <div className="canvas-empty" style={{ color: "#8da9c9" }}>Press play to start drawing</div>
            )}
            {busy && <div className="processing"><span className="spinner" /> Tracing curves…</div>}
            <div className="plot-legend">
              <span /> CURVE
              <b>{visibleCurves.toLocaleString()} / {art.curves.length.toLocaleString()}</b>
            </div>
          </div>

          <div className="timeline">
            <div className="timeline-label">
              <span>REVEAL PROGRESS</span>
              <b>{Math.round(progress * 100)}%</b>
            </div>
            <div
              className={exporting ? "track track-disabled" : "track"}
              onClick={event => {
                if (exporting) return;
                const rect = event.currentTarget.getBoundingClientRect();
                pause();
                setProgress(clamp((event.clientX - rect.left) / rect.width, 0, 1));
              }}
            >
              <div className="track-fill" style={{ width: `${progress * 100}%` }} />
              <div className="track-thumb" style={{ left: `${progress * 100}%` }} />
            </div>
            <div className="timeline-foot">
              <span>0:00</span>
              <span>{duration.toFixed(0)} SEC</span>
            </div>
          </div>

          <div className="player-controls">
            <div className="transport">
              <button
                className="icon-btn"
                title="Restart"
                onClick={restart}
                disabled={exporting}
              >
                <RotateCcw size={16} />
              </button>
              <button
                className="play-btn"
                onClick={playing ? pause : () => startAnimation(progress)}
                disabled={busy || exporting || !art.curves.length}
              >
                {playing ? <Pause size={16} fill="currentColor" /> : <Play size={16} fill="currentColor" />}
                {playing ? "Pause" : progress >= 1 ? "Replay animation" : "Play animation"}
              </button>
            </div>

            <div className="export-actions">
              <button
                className="icon-btn export-btn"
                title="Download the current graph as a PNG"
                onClick={downloadCanvas}
                disabled={exporting}
              >
                <Download size={16} /><span>Export PNG</span>
              </button>
              <button
                className="icon-btn export-btn video-export-btn"
                title="Download the drawing animation as a video"
                onClick={videoReady ? saveReadyVideo : downloadAnimation}
                disabled={busy || exporting || !art.curves.length}
              >
                <Film size={16} />
                <span>
                  {exporting
                    ? (encoding ? `Encoding… ${exportPercent}%` : "Recording…")
                    : videoReady ? "Share video" : "Download video"}
                </span>
              </button>
            </div>
          </div>

          {exporting && (
            <div className="video-export-note" style={{ padding: "0 19px 13px", color: "#8da9c9", fontSize: 10 }}>
              {encoding
                ? `Building the full ${duration}-second video frame by frame (${exportPercent}%). A slower phone just takes longer. Keep this page open until it is ready.`
                : "Using the phone's live video encoder. Keep this page open, do not switch apps, and keep the screen awake until the video is ready."}
            </div>
          )}
          {videoReady && !exporting && (
            <div className="video-export-note" style={{ padding: "0 19px 13px", color: "#8da9c9", fontSize: 10 }}>
              {videoNote || "Your drawing video is ready. Tap Save video to download it."}
            </div>
          )}
        </div>

        <aside className="side-panel">
          <div className="side-section source-section">
            <div className="section-heading">
              <span className="panel-kicker">02 / SOURCE IMAGE</span>
              <ImageIcon size={16} />
            </div>
            <div className="source-preview">
              <img src={imageSrc} alt="Selected portrait source" />
              <div className="source-overlay">
                <span>INPUT IMAGE</span>
                <b>{imageName}</b>
              </div>
            </div>
            <button
              className="subtle-btn"
              onClick={() => fileRef.current?.click()}
              disabled={exporting}
            >
              <Upload size={14} /> Replace image
            </button>
          </div>

          <div className="side-section equations-section">
            <div className="equations-title">
              <div>
                <span className="panel-kicker">03 / GENERATED FUNCTIONS</span>
                <h3>Equation sequence</h3>
              </div>
              <span className="count-pill">{visibleEquations} / {art.segments}</span>
            </div>
            <div className="equation-list">
              {displayed.length ? displayed.map(({ n, curve, from, to }) => (
                <Equation
                  key={n}
                  from={from}
                  to={to}
                  colour={curve[colourMode]}
                  index={n}
                  width={art.width}
                  height={art.height}
                />
              )) : (
                <div className="equation-placeholder">
                  Press play to reveal the generated parametric equations.
                </div>
              )}
            </div>
            <div className="equation-foot">Showing latest 8 plotted functions</div>
          </div>

          <div className="side-section settings-section">
            <button
              className="section-heading heading-button"
              onClick={() => setShowSettings(!showSettings)}
            >
              <span className="panel-kicker">04 / TRACE SETTINGS</span>
              <span className="heading-right">
                <SlidersHorizontal size={15} />
                <ChevronDown size={14} className={showSettings ? "chevron open" : "chevron"} />
              </span>
            </button>

            {showSettings && (
              <div className="settings-content">
                <label className="range-label">
                  <span>Edge sensitivity</span><b>{threshold}</b>
                </label>
                <input
                  type="range"
                  min="30"
                  max="200"
                  value={threshold}
                  disabled={exporting}
                  onChange={event => setThreshold(+event.target.value)}
                />
                <div className="range-hint"><span>More detail</span><span>Less detail</span></div>

                <label className="range-label detail-label">
                  <span>Shortest curve</span><b>{minLength}px</b>
                </label>
                <input
                  type="range"
                  min="4"
                  max="60"
                  step="1"
                  value={minLength}
                  disabled={exporting}
                  onChange={event => setMinLength(+event.target.value)}
                />
                <div className="range-hint"><span>Keep tiny details</span><span>Cleaner</span></div>

                <label className="range-label duration-label">
                  <span>Animation duration</span><b>{duration}s</b>
                </label>
                <input
                  type="range"
                  min="10"
                  max="90"
                  step="1"
                  value={duration}
                  disabled={exporting}
                  onChange={event => {
                    setDuration(+event.target.value);
                    clearReadyVideo();
                  }}
                />
                <div className="range-hint"><span>10 seconds</span><span>90 seconds</span></div>

                <label className="range-label duration-label">
                  <span>Line colours</span>
                </label>
                <select
                  style={FIELD_STYLE}
                  value={colourMode}
                  disabled={exporting}
                  onChange={event => { setColourMode(event.target.value); clearReadyVideo(); }}
                >
                  <option value="gold">Gold and blue (like the Short)</option>
                  <option value="photo">Colours from my photo</option>
                </select>

                <label className="range-label">
                  <span>Video shape</span>
                </label>
                <select
                  style={FIELD_STYLE}
                  value={videoShape}
                  disabled={exporting}
                  onChange={event => { setVideoShape(event.target.value); clearReadyVideo(); }}
                >
                  <option value="vertical">Vertical 9:16 (Shorts)</option>
                  <option value="landscape">Landscape 16:9</option>
                </select>

                <label className="range-label">
                  <span>Video title (optional)</span>
                </label>
                <input
                  type="text"
                  style={FIELD_STYLE}
                  value={caption}
                  maxLength={80}
                  placeholder="For Lokkhi, with love ❤️"
                  disabled={exporting}
                  onChange={event => { setCaption(event.target.value); clearReadyVideo(); }}
                />

                <button
                  className="apply-btn"
                  onClick={() => process(imageSrc, threshold, minLength)}
                  disabled={busy || exporting}
                >
                  {busy ? "Processing…" : "Regenerate curves"}<span>↗</span>
                </button>
              </div>
            )}
          </div>
        </aside>
      </section>

      {error && <div className="error-toast">{error}</div>}

      <footer>
        <span>TRACE / EQUATION STUDIO</span>
        <span>MADE WITH LOVE FOR LOKKHI · BY AVIK.</span>
        <span>01 — 04</span>
      </footer>
    </main>
  );
}

createRoot(document.getElementById("root")).render(<App />);