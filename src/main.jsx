import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { Upload, Play, Pause, RotateCcw, SlidersHorizontal, Image as ImageIcon, Sparkles, Download, Film, ChevronDown } from "lucide-react";
import "./styles.css";

const DEFAULT_IMAGE = "/default-portrait.webp";

function clamp(n, a, b) { return Math.max(a, Math.min(b, n)); }

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = reject;
    image.src = src;
  });
}

function drawPlot(ctx, width, height, dimensions, strokes, amount) {
  if (!dimensions.width || !dimensions.height) return;
  ctx.fillStyle = "#090d16"; ctx.fillRect(0, 0, width, height);
  const pad = 38;
  const scale = Math.min((width - pad * 2) / dimensions.width, (height - pad * 2) / dimensions.height);
  const plotW = dimensions.width * scale, plotH = dimensions.height * scale;
  const ox = (width - plotW) / 2, oy = (height - plotH) / 2;

  ctx.lineWidth = 1;
  for (let x = ox % 24; x < width; x += 24) {
    ctx.strokeStyle = "rgba(135,158,190,.10)";
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, height); ctx.stroke();
  }
  for (let y = oy % 24; y < height; y += 24) {
    ctx.strokeStyle = "rgba(135,158,190,.10)";
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(width, y); ctx.stroke();
  }
  ctx.strokeStyle = "rgba(178,199,226,.38)";
  ctx.beginPath(); ctx.moveTo(0, height/2); ctx.lineTo(width, height/2); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(width/2, 0); ctx.lineTo(width/2, height); ctx.stroke();

  const count = Math.floor(strokes.length * amount);
  ctx.save();
  ctx.translate(ox, oy); ctx.scale(scale, scale);
  ctx.lineCap = "round"; ctx.lineJoin = "round";
  for (let i = 0; i < count; i++) {
    const pts = strokes[i];
    ctx.beginPath(); ctx.moveTo(pts[0][0], pts[0][1]);
    for (let j = 1; j < pts.length; j++) ctx.lineTo(pts[j][0], pts[j][1]);
    ctx.strokeStyle = `hsla(${207 + (i % 7) * 2}, 82%, 64%, .88)`;
    ctx.lineWidth = 1.15 / scale;
    ctx.stroke();
  }
  const fraction = strokes.length * amount - count;
  if (count < strokes.length && fraction > 0) {
    const pts = strokes[count];
    const n = Math.max(1, Math.floor(pts.length * fraction));
    ctx.beginPath(); ctx.moveTo(pts[0][0], pts[0][1]);
    for (let j = 1; j < n; j++) ctx.lineTo(pts[j][0], pts[j][1]);
    ctx.strokeStyle = "#8cc9ff"; ctx.lineWidth = 1.4 / scale; ctx.stroke();
  }
  ctx.restore();
}

/*
 * Extracts Sobel edges from the actual uploaded image. Each row is divided
 * into contiguous edge runs. These runs are the plotted parametric strokes.
 * The original aspect ratio is preserved; no face-specific template is used.
 */
async function extractStrokes(src, threshold, detail) {
  const image = await loadImage(src);
  const maxW = 680;
  const scale = Math.min(1, maxW / image.naturalWidth);
  const w = Math.max(2, Math.round(image.naturalWidth * scale));
  const h = Math.max(2, Math.round(image.naturalHeight * scale));
  const off = document.createElement("canvas");
  off.width = w; off.height = h;
  const ctx = off.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(image, 0, 0, w, h);
  const rgba = ctx.getImageData(0, 0, w, h).data;
  const gray = new Float32Array(w * h);
  for (let i = 0; i < gray.length; i++) {
    const p = i * 4;
    gray[i] = 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
  }
  const edge = new Uint8Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const gx = -gray[i-w-1] + gray[i-w+1] - 2*gray[i-1] + 2*gray[i+1] - gray[i+w-1] + gray[i+w+1];
      const gy = -gray[i-w-1] - 2*gray[i-w] - gray[i-w+1] + gray[i+w-1] + 2*gray[i+w] + gray[i+w+1];
      if (Math.hypot(gx, gy) >= threshold) edge[i] = 1;
    }
  }

  const strokes = [];
  const rowStep = Math.max(1, Math.round(detail));
  const minRun = 2;
  for (let y = 1; y < h - 1; y += rowStep) {
    let start = -1;
    for (let x = 1; x <= w; x++) {
      const on = x < w && edge[y * w + x] === 1;
      if (on && start < 0) start = x;
      if (!on && start >= 0) {
        if (x - start >= minRun) {
          // Keep the curve as a sampled polyline so fine contour changes survive.
          const pts = [];
          for (let xx = start; xx < x; xx += 2) pts.push([xx, y]);
          pts.push([x - 1, y]);
          strokes.push(pts);
        }
        start = -1;
      }
    }
  }
  // A stable order makes the drawing reveal from top to bottom like a plotter.
  return { strokes, width: w, height: h, sourceWidth: image.naturalWidth, sourceHeight: image.naturalHeight };
}

function Equation({ stroke, index, width, height }) {
  const first = stroke[0], last = stroke[stroke.length - 1];
  const x1 = (first[0] / width * 2 - 1).toFixed(3);
  const x2 = (last[0] / width * 2 - 1).toFixed(3);
  const y = (1 - first[1] / height * 2).toFixed(3);
  return <div className="equation-row">
    <span className="eq-icon" style={{ background: `hsl(${205 + (index % 5) * 8} 78% 62%)` }} />
    <div className="eq-copy">
      <div className="eq-main">x(t) = {x1} + ({x2} − {x1})t</div>
      <div className="eq-sub">y(t) = {y} <span>· 0 ≤ t ≤ 1</span></div>
    </div>
    <span className="eq-index">{String(index + 1).padStart(3, "0")}</span>
  </div>;
}

function drawVideoFrame(ctx, { sourceImage, strokes, dimensions, amount, imageName, duration }) {
  const width = 1280, height = 720;
  const visibleCount = Math.floor(strokes.length * amount);
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#080b12";
  ctx.fillRect(0, 0, width, height);

  ctx.fillStyle = "#e9edf5";
  ctx.font = "600 20px 'DM Sans', sans-serif";
  ctx.fillText("FOR LOKKHI, WITH LOVE", 32, 48);
  ctx.fillStyle = "#8a9bb1";
  ctx.font = "11px 'DM Mono', monospace";
  ctx.textAlign = "right";
  ctx.fillText(`A GIFT FROM AVIK  ·  ${duration} SEC`, 1248, 45);
  ctx.textAlign = "left";
  ctx.strokeStyle = "#27354a";
  ctx.beginPath(); ctx.moveTo(32, 76); ctx.lineTo(1248, 76); ctx.stroke();

  const panels = [
    { x: 32, y: 96, w: 300, h: 592 },
    { x: 348, y: 96, w: 516, h: 592 },
    { x: 880, y: 96, w: 368, h: 592 },
  ];
  for (const panel of panels) {
    ctx.fillStyle = "#0d131e";
    ctx.fillRect(panel.x, panel.y, panel.w, panel.h);
    ctx.strokeStyle = "#27354a";
    ctx.strokeRect(panel.x + .5, panel.y + .5, panel.w - 1, panel.h - 1);
  }

  ctx.fillStyle = "#91a5bd";
  ctx.font = "10px 'DM Mono', monospace";
  ctx.fillText("SOURCE IMAGE", 52, 126);
  const imageBox = { x: 52, y: 146, w: 260, h: 492 };
  ctx.save();
  ctx.beginPath(); ctx.rect(imageBox.x, imageBox.y, imageBox.w, imageBox.h); ctx.clip();
  const scale = Math.max(imageBox.w / sourceImage.naturalWidth, imageBox.h / sourceImage.naturalHeight);
  const cropWidth = imageBox.w / scale, cropHeight = imageBox.h / scale;
  const cropX = (sourceImage.naturalWidth - cropWidth) / 2;
  const cropY = (sourceImage.naturalHeight - cropHeight) * .37;
  ctx.drawImage(sourceImage, cropX, cropY, cropWidth, cropHeight, imageBox.x, imageBox.y, imageBox.w, imageBox.h);
  ctx.restore();
  ctx.fillStyle = "#7d8da2";
  ctx.font = "9px 'DM Mono', monospace";
  ctx.fillText("INPUT  ·  " + imageName, 52, 664, 260);

  ctx.fillStyle = "#91a5bd";
  ctx.font = "10px 'DM Mono', monospace";
  ctx.fillText("LIVE GRAPH", 368, 126);
  ctx.save();
  ctx.beginPath(); ctx.rect(368, 146, 476, 500); ctx.clip();
  ctx.translate(368, 146);
  drawPlot(ctx, 476, 500, dimensions, strokes, amount);
  ctx.restore();
  ctx.fillStyle = "#7d8da2";
  ctx.font = "9px 'DM Mono', monospace";
  ctx.fillText(`EDGE TRACE  ·  ${visibleCount.toLocaleString()} / ${strokes.length.toLocaleString()}`, 368, 666);

  ctx.fillStyle = "#91a5bd";
  ctx.font = "10px 'DM Mono', monospace";
  ctx.fillText("EQUATION SEQUENCE", 900, 126);
  ctx.textAlign = "right";
  ctx.fillStyle = "#a6cfff";
  ctx.fillText(`${visibleCount} / ${strokes.length}`, 1228, 126);
  ctx.textAlign = "left";
  ctx.strokeStyle = "#ffffff18";
  ctx.beginPath(); ctx.moveTo(900, 140); ctx.lineTo(1228, 140); ctx.stroke();

  const visibleStrokes = strokes.slice(Math.max(0, visibleCount - 8), visibleCount).reverse();
  if (!visibleStrokes.length) {
    ctx.fillStyle = "#77879b";
    ctx.font = "12px 'DM Sans', sans-serif";
    ctx.fillText("Equations appear as the portrait is drawn.", 900, 176, 318);
  }
  visibleStrokes.forEach((stroke, row) => {
    const first = stroke[0], last = stroke[stroke.length - 1];
    const x1 = (first[0] / dimensions.width * 2 - 1).toFixed(3);
    const x2 = (last[0] / dimensions.width * 2 - 1).toFixed(3);
    const y = (1 - first[1] / dimensions.height * 2).toFixed(3);
    const top = 158 + row * 59;
    const color = `hsl(${205 + ((visibleCount - row - 1) % 5) * 8} 78% 62%)`;
    ctx.fillStyle = color;
    ctx.fillRect(900, top + 2, 3, 42);
    ctx.fillStyle = "#d5e0ee";
    ctx.font = "11px 'DM Mono', monospace";
    ctx.fillText(`x(t) = ${x1} + (${x2} − ${x1})t`, 912, top + 17, 304);
    ctx.fillStyle = "#91a5bd";
    ctx.font = "10px 'DM Mono', monospace";
    ctx.fillText(`y(t) = ${y} · 0 ≤ t ≤ 1`, 912, top + 35, 304);
    ctx.textAlign = "right";
    ctx.fillStyle = "#687b94";
    ctx.font = "9px 'DM Mono', monospace";
    ctx.fillText(String(visibleCount - row).padStart(3, "0"), 1228, top + 17);
    ctx.textAlign = "left";
    if (row < visibleStrokes.length - 1) {
      ctx.strokeStyle = "#ffffff0e";
      ctx.beginPath(); ctx.moveTo(900, top + 53); ctx.lineTo(1228, top + 53); ctx.stroke();
    }
  });
  ctx.fillStyle = "#65758b";
  ctx.font = "9px 'DM Mono', monospace";
  ctx.fillText("SHOWING LATEST 8 PLOTTED FUNCTIONS", 900, 666);
}

function App() {
  const canvasRef = useRef(null);
  const fileRef = useRef(null);
  const rafRef = useRef(null);
  const startedRef = useRef(0);
  const exportingRef = useRef(false);
  const [imageSrc, setImageSrc] = useState(DEFAULT_IMAGE);
  const [imageName, setImageName] = useState("ornate-portrait.webp");
  const [threshold, setThreshold] = useState(95);
  const [detail, setDetail] = useState(2);
  const [duration, setDuration] = useState(12);
  const [strokes, setStrokes] = useState([]);
  const [dimensions, setDimensions] = useState({ width: 0, height: 0 });
  const [progress, setProgress] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [busy, setBusy] = useState(false);
  const [showSettings, setShowSettings] = useState(true);
  const [error, setError] = useState("");

  const process = useCallback(async (src = imageSrc, t = threshold, d = detail) => {
    if (exportingRef.current) return;
    setBusy(true); setError(""); setPlaying(false); setProgress(0);
    if (rafRef.current) cancelAnimationFrame(rafRef.current);
    try {
      const result = await extractStrokes(src, t, d);
      setStrokes(result.strokes);
      setDimensions({ width: result.width, height: result.height });
      if (!result.strokes.length) setError("No clear edges found. Try lowering the edge threshold.");
    } catch {
      setError("Could not read this image. Please choose a JPG, PNG or WebP image.");
    } finally { setBusy(false); }
  }, [imageSrc, threshold, detail]);

  useEffect(() => { process(DEFAULT_IMAGE); return () => rafRef.current && cancelAnimationFrame(rafRef.current); }, []);

  const draw = useCallback((amount) => {
    const canvas = canvasRef.current;
    if (!canvas || !dimensions.width || !dimensions.height) return;
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = Math.max(1, Math.round(rect.width * dpr));
    const ch = Math.max(1, Math.round(rect.height * dpr));
    if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawPlot(ctx, rect.width, rect.height, dimensions, strokes, amount);
  }, [dimensions, strokes]);

  useEffect(() => { draw(progress); }, [draw, progress]);

  useEffect(() => {
    const onResize = () => draw(progress);
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, [draw, progress]);

  const animate = useCallback(() => {
    if (!strokes.length) return;
    setPlaying(true);
    startedRef.current = performance.now() - progress * duration * 1000;
    const tick = (now) => {
      const next = clamp((now - startedRef.current) / (duration * 1000), 0, 1);
      setProgress(next);
      if (next < 1) rafRef.current = requestAnimationFrame(tick);
      else setPlaying(false);
    };
    rafRef.current = requestAnimationFrame(tick);
  }, [strokes.length, progress, duration]);

  const pause = () => {
    if (rafRef.current) cancelAnimationFrame(rafRef.current);
    setPlaying(false);
  };
  const restart = () => {
    pause(); setProgress(0);
    requestAnimationFrame(() => animate());
  };
  const handleUpload = (event) => {
    const file = event.target.files?.[0];
    if (!file) return;
    if (!file.type.startsWith("image/")) { setError("Please select an image file."); return; }
    const url = URL.createObjectURL(file);
    setImageSrc(url); setImageName(file.name);
    process(url, threshold, detail);
  };
  const visibleEquations = Math.floor(strokes.length * progress);
  const displayed = useMemo(() => strokes.slice(Math.max(0, visibleEquations - 8), visibleEquations).reverse(), [strokes, visibleEquations]);

  const downloadCanvas = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const link = document.createElement("a");
    link.download = "equation-portrait.png";
    link.href = canvas.toDataURL("image/png");
    link.click();
  };

  const downloadAnimation = async () => {
    const graphCanvas = canvasRef.current;
    if (!graphCanvas || !strokes.length || exportingRef.current) return;
    if (!HTMLCanvasElement.prototype.captureStream || !window.MediaRecorder) {
      setError("Animation video export is not supported in this browser. Try a recent version of Chrome, Edge, Firefox, or Safari.");
      return;
    }

    const mimeTypes = [
      "video/mp4;codecs=avc1.42E01E",
      "video/mp4",
      "video/webm;codecs=vp9",
      "video/webm;codecs=vp8",
      "video/webm",
    ];
    const mimeType = mimeTypes.find(type => MediaRecorder.isTypeSupported?.(type));
    exportingRef.current = true;
    setExporting(true);
    setError("");
    setPlaying(false);
    if (rafRef.current) cancelAnimationFrame(rafRef.current);
    setProgress(0);

    let stream;
    try {
      const sourceImage = await loadImage(imageSrc);
      const videoCanvas = document.createElement("canvas");
      videoCanvas.width = 1280;
      videoCanvas.height = 720;
      const ctx = videoCanvas.getContext("2d");
      if (!ctx) throw new Error("Canvas unavailable");
      const renderFrame = amount => {
        draw(amount);
        drawVideoFrame(ctx, { sourceImage, strokes, dimensions, amount, imageName, duration });
      };
      renderFrame(0);
      stream = videoCanvas.captureStream(30);
      const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      const chunks = [];
      let recordingFailed = false;
      recorder.ondataavailable = event => {
        if (event.data.size) chunks.push(event.data);
      };
      recorder.onerror = () => {
        recordingFailed = true;
        if (rafRef.current) cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
        setPlaying(false);
        setError("Could not record this animation. Please try again in a supported browser.");
        stream.getTracks().forEach(track => track.stop());
        exportingRef.current = false;
        setExporting(false);
      };
      recorder.onstop = () => {
        if (recordingFailed) return;
        const actualType = recorder.mimeType || mimeType || "video/webm";
        const blob = new Blob(chunks, { type: actualType });
        stream.getTracks().forEach(track => track.stop());
        exportingRef.current = false;
        setExporting(false);
        if (!blob.size) {
          setError("The animation video was empty. Please try exporting again.");
          return;
        }
        const extension = actualType.includes("mp4") ? "mp4" : "webm";
        const baseName = imageName.replace(/\.[^.]+$/, "").replace(/[^a-z0-9_-]+/gi, "-") || "equation-portrait";
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        link.href = url;
        link.download = `${baseName}-animation.${extension}`;
        link.click();
        setTimeout(() => URL.revokeObjectURL(url), 60_000);
      };

      recorder.start();
      setPlaying(true);
      const animationStartedAt = performance.now();
      const recordFrame = now => {
        const next = clamp((now - animationStartedAt) / (duration * 1000), 0, 1);
        setProgress(next);
        renderFrame(next);
        if (next < 1) {
          rafRef.current = requestAnimationFrame(recordFrame);
        } else {
          rafRef.current = null;
          setPlaying(false);
          setTimeout(() => recorder.state !== "inactive" && recorder.stop(), 250);
        }
      };
      rafRef.current = requestAnimationFrame(recordFrame);
    } catch {
      if (stream) stream.getTracks().forEach(track => track.stop());
      exportingRef.current = false;
      setExporting(false);
      setPlaying(false);
      setError("Could not prepare the full animation video. Please try again.");
    }
  };

  return <main className="app-shell">
    <header className="topbar">
      <a className="brand" href="#"><span className="brand-mark">∿</span><span>TRACE<span className="brand-slash">/</span>EQUATION</span></a>
      <div className="top-meta"><span className="live-dot" /> MATHEMATICAL PORTRAIT ENGINE <span className="version">BETA 01</span></div>
      <button className="upload-btn" onClick={() => fileRef.current?.click()} disabled={exporting}><Upload size={15}/> Upload portrait</button>
      <input ref={fileRef} type="file" accept="image/*" hidden disabled={exporting} onChange={handleUpload}/>
    </header>

    <section className="intro">
      <div className="eyebrow"><Sparkles size={13}/> IMAGE → PARAMETRIC CURVES</div>
      <h1>For Lokkhi, with <em>love.</em></h1>
      <p>A mathematical portrait gift, made with love by Avik.</p>
    </section>

    <section className="workspace">
      <div className="graph-panel">
        <div className="panel-head">
          <div><span className="panel-kicker">01 / GRAPHING PLANE</span><h2>Live plotter</h2></div>
          <div className="graph-status"><span className="live-dot"/>{busy ? "ANALYZING" : playing ? "PLOTTING" : progress >= 1 ? "COMPLETE" : "STANDBY"}</div>
        </div>
        <div className="canvas-wrap">
          <canvas ref={canvasRef} />
          {!strokes.length && !busy && <div className="canvas-empty">Upload a portrait to begin</div>}
          {busy && <div className="processing"><span className="spinner"/> Extracting contours…</div>}
          <div className="axis-label axis-x">x</div><div className="axis-label axis-y">y</div>
          <div className="plot-legend"><span/> EDGE TRACE <b>{visibleEquations.toLocaleString()} / {strokes.length.toLocaleString()}</b></div>
        </div>
        <div className="timeline">
          <div className="timeline-label"><span>REVEAL PROGRESS</span><b>{Math.round(progress * 100)}%</b></div>
          <div className={exporting ? "track track-disabled" : "track"} onClick={(e) => { if (exporting) return; const r = e.currentTarget.getBoundingClientRect(); pause(); setProgress(clamp((e.clientX-r.left)/r.width,0,1)); }}><div className="track-fill" style={{width:`${progress*100}%`}}/><div className="track-thumb" style={{left:`${progress*100}%`}}/></div>
          <div className="timeline-foot"><span>0:00</span><span>{duration.toFixed(0)} SEC</span></div>
        </div>
        <div className="player-controls">
          <div className="transport">
            <button className="icon-btn" title="Restart" onClick={restart} disabled={exporting}><RotateCcw size={16}/></button>
            <button className="play-btn" onClick={playing ? pause : animate} disabled={busy || exporting || !strokes.length}>{playing ? <Pause size={16} fill="currentColor"/> : <Play size={16} fill="currentColor"/>}{playing ? "Pause" : progress >= 1 ? "Replay animation" : "Play animation"}</button>
          </div>
          <div className="export-actions">
            <button className="icon-btn export-btn" title="Download the current graph frame as a PNG" onClick={downloadCanvas}><Download size={16}/><span>Export PNG</span></button>
            <button className="icon-btn export-btn video-export-btn" title="Download the full animation with the original portrait, live graph, and equation sequence" onClick={downloadAnimation} disabled={busy || exporting || !strokes.length}><Film size={16}/><span>{exporting ? "Recording…" : "Download video"}</span></button>
          </div>
        </div>
      </div>

      <aside className="side-panel">
        <div className="side-section source-section">
          <div className="section-heading"><span className="panel-kicker">02 / SOURCE IMAGE</span><ImageIcon size={16}/></div>
          <div className="source-preview">
            <img src={imageSrc} alt="Selected portrait source"/>
            <div className="source-overlay"><span>INPUT IMAGE</span><b>{imageName}</b></div>
          </div>
          <button className="subtle-btn" onClick={() => fileRef.current?.click()}><Upload size={14}/> Replace image</button>
        </div>

        <div className="side-section equations-section">
          <div className="equations-title"><div><span className="panel-kicker">03 / GENERATED FUNCTIONS</span><h3>Equation sequence</h3></div><span className="count-pill">{visibleEquations} / {strokes.length}</span></div>
          <div className="equation-list">
            {displayed.length ? displayed.map((stroke, i) => <Equation key={visibleEquations-i} stroke={stroke} index={visibleEquations-i-1} width={dimensions.width} height={dimensions.height}/>) : <div className="equation-placeholder">Press play to reveal the generated parametric equations.</div>}
          </div>
          <div className="equation-foot">Showing latest 8 plotted functions</div>
        </div>

        <div className="side-section settings-section">
          <button className="section-heading heading-button" onClick={() => setShowSettings(!showSettings)}>
            <span className="panel-kicker">04 / TRACE SETTINGS</span><span className="heading-right"><SlidersHorizontal size={15}/><ChevronDown size={14} className={showSettings ? "chevron open" : "chevron"}/></span>
          </button>
          {showSettings && <div className="settings-content">
            <label className="range-label"><span>Edge sensitivity</span><b>{threshold}</b></label>
            <input type="range" min="35" max="190" value={threshold} onChange={e => setThreshold(+e.target.value)}/>
            <div className="range-hint"><span>More detail</span><span>Less detail</span></div>
            <label className="range-label detail-label"><span>Trace density</span><b>{detail === 1 ? "Fine" : detail === 2 ? "Balanced" : "Loose"}</b></label>
            <input type="range" min="1" max="5" step="1" value={detail} onChange={e => setDetail(+e.target.value)}/>
            <div className="range-hint"><span>Dense</span><span>Sparse</span></div>
            <label className="range-label duration-label"><span>Animation duration</span><b>{duration}s</b></label>
            <input type="range" min="6" max="60" step="1" value={duration} disabled={exporting} onChange={e => setDuration(+e.target.value)}/>
            <div className="range-hint"><span>6 seconds</span><span>60 seconds</span></div>
            <button className="apply-btn" onClick={() => process(imageSrc, threshold, detail)} disabled={busy || exporting}>{busy ? "Processing…" : "Regenerate equations"} <span>↗</span></button>
          </div>}
        </div>
      </aside>
    </section>

    {error && <div className="error-toast">{error}</div>}
    <footer><span>TRACE / EQUATION STUDIO</span><span>MADE WITH LOVE FOR LOKKHI · BY AVIK.</span><span>01 — 04</span></footer>
  </main>;
}

createRoot(document.getElementById("root")).render(<App/>);
