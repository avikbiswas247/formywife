import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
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
const VIDEO_WIDTH = 1280;
const VIDEO_HEIGHT = 720;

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

/*
 * Draws only the mathematical graph.
 * This function is shared by the on-page preview and the exported video.
 */
function drawPlot(ctx, width, height, dimensions, strokes, amount) {
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#090d16";
  ctx.fillRect(0, 0, width, height);

  if (!dimensions.width || !dimensions.height || !strokes.length) return;

  const pad = Math.max(28, Math.min(width, height) * 0.055);
  const scale = Math.min(
    (width - pad * 2) / dimensions.width,
    (height - pad * 2) / dimensions.height
  );
  const plotW = dimensions.width * scale;
  const plotH = dimensions.height * scale;
  const ox = (width - plotW) / 2;
  const oy = (height - plotH) / 2;

  // Graph-paper grid.
  ctx.save();
  ctx.lineWidth = 1;
  const gridStep = Math.max(18, Math.min(32, Math.round(width / 45)));
  for (let x = ox % gridStep; x < width; x += gridStep) {
    ctx.strokeStyle = "rgba(135,158,190,.105)";
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
    ctx.stroke();
  }
  for (let y = oy % gridStep; y < height; y += gridStep) {
    ctx.strokeStyle = "rgba(135,158,190,.105)";
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
    ctx.stroke();
  }

  // Main axes.
  ctx.strokeStyle = "rgba(178,199,226,.40)";
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(0, height / 2);
  ctx.lineTo(width, height / 2);
  ctx.moveTo(width / 2, 0);
  ctx.lineTo(width / 2, height);
  ctx.stroke();

  // Draw the contour strokes in their top-to-bottom order.
  const safeAmount = clamp(amount, 0, 1);
  const total = strokes.length * safeAmount;
  const completeCount = Math.min(strokes.length, Math.floor(total));
  const partialAmount = total - completeCount;

  ctx.save();
  ctx.translate(ox, oy);
  ctx.scale(scale, scale);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  for (let i = 0; i < completeCount; i++) {
    const points = strokes[i];
    if (!points || points.length < 2) continue;

    ctx.beginPath();
    ctx.moveTo(points[0][0], points[0][1]);
    for (let j = 1; j < points.length; j++) {
      ctx.lineTo(points[j][0], points[j][1]);
    }
    ctx.strokeStyle = `hsla(${207 + (i % 7) * 2}, 82%, 66%, .92)`;
    ctx.lineWidth = 1.25 / scale;
    ctx.stroke();
  }

  // The current stroke glows slightly as the plotter draws it.
  if (completeCount < strokes.length && partialAmount > 0) {
    const points = strokes[completeCount];
    if (points?.length) {
      const pointCount = Math.max(
        1,
        Math.min(points.length, Math.ceil(points.length * partialAmount))
      );

      ctx.beginPath();
      ctx.moveTo(points[0][0], points[0][1]);
      for (let j = 1; j < pointCount; j++) {
        ctx.lineTo(points[j][0], points[j][1]);
      }
      ctx.strokeStyle = "rgba(140, 201, 255, .98)";
      ctx.lineWidth = 1.7 / scale;
      ctx.shadowColor = "rgba(91, 174, 255, .8)";
      ctx.shadowBlur = 7 / scale;
      ctx.stroke();
      ctx.shadowBlur = 0;
    }
  }

  // A faint horizontal sweep makes the top-to-bottom reveal easier to follow.
  const sweepY = dimensions.height * safeAmount;
  ctx.beginPath();
  ctx.moveTo(0, sweepY);
  ctx.lineTo(dimensions.width, sweepY);
  ctx.strokeStyle = "rgba(111, 184, 255, .28)";
  ctx.lineWidth = 1 / scale;
  ctx.shadowColor = "rgba(111, 184, 255, .65)";
  ctx.shadowBlur = 9 / scale;
  ctx.stroke();
  ctx.shadowBlur = 0;

  ctx.restore();
  ctx.restore();
}

/*
 * Sobel edge extraction. Strokes are sorted by their vertical position,
 * so the graph is revealed row by row from the top of the portrait downward.
 */
async function extractStrokes(src, threshold, detail) {
  const image = await loadImage(src);
  const maxW = 680;
  const scale = Math.min(1, maxW / image.naturalWidth);
  const width = Math.max(2, Math.round(image.naturalWidth * scale));
  const height = Math.max(2, Math.round(image.naturalHeight * scale));

  const offscreen = document.createElement("canvas");
  offscreen.width = width;
  offscreen.height = height;
  const context = offscreen.getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("Canvas context unavailable");

  context.drawImage(image, 0, 0, width, height);
  const rgba = context.getImageData(0, 0, width, height).data;
  const gray = new Float32Array(width * height);

  for (let i = 0; i < gray.length; i++) {
    const p = i * 4;
    gray[i] = 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
  }

  const edge = new Uint8Array(width * height);
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const i = y * width + x;
      const gx =
        -gray[i - width - 1] + gray[i - width + 1] -
        2 * gray[i - 1] + 2 * gray[i + 1] -
        gray[i + width - 1] + gray[i + width + 1];
      const gy =
        -gray[i - width - 1] - 2 * gray[i - width] - gray[i - width + 1] +
        gray[i + width - 1] + 2 * gray[i + width] + gray[i + width + 1];
      if (Math.hypot(gx, gy) >= threshold) edge[i] = 1;
    }
  }

  const strokes = [];
  const rowStep = Math.max(1, Math.round(detail));

  for (let y = 1; y < height - 1; y += rowStep) {
    let start = -1;
    for (let x = 1; x <= width; x++) {
      const isEdge = x < width && edge[y * width + x] === 1;
      if (isEdge && start < 0) start = x;

      if (!isEdge && start >= 0) {
        if (x - start >= 2) {
          const points = [];
          for (let xx = start; xx < x; xx += 2) points.push([xx, y]);
          points.push([x - 1, y]);
          if (points.length >= 2) strokes.push(points);
        }
        start = -1;
      }
    }
  }

  // Explicit top-to-bottom order; left-to-right within each sampled row.
  strokes.sort((a, b) => {
    const yDifference = a[0][1] - b[0][1];
    return yDifference || a[0][0] - b[0][0];
  });

  return {
    strokes,
    width,
    height,
    sourceWidth: image.naturalWidth,
    sourceHeight: image.naturalHeight,
  };
}

function Equation({ stroke, index, width, height }) {
  const first = stroke[0];
  const last = stroke[stroke.length - 1];
  const x1 = (first[0] / width * 2 - 1).toFixed(3);
  const x2 = (last[0] / width * 2 - 1).toFixed(3);
  const y = (1 - first[1] / height * 2).toFixed(3);

  return (
    <div className="equation-row">
      <span
        className="eq-icon"
        style={{ background: `hsl(${205 + (index % 5) * 8} 78% 62%)` }}
      />
      <div className="eq-copy">
        <div className="eq-main">
          x(t) = {x1} + ({x2} − {x1})t
        </div>
        <div className="eq-sub">
          y(t) = {y} <span>· 0 ≤ t ≤ 1</span>
        </div>
      </div>
      <span className="eq-index">{String(index + 1).padStart(3, "0")}</span>
    </div>
  );
}

function App() {
  const canvasRef = useRef(null);
  const fileRef = useRef(null);
  const rafRef = useRef(null);
  const animationStartRef = useRef(0);
  const exportingRef = useRef(false);
  const videoUrlRef = useRef(null);
  const videoFilenameRef = useRef(null);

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
  const [videoReady, setVideoReady] = useState(false);
  const [busy, setBusy] = useState(false);
  const [showSettings, setShowSettings] = useState(true);
  const [error, setError] = useState("");

  const clearReadyVideo = useCallback(() => {
    if (videoUrlRef.current) {
      URL.revokeObjectURL(videoUrlRef.current);
      videoUrlRef.current = null;
      videoFilenameRef.current = null;
    }
    setVideoReady(false);
  }, []);

  useEffect(() => {
    return () => {
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
      if (videoUrlRef.current) URL.revokeObjectURL(videoUrlRef.current);
    };
  }, []);

  const process = useCallback(async (src = imageSrc, t = threshold, d = detail) => {
    if (exportingRef.current) return;
    clearReadyVideo();
    setBusy(true);
    setError("");
    setPlaying(false);
    setProgress(0);
    if (rafRef.current) cancelAnimationFrame(rafRef.current);

    try {
      const result = await extractStrokes(src, t, d);
      setStrokes(result.strokes);
      setDimensions({ width: result.width, height: result.height });
      if (!result.strokes.length) {
        setError("No clear edges found. Try lowering the edge threshold.");
      }
    } catch (err) {
      console.error(err);
      setError("Could not read this image. Please choose a JPG, PNG or WebP image.");
    } finally {
      setBusy(false);
    }
  }, [imageSrc, threshold, detail, clearReadyVideo]);

  useEffect(() => {
    process(DEFAULT_IMAGE);
    // Load the bundled starter portrait once on mount.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const draw = useCallback((amount) => {
    const canvas = canvasRef.current;
    if (!canvas || !dimensions.width || !dimensions.height) return;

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
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawPlot(ctx, rect.width, rect.height, dimensions, strokes, amount);
  }, [dimensions, strokes]);

  useEffect(() => {
    draw(progress);
  }, [draw, progress]);

  useEffect(() => {
    const onResize = () => draw(progress);
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, [draw, progress]);

  const startAnimation = useCallback((fromProgress = 0) => {
    if (!strokes.length || exportingRef.current) return;
    setPlaying(true);
    animationStartRef.current = performance.now() - fromProgress * duration * 1000;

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
  }, [strokes.length, duration]);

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
    process(url, threshold, detail);
    if (previousSrc.startsWith("blob:")) URL.revokeObjectURL(previousSrc);
    event.target.value = "";
  };

  const visibleEquations = Math.floor(strokes.length * progress);
  const displayed = useMemo(
    () => strokes
      .slice(Math.max(0, visibleEquations - 8), visibleEquations)
      .reverse(),
    [strokes, visibleEquations]
  );

  const downloadCanvas = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const link = document.createElement("a");
    link.download = "equation-portrait.png";
    link.href = canvas.toDataURL("image/png");
    link.click();
  };

  const saveReadyVideo = () => {
    if (!videoUrlRef.current) return;
    const link = document.createElement("a");
    link.href = videoUrlRef.current;
    link.download = videoFilenameRef.current || "portrait-plot-animation.webm";
    link.rel = "noopener";
    document.body.appendChild(link);
    link.click();
    link.remove();
  };

  /*
   * Export only the graph animation.
   * The source portrait panel and equation list are deliberately not drawn
   * on the recording canvas, so they cannot appear in the downloaded video.
   */
  const downloadAnimation = async () => {
    if (!strokes.length || exportingRef.current) return;

    if (
      typeof HTMLCanvasElement === "undefined" ||
      !HTMLCanvasElement.prototype.captureStream ||
      typeof window.MediaRecorder === "undefined"
    ) {
      setError("Video recording is not supported by this browser. Try an up-to-date Chrome, Edge, Firefox or Safari browser.");
      return;
    }

    clearReadyVideo();
    setError("");
    pause();
    setProgress(0);
    exportingRef.current = true;
    setExporting(true);
    setPlaying(true);

    let stream = null;
    let recorder = null;
    let wakeLock = null;
    let rafId = null;
    let stopTimer = null;
    let settled = false;
    let paused = false;
    let activeElapsed = 0;
    let runStartedAt = 0;
    let lastUiUpdate = 0;
    const chunks = [];

    const videoCanvas = document.createElement("canvas");
    videoCanvas.width = VIDEO_WIDTH;
    videoCanvas.height = VIDEO_HEIGHT;
    const videoContext = videoCanvas.getContext("2d", { alpha: false });

    if (!videoContext) {
      exportingRef.current = false;
      setExporting(false);
      setPlaying(false);
      setError("Could not create the video canvas.");
      return;
    }

    const releaseWakeLock = async () => {
      if (wakeLock) {
        try {
          await wakeLock.release();
        } catch {
          // Wake Lock release is best-effort.
        }
        wakeLock = null;
      }
    };

    const requestWakeLock = async () => {
      if (!("wakeLock" in navigator) || document.hidden || wakeLock) return;
      try {
        wakeLock = await navigator.wakeLock.request("screen");
        wakeLock.addEventListener("release", () => {
          wakeLock = null;
        }, { once: true });
      } catch {
        // Not all browsers/devices allow Wake Lock.
      }
    };

    const cleanup = () => {
      if (rafId !== null) cancelAnimationFrame(rafId);
      if (stopTimer !== null) window.clearTimeout(stopTimer);
      rafId = null;
      stopTimer = null;
      document.removeEventListener("visibilitychange", onVisibilityChange);
      releaseWakeLock();
      if (stream) stream.getTracks().forEach(track => track.stop());
    };

    const fail = (message) => {
      if (settled) return;
      settled = true;
      cleanup();
      exportingRef.current = false;
      setExporting(false);
      setPlaying(false);
      setError(message);
      if (recorder && recorder.state !== "inactive") {
        try { recorder.stop(); } catch { /* already stopped */ }
      }
    };

    const finishRecording = () => {
      if (settled || !recorder || recorder.state === "inactive") return;
      // Leave the final, fully drawn frame on screen long enough to be encoded.
      stopTimer = window.setTimeout(() => {
        if (recorder && recorder.state !== "inactive") recorder.stop();
      }, 600);
    };

    const renderFrame = (amount) => {
      drawPlot(videoContext, VIDEO_WIDTH, VIDEO_HEIGHT, dimensions, strokes, amount);
    };

    const tick = (now) => {
      if (settled || paused || document.hidden) return;

      const elapsed = activeElapsed + (now - runStartedAt);
      const amount = clamp(elapsed / (duration * 1000), 0, 1);

      // This is a graph-only frame: no source photo, equation table or controls.
      renderFrame(amount);

      if (now - lastUiUpdate > 100 || amount === 1) {
        setProgress(amount);
        lastUiUpdate = now;
      }

      if (amount < 1) {
        rafId = requestAnimationFrame(tick);
      } else {
        rafId = null;
        setProgress(1);
        setPlaying(false);
        finishRecording();
      }
    };

    const onVisibilityChange = () => {
      if (document.hidden) {
        if (!paused && !settled) {
          activeElapsed += performance.now() - runStartedAt;
          paused = true;
          if (rafId !== null) cancelAnimationFrame(rafId);
          rafId = null;
          if (recorder?.state === "recording") {
            try { recorder.pause(); } catch { /* best-effort pause */ }
          }
          releaseWakeLock();
        }
      } else if (paused && !settled) {
        paused = false;
        runStartedAt = performance.now();
        requestWakeLock();
        if (recorder?.state === "paused") {
          try { recorder.resume(); } catch { /* best-effort resume */ }
        }
        rafId = requestAnimationFrame(tick);
      }
    };

    try {
      // Paint frame zero before opening the recording stream.
      renderFrame(0);

      // Realtime capture is more broadly supported than manual requestFrame
      // capture on mobile Safari and several Android browsers.
      stream = videoCanvas.captureStream(VIDEO_FPS);

      const mimeCandidates = [
        "video/mp4;codecs=avc1.42E01E",
        "video/mp4",
        "video/webm;codecs=vp9",
        "video/webm;codecs=vp8",
        "video/webm",
      ];
      const supportedMime = mimeCandidates.find(type => {
        try {
          return typeof MediaRecorder.isTypeSupported === "function" &&
            MediaRecorder.isTypeSupported(type);
        } catch {
          return false;
        }
      });

      recorder = supportedMime
        ? new MediaRecorder(stream, { mimeType: supportedMime })
        : new MediaRecorder(stream);

      recorder.ondataavailable = event => {
        if (event.data && event.data.size > 0) chunks.push(event.data);
      };

      recorder.onerror = () => {
        fail("The browser encountered an error while recording. Please try again.");
      };

      recorder.onstop = () => {
        if (settled) return;
        settled = true;
        cleanup();
        exportingRef.current = false;
        setExporting(false);
        setPlaying(false);
        setProgress(1);

        const mimeType = recorder.mimeType || supportedMime || "video/webm";
        const blob = new Blob(chunks, { type: mimeType });
        if (!blob.size) {
          setError("The browser created an empty video. Please try another browser.");
          return;
        }

        const url = URL.createObjectURL(blob);
        videoUrlRef.current = url;
        const extension = mimeType.toLowerCase().includes("mp4") ? "mp4" : "webm";
        const filename = `portrait-plot-animation.${extension}`;
        videoFilenameRef.current = filename;
        setVideoReady(true);
        const link = document.createElement("a");
        link.href = url;
        link.download = filename;
        link.rel = "noopener";
        link.style.display = "none";
        document.body.appendChild(link);
        link.click();
        link.remove();
      };

      await requestWakeLock();
      document.addEventListener("visibilitychange", onVisibilityChange);

      recorder.start(1000);
      activeElapsed = 0;
      runStartedAt = performance.now();
      rafId = requestAnimationFrame(tick);

    } catch (err) {
      console.error("Animation export failed:", err);
      fail("Could not start the video recording. Check browser support and try again.");
    }
  };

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
              {busy ? "ANALYZING" : exporting ? "RECORDING GRAPH" : playing ? "PLOTTING" : progress >= 1 ? "COMPLETE" : "STANDBY"}
            </div>
          </div>

          <div className="canvas-wrap">
            <canvas ref={canvasRef} />
            {!strokes.length && !busy && <div className="canvas-empty">Upload a portrait to begin</div>}
            {busy && <div className="processing"><span className="spinner" /> Extracting contours…</div>}
            <div className="axis-label axis-x">x</div>
            <div className="axis-label axis-y">y</div>
            <div className="plot-legend">
              <span /> EDGE TRACE
              <b>{visibleEquations.toLocaleString()} / {strokes.length.toLocaleString()}</b>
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
                disabled={busy || exporting || !strokes.length}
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
                title="Download only the complete top-to-bottom graph animation"
                onClick={videoReady ? saveReadyVideo : downloadAnimation}
                disabled={busy || exporting || !strokes.length}
              >
                <Film size={16} />
                <span>
                  {exporting ? "Recording…" : videoReady ? "Save video again" : "Download video"}
                </span>
              </button>
            </div>
          </div>

          {exporting && (
            <div className="video-export-note" style={{ padding: "0 19px 13px", color: "#8da9c9", fontSize: 10 }}>
              Recording the graph from top to bottom. Keep this page open until the video is ready.
            </div>
          )}
          {videoReady && !exporting && (
            <div className="video-export-note" style={{ padding: "0 19px 13px", color: "#8da9c9", fontSize: 10 }}>
              Your graph-only animation is ready. If automatic download was blocked, tap “Save video again”.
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
              <span className="count-pill">{visibleEquations} / {strokes.length}</span>
            </div>
            <div className="equation-list">
              {displayed.length ? displayed.map((stroke, index) => (
                <Equation
                  key={visibleEquations - index}
                  stroke={stroke}
                  index={visibleEquations - index - 1}
                  width={dimensions.width}
                  height={dimensions.height}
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
                  min="35"
                  max="190"
                  value={threshold}
                  disabled={exporting}
                  onChange={event => setThreshold(+event.target.value)}
                />
                <div className="range-hint"><span>More detail</span><span>Less detail</span></div>

                <label className="range-label detail-label">
                  <span>Trace density</span>
                  <b>{detail === 1 ? "Fine" : detail === 2 ? "Balanced" : "Loose"}</b>
                </label>
                <input
                  type="range"
                  min="1"
                  max="5"
                  step="1"
                  value={detail}
                  disabled={exporting}
                  onChange={event => setDetail(+event.target.value)}
                />
                <div className="range-hint"><span>Dense</span><span>Sparse</span></div>

                <label className="range-label duration-label">
                  <span>Animation duration</span><b>{duration}s</b>
                </label>
                <input
                  type="range"
                  min="6"
                  max="60"
                  step="1"
                  value={duration}
                  disabled={exporting}
                  onChange={event => {
                    setDuration(+event.target.value);
                    clearReadyVideo();
                  }}
                />
                <div className="range-hint"><span>6 seconds</span><span>60 seconds</span></div>

                <button
                  className="apply-btn"
                  onClick={() => process(imageSrc, threshold, detail)}
                  disabled={busy || exporting}
                >
                  {busy ? "Processing…" : "Regenerate equations"}<span>↗</span>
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
