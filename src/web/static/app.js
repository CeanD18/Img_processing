let currentZones = {
  line: { enabled: true, p1: [0.1, 0.55], p2: [0.9, 0.55], invert_direction: false, label: "Vạch đếm chính" },
  zones: [],
};
let drawMode = "none";
let draftPoints = [];
let hoverPoint = null;
let drawRafPending = false;
let lastEventIdSeen = 0;
let isPollingState = false;
let sharedAudioCtx = null;
let dipDebounceTimer = null;
let modelDebounceTimer = null;
let lastSamplesSig = "";
let lastNatW = 0;
let lastNatH = 0;
let lastStageW = 0;
let lastStageH = 0;
let streamReconnectTimer = null;
let streamRetryDelay = 1500;
let streamBroken = false;

const videoStage = document.getElementById("videoStage");
const videoFrameWrap = document.getElementById("videoFrameWrap");
const videoFeed = document.getElementById("videoFeed");
const drawCanvas = document.getElementById("drawCanvas");
const ctx = drawCanvas.getContext("2d");

function escapeHtml(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function setTextIfChanged(el, text) {
  const next = String(text);
  if (el && el.textContent !== next) el.textContent = next;
}

async function apiJson(url, method = "GET", body = null) {
  const opts = { method, headers: {} };
  if (body !== null) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const resp = await fetch(url, opts);
  let data = null;
  try {
    data = await resp.json();
  } catch (_) {
    data = null;
  }
  if (!resp.ok) {
    const detail = (data && (data.detail || data.message)) || `Lỗi máy chủ (${resp.status})`;
    throw new Error(detail);
  }
  return data;
}

function showToast(msg, type = "info") {
  const box = document.getElementById("toastContainer");
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.textContent = msg;
  box.appendChild(el);
  setTimeout(() => {
    el.style.opacity = "0";
    setTimeout(() => el.remove(), 180);
  }, 2400);
}

function playBrowserBeep() {
  if (!document.getElementById("browserAudioOn").checked) return;
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    if (!sharedAudioCtx) sharedAudioCtx = new AudioCtx();
    if (sharedAudioCtx.state === "suspended") sharedAudioCtx.resume();
    const osc = sharedAudioCtx.createOscillator();
    const gain = sharedAudioCtx.createGain();
    osc.type = "sine";
    osc.frequency.value = 960;
    gain.gain.value = 0.08;
    osc.connect(gain);
    gain.connect(sharedAudioCtx.destination);
    osc.start();
    osc.stop(sharedAudioCtx.currentTime + 0.18);
  } catch (_) {}
}

function reconnectVideoStream(immediate = false) {
  clearTimeout(streamReconnectTimer);
  const trigger = () => {
    streamReconnectTimer = null;
    videoFeed.src = `/video_feed?t=${Date.now()}`;
  };
  if (immediate) {
    streamRetryDelay = 1500;
    trigger();
  } else {
    streamReconnectTimer = setTimeout(trigger, streamRetryDelay);
    streamRetryDelay = Math.min(5000, Math.round(streamRetryDelay * 1.5));
  }
}

function syncCanvasSize(force = false) {
  const stageRect = videoStage.getBoundingClientRect();
  const sw = Math.floor(stageRect.width);
  const sh = Math.floor(stageRect.height);
  if (sw <= 0 || sh <= 0) return;

  const nw = videoFeed.naturalWidth || 854;
  const nh = videoFeed.naturalHeight || 480;
  if (!force && nw === lastNatW && nh === lastNatH && sw === lastStageW && sh === lastStageH) {
    return;
  }
  lastNatW = nw;
  lastNatH = nh;
  lastStageW = sw;
  lastStageH = sh;

  const scale = Math.min(sw / nw, sh / nh);
  const dispW = Math.max(1, Math.floor(nw * scale));
  const dispH = Math.max(1, Math.floor(nh * scale));

  videoFrameWrap.style.width = `${dispW}px`;
  videoFrameWrap.style.height = `${dispH}px`;

  if (drawCanvas.width !== dispW || drawCanvas.height !== dispH) {
    drawCanvas.width = dispW;
    drawCanvas.height = dispH;
    scheduleRedraw();
  }
}

function setDrawMode(mode) {
  drawMode = mode;
  draftPoints = [];
  hoverPoint = null;
  document.getElementById("btnModeNone").classList.toggle("active", mode === "none");
  document.getElementById("btnModeLine").classList.toggle("active", mode === "line");
  document.getElementById("btnModePoly").classList.toggle("active", mode === "poly");
  drawCanvas.classList.toggle("drawing", mode !== "none");
  document.getElementById("btnFinishPoly").disabled = mode !== "poly";
  document.getElementById("btnCancelDraw").disabled = mode === "none";
  syncCanvasSize(true);
  scheduleRedraw();
}

function getNormPoint(evt) {
  const rect = drawCanvas.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return [0, 0];
  const x = Math.max(0, Math.min(1, (evt.clientX - rect.left) / rect.width));
  const y = Math.max(0, Math.min(1, (evt.clientY - rect.top) / rect.height));
  return [Number(x.toFixed(5)), Number(y.toFixed(5))];
}

function scheduleRedraw() {
  if (drawRafPending) return;
  drawRafPending = true;
  requestAnimationFrame(() => {
    drawRafPending = false;
    redrawDraft();
  });
}

function redrawDraft() {
  ctx.clearRect(0, 0, drawCanvas.width, drawCanvas.height);
  if (drawMode === "none" || draftPoints.length === 0) return;

  const w = drawCanvas.width;
  const h = drawCanvas.height;
  const stroke = drawMode === "line" ? "#38bdf8" : "#f43f5e";
  const fill = drawMode === "line" ? "rgba(56,189,248,0.2)" : "rgba(244,63,94,0.2)";

  ctx.strokeStyle = stroke;
  ctx.fillStyle = fill;
  ctx.lineWidth = 2;
  ctx.setLineDash([]);

  ctx.beginPath();
  draftPoints.forEach(([nx, ny], i) => {
    const px = nx * w;
    const py = ny * h;
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  if (drawMode === "poly" && draftPoints.length >= 3) {
    ctx.closePath();
    ctx.fill();
  }
  ctx.stroke();

  if (hoverPoint && ((drawMode === "line" && draftPoints.length === 1) || drawMode === "poly")) {
    const last = draftPoints[draftPoints.length - 1];
    ctx.beginPath();
    ctx.setLineDash([6, 4]);
    ctx.moveTo(last[0] * w, last[1] * h);
    ctx.lineTo(hoverPoint[0] * w, hoverPoint[1] * h);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  draftPoints.forEach(([nx, ny]) => {
    ctx.beginPath();
    ctx.arc(nx * w, ny * h, 4.5, 0, Math.PI * 2);
    ctx.fillStyle = "#fde047";
    ctx.fill();
  });
}

drawCanvas.addEventListener("mousemove", (evt) => {
  if (drawMode === "none" || draftPoints.length === 0) return;
  hoverPoint = getNormPoint(evt);
  scheduleRedraw();
});

drawCanvas.addEventListener("mouseleave", () => {
  hoverPoint = null;
  scheduleRedraw();
});

drawCanvas.addEventListener("click", async (evt) => {
  if (drawMode === "none") return;
  const pt = getNormPoint(evt);
  if (drawMode === "poly" && draftPoints.length > 0) {
    const prev = draftPoints[draftPoints.length - 1];
    if (Math.hypot(pt[0] - prev[0], pt[1] - prev[1]) < 0.004) return;
  }
  draftPoints.push(pt);
  scheduleRedraw();

  if (drawMode === "line" && draftPoints.length === 2) {
    currentZones.line.enabled = true;
    currentZones.line.p1 = draftPoints[0];
    currentZones.line.p2 = draftPoints[1];
    try {
      await saveZonesToServer();
      setDrawMode("none");
      showToast("Đã cập nhật vạch đếm", "ok");
    } catch (err) {
      showToast(err.message, "err");
    }
  }
});

drawCanvas.addEventListener("dblclick", async () => {
  if (drawMode === "poly" && draftPoints.length >= 3) {
    await finishPolygon();
  }
});

document.addEventListener("keydown", (evt) => {
  if (evt.key === "Escape") {
    if (drawMode !== "none") setDrawMode("none");
    document.getElementById("lightbox").classList.add("hidden");
  }
});

async function finishPolygon() {
  if (draftPoints.length < 3) {
    showToast("Cần ít nhất 3 đỉnh", "err");
    return;
  }
  const customName = document.getElementById("polyNameInput").value.trim();
  const nextIdx = currentZones.zones.length + 1;
  currentZones.zones.push({
    id: `zone_${Date.now().toString().slice(-5)}`,
    name: customName || `Vùng cấm ${nextIdx}`,
    enabled: true,
    color: [0, 0, 255],
    points: draftPoints,
  });
  try {
    await saveZonesToServer();
    document.getElementById("polyNameInput").value = "";
    setDrawMode("none");
    showToast("Đã lưu vùng cấm", "ok");
  } catch (err) {
    currentZones.zones.pop();
    showToast(err.message, "err");
  }
}

async function saveZonesToServer() {
  const res = await apiJson("/api/zones", "POST", currentZones);
  if (res && res.ok) {
    currentZones = res.zones;
    renderZonesList();
  }
}

function renderZonesList() {
  const box = document.getElementById("zonesList");
  if (!currentZones.zones.length) {
    box.innerHTML = `<span class="zone-empty">Chưa có vùng cấm</span>`;
    return;
  }
  box.innerHTML = currentZones.zones
    .map(
      (z, idx) =>
        `<div class="zone-chip"><span>${escapeHtml(z.name)}</span><button type="button" data-del-zone="${idx}" aria-label="Xóa">×</button></div>`
    )
    .join("");
}

function updateSourceInputs() {
  const t = document.getElementById("sourceType").value;
  document.getElementById("sourceFileWrap").classList.toggle("hidden", t !== "file");
  document.getElementById("sourceWebcamWrap").classList.toggle("hidden", t !== "webcam");
  document.getElementById("sourceRtspWrap").classList.toggle("hidden", t !== "rtsp");
}

function populateSamples(samples, runningSource = "") {
  const list = Array.isArray(samples) ? samples : [];
  const sig = list.map((s) => `${s.name}\t${s.path}`).join("\n");
  if (sig === lastSamplesSig) return;
  lastSamplesSig = sig;

  const sel = document.getElementById("sampleSelect");
  const prev = sel.value;
  sel.innerHTML = list
    .map((s) => `<option value="${escapeHtml(s.path)}">${escapeHtml(s.name)}</option>`)
    .join("");
  if (prev && list.some((s) => s.path === prev)) {
    sel.value = prev;
  } else if (runningSource && list.some((s) => s.path === runningSource)) {
    sel.value = runningSource;
  }
}

function ensureImgszOption(val) {
  const sel = document.getElementById("modelImgsz");
  const strVal = String(val);
  if ([...sel.options].some((o) => o.value === strVal)) return;
  const opt = document.createElement("option");
  opt.value = strVal;
  opt.textContent = strVal;
  const numVal = Number(val);
  const insertBefore = [...sel.options].find((o) => Number(o.value) > numVal) || null;
  sel.insertBefore(opt, insertBefore);
}

function applyInitialState(state) {
  populateSamples(state.samples || [], state.stats && state.stats.source);
  currentZones = state.zones || currentZones;
  renderZonesList();

  const d = state.dip;
  document.getElementById("dipViewMode").value = d.view_mode;
  document.getElementById("dipColorSpace").value = d.color_space;
  document.getElementById("dipFilter").value = d.denoise_method;
  document.getElementById("dipGammaOn").checked = d.gamma_enabled;
  document.getElementById("dipGamma").value = d.gamma;
  document.getElementById("gammaVal").textContent = Number(d.gamma).toFixed(2);
  document.getElementById("dipClaheOn").checked = d.clahe_enabled;
  document.getElementById("dipClaheClip").value = d.clahe_clip_limit;
  document.getElementById("claheVal").textContent = Number(d.clahe_clip_limit).toFixed(1);
  document.getElementById("dipMotionOn").checked = d.motion_gate_enabled;
  document.getElementById("dipMotionThresh").value = d.motion_threshold;
  document.getElementById("motionVal").textContent = `${(d.motion_threshold * 100).toFixed(1)}%`;
  document.getElementById("dipAlpha").value = d.alpha_blend;
  document.getElementById("alphaVal").textContent = Number(d.alpha_blend).toFixed(2);
  document.getElementById("dipDpEps").value = d.dp_epsilon_ratio;
  document.getElementById("dpVal").textContent = Number(d.dp_epsilon_ratio).toFixed(3);

  const m = state.model;
  document.getElementById("modelName").value = m.model_name;
  ensureImgszOption(m.imgsz);
  document.getElementById("modelImgsz").value = String(m.imgsz);
  const confInput = document.getElementById("modelConf");
  if (Number(m.conf) < Number(confInput.min)) confInput.min = String(m.conf);
  confInput.value = m.conf;
  document.getElementById("confVal").textContent = Number(m.conf).toFixed(2);

  const r = state.rules;
  document.getElementById("ruleDebounce").value = r.line_debounce_sec;
  document.getElementById("ruleCooldown").value = r.alert_cooldown_sec;

  const n = state.notifications;
  document.getElementById("localAudioOn").checked = n.local_audio_enabled;
  document.getElementById("browserAudioOn").checked = n.browser_audio_enabled;
  document.getElementById("telegramOn").checked = n.telegram_enabled;
  document.getElementById("tgChatId").value = n.telegram_chat_id || "";
  document.getElementById("tgStatus").textContent = n.telegram_token_configured
    ? "Đã có token"
    : "Chưa có token";
}

async function pollState() {
  if (isPollingState || document.hidden) return;
  isPollingState = true;
  try {
    const state = await apiJson("/api/state");
    const st = state.stats;

    // Tự đồng bộ danh sách video mới trong data/samples/ không cần F5
    if (Array.isArray(state.samples)) {
      populateSamples(state.samples, st.source);
    }

    document.getElementById("liveDot").classList.toggle("running", Boolean(st.running));
    setTextIfChanged(document.getElementById("kpiIn"), st.in_count);
    setTextIfChanged(document.getElementById("kpiOut"), st.out_count);
    setTextIfChanged(document.getElementById("kpiIntrusion"), st.active_intrusions);
    document.getElementById("kpiAlertBox").classList.toggle("active", st.active_intrusions > 0);
    setTextIfChanged(document.getElementById("kpiFps"), Number(st.fps).toFixed(1));
    setTextIfChanged(document.getElementById("kpiDevice"), st.device);

    const statusEl = document.getElementById("sourceStatus");
    const hasErr = Boolean(st.last_error);
    statusEl.classList.toggle("err", hasErr);
    setTextIfChanged(
      statusEl,
      hasErr
        ? st.last_error
        : st.running
        ? `Đang chạy · ${String(st.source || "").split(/[\\/]/).pop()}`
        : "Sẵn sàng"
    );

    setTextIfChanged(
      document.getElementById("motionInfo"),
      `${st.motion_state} · ${(st.motion_ratio * 100).toFixed(2)}% · Otsu ${st.otsu_threshold}`
    );

    if (st.last_event_id && st.last_event_id !== lastEventIdSeen) {
      if (lastEventIdSeen !== 0) playBrowserBeep();
      lastEventIdSeen = st.last_event_id;
      pollEvents();
    }

    syncCanvasSize();
  } catch (_) {
  } finally {
    isPollingState = false;
  }
}

async function pollEvents() {
  try {
    const data = await apiJson("/api/events?limit=30");
    const tbody = document.getElementById("eventsBody");
    if (!data.events || !data.events.length) {
      tbody.innerHTML = `<tr><td colspan="8" class="empty">Chưa có vi phạm</td></tr>`;
      return;
    }
    tbody.innerHTML = data.events
      .map((e) => {
        const fullUrl = `/evidence/${encodeURI(e.full_image_path || "")}`;
        const cropUrl = `/evidence/${encodeURI(e.crop_image_path || "")}`;
        const capFull = `${e.zone_name} · #${e.track_id} · ${e.created_at}`;
        const capCrop = `Crop #${e.track_id} · ${e.created_at}`;
        return `
      <tr>
        <td>#${escapeHtml(e.id)}</td>
        <td>${escapeHtml(e.created_at)}</td>
        <td>${escapeHtml(e.zone_name)}</td>
        <td>#${escapeHtml(e.track_id)}</td>
        <td>${Number(e.confidence).toFixed(2)}</td>
        <td>${e.telegram_sent ? '<span class="badge-ok">Đã gửi</span>' : '<span class="badge-no">—</span>'}</td>
        <td><img class="thumb" loading="lazy" src="${escapeHtml(fullUrl)}" data-lightbox-src="${escapeHtml(fullUrl)}" data-lightbox-cap="${escapeHtml(capFull)}" /></td>
        <td><img class="thumb crop" loading="lazy" src="${escapeHtml(cropUrl)}" data-lightbox-src="${escapeHtml(cropUrl)}" data-lightbox-cap="${escapeHtml(capCrop)}" /></td>
      </tr>`;
      })
      .join("");
  } catch (_) {}
}

function openLightbox(src, caption) {
  document.getElementById("lightboxImg").src = src;
  document.getElementById("lightboxCaption").textContent = caption;
  document.getElementById("lightbox").classList.remove("hidden");
}

function pushDipUpdate(immediate = false) {
  const payload = {
    view_mode: document.getElementById("dipViewMode").value,
    color_space: document.getElementById("dipColorSpace").value,
    denoise_method: document.getElementById("dipFilter").value,
    gamma_enabled: document.getElementById("dipGammaOn").checked,
    gamma: parseFloat(document.getElementById("dipGamma").value),
    clahe_enabled: document.getElementById("dipClaheOn").checked,
    clahe_clip_limit: parseFloat(document.getElementById("dipClaheClip").value),
    motion_gate_enabled: document.getElementById("dipMotionOn").checked,
    motion_threshold: parseFloat(document.getElementById("dipMotionThresh").value),
    alpha_blend: parseFloat(document.getElementById("dipAlpha").value),
    dp_epsilon_ratio: parseFloat(document.getElementById("dipDpEps").value),
  };
  document.getElementById("gammaVal").textContent = payload.gamma.toFixed(2);
  document.getElementById("claheVal").textContent = payload.clahe_clip_limit.toFixed(1);
  document.getElementById("motionVal").textContent = `${(payload.motion_threshold * 100).toFixed(1)}%`;
  document.getElementById("alphaVal").textContent = payload.alpha_blend.toFixed(2);
  document.getElementById("dpVal").textContent = payload.dp_epsilon_ratio.toFixed(3);
  clearTimeout(dipDebounceTimer);
  const send = () => apiJson("/api/config/dip", "POST", payload).catch((err) => showToast(err.message, "err"));
  if (immediate) send();
  else dipDebounceTimer = setTimeout(send, 120);
}

function pushModelUpdate(immediate = false) {
  const conf = parseFloat(document.getElementById("modelConf").value);
  document.getElementById("confVal").textContent = conf.toFixed(2);
  const payload = {
    model_name: document.getElementById("modelName").value,
    imgsz: parseInt(document.getElementById("modelImgsz").value, 10),
    conf,
  };
  clearTimeout(modelDebounceTimer);
  const send = () =>
    apiJson("/api/config/model", "POST", payload).catch((err) => showToast(err.message, "err"));
  if (immediate) send();
  else modelDebounceTimer = setTimeout(send, 120);
}

function pushRulesUpdate() {
  apiJson("/api/config/rules", "POST", {
    line_debounce_sec: parseFloat(document.getElementById("ruleDebounce").value),
    alert_cooldown_sec: parseFloat(document.getElementById("ruleCooldown").value),
  }).catch((err) => showToast(err.message, "err"));
}

document.addEventListener("DOMContentLoaded", async () => {
  // Chuyển tab mượt
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".tab-pane").forEach((p) => p.classList.toggle("active", p.dataset.pane === target));
    });
  });

  // Đồng bộ khung hình & canvas khi resize hoặc khi video đổi tỷ lệ khung (16:9 <-> 9:16)
  const ro = new ResizeObserver(() => syncCanvasSize(false));
  ro.observe(videoStage);
  ro.observe(videoFeed);
  window.addEventListener("resize", () => syncCanvasSize(false));

  videoFeed.addEventListener("load", () => {
    streamBroken = false;
    streamRetryDelay = 1500;
    clearTimeout(streamReconnectTimer);
    syncCanvasSize(true);
  });
  videoFeed.addEventListener("error", () => {
    streamBroken = true;
    reconnectVideoStream(false);
  });

  // Theo dõi thay đổi naturalWidth/naturalHeight của luồng MJPEG (load không luôn phát lại)
  setInterval(() => {
    if (document.hidden) return;
    if (videoFeed.naturalWidth !== lastNatW || videoFeed.naturalHeight !== lastNatH) {
      syncCanvasSize(false);
    }
  }, 250);

  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) {
      syncCanvasSize(true);
      pollState();
    }
  });

  // Event delegation cho xóa vùng cấm & mở ảnh lightbox
  document.getElementById("zonesList").addEventListener("click", async (evt) => {
    const btn = evt.target.closest("button[data-del-zone]");
    if (!btn) return;
    const idx = parseInt(btn.dataset.delZone, 10);
    if (Number.isNaN(idx) || idx < 0 || idx >= currentZones.zones.length) return;
    const removed = currentZones.zones.splice(idx, 1);
    try {
      await saveZonesToServer();
    } catch (err) {
      currentZones.zones.splice(idx, 0, ...removed);
      showToast(err.message, "err");
    }
  });

  document.getElementById("eventsBody").addEventListener("click", (evt) => {
    const img = evt.target.closest("img[data-lightbox-src]");
    if (!img) return;
    openLightbox(img.dataset.lightboxSrc, img.dataset.lightboxCap || "");
  });

  document.getElementById("btnModeNone").onclick = () => setDrawMode("none");
  document.getElementById("btnModeLine").onclick = () => setDrawMode("line");
  document.getElementById("btnModePoly").onclick = () => setDrawMode("poly");
  document.getElementById("btnFinishPoly").onclick = finishPolygon;
  document.getElementById("btnCancelDraw").onclick = () => setDrawMode("none");
  document.getElementById("btnInvertLine").onclick = async () => {
    currentZones.line.invert_direction = !currentZones.line.invert_direction;
    try {
      await saveZonesToServer();
      showToast("Đã đảo chiều IN/OUT", "ok");
    } catch (err) {
      currentZones.line.invert_direction = !currentZones.line.invert_direction;
      showToast(err.message, "err");
    }
  };
  document.getElementById("btnClearZones").onclick = async () => {
    const backup = currentZones.zones.slice();
    currentZones.zones = [];
    try {
      await saveZonesToServer();
      showToast("Đã xóa tất cả vùng cấm", "info");
    } catch (err) {
      currentZones.zones = backup;
      showToast(err.message, "err");
    }
  };

  document.getElementById("sourceType").onchange = updateSourceInputs;
  document.getElementById("btnStart").onclick = async () => {
    const t = document.getElementById("sourceType").value;
    let source = "";
    if (t === "file") source = document.getElementById("sampleSelect").value;
    else if (t === "webcam") source = document.getElementById("webcamIndex").value;
    else source = document.getElementById("rtspUrl").value.trim();
    if (!source) return showToast("Chưa chọn nguồn video", "err");
    try {
      await apiJson("/api/source/start", "POST", { source, loop_file: t === "file" });
      if (streamBroken) reconnectVideoStream(true);
      showToast("Đang khởi động...", "ok");
    } catch (err) {
      showToast(err.message, "err");
    }
  };
  document.getElementById("btnStop").onclick = async () => {
    try {
      await apiJson("/api/source/stop", "POST");
      showToast("Đã dừng", "info");
    } catch (err) {
      showToast(err.message, "err");
    }
  };
  document.getElementById("btnResetCounts").onclick = async () => {
    try {
      await apiJson("/api/counts/reset", "POST");
      showToast("Đã reset bộ đếm", "ok");
    } catch (err) {
      showToast(err.message, "err");
    }
  };

  document.getElementById("btnUpload").onclick = async () => {
    const inp = document.getElementById("uploadInput");
    const btn = document.getElementById("btnUpload");
    if (!inp.files.length) return showToast("Chưa chọn file video", "err");
    const fd = new FormData();
    fd.append("file", inp.files[0]);
    btn.disabled = true;
    btn.textContent = "Đang tải...";
    try {
      const resp = await fetch("/api/source/upload", { method: "POST", body: fd });
      const data = await resp.json().catch(() => null);
      if (resp.ok && data && data.ok) {
        populateSamples(data.samples, data.path);
        document.getElementById("sampleSelect").value = data.path;
        inp.value = "";
        showToast(`Đã tải lên ${data.name}`, "ok");
      } else {
        showToast((data && data.detail) || "Tải lên thất bại", "err");
      }
    } catch (_) {
      showToast("Lỗi kết nối khi tải video", "err");
    } finally {
      btn.disabled = false;
      btn.textContent = "Tải lên";
    }
  };

  ["dipViewMode", "dipColorSpace", "dipFilter", "dipGammaOn", "dipClaheOn", "dipMotionOn"].forEach((id) => {
    document.getElementById(id).addEventListener("change", () => pushDipUpdate(true));
  });
  ["dipGamma", "dipClaheClip", "dipMotionThresh", "dipAlpha", "dipDpEps"].forEach((id) => {
    document.getElementById(id).addEventListener("input", () => pushDipUpdate(false));
  });

  ["modelName", "modelImgsz"].forEach((id) => {
    document.getElementById(id).addEventListener("change", () => pushModelUpdate(true));
  });
  document.getElementById("modelConf").addEventListener("input", () => pushModelUpdate(false));

  ["ruleDebounce", "ruleCooldown"].forEach((id) => {
    document.getElementById(id).addEventListener("change", pushRulesUpdate);
  });

  document.getElementById("btnSaveNotif").onclick = async () => {
    try {
      const data = await apiJson("/api/config/notifications", "POST", {
        local_audio_enabled: document.getElementById("localAudioOn").checked,
        browser_audio_enabled: document.getElementById("browserAudioOn").checked,
        telegram_enabled: document.getElementById("telegramOn").checked,
        telegram_bot_token: document.getElementById("tgToken").value.trim() || null,
        telegram_chat_id: document.getElementById("tgChatId").value.trim(),
      });
      document.getElementById("tgToken").value = "";
      document.getElementById("tgStatus").textContent = data.notifications.telegram_token_configured
        ? "Đã có token"
        : "Chưa có token";
      showToast("Đã lưu cấu hình cảnh báo", "ok");
    } catch (err) {
      showToast(err.message, "err");
    }
  };

  document.getElementById("btnTestTg").onclick = async () => {
    const statusEl = document.getElementById("tgStatus");
    statusEl.textContent = "Đang gửi...";
    try {
      const res = await apiJson("/api/telegram/test", "POST");
      statusEl.textContent = res.message;
      showToast(res.message, res.ok ? "ok" : "err");
    } catch (err) {
      statusEl.textContent = err.message;
      showToast(err.message, "err");
    }
  };

  document.getElementById("lightboxClose").onclick = () => {
    document.getElementById("lightbox").classList.add("hidden");
  };
  document.getElementById("lightbox").onclick = (e) => {
    if (e.target.id === "lightbox") document.getElementById("lightbox").classList.add("hidden");
  };

  try {
    const initial = await apiJson("/api/state");
    applyInitialState(initial);
    lastEventIdSeen = (initial.stats && initial.stats.last_event_id) || 0;
  } catch (err) {
    showToast(err.message, "err");
  }
  await pollEvents();
  syncCanvasSize(true);
  setInterval(pollState, 1000);
});
