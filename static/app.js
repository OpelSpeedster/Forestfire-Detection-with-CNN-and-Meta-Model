/* FireCascade AI dashboard client (no build step, no dependencies). */
const $ = (id) => document.getElementById(id);
const api = async (path, opts) => {
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error("HTTP " + r.status + " " + path);
  return r.json();
};
let lastEventTs = 0;

document.querySelectorAll(".tab-btn").forEach((b) => {
  b.onclick = () => {
    document.querySelectorAll(".tab-btn").forEach((x) => x.classList.remove("active"));
    document.querySelectorAll(".tab").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    $("tab-" + b.dataset.tab).classList.add("active");
    if (b.dataset.tab === "incidents") loadIncidents();
    if (b.dataset.tab === "evidence") loadEvidenceList();
    if (b.dataset.tab === "performance") loadMetrics();
  };
});

function card(title, value) {
  const d = document.createElement("div");
  d.className = "card";
  d.innerHTML = "<h3></h3><p></p>";
  d.querySelector("h3").textContent = title;
  d.querySelector("p").textContent = value;
  return d;
}

async function refreshStatus() {
  try {
    const s = await api("/api/status");
    const c = s.counts || {};
    const total = (c.fire || 0) + (c.smoke || 0) + (c.normal || 0);
    $("stat-total").textContent = total;
    $("stat-fire").textContent = c.fire || 0;
    $("stat-smoke").textContent = c.smoke || 0;
    $("stat-normal").textContent = c.normal || 0;
    $("sys-status").textContent =
      "firenet:" + s.firenet.mode + " · sam:" +
      (s.sam.available ? "on" : "fallback") + " · muse:" +
      (s.muse.configured ? "on" : "off") + " · telegram:" +
      (s.telegram.configured ? "on" : "off");
    const box = $("status-cards");
    box.innerHTML = "";
    box.appendChild(card("FireNetCNN", s.firenet.loaded ? "weights loaded" : s.firenet.mode));
    box.appendChild(card("SAM", s.sam.available ? "available" : "fallback"));
    box.appendChild(card("Muse Spark", s.muse.configured ? s.muse.model : "not configured"));
    box.appendChild(card("Telegram", s.telegram.configured ? "connected" : "dry-run"));
    box.appendChild(card("Dataset metrics",
      s.eval.evaluated ? (s.eval.accuracy * 100).toFixed(1) + "% acc" : "not evaluated"));
    const preds = await api("/api/predictions");
    const ul = $("recent-list");
    ul.innerHTML = "";
    (preds.predictions || []).slice(0, 20).forEach((p) => {
      const li = document.createElement("li");
      li.textContent = "t=" + Number(p.frame_time).toFixed(1) + "s [" + p.source +
        "] " + p.predicted + " (" + Number(p.confidence).toFixed(2) + ") " + p.model_mode;
      ul.appendChild(li);
    });
    const fb = $("frames-body");
    if (fb) {
      fb.innerHTML = "";
      (preds.predictions || []).slice(0, 30).forEach((p) => {
        const tr = document.createElement("tr");
        ["frame_time", "predicted", "confidence", "latency_ms"].forEach((k) => {
          const td = document.createElement("td");
          let v = p[k];
          if (typeof v === "number") v = k === "predicted" ? v : Number(v).toFixed(k === "frame_time" ? 1 : 2);
          td.textContent = v;
          tr.appendChild(td);
        });
        fb.appendChild(tr);
      });
    }
  } catch (e) { $("sys-status").textContent = "server unreachable"; }
}

async function pollEvents() {
  try {
    const r = await api("/api/events?since=" + lastEventTs);
    (r.events || []).forEach((e) => {
      lastEventTs = Math.max(lastEventTs, e.t || 0);
      const li = document.createElement("li");
      if (e.type === "incident") {
        li.textContent = "INCIDENT " + e.incident_id + " " +
          (e.incident ? e.incident.event_type : "") + " — " +
          ((e.verdict && e.verdict.summary) || "");
        [$("event-timeline"), $("live-events")].forEach((ul) => {
          if (ul) ul.prepend(li.cloneNode(true));
        });
      } else if (e.type === "prediction" && e.prediction.predicted !== "normal") {
        li.textContent = "t=" + Number(e.prediction.frame_time).toFixed(1) +
          "s " + e.prediction.predicted + " (" +
          Number(e.prediction.confidence).toFixed(2) + ")";
        const tl = $("event-timeline");
        if (tl) tl.prepend(li);
      }
    });
    trimFeed($("event-timeline")); trimFeed($("live-events"));
  } catch (e) { /* server down; retry next tick */ }
}
function trimFeed(ul) {
  if (ul) while (ul.children.length > 60) ul.lastChild.remove();
}

/* ---- video upload ---- */
$("upload-btn").onclick = () => {
  const f = $("video-file").files[0];
  if (!f) { $("job-status").textContent = "Choose a video file first."; return; }
  $("video-preview").src = URL.createObjectURL(f);
  const xhr = new XMLHttpRequest();
  xhr.open("POST", "/api/upload");
  xhr.upload.onprogress = (e) => {
    if (e.lengthComputable) $("upload-bar").style.width = (100 * e.loaded / e.total) + "%";
  };
  xhr.onload = () => {
    let job = {};
    try { job = JSON.parse(xhr.responseText); } catch (e) { /* noop */ }
    if (job.job_id) watchJob(job.job_id);
    else $("job-status").textContent = "Upload failed: " + xhr.responseText;
  };
  const fd = new FormData();
  fd.append("video", f, f.name);
  $("job-status").textContent = "Uploading…";
  xhr.send(fd);
};
async function watchJob(jid) {
  $("job-status").textContent = "Processing…";
  for (;;) {
    await new Promise((r) => setTimeout(r, 1500));
    try {
      const job = await api("/api/jobs/" + jid);
      const pct = Math.round((job.progress || 0) * 100);
      $("job-status").textContent = job.status + " — " + pct + "% (" +
        (job.processed || 0) + " frames)" +
        (job.incidents && job.incidents.length ? " · incidents: " + job.incidents.join(", ") : "");
      if (job.status === "done" || job.status === "error") {
        refreshStatus(); loadIncidents(); loadEvidenceList();
        break;
      }
    } catch (e) { $("job-status").textContent = "Lost contact with job."; break; }
  }
}

/* ---- live webcam ---- */
let camStream = null, camTimer = null, camClock = 0;
async function listCameras() {
  try {
    const devs = await navigator.mediaDevices.enumerateDevices();
    const sel = $("cam-select");
    sel.innerHTML = "";
    devs.filter((d) => d.kind === "videoinput").forEach((d, i) => {
      const o = document.createElement("option");
      o.value = d.deviceId;
      o.textContent = d.label || ("Camera " + (i + 1));
      sel.appendChild(o);
    });
  } catch (e) { /* no camera API */ }
}
$("cam-start").onclick = async () => {
  try {
    await listCameras();
    const dev = $("cam-select").value || undefined;
    camStream = await navigator.mediaDevices.getUserMedia(
      { video: dev ? { deviceId: { exact: dev } } : true });
    $("cam-feed").srcObject = camStream;
    $("live-status").textContent = "monitoring";
    camClock = 0;
    const canvas = document.createElement("canvas");
    camTimer = setInterval(async () => {
      const v = $("cam-feed");
      if (!v.videoWidth) return;
      canvas.width = 320;
      canvas.height = Math.round(320 * v.videoHeight / v.videoWidth);
      canvas.getContext("2d").drawImage(v, 0, 0, canvas.width, canvas.height);
      camClock += 0.7;
      try {
        const r = await api("/api/frame", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            image: canvas.toDataURL("image/jpeg", 0.7),
            frame_time: camClock, source: "webcam",
          }),
        });
        const p = r.prediction;
        const el = $("live-class");
        el.textContent = p.predicted.toUpperCase();
        el.className = "big " + p.predicted;
        $("live-conf").textContent = Number(p.confidence).toFixed(2) +
          " (" + p.model_mode + ")";
      } catch (e) { $("live-status").textContent = "server error"; }
    }, 700);
  } catch (e) { $("live-status").textContent = "camera denied/unavailable"; }
};
$("cam-stop").onclick = () => {
  clearInterval(camTimer); camTimer = null;
  if (camStream) camStream.getTracks().forEach((t) => t.stop());
  $("live-status").textContent = "idle";
};

/* ---- incidents / evidence ---- */
async function loadIncidents() {
  try {
    const r = await api("/api/incidents");
    const tb = $("incidents-body");
    tb.innerHTML = "";
    (r.incidents || []).forEach((i) => {
      const tr = document.createElement("tr");
      tr.innerHTML = "<td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td>";
      const c = tr.children;
      c[0].textContent = i.id; c[1].textContent = i.event_type;
      c[2].textContent = i.source; c[3].textContent = Number(i.frame_time).toFixed(1);
      c[4].textContent = Number(i.confidence).toFixed(2);
      c[5].textContent = i.verification; c[6].textContent = i.review;
      ["confirmed", "rejected", "investigating"].forEach((d) => {
        const b = document.createElement("button");
        b.textContent = d; b.style.marginRight = ".3rem";
        b.onclick = async () => {
          await api("/api/incidents/" + i.id + "/review", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ decision: d }),
          });
          loadIncidents();
        };
        c[7].appendChild(b);
      });
      tb.appendChild(tr);
    });
  } catch (e) { /* noop */ }
}

let evIndex = {};
async function loadEvidenceList() {
  try {
    const r = await api("/api/incidents");
    const sel = $("ev-incident-select");
    sel.innerHTML = "";
    evIndex = {};
    (r.incidents || []).forEach((i) => {
      evIndex[i.id] = i;
      const o = document.createElement("option");
      o.value = i.id;
      o.textContent = i.id + " · " + i.event_type + " · t=" + Number(i.frame_time).toFixed(1);
      sel.appendChild(o);
    });
    if (r.incidents && r.incidents.length) showEvidence(r.incidents[0].id);
  } catch (e) { /* noop */ }
}
$("ev-incident-select").onchange = (e) => showEvidence(e.target.value);
function evUrl(p) {
  if (!p) return "";
  const name = p.split(/[\\/]/).pop();
  return "/api/evidence/" + encodeURIComponent(name);
}
function showEvidence(iid) {
  const i = evIndex[iid];
  if (!i) return;
  let paths = [];
  try { paths = JSON.parse(i.evidence || "[]"); } catch (e) { paths = []; }
  const pick = (frag, fallback) => {
    const hit = paths.find((p) => p.includes(frag));
    return hit ? evUrl(hit) : (fallback && paths[fallback] ? evUrl(paths[fallback]) : "");
  };
  $("ev-original").src = pick("_original") || pick("original");
  $("ev-gradcam").src = pick("gradcam") || pick("comparison");
  $("ev-sam").src = pick("sam_overlay") || pick("sam");
  $("ev-summary").textContent = i.summary || "No AI summary (Muse Spark not configured or pending).";
  const box = $("ev-crops");
  box.innerHTML = "";
  paths.filter((p) => p.includes("crop")).forEach((p) => {
    const img = document.createElement("img");
    img.src = evUrl(p); img.alt = "region crop";
    box.appendChild(img);
  });
}

/* ---- performance ---- */
async function loadMetrics() {
  try {
    const m = await api("/api/metrics");
    const e = m.eval || {};
    if (e.evaluated) {
      $("m-acc").textContent = (e.accuracy * 100).toFixed(1) + "%";
      const avg = (k) => {
        const pcs = Object.values(e.per_class || {}).map((x) => x[k] || 0);
        return pcs.length ? (100 * pcs.reduce((a, b) => a + b, 0) / pcs.length).toFixed(1) + "%" : "–";
      };
      $("m-prec").textContent = avg("precision");
      $("m-rec").textContent = avg("recall");
      $("m-f1").textContent = avg("f1");
      $("conf-matrix").textContent = JSON.stringify(e.confusion_matrix, null, 1);
    } else {
      ["m-acc", "m-prec", "m-rec", "m-f1"].forEach((id) => { $(id).textContent = "not evaluated"; });
      $("conf-matrix").textContent = "No labelled evaluation run yet — run scripts/evaluate.py";
    }
    $("perf-latency").textContent = "latency: " + JSON.stringify(m.latency);
    $("perf-cost").textContent = "api usage: " + JSON.stringify(m.cost);
  } catch (e) { /* noop */ }
}

/* ---- settings ---- */
async function loadSettings() {
  try {
    const c = await api("/api/config");
    $("set-fire").value = c.fire_threshold;
    $("set-smoke").value = c.smoke_threshold;
    $("set-sustain").value = c.min_sustained_seconds;
    $("set-sample").value = c.frame_sample_every;
    const s = await api("/api/status");
    $("api-muse").textContent = "Muse Spark [" + s.muse.model + "]: " +
      (s.muse.configured ? "configured" : "NOT configured — " + s.muse.note);
    $("api-telegram").textContent = "Telegram: " +
      (s.telegram.configured ? "configured" : "NOT configured — " + s.telegram.note);
  } catch (e) { /* noop */ }
}
$("save-settings").onclick = async () => {
  await api("/api/config", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      fire_threshold: parseFloat($("set-fire").value),
      smoke_threshold: parseFloat($("set-smoke").value),
      min_sustained_seconds: parseFloat($("set-sustain").value),
      frame_sample_every: parseInt($("set-sample").value, 10),
    }),
  });
  $("settings-msg").textContent = "saved";
  setTimeout(() => { $("settings-msg").textContent = ""; }, 2000);
};
$("tg-test").onclick = async () => {
  const r = await api("/api/telegram/test", { method: "POST" });
  $("tg-test-result").textContent = r.sent ? "sent" :
    (r.dry_run ? "dry-run logged (no token)" : "failed: " + (r.error || "?"));
};

refreshStatus(); loadSettings(); pollEvents();
setInterval(refreshStatus, 5000);
setInterval(pollEvents, 2000);
