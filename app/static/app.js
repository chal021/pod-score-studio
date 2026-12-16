// Score Studio front end: no build step.
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const ts = (t) => `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, "0")}`;
let cur = null;        // the open project
let pollTimer = null;
let src = "render";
let defaultQuality = "high";

async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  let d = null;
  try { d = await r.json(); } catch { /* not json */ }
  if (!r.ok) throw new Error((d && d.detail) || `${r.status} ${r.statusText}`);
  return d;
}
const send = (path, method, body) => api(path, { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

function show(view) {
  for (const v of ["newView", "projView", "emptyView"]) $("#" + v).hidden = v !== view;
}

// ------------------------------------------------------------------ status line
async function status() {
  try {
    const s = await api("/api/status");
    if (s.default_quality && defaultQuality !== s.default_quality) { defaultQuality = s.default_quality; if (!$("#newView").hidden || !cur) $("#quality").value = defaultQuality; }
    const m = s.models.state === "ready" ? "models ready" : s.models.state === "downloading"
      ? `downloading ${s.models.detail}` : `models: ${s.models.state} ${s.models.detail || ""}`;
    const idle = s.idle.enabled ? ` · shuts down after ${Math.ceil(s.idle.seconds_left / 60)} idle min` : "";
    $("#status").textContent = `${s.user} · ${m}${s.busy ? " · working" : ""}${idle}${s.volume ? "" : " · NO VOLUME: work is lost when the pod ends"}${s.fake ? " · TEST MODE" : ""}`;
  } catch { $("#status").textContent = "offline?"; }
}

// ------------------------------------------------------------------ project list
async function loadList() {
  const { projects } = await api("/api/projects");
  $("#plist").innerHTML = projects.map((p) => `<div class="pitem ${cur && cur.id === p.id ? "on" : ""}" data-id="${p.id}">
    ${esc(p.name)}<small>${p.duration ? ts(p.duration) + " · " : ""}${p.cues} cues · ${esc(p.status)}</small></div>`).join("")
    || '<p class="hint">No scores yet.</p>';
  for (const el of document.querySelectorAll(".pitem")) el.onclick = () => openProject(el.dataset.id);
}

// ------------------------------------------------------------------ new score
async function newScore() {
  cur = null; loadList(); show("newView");
  $("#newMsg").textContent = "";
  const { renders } = await api("/api/renders");
  $("#renderSel").innerHTML = renders.map((r) =>
    `<option value="${esc(r.path)}">${esc(r.name)} (${(r.size / 1e6).toFixed(0)} MB, ${new Date(r.mtime * 1000).toLocaleString()})</option>`).join("")
    || "<option disabled>No renders on the volume</option>";
}
for (const b of document.querySelectorAll(".tab")) b.onclick = () => {
  src = b.dataset.src;
  for (const x of document.querySelectorAll(".tab")) x.classList.toggle("on", x === b);
  $("#srcRender").hidden = src !== "render"; $("#srcUpload").hidden = src !== "upload";
};
$("#newBtn").onclick = newScore;
$("#startBtn").onclick = async () => {
  const fd = new FormData();
  fd.append("name", $("#pname").value); fd.append("note", $("#note").value);
  fd.append("mode", $("#mode").value); fd.append("takes", $("#takes").value); fd.append("quality", $("#quality").value);
  if (src === "render") {
    if (!$("#renderSel").value) return ($("#newMsg").textContent = "Pick a render first.");
    fd.append("render", $("#renderSel").value);
  } else {
    const f = $("#videoFile").files[0];
    if (!f) return ($("#newMsg").textContent = "Choose a video file first.");
    fd.append("video", f); fd.append("script", $("#scriptText").value);
  }
  $("#startBtn").disabled = true;
  $("#newMsg").textContent = src === "upload" ? "Uploading..." : "Opening the render...";
  try {
    const d = await api("/api/projects", { method: "POST", body: fd });
    await openProject(d.project.id);
  } catch (e) { $("#newMsg").textContent = e.message; }
  $("#startBtn").disabled = false;
};

// ------------------------------------------------------------------ a project
async function openProject(id) {
  const d = await api(`/api/projects/${id}`);
  cur = d.project;
  show("projView"); render(d.job); loadList();
  const v = $("#player");
  const want = `/api/projects/${cur.id}/file/${cur.outputs && cur.outputs.final ? "final.mp4" : cur.source}?t=${(cur.outputs && cur.outputs.at) || 0}`;
  if (v.dataset.src !== want) { v.src = want; v.dataset.src = want; }
  if (d.job && ["queued", "running"].includes(d.job.status)) poll(d.job.id);
}

function render(job) {
  const p = cur;
  $("#ptitle").textContent = p.name;
  const v = p.video || {};
  $("#pinfo").textContent = `${v.duration ? ts(v.duration) : ""} · ${v.width || "?"}×${v.height || "?"} · ${p.sections_how || ""}${p.render ? " · from " + p.render : ""}`;
  $("#errBox").hidden = !p.error; $("#errBox").textContent = p.error || "";
  $("#pmode").value = p.mode; $("#pdb").value = p.music_db; $("#pdbv").textContent = p.music_db;
  const plan = p.plan || {};
  $("#plStyle").value = plan.style || ""; $("#plInst").value = plan.instruments || ""; $("#plKey").value = plan.key || "";
  $("#plQuality").value = p.quality || defaultQuality;
  const has = !!(p.outputs && p.outputs.final);
  for (const [id, f] of [["#dlScore", "score.wav"], ["#dlSheet", "cue_sheet.txt"]]) {
    $(id).href = `/api/projects/${p.id}/file/${f}`; $(id).hidden = !has;
  }
  $("#dlZip").href = `/api/projects/${p.id}/download`; $("#dlZip").hidden = !has;
  const running = job && ["queued", "running"].includes(job.status);
  for (const b of ["#remixBtn", "#recomposeBtn", "#rereadBtn", "#planSave", "#delBtn"]) $(b).disabled = running;
  renderTimeline(); renderCues(running); renderReads();
}

const COLORS = ["#6aa6ff", "#f0b45a", "#7ad49a", "#d98be8", "#ff8f7a", "#5fd0d0", "#c9c96b"];
function renderTimeline() {
  const p = cur, dur = (p.video || {}).duration || 1;
  let h = (p.cues || []).map((c, i) => `<div class="seg" style="left:${100 * c.start / dur}%;width:${100 * (c.end - c.start) / dur}%;background:${COLORS[i % COLORS.length]}" title="Cue ${c.id}: ${esc(c.mood)}">${c.id} ${esc(c.mood)}</div>`).join("");
  for (const r of p.reads || []) for (const x of r.hits || []) h += `<div class="hit" style="left:${100 * x.t / dur}%" title="${esc(x.what)}"></div>`;
  $("#timeline").innerHTML = h + '<div class="now" id="now"></div>';
}
$("#timeline").onclick = (e) => {
  const r = $("#timeline").getBoundingClientRect(), dur = (cur.video || {}).duration || 0;
  $("#player").currentTime = dur * (e.clientX - r.left) / r.width;
};
$("#player").ontimeupdate = () => {
  const n = $("#now"), dur = (cur && cur.video || {}).duration;
  if (n && dur) n.style.left = `${100 * $("#player").currentTime / dur}%`;
};

function renderCues(running) {
  const p = cur;
  $("#cues").innerHTML = (p.cues || []).map((c) => `<div class="cue" data-id="${c.id}">
    <div class="head">
      <b data-seek="${c.start}">Cue ${c.id} · ${ts(c.start)}–${ts(c.end)}</b>
      <label>Mood <input class="c-mood" value="${esc(c.mood)}" size="16"></label>
      <label>Intensity <input class="c-int" type="number" min="1" max="10" value="${c.intensity}" style="width:56px"></label>
      <label>BPM <input class="c-bpm" type="number" min="40" max="200" value="${c.bpm}" style="width:64px"></label>
      <label>Into it <select class="c-tr"><option value="blend" ${c.transition !== "cut" ? "selected" : ""}>blend</option><option value="cut" ${c.transition === "cut" ? "selected" : ""}>cut</option></select></label>
    </div>
    <textarea class="c-cap" rows="2" title="What ACE-Step is asked for">${esc(c.caption)}</textarea>
    <div class="takes">${(c.takes || []).map((t, k) => `<label><input type="radio" name="take${c.id}" value="${k}" ${k === (c.take || 0) ? "checked" : ""}>
      take ${k + 1}${/still ends/.test((c.notes || [])[k] || "") ? ' <span class="hint" title="' + esc(c.notes[k]) + '">⚠ ends early</span>' : ""} <audio controls preload="none" src="/api/projects/${p.id}/file/cues/${t}"></audio></label>`).join("")}</div>
    <div class="row" style="margin-top:6px">
      <button class="c-save" ${running ? "disabled" : ""}>Save</button>
      <button class="c-regen" ${running ? "disabled" : ""}>Save and compose this cue again</button>
      <button class="c-take" ${running ? "disabled" : ""} hidden>Use the chosen take</button>
    </div></div>`).join("") || '<p class="hint">The cue sheet appears after Qwen has watched the film.</p>';
  for (const el of document.querySelectorAll(".cue")) {
    const id = +el.dataset.id;
    const body = () => ({ mood: el.querySelector(".c-mood").value, intensity: +el.querySelector(".c-int").value,
      bpm: +el.querySelector(".c-bpm").value, transition: el.querySelector(".c-tr").value,
      ...(el.querySelector(".c-cap").value !== (cur.cues.find((c) => c.id === id) || {}).caption ? { caption: el.querySelector(".c-cap").value } : {}) });
    el.querySelector("[data-seek]").onclick = () => { $("#player").currentTime = +el.querySelector("[data-seek]").dataset.seek; $("#player").play(); };
    el.querySelector(".c-save").onclick = async () => { cur = (await send(`/api/projects/${cur.id}/cues/${id}`, "PATCH", body())).project; render(); };
    el.querySelector(".c-regen").onclick = async () => {
      cur = (await send(`/api/projects/${cur.id}/cues/${id}`, "PATCH", body())).project;
      run("regen", [id]);
    };
    for (const r of el.querySelectorAll(`input[name=take${id}]`)) r.onchange = () => { el.querySelector(".c-take").hidden = false; };
    el.querySelector(".c-take").onclick = async () => {
      const k = +el.querySelector(`input[name=take${id}]:checked`).value;
      cur = (await send(`/api/projects/${cur.id}/cues/${id}`, "PATCH", { take: k })).project;
      run("takes");
    };
  }
}

function renderReads() {
  $("#reads").innerHTML = (cur.reads || []).map((r) => `<div><b>${ts(r.start)}–${ts(r.end)}</b> · ${esc(r.mood)} · intensity ${r.intensity} · ${esc(r.pace)}<br>
    ${esc(r.summary)}${(r.hits || []).map((h) => `<br><span class="hint">⚡ ${ts(h.t)} ${esc(h.what)}</span>`).join("")}</div>`).join("");
}

async function run(kind, cues = []) {
  try {
    const d = await send(`/api/projects/${cur.id}/run`, "POST", { kind, cues });
    poll(d.job.id);
  } catch (e) { alert(e.message); }
}

function poll(jid) {
  clearTimeout(pollTimer);
  $("#jobBox").hidden = false;
  const tick = async () => {
    let j;
    try { j = await api(`/api/jobs/${jid}`); } catch { pollTimer = setTimeout(tick, 3000); return; }
    if (!cur || j.pid !== cur.id) return;
    $("#jobBar").style.width = `${j.total ? 100 * j.done / j.total : 3}%`;
    $("#jobStep").textContent = j.status === "queued" ? "Waiting for another job to finish..." : j.step;
    if (["queued", "running"].includes(j.status)) {
      render(j); pollTimer = setTimeout(tick, 1500);
    } else {
      $("#jobBox").hidden = true;
      const d = await api(`/api/projects/${cur.id}`);
      cur = d.project; render(j); loadList();
      const v = $("#player");
      if (cur.outputs && cur.outputs.final) { const s = `/api/projects/${cur.id}/file/final.mp4?t=${cur.outputs.at}`; if (v.dataset.src !== s) { v.src = s; v.dataset.src = s; } }
      if (j.status === "error") { $("#errBox").hidden = false; $("#errBox").textContent = j.error; }
    }
  };
  tick();
}

$("#pdb").oninput = () => { $("#pdbv").textContent = $("#pdb").value; };
$("#remixBtn").onclick = async () => {
  cur = (await send(`/api/projects/${cur.id}`, "PATCH", { mode: $("#pmode").value, music_db: +$("#pdb").value })).project;
  run("remix");
};
$("#planSave").onclick = async () => {
  cur = (await send(`/api/projects/${cur.id}`, "PATCH", { style: $("#plStyle").value, instruments: $("#plInst").value, key: $("#plKey").value, quality: $("#plQuality").value })).project;
  render();
};
$("#recomposeBtn").onclick = async () => {
  cur = (await send(`/api/projects/${cur.id}`, "PATCH", { style: $("#plStyle").value, instruments: $("#plInst").value, key: $("#plKey").value, quality: $("#plQuality").value })).project;
  if (confirm("Compose every cue again? Your takes are replaced.")) run("recompose");
};
$("#rereadBtn").onclick = () => { if (confirm("Watch the film again and make a new cue sheet? Cue edits are lost.")) run("reread"); };
$("#delBtn").onclick = async () => {
  const name = prompt(`Type the project's name to delete it:\n${cur.name}`);
  if (name === null) return;
  try { await api(`/api/projects/${cur.id}?confirm=${encodeURIComponent(name)}`, { method: "DELETE" }); cur = null; show("emptyView"); loadList(); }
  catch (e) { alert(e.message); }
};
// activity ping while the page is visible and someone is using it
document.addEventListener("click", () => fetch("/api/ping", { method: "POST" }).catch(() => {}));

status(); setInterval(status, 15000);
loadList();
