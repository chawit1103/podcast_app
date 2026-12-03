// Thai Podcast TTS — frontend (no build step)
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];

const state = { voices: [], project: null, poll: null, playQueue: null, focus: null, dict: { user: {}, defaults: {} }, presets: null };
const encM = m => encodeURIComponent(m);
async function presets() {
  if (!state.presets) {
    try { state.presets = await api("/api/presets"); }
    catch (_) {
      toast("โปรแกรมด้านหลังยังเป็นเวอร์ชันเก่า: ปิด Terminal แล้วเปิดแอปใหม่ จึงจะใช้แนวเรื่องและแท็กอารมณ์ได้", true);
      return { genres: { custom: { label: "กำหนดเอง", hint: "" } }, suggested_moods: [], sounds: {}, speeds: {} };
    }
  }
  return state.presets;
}
const projectVoice = () => state.voices.find(v => v.id === state.project?.voice_id);
const voiceMoods = v => Object.keys(v?.moods || {});
const segVoice = s => state.voices.find(v => v.id === s.voice_id_used) || projectVoice();
// short name for a [เสียง ...] tag: the first word when no other voice starts with it
function voiceTagName(v, all = state.voices) {
  const first = (v.name || "").trim().split(/\s+/)[0];
  const same = all.filter(x => (x.name || "").trim().split(/\s+/)[0].toLowerCase() === first.toLowerCase());
  return same.length === 1 ? first : v.name.trim();
}
const STATE_LABEL = { done: "เสร็จ", pending: "รอสร้าง", stale: "ต้องสร้างใหม่", error: "ผิดพลาด", running: "กำลังสร้าง…" };

async function api(path, opts = {}) {
  const init = { ...opts };
  if (opts.json !== undefined) {
    init.method = opts.method || "POST";
    init.headers = { "Content-Type": "application/json" };
    init.body = JSON.stringify(opts.json);
  }
  const res = await fetch(path, init);
  if (!res.ok) {
    let msg = res.statusText;
    try { msg = (await res.json()).detail || msg; } catch (_) {}
    throw new Error(msg);
  }
  const type = res.headers.get("content-type") || "";
  return type.includes("json") ? res.json() : res.blob();
}

function toast(msg, err = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.className = "toast" + (err ? " err" : "");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.add("hidden"), err ? 6000 : 2600);
}

function esc(s) { return String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }
function fmtTime(sec) {
  sec = Math.round(sec || 0);
  const m = Math.floor(sec / 60), s = sec % 60;
  return m ? `${m} นาที ${s ? s + " วินาที" : ""}`.trim() : `${s} วินาที`;
}
function clock(sec) { sec = Math.round(sec || 0); return `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, "0")}`; }

// ------------------------------------------------------------------ views
function show(view) {
  $$(".view").forEach(v => v.classList.add("hidden"));
  $(`#view-${view}`).classList.remove("hidden");
  $$(".tabs button").forEach(b => b.classList.toggle("active", b.dataset.view === (["editor", "series"].includes(view) ? "projects" : view)));
  if (view !== "editor") { stopPolling(); stopPlayback(); }
  if (view === "projects") presets().then(loadSeriesList);
  if (view === "voices") loadVoices();
  if (view === "dictionary") loadDictionary();
  if (view === "tags") loadTagGuide();
  if (view === "sfx") loadSfxLib();
  if (view === "prompt") loadPromptMaster().catch(e => toast(e.message, true));
  else stopGuide();
}
$$(".tabs button").forEach(b => b.onclick = () => { location.hash = b.dataset.view; });
window.addEventListener("hashchange", route);
function route() {
  const h = location.hash.slice(1) || "projects";
  if (h !== "dictionary" && !$("#view-dictionary").classList.contains("hidden") && dictDirty()) {
    if (!confirm("พจนานุกรมมีการแก้ไขที่ยังไม่ได้บันทึก\nออกจากหน้านี้โดยไม่บันทึก?")) {
      history.replaceState(null, "", "#dictionary");
      return;
    }
    state.dictSaved = undefined;  // discarded
  }
  if (h.startsWith("p/")) openProject(h.slice(2));
  else if (h.startsWith("s/")) openSeries(h.slice(2));
  else show(["projects", "voices", "dictionary", "tags", "sfx", "prompt"].includes(h) ? h : "projects");
}

// ---------------------------------------------------------------- engine pill
async function refreshEngine() {
  try {
    const s = await api("/api/status");
    const pill = $("#engine");
    if (s.mock) { pill.textContent = "โหมดทดสอบ (ไม่มีโมเดล)"; pill.className = "pill loading"; }
    else if (s.engine === "ready") { pill.textContent = `โมเดลพร้อม · ${s.device}`; pill.className = "pill ready"; }
    else if (s.engine === "error") { pill.textContent = "โมเดลโหลดไม่สำเร็จ"; pill.title = s.error; pill.className = "pill error"; }
    else { pill.textContent = "กำลังโหลดโมเดล…"; pill.className = "pill loading"; }
    renderBackend(s);
    if (s.engine !== "ready") setTimeout(refreshEngine, 3000);
  } catch (_) { setTimeout(refreshEngine, 3000); }
}

function renderBackend(s) {
  const sel = $("#backend");
  if (!sel) return;
  sel.value = s.backend || "torch";
  const mlx = sel.querySelector('option[value="mlx"]');
  mlx.disabled = !(s.backends && s.backends.mlx);
  const vox = sel.querySelector('option[value="voxcpm2"]');
  if (vox) {
    vox.disabled = !(s.backends && s.backends.voxcpm2);
    vox.title = vox.disabled ? (s.backends?.voxcpm2_hint || "VoxCPM2 ใช้ไม่ได้") : "VoxCPM2: โมเดลอีกตัว เสียงต่างจาก OmniVoice" + (s.backends?.voxcpm2_impl === "pytorch" ? " · ตัวต้นฉบับ (PyTorch) ช้ากว่า OmniVoice MLX ราว 2 เท่า" : " · ตัว MLX (เสียงอาจเป็นคลื่น ติดตั้งตัวต้นฉบับด้วย setup_voxcpm2_pt.command)");
    vox.textContent = s.backends?.voxcpm2_impl === "pytorch" ? "VoxCPM2 (ตัวต้นฉบับ)" : "VoxCPM2 (MLX ทดลอง)";
  }
  const cur = sel.querySelector(`option[value="${sel.value}"]`);
  sel.title = cur && cur.disabled ? (cur.title || s.backends?.mlx_hint || "ใช้ไม่ได้") : "ตัวประมวลผลเสียง";
  sel.disabled = !!s.mock || s.engine === "loading";
}
$("#backend").onchange = async e => {
  const want = e.target.value;
  try {
    await api("/api/engine/backend", { json: { backend: want } });
    const names = { torch: "PyTorch", mlx: "MLX", voxcpm2: "VoxCPM2" };
    toast(`เปลี่ยนเป็น ${names[want] || want} กำลังโหลดโมเดล…` +
      (want === "voxcpm2" ? " (ครั้งแรกอาจดาวน์โหลดโมเดล 3–5 GB) ประโยคที่ทำด้วย OmniVoice หรือ VoxCPM2 ตัว MLX จะขึ้นว่าต้องสร้างใหม่" : ""));
  } catch (err) {
    toast(err.message, true);
  }
  refreshEngine();
};

// --------------------------------------------------------------- series list
const dateTH = t => t ? new Date(t * 1000).toLocaleString("th-TH", { dateStyle: "medium", timeStyle: "short" }) : "";

async function loadSeriesList() {
  const list = $("#series-list");
  const [items, voices] = await Promise.all([api("/api/series"), api("/api/voices")]);
  state.voices = voices;
  if (!items.length) {
    list.innerHTML = `<div class="empty">ยังไม่มีเรื่อง กด <b>+ สร้างเรื่องใหม่</b> เพื่อเริ่ม${voices.length ? "" : "<br>แต่ควรเพิ่มเสียงใน <a href='#voices'>คลังเสียง</a> ก่อน"}</div>`;
    return;
  }
  list.innerHTML = items.map(s => {
    const pct = s.episodes ? Math.round(100 * s.complete / s.episodes) : 0;
    const voice = voices.find(v => v.id === s.voice_id);
    const genre = state.presets?.genres?.[s.settings?.genre]?.label;
    return `<div class="card ${s.virtual ? "virtual" : ""}" data-id="${s.id}">
      <h3>${s.virtual ? "📂" : "📚"} ${esc(s.title)}</h3>
      ${s.description ? `<div class="sub">${esc(s.description)}</div>` : ""}
      <div class="meta"><span>${s.episodes} ตอน</span><span>≈ ${fmtTime(s.est_total_seconds)}</span>${voice ? `<span>🎙 ${esc(voice.name)}</span>` : ""}${genre && s.settings.genre !== "custom" ? `<span>${esc(genre)}</span>` : ""}</div>
      <div class="bar"><div style="width:${pct}%"></div></div>
      <div class="meta"><span>${s.running ? "กำลังสร้างเสียง…" : `เสร็จ ${s.complete}/${s.episodes} ตอน`}</span><span>${dateTH(s.last_updated)}</span></div>
    </div>`;
  }).join("");
  $$(".card", list).forEach(c => c.onclick = () => { location.hash = "s/" + c.dataset.id; });
}

$("#btn-new-series").onclick = async () => {
  const title = prompt("ชื่อเรื่อง", "");
  if (title === null) return;
  await presets();
  if (!state.voices.length) state.voices = await api("/api/voices");
  try {
    const s = await api("/api/series", { json: { title, voice_id: state.voices[0]?.id || null } });
    location.hash = "s/" + s.id;
  } catch (e) { toast(e.message, true); }
};

// ------------------------------------------------------------- one series
async function openSeries(id) {
  show("series");
  await presets();
  try {
    [state.series, state.voices] = await Promise.all([api(`/api/series/${id}`), api("/api/voices")]);
  } catch (e) { toast(e.message, true); location.hash = "projects"; return; }
  state.allSeries = await api("/api/series");
  renderSeries();
}

function renderSeries() {
  const s = state.series;
  const virtual = !!s.virtual;
  $("#sr-crumb").textContent = s.title;
  $("#sr-title").value = s.title;
  $("#sr-title").disabled = $("#sr-desc").disabled = virtual;
  $("#sr-desc").value = s.description || "";
  $("#sr-desc").classList.toggle("hidden", virtual && !s.description);
  $("#sr-stats").textContent = `${s.episodes} ตอน · เสร็จ ${s.complete} ตอน · ยาวรวมประมาณ ${fmtTime(s.est_total_seconds)}`;
  $("#sr-delete").classList.toggle("hidden", virtual);
  $("#sr-defaults").classList.toggle("hidden", virtual);
  $("#sr-zip-result").classList.add("hidden");
  if (!virtual) {
    $("#sr-voice").innerHTML = `<option value="">— ไม่กำหนด —</option>` + state.voices.map(v => `<option value="${v.id}">${esc(v.name)}</option>`).join("");
    $("#sr-voice").value = s.voice_id || "";
    $("#sr-genre").innerHTML = Object.entries(state.presets.genres).map(([k, g]) => `<option value="${k}">${esc(g.label)}</option>`).join("");
    const st = s.settings || {};
    $("#sr-genre").value = st.genre || "custom";
    $("#sr-genre-hint").textContent = state.presets.genres[st.genre || "custom"]?.hint || "";
    $("#sr-settings-summary").textContent = st.speed ? `ความเร็ว ${st.speed}×${(st.tempo ?? 1) < 1 ? " · ยืด " + st.tempo + "×" : ""} · คุณภาพ ${st.num_step} ขั้น · อารมณ์หลัก ${st.default_mood || "คลิปหลัก"} · ความดัง ${st.target_lufs} LUFS` : "";
  }
  const others = (state.allSeries || []).filter(x => x.id !== s.id && !x.virtual);
  const moveOpts = `<option value="">ย้ายไป…</option>` + others.map(x => `<option value="${x.id}">${esc(x.title)}</option>`).join("") +
    (virtual ? "" : `<option value="_none">ยังไม่จัดเรื่อง</option>`);
  const eps = s.episode_list;
  $("#episode-list").innerHTML = eps.length ? eps.map((e, i) => {
    const pct = e.segments ? Math.round(100 * e.counts.done / e.segments) : 0;
    const running = e.job && ["queued", "running"].includes(e.job.state);
    return `<div class="ep" data-id="${e.id}">
      <div class="ep-num">${i + 1}</div>
      <div class="ep-main" title="เปิดตอนนี้">
        <div class="t">${esc(e.title)}</div>
        <div class="m"><span>${e.segments} ประโยค</span>${e.sections > 1 ? `<span>${e.sections} หัวข้อ</span>` : ""}<span>≈ ${fmtTime(e.est_total_seconds)}</span><span>${dateTH(e.updated)}</span></div>
      </div>
      <div class="ep-prog">
        <div class="bar"><div style="width:${pct}%"></div></div>
        <span>${running ? "กำลังสร้างเสียง…" : e.complete ? "✓ พร้อม export" : e.segments ? `สร้างแล้ว ${pct}%` : "ยังไม่มีบท"}</span>
      </div>
      <div class="ep-actions">
        <button class="icon-btn act-up" title="เลื่อนขึ้น" ${i === 0 ? "disabled" : ""}>↑</button>
        <button class="icon-btn act-down" title="เลื่อนลง" ${i === eps.length - 1 ? "disabled" : ""}>↓</button>
        <button class="icon-btn act-dup" title="ทำสำเนาตอนนี้">⧉</button>
        <select class="act-move" title="ย้ายไปเรื่องอื่น">${moveOpts}</select>
        <button class="icon-btn act-del" title="ลบตอน">🗑</button>
      </div>
    </div>`;
  }).join("") : `<div class="empty">ยังไม่มีตอน กด <b>+ เพิ่มตอน</b></div>`;
}

$("#episode-list").addEventListener("click", async e => {
  const row = e.target.closest(".ep");
  if (!row) return;
  const id = row.dataset.id;
  const s = state.series;
  const ids = s.episode_list.map(x => x.id);
  const i = ids.indexOf(id);
  try {
    if (e.target.closest(".ep-main")) { location.hash = "p/" + id; return; }
    if (e.target.closest(".act-up") || e.target.closest(".act-down")) {
      const j = e.target.closest(".act-up") ? i - 1 : i + 1;
      [ids[i], ids[j]] = [ids[j], ids[i]];
      state.series = await api(`/api/series/${s.id}/reorder`, { json: { ids } });
      renderSeries();
    }
    if (e.target.closest(".act-dup")) {
      await api(`/api/projects/${id}/duplicate`, { method: "POST" });
      toast("ทำสำเนาแล้ว (รวมเสียงที่สร้างไว้)");
      await openSeries(s.id);
    }
    if (e.target.closest(".act-del")) {
      const ep = s.episode_list[i];
      if (!confirm(`ลบตอน “${ep.title}”? (ย้ายไปโฟลเดอร์ trash กู้คืนได้)`)) return;
      await api(`/api/projects/${id}`, { method: "DELETE" });
      await openSeries(s.id);
    }
  } catch (err) { toast(err.message, true); }
});
$("#episode-list").addEventListener("change", async e => {
  const sel = e.target.closest(".act-move");
  if (!sel || !sel.value) return;
  const id = sel.closest(".ep").dataset.id;
  try {
    const p = await api(`/api/projects/${id}`, { method: "PUT", json: { series_id: sel.value } });
    toast(`ย้ายไป “${p.series_title}” แล้ว`);
    await openSeries(state.series.id);
  } catch (err) { toast(err.message, true); }
});

$("#sr-add").onclick = async () => {
  const s = state.series;
  const title = prompt("ชื่อตอน", `ตอนที่ ${s.episode_list.length + 1}`);
  if (title === null) return;
  try {
    const p = await api("/api/projects", { json: { title, series_id: s.virtual ? null : s.id, voice_id: s.voice_id || state.voices[0]?.id || null } });
    location.hash = "p/" + p.id;
  } catch (e) { toast(e.message, true); }
};
async function saveSeries(body) {
  try { state.series = await api(`/api/series/${state.series.id}`, { method: "PUT", json: body }); renderSeries(); }
  catch (e) { toast(e.message, true); }
}
$("#sr-title").onchange = () => saveSeries({ title: $("#sr-title").value });
$("#sr-desc").onchange = () => saveSeries({ description: $("#sr-desc").value });
$("#sr-voice").onchange = () => saveSeries({ voice_id: $("#sr-voice").value }).then(() => toast("ตั้งเสียงประจำเรื่องแล้ว"));
$("#sr-genre").onchange = async () => {
  const key = $("#sr-genre").value, g = state.presets.genres[key];
  const settings = { genre: key };
  if (key !== "custom") Object.assign(settings, { speed: g.speed, tempo: g.tempo ?? 1, target_chars: g.target_chars, pauses: g.pauses, default_mood: g.default_mood });
  await saveSeries({ settings });
  toast(`ตอนใหม่ในเรื่องนี้จะใช้แนว “${g.label}”`);
};
$("#sr-delete").onclick = async () => {
  const s = state.series;
  if (!confirm(`ลบเรื่อง “${s.title}”?\n\nตอนทั้ง ${s.episodes} ตอนจะไม่ถูกลบ แต่จะย้ายไปอยู่ใน “ยังไม่จัดเรื่อง”`)) return;
  try { await api(`/api/series/${s.id}`, { method: "DELETE" }); toast("ลบเรื่องแล้ว"); location.hash = "projects"; }
  catch (e) { toast(e.message, true); }
};
$("#sr-zip").onclick = async () => {
  const btn = $("#sr-zip"), label = btn.textContent;
  btn.disabled = true; btn.textContent = "กำลังรวมไฟล์… (ตอนยาวอาจใช้เวลาหลายนาที)";
  try {
    const r = await api(`/api/series/${state.series.id}/export-zip`, { method: "POST" });
    const skipped = r.skipped.length ? `<span class="seg-warn">ข้าม ${r.skipped.length} ตอนที่ยังสร้างเสียงไม่ครบ: ${r.skipped.map(k => `ตอนที่ ${k.number} ${esc(k.title)}`).join(", ")}</span>` : "";
    $("#sr-zip-result").innerHTML = `<b>✓ ได้ไฟล์ zip แล้ว</b> <span>${esc(r.file)} · ${r.included} ตอน · ${(r.size / 1048576).toFixed(1)} MB</span>
      <a class="btn dark small" href="${r.url}" download>ดาวน์โหลด</a>${skipped}`;
    $("#sr-zip-result").classList.remove("hidden");
  } catch (e) { toast(e.message, true); }
  finally { btn.disabled = false; btn.textContent = label; }
};

// ------------------------------------------------------------------ editor
async function openProject(id) {
  show("editor");
  state.voices = await api("/api/voices");
  await loadSfx();
  try { state.project = await api(`/api/projects/${id}`); }
  catch (e) { toast(e.message, true); location.hash = "projects"; return; }
  const p = state.project;
  $("#p-title").value = p.title;
  $("#p-crumb").textContent = `${p.series_title}${p.episode_number ? " › ตอนที่ " + p.episode_number : ""}`;
  $("#p-crumb").href = "#s/" + p.series_id;
  $("#p-script").value = p.script;
  state.savedScript = p.script;
  $("#p-voice").innerHTML = (state.voices.length ? "" : `<option value="">— ยังไม่มีเสียง —</option>`) +
    state.voices.map(v => `<option value="${v.id}" ${v.id === p.voice_id ? "selected" : ""}>${esc(v.name)}</option>`).join("");
  if (!p.voice_id && state.voices[0]) $("#p-voice").value = "";
  state.presets = await presets();
  $("#s-genre").innerHTML = Object.entries(state.presets.genres).map(([k, g]) => `<option value="${k}">${esc(g.label)}</option>`).join("");
  fillSettings(p.settings);
  $("#export-result").classList.add("hidden");
  $("#draft-result")?.classList.add("hidden");
  $("#wordcheck-result")?.classList.add("hidden");
  try { draft.audio?.pause(); } catch (_) {}
  $("#save-state").textContent = "";
  renderProject();
  updateScriptStats();
  if (p.job && ["queued", "running"].includes(p.job.state)) startPolling();
}

function fillMoodSelect() {
  const s = state.project.settings;
  const moods = voiceMoods(projectVoice());
  const opts = [["", "คลิปหลัก (ปกติ)"], ...moods.map(m => [m, m])];
  if (s.default_mood && !moods.includes(s.default_mood)) opts.push([s.default_mood, `${s.default_mood} (ยังไม่มีคลิป)`]);
  $("#s-mood").innerHTML = opts.map(([v, l]) => `<option value="${esc(v)}">${esc(l)}</option>`).join("");
  $("#s-mood").value = s.default_mood || "";
  const g = state.presets.genres[s.genre] || state.presets.genres.custom;
  $("#genre-hint").textContent = g.hint || "";
}

// ---------------------------------------------------------------- audio tags
// Tag names follow ElevenLabs Eleven v4 (see server/tag_catalog.py)
const catTags = (group) => (state.presets?.tags?.tags || []).filter(t => t.group === group);
const normName = n => (/^[\x00-\x7f]*$/.test(n) ? n.toLowerCase() : n);
// the clip a mood tag would use with this voice ("" = none: the main clip is used)
function moodClipFor(t, v) {
  const have = new Map(voiceMoods(v).map(m => [normName(m), m]));
  for (const c of [t.tag.slice(1, -1), ...(t.clips || [])]) if (have.has(normName(c))) return have.get(normName(c));
  return "";
}
function renderTagbar() {
  const v = projectVoice();
  const others = state.voices.filter(x => x.id !== state.project?.voice_id);
  const btn = (tag, cls = "", title = "") => `<button class="tagbtn ${cls}" data-tag="${esc(tag)}" title="${esc(title)}">${esc(tag)}</button>`;
  const moods = catTags("emotion");
  const mapped = new Set(moods.map(t => moodClipFor(t, v)).filter(Boolean).map(normName));
  const extra = voiceMoods(v).filter(m => !mapped.has(normName(m)));  // clips with a name of their own
  const moodBtns = moods.map(t => {
    const clip = moodClipFor(t, v);
    return clip ? btn(t.tag, "mood", `${t.th} · ใช้คลิป “${clip}” จนจบย่อหน้า`)
      : btn(t.tag, "mood missing", `${t.th} · เสียงนี้ยังไม่มีคลิปอารมณ์นี้ (เพิ่มในคลังเสียงโดยตั้งชื่อ “${t.clips.join("” หรือ “")}”) ระหว่างนี้จะใช้คลิปหลัก`);
  });
  moodBtns.sort((a, b) => a.includes("missing") - b.includes("missing"));
  const sounds = catTags("reaction").map(t => btn(t.tag, "", `${t.th} · ${t.desc}`)).join("");
  const pacing = catTags("pacing").map(t => btn(t.tag, "", `${t.th} · ${t.desc}`)).join("") + btn("[pause 3]", "", "เว้นเงียบตามวินาทีที่ใส่ (สูงสุด 10)");
  const drawn = catTags("drawn").filter(t => t.key !== "drawn-bare").map(t => btn(t.tag, "stretch", t.desc)).join("");
  $("#tagbar").innerHTML = `
    <div class="tag-group"><span>อารมณ์</span>${moodBtns.join("")}${extra.map(m => btn(`[${m}]`, "mood", "คลิปอารมณ์ของเสียงนี้")).join("")}</div>
    <div class="tag-group"><span>ปฏิกิริยา</span>${sounds}</div>
    <div class="tag-group"><span>เสียงประกอบ</span>${(state.sfx || []).map(f => btn(`[${f.name}]`, "sfx", `แทรกเสียง “${f.name}” (${f.seconds} วิ) ตรงจุดนี้${f.aliases?.length ? " · ใช้ชื่ออื่นได้: " + f.aliases.join(", ") : ""}`)).join("")}<a class="tagbtn help-toggle" href="#sfx" title="อัปโหลดไฟล์ WAV/MP3 เป็นเสียงประกอบ">${state.sfx?.length ? "+ เพิ่ม" : "+ อัปโหลดไฟล์เสียงประกอบ"}</a></div>
    ${others.length ? `<div class="tag-group"><span>เสียงตัวละคร</span>${others.map(o => btn(`[voice ${voiceTagName(o)}]`, "voice", `อ่านด้วยเสียง “${o.name}” จนจบย่อหน้า${voiceMoods(o).length ? " · อารมณ์ที่มี: " + voiceMoods(o).join(" ") : " · ยังไม่มีคลิปอารมณ์"}`)).join("")}${btn("[narrator]", "voice", "กลับไปใช้เสียงหลักของตอน")}</div>` : ""}
    <div class="tag-group"><span>จังหวะ</span>${pacing}</div>
    <div class="tag-group"><span>เสียงลาก</span>${drawn}<button class="tagbtn stretch wrap" data-action="stretch-wrap" title="เลือกคำในบทแล้วกดปุ่มนี้ เพื่อทำให้คำนั้นลากยาว (ถ้าไม่ได้เลือก จะใส่แท็กเปล่าให้พิมพ์คำเอง)">[drawn out คำที่เลือก]</button></div>
    <div class="tag-group"><span></span><span class="muted small">รวมหลายแท็กได้ด้วยจุลภาค เช่น <code>[sad, slowly]</code> · แท็กไทยแบบเดิมยังใช้ได้</span><a class="tagbtn help-toggle" href="#tags" title="เปิดคู่มือ Audio Tag พร้อมเสียงตัวอย่าง">📖 คู่มือแท็ก</a></div>`;
}
$("#tagbar").addEventListener("click", e => {
  const b = e.target.closest(".tagbtn");
  if (!b || b.tagName === "A") return;
  const ta = $("#p-script");
  if (b.dataset.action === "stretch-wrap") {
    // wrap the selected word as [drawn out word 2]; nothing selected -> [drawn out คำ 2] with "คำ" selected to type over
    const s0 = ta.selectionStart, s1 = ta.selectionEnd;
    const picked = ta.value.slice(s0, s1).trim().replace(/[\[\]]/g, "");
    const word = picked || "คำ";
    const before = ta.value.slice(0, s0);
    const lead = before && !/\s$/.test(before) ? " " : "";
    const tag = `[drawn out ${word} 2]`;
    ta.value = before + lead + tag + " " + ta.value.slice(s1);
    ta.focus();
    const wordStart = s0 + lead.length + "[drawn out ".length;
    if (picked) ta.selectionStart = ta.selectionEnd = s0 + lead.length + tag.length + 1;
    else { ta.selectionStart = wordStart; ta.selectionEnd = wordStart + word.length; }
    ta.oninput();
    return;
  }
  const start = ta.selectionStart, end = ta.selectionEnd;
  const before = ta.value.slice(0, start);
  const ins = (before && !/\s$/.test(before) ? " " : "") + b.dataset.tag + " ";
  ta.value = before + ins + ta.value.slice(end);
  ta.focus();
  ta.selectionStart = ta.selectionEnd = start + ins.length;
  ta.oninput();
});

async function saveSettings(partial) {
  state.project = await api(`/api/projects/${state.project.id}`, { method: "PUT", json: { settings: partial } });
  fillSettings(state.project.settings);
  renderProject();
}
$("#s-genre").onchange = async () => {
  const key = $("#s-genre").value;
  const g = state.presets.genres[key];
  const partial = { genre: key };
  if (key !== "custom") Object.assign(partial, { speed: g.speed, tempo: g.tempo ?? 1, target_chars: g.target_chars, pauses: g.pauses, default_mood: g.default_mood });
  try {
    if ($("#p-script").value !== state.project.script) await saveScript();
    await saveSettings(partial);
    const moods = voiceMoods(projectVoice());
    if (g.default_mood && !moods.includes(g.default_mood)) toast(`ตั้งเป็นแนว “${g.label}” แล้ว แต่เสียงนี้ยังไม่มีคลิปอารมณ์ “${g.default_mood}” จึงใช้คลิปหลักไปก่อน เพิ่มคลิปได้ในคลังเสียง`);
    else toast(`ตั้งเป็นแนว “${g.label}” แล้ว`);
  } catch (e) { toast(e.message, true); }
};
$("#s-mood").onchange = () => saveSettings({ default_mood: $("#s-mood").value }).catch(e => toast(e.message, true));

function fillSettings(s) {
  $("#settings-summary").textContent = `· ความเร็ว ${s.speed}×${(s.tempo ?? 1) < 1 ? ` · ยืด ${s.tempo}×` : ""} · ${s.num_step} ขั้น · หยุด ${s.pauses.clause}/${s.pauses.sentence}/${s.pauses.paragraph} วิ`;
  $("#s-genre").value = s.genre || "custom";
  fillMoodSelect();
  renderTagbar();
  $("#s-speed").value = s.speed; showSpeed(s.speed);
  $("#s-tempo").value = s.tempo ?? 1; showTempo(s.tempo ?? 1);
  $("#s-steps").value = String(s.num_step);
  const worldOk = !!state.presets?.world_available;
  const worldOpt = $("#s-stretch").querySelector('option[value="world"]');
  worldOpt.disabled = !worldOk;
  worldOpt.textContent = worldOk ? "WORLD · เรียบนิ่ง ฟังสังเคราะห์กว่า" : "WORLD · ยังไม่ได้ติดตั้ง pyworld";
  $("#s-stretch").value = s.stretch_method === "world" && worldOk ? "world" : "psola";
  $("#stretch-hint").textContent = s.stretch_method === "world" && !worldOk
    ? "ตอนนี้ตั้งเป็น WORLD แต่ยังไม่ได้ติดตั้ง pyworld จึงใช้ PSOLA แทน"
    : "เปลี่ยนแล้วเฉพาะประโยคที่มีแท็กลากต้องสร้างใหม่";
  $("#s-chars").value = s.target_chars; $("#v-chars").textContent = `${s.target_chars} ตัวอักษร ≈ ${Math.round(s.target_chars / 13)} วินาที`;
  $("#s-lufs").value = String(s.target_lufs);
  $("#s-verify").value = s.verify || "off";
  $("#s-verify").classList.toggle("on", (s.verify || "off") !== "off");
  for (const k of ["clause", "sentence", "paragraph", "section"]) $(`#pz-${k}`).value = s.pauses[k];
}
function showSpeed(v) {
  v = Number(v);
  $("#v-speed").textContent = v.toFixed(2) + "×";
  $("#speed-hint").textContent = v < 0.85 ? "ต่ำกว่า 0.85 โมเดลอาจลากเสียงหรือสะดุด ถ้าอยากให้ช้าลงอีก ใช้ “ยืดเสียงให้ช้าลง” แทน" : "";
}
function showTempo(v) {
  v = Number(v);
  $("#v-tempo").textContent = v >= 0.999 ? "ปิด" : `${v.toFixed(2)}× (ช้าลง ${Math.round((1 / v - 1) * 100)}%)`;
}
$("#s-speed").oninput = e => showSpeed(e.target.value);
$("#s-tempo").oninput = e => showTempo(e.target.value);
$("#s-chars").oninput = e => $("#v-chars").textContent = `${e.target.value} ตัวอักษร ≈ ${Math.round(e.target.value / 13)} วินาที`;

function updateScriptStats() {
  const t = $("#p-script").value;
  const chars = t.replace(/\s/g, "").length;
  $("#script-stats").textContent = chars ? `${chars.toLocaleString()} ตัวอักษร · ≈ ${fmtTime(chars / 13)}` : "";
}
$("#p-script").oninput = () => { updateScriptStats(); $("#save-state").textContent = "มีการแก้ไขที่ยังไม่บันทึก"; };

function renderProject() {
  const p = state.project;
  const job = p.job && ["queued", "running"].includes(p.job.state) ? p.job : null;
  const segs = p.segments;
  $("#seg-count").textContent = segs.length ? `(${segs.length} · เสียงจริง ${clock(p.audio_seconds)} · รวมจังหวะหยุดประมาณ ${fmtTime(p.est_total_seconds)})` : "";
  const wrap = $("#segments");
  if (!segs.length) {
    wrap.innerHTML = `<div class="empty">วางบทด้านซ้าย แล้วกด <b>บันทึกและแบ่งประโยค</b></div>`;
  } else {
    let html = "", lastSection = -1;
    segs.forEach((s, i) => {
      if (s.section !== lastSection) {
        if (lastSection !== -1) html += `<div class="section-gap"></div>`;
        html += `<div class="section-label" data-section="${s.section}">${esc(s.section_title || "ช่วงที่ " + (s.section + 1))}</div>`;
        lastSection = s.section;
      }
      const running = job && job.current === s.id;
      const st = running ? "running" : s.state;
      const showTts = s.tts_text.replace(/\s/g, "") !== s.text.replace(/\s/g, "");
      const v = s.check?.approved ? "ok" : s.check?.verdict;
      const quickWarn = s.quick?.verdict === "warn" && !s.check?.approved;
      html += `<div class="seg ${running ? "running" : ""} ${v === "bad" || v === "warn" ? "flag-" + v : ""} ${quickWarn ? "flag-quick" : ""}" data-id="${s.id}">
        <div class="seg-num">${i + 1}</div>
        <div>
          <div class="seg-text" title="ดับเบิลคลิกเพื่อแก้ไข">${esc(s.text)}</div>
          ${showTts ? `<div class="seg-tts">อ่านว่า: ${esc(s.tts_text)}</div>` : ""}
          <div class="seg-meta">${voiceSelect(s)}${moodSelect(s)}${s.speed && s.speed !== 1 ? `<span class="meta-chip">ความเร็ว ×${s.speed}</span>` : ""}${s.extra_pause ? `<span class="meta-chip">หยุดเพิ่ม ${s.extra_pause} วิ</span>` : ""}${sfxChips(s)}${riskChip(s)}</div>
          ${s.voice_warning ? `<div class="seg-warn">⚠ ${esc(s.voice_warning)}</div>` : ""}
          ${s.mood_warning ? `<div class="seg-warn">⚠ ${esc(s.mood_warning)}</div>` : ""}
          ${s.tag_warning ? `<div class="seg-warn">⚠ ${esc(s.tag_warning)}</div>` : ""}
          ${s.sfx_warning ? `<div class="seg-warn">⚠ ${esc(s.sfx_warning)}</div>` : ""}
          ${quickWarn ? `<div class="seg-warn" title="ตรวจเร็วจากตัวเสียง ไม่ได้ใช้ Whisper">⚠ ควรฟัง: ${esc(s.quick.notes.join(" · "))}</div>` : ""}
          ${s.state === "error" && s.error ? `<div class="seg-err">${esc(s.error)}</div>` : ""}
          ${checkDetail(s)}
        </div>
        <div class="seg-side">
          <span class="chip ${st}">${STATE_LABEL[st]}</span>${checkChip(s)}
          <span class="seg-dur">${s.state === "done" ? s.duration.toFixed(1) + " วิ" : "~" + s.est_seconds + " วิ"}</span>
          <button class="icon-btn act-play" title="ฟัง" ${s.state === "done" || s.state === "stale" ? "" : "disabled"}>▶</button>
          <button class="icon-btn act-regen" title="สร้างประโยคนี้ใหม่">↻</button>
          <button class="icon-btn act-retake" title="สร้างหลายรอบ แล้วเลือกรอบที่ Whisper ฟังแล้วตรงที่สุด" ${s.state === "done" ? "" : "disabled"}>⧉</button>
          <button class="icon-btn act-edit" title="แก้ข้อความ">✎</button>
        </div>
      </div>`;
      if (s.pause === "paragraph") html += `<div class="para-gap"></div>`;
    });
    wrap.innerHTML = html;
    markFocus();
  }
  renderOutline();
  renderCheckBar();
  // buttons
  $("#btn-generate").classList.toggle("hidden", !!job);
  $("#btn-cancel").classList.toggle("hidden", !job);
  const todo = p.counts.pending + p.counts.stale + p.counts.error;
  $("#btn-generate").textContent = todo === segs.length ? "สร้างเสียงทั้งหมด" : todo ? `สร้างเสียงที่เหลือ (${todo})` : "สร้างเสียงครบแล้ว ✓";
  $("#btn-generate").disabled = !todo || !segs.length;
  $("#btn-export").disabled = !segs.length || todo > 0;
  $("#btn-export").title = todo ? `ยังเหลือ ${todo} ประโยค` : "";
  renderProgress();
}

// voice of one sentence: follow the script's [เสียง ...] tag, or pick any voice
function voiceSelect(s) {
  const main = projectVoice();
  const scriptLabel = s.voice ? `🎙 [voice ${s.voice}] จากบท` : `🎙 เสียงหลัก${main ? " (" + main.name + ")" : ""}`;
  const opts = [["__script__", scriptLabel]];
  if (s.voice) opts.push(["", `🎙 เสียงหลัก${main ? " (" + main.name + ")" : ""}`]);
  for (const v of state.voices) if (v.id !== main?.id) opts.push([v.id, "🎙 " + v.name]);
  const override = s.voice_override === null || s.voice_override === undefined ? "__script__" : s.voice_override;
  const custom = !!(s.voice || override !== "__script__");
  return `<select class="voice-select ${custom ? "active" : ""} ${override !== "__script__" ? "override" : ""}" title="เสียงที่ใช้อ่านประโยคนี้">${opts.map(([v, l]) => `<option value="${esc(v)}" ${v === override ? "selected" : ""}>${esc(l)}</option>`).join("")}</select>`;
}
function moodSelect(s) {
  const moods = voiceMoods(segVoice(s));
  const def = state.project.settings.default_mood;
  const scriptLabel = s.mood ? `[${s.mood}] จากบท` : `อารมณ์หลัก${def ? " (" + def + ")" : ""}`;
  const opts = [["__script__", scriptLabel], ["__base__", "คลิปหลัก (ปกติ)"], ...moods.map(m => [m, m])];
  if (s.mood && !moods.includes(s.mood)) opts.push([s.mood, s.mood + " (ยังไม่มีคลิป)"]);
  const cur = s.mood_override === null || s.mood_override === undefined ? "__script__" : (s.mood_override || "__script__");
  return `<select class="mood-select ${cur !== "__script__" ? "override" : ""}" title="อารมณ์ของประโยคนี้">${opts.map(([v, l]) => `<option value="${esc(v)}" ${v === cur ? "selected" : ""}>${esc(l)}</option>`).join("")}</select>`;
}
$("#segments").addEventListener("change", async e => {
  const vsel = e.target.closest(".voice-select");
  if (vsel) {
    const id = vsel.closest(".seg").dataset.id;
    try {
      await api(`/api/projects/${state.project.id}/segments/${id}`, { method: "PATCH", json: { voice: vsel.value } });
      await reloadProject();
      toast("เปลี่ยนเสียงแล้ว กด ↻ หรือ สร้างเสียงที่เหลือ เพื่อสร้างเสียงใหม่");
    } catch (err) { toast(err.message, true); }
    return;
  }
  const sel = e.target.closest(".mood-select");
  if (!sel) return;
  const id = sel.closest(".seg").dataset.id;
  try {
    await api(`/api/projects/${state.project.id}/segments/${id}`, { method: "PATCH", json: { mood: sel.value } });
    await reloadProject();
  } catch (err) { toast(err.message, true); }
});

function renderOutline() {
  const segs = state.project.segments;
  const sections = [];
  for (const s of segs) {
    let sec = sections[sections.length - 1];
    if (!sec || sec.n !== s.section) sections.push(sec = { n: s.section, title: s.section_title || `ช่วงที่ ${s.section + 1}`, total: 0, done: 0, secs: 0 });
    sec.total++;
    if (s.state === "done") { sec.done++; sec.secs += s.duration || 0; } else sec.secs += s.est_seconds;
  }
  const box = $("#outline");
  box.classList.toggle("hidden", sections.length < 2);
  box.innerHTML = sections.map(x => `<button data-section="${x.n}" data-title="${esc(x.title)}" class="${x.done === x.total ? "complete" : ""}" title="ไปที่หัวข้อนี้">${esc(x.title)}<small>${x.done}/${x.total} · ${clock(x.secs)}</small></button>`).join("");
}
$("#outline").addEventListener("click", e => {
  const b = e.target.closest("button");
  if (!b) return;
  $(`.section-label[data-section="${b.dataset.section}"]`)?.scrollIntoView({ behavior: "smooth", block: "start" });
  // move the script cursor to the heading line too
  const ta = $("#p-script"), title = b.dataset.title;
  const m = [...ta.value.matchAll(/^#+\s*(.*)$/gm)].find(x => x[1].trim() === title);
  if (m) {
    ta.focus({ preventScroll: true });
    ta.setSelectionRange(m.index, m.index + m[0].length);
    const lineH = parseFloat(getComputedStyle(ta).lineHeight) || 26;
    ta.scrollTop = Math.max(0, ta.value.slice(0, m.index).split("\n").length - 2) * lineH;
  }
});

function renderProgress() {
  const job = state.project?.job;
  const box = $("#progress");
  if (!job || !["queued", "running"].includes(job.state)) { box.classList.add("hidden"); return; }
  box.classList.remove("hidden");
  const pct = job.total ? (100 * job.done / job.total) : 0;
  $(".progress-fill", box).style.width = pct + "%";
  const elapsed = Date.now() / 1000 - job.started;
  const eta = job.done ? elapsed / job.done * (job.total - job.done) : null;
  const what = job.after_render ? `เสียงครบแล้ว กดฟังได้เลย · Whisper ฟังตรวจ${job.after_render === "risk" ? "ประโยคคำเสี่ยง" : ""} `
    : { verify: "ตรวจเสียง ", retake: "สร้างหลายรอบ " }[job.kind] || "";
  $(".progress-text", box).textContent = job.message ||
    `${what}${job.done}/${job.total} ประโยค${job.phase ? ` (${job.phase})` : ""}${job.failed ? ` · ผิดพลาด ${job.failed}` : ""}${job.flagged ? ` · ควรฟัง ${job.flagged}` : ""}${job.retaken ? ` · สร้างใหม่หลายรอบ ${job.retaken}` : ""}${eta !== null ? ` · เหลืออีกราว ${fmtTime(eta)}` : ""}`;
}

// segment actions (event delegation)
$("#segments").addEventListener("click", async e => {
  const row = e.target.closest(".seg");
  if (!row) return;
  const id = row.dataset.id;
  if (e.target.closest(".act-play")) return playFrom(id, false);
  if (e.target.closest(".act-regen")) return regenerate([id]);
  if (e.target.closest(".act-retake")) return startJob("retake", { mode: "ids", ids: [id] });
  const appr = e.target.closest(".act-approve, .act-unapprove");
  if (appr) {
    const approved = appr.classList.contains("act-approve");
    try {
      const seg = await api(`/api/projects/${state.project.id}/segments/${id}/approve`, { json: { approved } });
      if (seg.learned) {  // other sentences may have been re-scored too
        state.project = await api(`/api/projects/${state.project.id}`);
        toast(`ผ่านแล้ว · จำคำที่ Whisper ฟังผิด ${seg.learned} คู่ ประโยคอื่นที่ผิดแบบเดียวกันไม่ถูกเตือนแล้ว`);
      } else {
        Object.assign(state.project.segments.find(x => x.id === id), seg);
        state.project = await api(`/api/projects/${state.project.id}`);
        toast(approved ? "ทำเครื่องหมายผ่านแล้ว" : "ยกเลิกแล้ว");
      }
      renderProject();
    } catch (err) { toast(err.message, true); }
    return;
  }
  const tk = e.target.closest(".take-play");
  if (tk) { player.src = `/api/projects/${state.project.id}/segments/${id}/takes/${tk.dataset.n}/audio?t=${Date.now()}`; player.play(); return; }
  const use = e.target.closest(".take-use");
  if (use) {
    try {
      const seg = await api(`/api/projects/${state.project.id}/segments/${id}/takes/${use.dataset.n}/use`, { method: "POST" });
      Object.assign(state.project.segments.find(x => x.id === id), seg);
      renderProject(); toast(`ใช้รอบที่ ${+use.dataset.n + 1} แล้ว`);
    } catch (err) { toast(err.message, true); }
    return;
  }
  if (e.target.closest(".act-edit")) return startEdit(row);
});
$("#segments").addEventListener("dblclick", e => {
  const row = e.target.closest(".seg");
  if (row && e.target.closest(".seg-text")) startEdit(row);
});

function startEdit(row) {
  const el = $(".seg-text", row);
  if (el.isContentEditable) return;
  const original = el.textContent;
  el.contentEditable = "true";
  el.focus();
  document.getSelection().selectAllChildren(el);
  const finish = async save => {
    el.contentEditable = "false";
    el.onblur = el.onkeydown = null;
    const text = el.textContent.trim();
    if (!save || !text || text === original) { el.textContent = original; return; }
    try {
      await api(`/api/projects/${state.project.id}/segments/${row.dataset.id}`, { method: "PATCH", json: { text } });
      await reloadProject();
      toast("แก้ข้อความแล้ว กด ↻ หรือ สร้างเสียงที่เหลือ เพื่อสร้างเสียงใหม่");
    } catch (err) { toast(err.message, true); el.textContent = original; }
  };
  el.onkeydown = ev => {
    if (ev.key === "Enter" && !ev.shiftKey) { ev.preventDefault(); finish(true); }
    if (ev.key === "Escape") finish(false);
  };
  el.onblur = () => finish(true);
}

async function reloadProject() {
  state.project = await api(`/api/projects/${state.project.id}`);
  renderProject();
  syncScriptBox();
}

// Refresh the script box from the server only when the user has no unsaved edits.
function syncScriptBox() {
  const ta = $("#p-script");
  if (ta.value === state.savedScript) ta.value = state.project.script;
  else if (state.project.script !== state.savedScript) toast("บทด้านซ้ายมีการแก้ไขที่ยังไม่บันทึก กด “บันทึกและแบ่งประโยค” ก่อนแก้ในรายการประโยค", true);
  state.savedScript = state.project.script;
  updateScriptStats();
}

async function saveScript() {
  const p = state.project;
  const body = { title: $("#p-title").value, script: $("#p-script").value };
  if ($("#p-voice").value) body.voice_id = $("#p-voice").value;
  state.project = await api(`/api/projects/${p.id}`, { method: "PUT", json: body });
  state.savedScript = state.project.script;
  $("#save-state").textContent = "บันทึกแล้ว";
  renderProject();
}
$("#btn-split").onclick = () => saveScript().then(() => toast(`แบ่งได้ ${state.project.segments.length} ประโยค`)).catch(e => toast(e.message, true));
$("#p-title").onchange = () => api(`/api/projects/${state.project.id}`, { method: "PUT", json: { title: $("#p-title").value } }).catch(e => toast(e.message, true));
$("#p-voice").onchange = async () => {
  if (!$("#p-voice").value) return;
  state.project = await api(`/api/projects/${state.project.id}`, { method: "PUT", json: { voice_id: $("#p-voice").value } });
  fillSettings(state.project.settings);
  renderProject();
  if (state.project.counts.stale) toast("เปลี่ยนเสียงแล้ว ประโยคเดิมต้องสร้างใหม่");
};

$("#btn-save-settings").onclick = async () => {
  const settings = {
    speed: Number($("#s-speed").value), tempo: Number($("#s-tempo").value), num_step: Number($("#s-steps").value),
    stretch_method: $("#s-stretch").value, verify: $("#s-verify").value,
    target_chars: Number($("#s-chars").value), target_lufs: Number($("#s-lufs").value),
    pauses: Object.fromEntries(["clause", "sentence", "paragraph", "section"].map(k => [k, Number($(`#pz-${k}`).value)])),
  };
  const before = state.project.settings.target_chars;
  if (settings.target_chars !== before && $("#p-script").value !== state.project.script) await saveScript();
  state.project = await api(`/api/projects/${state.project.id}`, { method: "PUT", json: { settings } });
  renderProject();
  toast("บันทึกการตั้งค่าแล้ว");
};

$("#btn-settings-to-series").onclick = async () => {
  const p = state.project;
  if (!p.series_id || p.series_id === "_none") return toast("ตอนนี้ยังไม่อยู่ในเรื่องใด ย้ายเข้าเรื่องก่อนจากหน้ารายการตอน", true);
  if (!confirm(`ตั้งเสียงและค่าของตอนนี้เป็นค่าประจำเรื่อง “${p.series_title}”?\nตอนใหม่ที่สร้างหลังจากนี้จะใช้ค่าเหล่านี้`)) return;
  try {
    await api(`/api/series/${p.series_id}`, { method: "PUT", json: { voice_id: p.voice_id || "", settings: p.settings } });
    toast("บันทึกเป็นค่าประจำเรื่องแล้ว");
  } catch (e) { toast(e.message, true); }
};

async function regenerate(ids) {
  try {
    if ($("#p-script").value !== state.project.script) await saveScript();
    const body = ids ? { mode: "ids", ids } : { mode: "missing" };
    const r = await api(`/api/projects/${state.project.id}/generate`, { json: body });
    if (!r.job) { toast(r.message); return; }
    state.project.job = r.job;
    renderProject();
    startPolling();
  } catch (e) { toast(e.message, true); }
}
$("#btn-generate").onclick = () => regenerate(null);
// verify mode sits next to "สร้างเสียง" and saves at once (no need to open ⚙ settings)
$("#s-verify").onchange = async e => {
  const verify = e.target.value;
  try {
    const p = await api(`/api/projects/${state.project.id}`, { method: "PUT", json: { settings: { verify } } });
    state.project.settings = p.settings;
    e.target.classList.toggle("on", verify !== "off");
    toast(verify === "off" ? "ปิดการตรวจเสียงแล้ว — สร้างเสียงอย่างเดียว" : "ตั้งการตรวจเสียงแล้ว (มีผลตั้งแต่ประโยคถัดไป)");
    renderProject();
  } catch (err) { toast(err.message, true); }
};
$("#btn-cancel").onclick = () => api(`/api/projects/${state.project.id}/cancel`, { method: "POST" }).then(() => toast("กำลังหยุดหลังประโยคปัจจุบัน…"));

function startPolling() {
  stopPolling();
  state.poll = setInterval(async () => {
    if (!state.project) return stopPolling();
    try {
      const p = await api(`/api/projects/${state.project.id}`);
      state.project = p;
      renderProject();
      if (!p.job || !["queued", "running"].includes(p.job.state)) {
        stopPolling();
        // that view may have been read just before the job's last save: read once more
        try { state.project = await api(`/api/projects/${state.project.id}`); renderProject(); } catch (_) {}
        const q = state.project, failed = q.counts.error, flagged = (q.check_counts?.warn || 0) + (q.check_counts?.bad || 0) + (q.check_counts?.quick_warn || 0);
        const done = p.job?.after_render ? "สร้างเสียงและตรวจเสร็จแล้ว" : p.job?.kind === "verify" ? "ตรวจเสียงเสร็จแล้ว" : "สร้างเสียงเสร็จแล้ว";
        const quiet = (q.settings?.verify || "off") === "off" && p.job?.kind !== "verify";
        toast(p.job?.state === "cancelled" ? "หยุดแล้ว" : failed ? `เสร็จ แต่มี ${failed} ประโยคผิดพลาด`
          : quiet ? done
          : flagged ? `${done} · มี ${flagged} ประโยคที่ควรฟังเช็ก${q.check_counts?.risky ? ` · คำเสี่ยงใน ${q.check_counts.risky} ประโยค กด “ฟังคำเสี่ยง”` : ""}`
          : q.check_counts?.risky ? `${done} · มีคำเสี่ยงใน ${q.check_counts.risky} ประโยค กด “ฟังคำเสี่ยง” เพื่อฟังทีละคำ` : done, !!failed || !!flagged);
      }
    } catch (_) {}
  }, 1500);
}
function stopPolling() { clearInterval(state.poll); state.poll = null; }

// playback ------------------------------------------------------------------
const player = $("#player");
function playFrom(id, continuous) {
  const segs = state.project.segments;
  let i = segs.findIndex(s => s.id === id);
  if (i < 0) i = 0;
  stopPlayback();
  state.playQueue = { i, continuous };
  playIndex();
}
function playIndex() {
  const q = state.playQueue;
  if (!q) return;
  const segs = state.project.segments;
  while (q.i < segs.length && !["done", "stale"].includes(segs[q.i].state)) {
    if (!q.continuous) return stopPlayback();
    q.i++;
  }
  if (q.i >= segs.length) return stopPlayback();
  const s = segs[q.i];
  $$(".seg.playing").forEach(r => r.classList.remove("playing"));
  const row = $(`.seg[data-id="${s.id}"]`);
  if (row) { row.classList.add("playing"); if (q.continuous) row.scrollIntoView({ block: "center", behavior: "smooth" }); }
  player.src = `/api/projects/${state.project.id}/segments/${s.id}/audio?t=${Date.now()}`;
  player.play();
  player.onended = () => {
    if (!q.continuous) return stopPlayback();
    const pause = state.project.settings.pauses[s.pause] ?? 0.5;
    q.timer = setTimeout(() => { q.i++; playIndex(); }, pause * 1000);
  };
}
function stopPlayback() {
  if (state.playQueue?.timer) clearTimeout(state.playQueue.timer);
  state.playQueue = null;
  player.pause();
  $$(".seg.playing").forEach(r => r.classList.remove("playing"));
  $("#btn-play-all").textContent = "▶ ฟังต่อเนื่อง";
}
// where "ฟังต่อเนื่อง" starts: the sentence the user last clicked/edited,
// or the sentence under the cursor in the script box
function setFocusSeg(id) {
  state.focus = { type: "seg", id };
  markFocus();
}
function markFocus() {
  $$(".seg.focused").forEach(r => r.classList.remove("focused"));
  if (state.focus?.type === "seg") $(`.seg[data-id="${state.focus.id}"]`)?.classList.add("focused");
}
function segAtScriptCaret() {
  const ta = $("#p-script"), script = ta.value, pos = ta.selectionStart;
  let from = 0, best = null;
  for (const s of state.project.segments) {
    const key = s.text.replace(/\s+/g, " ").trim().slice(0, 12);
    if (!key) continue;
    const at = script.indexOf(key, from);
    if (at < 0) continue;
    if (at > pos) break;
    best = s;
    from = at + key.length;
  }
  return best?.id;
}
function playStartId() {
  const segs = state.project.segments, has = id => id && segs.some(s => s.id === id);
  const f = state.focus;
  if (f?.type === "seg" && has(f.id)) return f.id;
  if (f?.type === "script") { const id = segAtScriptCaret(); if (has(id)) return id; }
  return segs[0]?.id;
}
$("#segments").addEventListener("pointerdown", e => {
  const row = e.target.closest(".seg");
  if (row) setFocusSeg(row.dataset.id);
});
$("#segments").addEventListener("focusin", e => {
  const row = e.target.closest(".seg");
  if (row) setFocusSeg(row.dataset.id);
});
for (const ev of ["focus", "click", "keyup", "select"]) {
  $("#p-script").addEventListener(ev, () => {
    state.focus = { type: "script" };
    markFocus();
  });
}
$("#btn-play-all").onclick = () => {
  if (state.playQueue?.continuous) return stopPlayback();
  const first = playStartId();
  if (!first) return;
  playFrom(first, true);
  $("#btn-play-all").textContent = "■ หยุดฟัง";
};
$("#btn-back").onclick = () => { stopPlayback(); location.hash = "s/" + (state.project?.series_id || "_none"); };

// export -----------------------------------------------------------------------
async function doExport() {
  const btn = $("#btn-export");
  const mode = $("#ex-mode").value, format = $("#ex-fmt").value;
  try { localStorage.setItem("exportChoice", JSON.stringify({ mode, format })); } catch (_) {}
  btn.disabled = true; btn.textContent = mode === "split" ? "กำลังแยกไฟล์…" : "กำลังรวมไฟล์…";
  try {
    const r = await api(`/api/projects/${state.project.id}/export`, { json: { format, mode } });
    const box = $("#export-result");
    const size = `${(r.size / 1048576).toFixed(1)} MB`;
    box.innerHTML = r.zip
      ? `<b>✓ ได้ไฟล์ zip แล้ว</b> <span>${esc(r.file)} · ${r.count} ประโยค · ${size}</span>
         <a class="btn dark small" href="${r.url}" download>ดาวน์โหลด</a>
         <span class="muted small">ในไฟล์มีเสียงทีละประโยค + รายการประโยค.csv + timeline สำหรับ Audacity</span>`
      : `<b>✓ ได้ไฟล์แล้ว</b> <span>${esc(r.file)} · ${fmtTime(r.seconds)} · ${size}</span>
         <audio controls src="${r.url}?t=${Date.now()}"></audio>
         <a class="btn dark small" href="${r.url}" download>ดาวน์โหลด</a>`;
    box.classList.remove("hidden");
  } catch (e) { toast(e.message, true); }
  finally { btn.textContent = "Export"; btn.disabled = false; renderProject(); }
}
$("#btn-export").onclick = () => doExport();
try {
  const saved = JSON.parse(localStorage.getItem("exportChoice") || "null");
  if (saved) { $("#ex-mode").value = saved.mode; $("#ex-fmt").value = saved.format; }
} catch (_) {}

// ------------------------------------------------------------------ voices
async function loadVoices() {
  await presets();
  state.voices = await api("/api/voices");
  const list = $("#voice-list");
  if (!state.voices.length) { list.innerHTML = `<div class="empty">ยังไม่มีเสียง อัปโหลดคลิปทางซ้ายเพื่อเริ่ม</div>`; return; }
  list.innerHTML = state.voices.map(v => `
    <div class="voice-card" data-id="${v.id}">
      <div class="head">
        <input class="name" value="${esc(v.name)}">
        ${v.auto_transcribed ? `<span class="tag" title="ข้อความถูกถอดอัตโนมัติ ควรตรวจให้ตรงกับคลิป">ถอดข้อความอัตโนมัติ</span>` : ""}
        <span class="muted small">${v.ref_seconds ? v.ref_seconds.toFixed(1) + " วินาที" : ""}</span>
        <a class="btn ghost small" href="/api/voices/${v.id}/prompt" title="ดาวน์โหลดไฟล์เสียงโคลน (.pt)">⤓ .pt</a>
        <button class="icon-btn act-del" title="ลบ">🗑</button>
      </div>
      ${v.ref_seconds && (v.ref_seconds < 3 || v.ref_seconds > 15) ? `<div class="seg-err">คลิปยาว ${v.ref_seconds.toFixed(1)} วินาที แนะนำ 5–10 วินาทีเพื่อคุณภาพที่ดีที่สุด</div>` : ""}
      <audio controls preload="none" src="/api/voices/${v.id}/reference"></audio>
      <label class="field">คำอธิบายสำหรับ Prompt Master (เพศ วัย บุคลิก เหมาะกับบทไหน)
        <input class="desc" maxlength="300" value="${esc(v.desc || "")}" placeholder="เช่น หญิง 53 เสียงอบอุ่น เหมาะกับยาย แม่ค้า">
      </label>
      <label class="field">ข้อความในคลิป (แก้แล้วกดบันทึก ระบบจะสร้างไฟล์เสียงโคลนใหม่)
        <textarea class="ref" rows="2">${esc(v.ref_text)}</textarea>
      </label>
      <div class="row"><button class="btn small act-save">บันทึก</button></div>
      <div class="test">
        <input class="test-text" value="สวัสดีครับ ยินดีต้อนรับเข้าสู่รายการของเรา วันนี้มีเรื่องน่าสนใจมาเล่าให้ฟังครับ">
        <select class="test-mood"><option value="">คลิปหลัก</option>${voiceMoods(v).map(m => `<option>${esc(m)}</option>`).join("")}</select>
        <button class="btn primary small act-test">▶ ทดลองเสียง</button>
      </div>
      <audio class="test-audio hidden" controls></audio>
      <div class="mood-list">
        <h2>อารมณ์ของเสียงนี้ <span class="muted small">(${voiceMoods(v).length})</span></h2>
        <div class="mood-hint">อัดเสียงเดียวกันด้วยไมค์และห้องเดิม แต่พูดด้วยอารมณ์ต่างกัน แล้วใช้แท็ก เช่น [excited] ในบทเพื่อสลับอารมณ์ · ตั้งชื่อคลิปเป็นไทยหรืออังกฤษก็ได้ เช่น “ดีใจ” หรือ “happy” แท็ก [happy] ใช้ได้ทั้งคู่ (ดูแท็บคู่มือ Audio Tag)</div>
        ${Object.entries(v.moods || {}).map(([m, info]) => `
          <div class="mood-item" data-mood="${esc(m)}">
            <b>[${esc(m)}]</b>
            <audio controls preload="none" src="/api/voices/${v.id}/moods/${encM(m)}/reference"></audio>
            <button class="icon-btn act-mood-del" title="ลบอารมณ์นี้">🗑</button>
            <div class="ref-small">${info.auto_transcribed ? "⚠ ถอดอัตโนมัติ: " : ""}${esc(info.ref_text)}</div>
          </div>`).join("")}
        <div class="mood-add">
          <input class="mood-name" list="mood-suggest" placeholder="ชื่ออารมณ์ เช่น ตื่นเต้น">
          <input class="mood-file" type="file" accept="audio/*">
          <input class="mood-ref" placeholder="ข้อความที่พูดในคลิป">
          <button class="btn small act-mood-add">+ เพิ่ม</button>
        </div>
      </div>
    </div>`).join("") + `<datalist id="mood-suggest">${(state.presets?.suggested_moods || []).map(m => `<option value="${esc(m)}">`).join("")}</datalist>`;
}

$("#voice-list").addEventListener("click", async e => {
  const card = e.target.closest(".voice-card");
  if (!card) return;
  const id = card.dataset.id;
  if (e.target.closest(".act-del")) {
    if (!confirm("ลบเสียงนี้? (ไฟล์จะถูกย้ายไปโฟลเดอร์ trash)")) return;
    try { await api(`/api/voices/${id}`, { method: "DELETE" }); loadVoices(); } catch (err) { toast(err.message, true); }
  }
  if (e.target.closest(".act-save")) {
    const btn = e.target.closest(".act-save");
    btn.disabled = true; btn.textContent = "กำลังบันทึก…";
    try {
      await api(`/api/voices/${id}`, { method: "PUT", json: { name: $(".name", card).value, ref_text: $(".ref", card).value, desc: $(".desc", card).value } });
      toast("บันทึกแล้ว"); loadVoices();
    } catch (err) { toast(err.message, true); btn.disabled = false; btn.textContent = "บันทึก"; }
  }
  if (e.target.closest(".act-mood-del")) {
    const mood = e.target.closest(".mood-item").dataset.mood;
    if (!confirm(`ลบอารมณ์ [${mood}]? ประโยคที่ใช้อารมณ์นี้จะกลับไปใช้คลิปหลัก`)) return;
    try { await api(`/api/voices/${id}/moods/${encM(mood)}`, { method: "DELETE" }); loadVoices(); } catch (err) { toast(err.message, true); }
  }
  if (e.target.closest(".act-mood-add")) {
    const btn = e.target.closest(".act-mood-add");
    const name = $(".mood-name", card).value.trim(), file = $(".mood-file", card).files[0];
    if (!name || !file) return toast("ใส่ชื่ออารมณ์และเลือกไฟล์เสียงก่อน", true);
    const fd = new FormData();
    fd.append("mood", name); fd.append("ref_text", $(".mood-ref", card).value); fd.append("file", file);
    btn.disabled = true; btn.textContent = "กำลังโคลน…";
    try { await api(`/api/voices/${id}/moods`, { method: "POST", body: fd }); toast(`เพิ่มอารมณ์ [${name}] แล้ว`); loadVoices(); }
    catch (err) { toast(err.message, true); btn.disabled = false; btn.textContent = "+ เพิ่ม"; }
  }
  if (e.target.closest(".act-test")) {
    const btn = e.target.closest(".act-test");
    btn.disabled = true; btn.textContent = "กำลังสร้าง…";
    try {
      const blob = await api(`/api/voices/${id}/preview`, { json: { text: $(".test-text", card).value, mood: $(".test-mood", card).value } });
      const a = $(".test-audio", card);
      a.src = URL.createObjectURL(blob); a.classList.remove("hidden"); a.play();
    } catch (err) { toast(err.message, true); }
    finally { btn.disabled = false; btn.textContent = "▶ ทดลองเสียง"; }
  }
});

$("#voice-form").onsubmit = async e => {
  e.preventDefault();
  const form = e.target;
  const btn = $("button[type=submit]", form);
  btn.disabled = true; btn.textContent = "กำลังโคลนเสียง… (ครั้งแรกอาจใช้เวลาหลายนาที)";
  try {
    const v = await api("/api/voices", { method: "POST", body: new FormData(form) });
    form.reset();
    toast(`เพิ่มเสียง "${v.name}" แล้ว`);
    loadVoices();
  } catch (err) { toast(err.message, true); }
  finally { btn.disabled = false; btn.textContent = "โคลนเสียง"; }
};

// -------------------------------------------------------------- dictionary
// The table is the editing copy; state.dictSaved is what the server has, so we can
// tell unsaved edits (warn before leaving) and show per-word "found in N sentences".
async function loadDictionary() {
  state.dict = await api("/api/dictionary");
  state.voices = await api("/api/voices");
  $("#dict-voice").innerHTML = state.voices.map(v => `<option value="${v.id}">${esc(v.name)}</option>`).join("") || `<option value="">ยังไม่มีเสียง</option>`;
  const rows = Object.entries(state.dict.user);
  $("#dict-rows").innerHTML = (rows.length ? rows : [["", ""]]).map(([k, v]) => dictRow(k, v)).join("");
  $("#dict-defaults").innerHTML = Object.entries(state.dict.defaults).map(([k, v]) => `<div><b>${esc(k.trim())}</b> → ${esc(v.trim())}</div>`).join("");
  state.dictSaved = dictKey(state.dict.user);
  $("#dict-search").value = "";
  dictAfterChange();
  runDictTest();
}
const dictRow = (k = "", v = "") => `<tr><td><input class="dk" value="${esc(k)}" placeholder="เช่น ราศีตุลย์"></td><td><input class="dv" value="${esc(v)}" placeholder="เช่น ราสีตุน"></td><td class="du"></td><td><button class="icon-btn act-rm" title="ลบคำนี้ (มีผลเมื่อกดบันทึก)">✕</button></td></tr>`;
const dictKey = d => JSON.stringify(Object.entries(d).sort(([a], [b]) => a.localeCompare(b)));
const dictDirty = () => state.dictSaved !== undefined && dictKey(dictEntriesFromTable()) !== state.dictSaved;
function dictAfterChange() {
  $("#dict-dirty").classList.toggle("hidden", !dictDirty());
  const n = Object.keys(state.dict?.user || {}).length;
  $("#dict-count").textContent = `· บันทึกแล้ว ${n} คำ`;
  dictFilter();
  clearTimeout(dictAfterChange._t);
  dictAfterChange._t = setTimeout(dictUsage, 400);
}
function dictFilter() {
  const q = $("#dict-search").value.trim();
  $$("#dict-rows tr").forEach(tr => {
    const k = $(".dk", tr).value, v = $(".dv", tr).value;
    tr.classList.toggle("dict-hidden", !!q && !k.includes(q) && !v.includes(q) && (k || v));
  });
}
async function dictUsage() {
  const entries = dictEntriesFromTable();
  if (!Object.keys(entries).length) return;
  let r;
  try { r = await api("/api/dictionary/usage", { json: { entries } }); } catch (_) { return; }
  $$("#dict-rows tr").forEach(tr => {
    const k = $(".dk", tr).value.trim(), cell = $(".du", tr), u = r.usage[k];
    if (!k || !u) { cell.innerHTML = ""; return; }
    if (u.hits) cell.innerHTML = `<span class="du-chip ok" title="คำนี้เปลี่ยนคำอ่านใน ${u.hits} ประโยค">${u.hits} ประโยค</span>`;
    else if (u.seen) cell.innerHTML = `<span class="du-chip warn" title="พบใน ${u.seen} ประโยค แต่เป็นส่วนหนึ่งของคำที่ยาวกว่า จึงไม่ถูกแทน (คำไทยล้วนจะแทนเฉพาะเมื่อเป็นคำเดี่ยว)">⚠ อยู่ในคำอื่น</span>`;
    else cell.innerHTML = `<span class="du-chip warn" title="ไม่พบคำนี้ในบทของตอนใดเลย — ตรวจตัวสะกดให้ตรงกับในบท เช่น สระ อี/อึ วรรณยุกต์ การันต์">⚠ ไม่พบในบท</span>`;
  });
}
$("#btn-dict-add").onclick = () => { $("#dict-search").value = ""; dictFilter(); $("#dict-rows").insertAdjacentHTML("beforeend", dictRow()); $$("#dict-rows .dk").pop().focus(); };
$("#dict-rows").addEventListener("click", e => { if (e.target.closest(".act-rm")) { e.target.closest("tr").remove(); dictAfterChange(); } });
$("#dict-rows").addEventListener("input", dictAfterChange);
$("#dict-search").oninput = dictFilter;
$("#btn-dict-save").onclick = async () => {
  const entries = dictEntriesFromTable();
  try {
    const r = await api("/api/dictionary", { method: "PUT", json: { entries } });
    state.dict.user = r.user; state.dictSaved = dictKey(r.user);
    dictAfterChange();
    toast(`บันทึกพจนานุกรมแล้ว ${Object.keys(r.user).length} คำ (ประโยคที่คำอ่านเปลี่ยนจะต้องสร้างใหม่)`);
    runDictTest();
  } catch (e) { toast(e.message, true); }
};
window.addEventListener("beforeunload", e => {
  if (!$("#view-dictionary").classList.contains("hidden") && dictDirty()) { e.preventDefault(); e.returnValue = ""; }
});
function dictEntriesFromTable() {
  const entries = {};
  $$("#dict-rows tr").forEach(tr => { const k = $(".dk", tr).value.trim(); if (k) entries[k] = $(".dv", tr).value.trim(); });
  return entries;
}
$("#btn-dict-listen").onclick = async () => {
  const text = $("#dict-test").value.trim(), vid = $("#dict-voice").value;
  if (!text) return toast("พิมพ์ข้อความในช่องทดลองก่อน", true);
  if (!vid) return toast("ยังไม่มีเสียงในคลังเสียง", true);
  const btn = $("#btn-dict-listen");
  btn.disabled = true; btn.textContent = "กำลังสร้าง…";
  try {
    // use the table as it is now (even unsaved) so a new spelling can be heard before saving
    const r = await api("/api/text/normalize", { json: { text, entries: dictEntriesFromTable() } });
    $("#dict-result").textContent = r.text;
    const blob = await api(`/api/voices/${vid}/preview`, { json: { text: r.text, raw: true } });
    const a = $("#dict-audio");
    a.src = URL.createObjectURL(blob); a.classList.remove("hidden"); a.play();
  } catch (e) { toast(e.message, true); }
  finally { btn.disabled = false; btn.textContent = "▶ ฟังด้วยเสียงนี้"; }
};
let dictTimer;
$("#dict-test").oninput = () => { clearTimeout(dictTimer); dictTimer = setTimeout(runDictTest, 300); };
async function runDictTest() {
  const text = $("#dict-test").value.trim();
  if (!text) { $("#dict-result").innerHTML = `<span class="muted">ผลคำอ่านจะแสดงตรงนี้</span>`; return; }
  const r = await api("/api/text/normalize", { json: { text, entries: dictEntriesFromTable() } });
  $("#dict-result").textContent = r.text;
}


// ------------------------------------------------------------------ audio tag guide
const V4_BADGE = { same: ["v4-same", "เหมือน v4"], close: ["v4-close", "แนวเดียวกับ v4"], app: ["v4-app", "เฉพาะแอปนี้"] };
const KIND_SCOPE = { mood: "จนจบย่อหน้า", speed: "จนจบย่อหน้า", sound: "ตรงจุดนั้น", pause: "ตรงจุดนั้น", stretch: "ตรงจุดนั้น",
  reset: "ตรงจุดนั้น", voice: "จนจบย่อหน้า", "voice-reset": "ตรงจุดนั้น" };
const guide = { urls: {}, ready: {}, busy: false, stop: false, audio: new Audio(), playing: null };
const markTags = t => esc(t).replace(/\[[^\]\n]+\]/g, m => `<mark>${m}</mark>`);
function guideSel() { return { voice: $("#g-voice").value, other: $("#g-other").value }; }
function stopGuide() { guide.stop = true; try { guide.audio.pause(); } catch (_) {} }

async function loadTagGuide() {
  await presets();
  state.voices = await api("/api/voices");
  await loadSfx();
  const pr = state.presets.tags;
  if (!pr) { $("#g-groups").innerHTML = `<div class="empty">โปรแกรมด้านหลังยังเป็นเวอร์ชันเก่า ปิด Terminal แล้วเปิดแอปใหม่</div>`; return; }
  // voices: the one with the most mood clips first (so emotion samples can be heard)
  const vs = [...state.voices].sort((a, b) => voiceMoods(b).length - voiceMoods(a).length || a.name.localeCompare(b.name));
  const keep = (sel, key, fallback) => {
    let saved = ""; try { saved = localStorage.getItem(key) || ""; } catch (_) {}
    sel.value = vs.some(v => v.id === saved) ? saved : fallback;
  };
  const opt = v => `<option value="${v.id}">${esc(v.name)}${voiceMoods(v).length ? " · " + voiceMoods(v).length + " อารมณ์" : ""}</option>`;
  $("#g-voice").innerHTML = vs.length ? vs.map(opt).join("") : `<option value="">— ยังไม่มีเสียงในคลังเสียง —</option>`;
  $("#g-other").innerHTML = vs.map(opt).join("");
  keep($("#g-voice"), "guideVoice", vs[0]?.id || "");
  const v05 = vs.find(v => /^v05\b/i.test(v.name) && v.id !== $("#g-voice").value);
  keep($("#g-other"), "guideOther", (v05 || vs.find(v => v.id !== $("#g-voice").value) || vs[0] || {}).id || "");
  $("#g-toc").innerHTML = pr.groups.map(g => `<a href="#tags" data-goto="g-${g.id}">${esc(g.title)}</a>`).join("")
    + `<a href="#tags" data-goto="g-sfx">เสียงประกอบ (Sound effects)</a>`;
  $("#g-unsupported").innerHTML = Object.entries(pr.unsupported).map(([k, list]) =>
    `<div><b>${{ "sound effects": "เสียงประกอบฉาก", accents: "สำเนียง", characters: "คำบรรยายตัวละคร/สถานการณ์" }[k] || k}</b> ${list.map(t => `<code>${esc(t)}</code>`).join(" ")}</div>`).join("") +
    `<div class="muted">ทางเลือก: เสียงประกอบฉากให้ใส่ตอนตัดต่อ · ตัวละครอื่นใช้ <code>[voice …]</code> กับเสียงในคลัง · เสียงเลียนแบบ เช่น รถ ประตู ใช้ <code>[drawn out …]</code></div>`;
  renderGuideCards();
  refreshGuideStatus();
}

function renderGuideCards() {
  const pr = state.presets.tags, v = state.voices.find(x => x.id === $("#g-voice").value);
  const other = state.voices.find(x => x.id === $("#g-other").value);
  const tagName = other ? voiceTagName(other) : "V05";
  $("#g-voice-info").innerHTML = v ? (voiceMoods(v).length ? `คลิปอารมณ์ของเสียงนี้: ${voiceMoods(v).map(m => `<code>${esc(m)}</code>`).join(" ")}` :
    `⚠ เสียงนี้ยังไม่มีคลิปอารมณ์ ตัวอย่างกลุ่มอารมณ์จะฟังเหมือนไม่ใส่แท็ก ลองเลือกเสียงที่มีอารมณ์`) : "";
  $("#g-groups").innerHTML = pr.groups.map(g => {
    const tags = pr.tags.filter(t => t.group === g.id);
    return `<section class="guide-group" id="g-${g.id}">
      <h2>${esc(g.title)}</h2><p class="muted small">${esc(g.intro)}</p>
      <div class="tcards">${tags.map(t => {
        const [bcls, blabel] = V4_BADGE[t.v4] || V4_BADGE.app;
        const tag = t.key === "voice" ? `[voice ${tagName}]` : t.tag;
        const sample = (t.sample || "").replace("{voice}", `[voice ${tagName}]`);
        const aliases = (t.aliases || []).filter(a => a !== "เสียง ชื่อเสียง").map(a => `<code>[${esc(a)}]</code>`).join(" ");
        let note = "";
        if (t.kind === "mood" && v) {
          const clip = moodClipFor(t, v);
          note = clip ? `<div class="clip-note ok">✓ เสียงนี้ใช้คลิป “${esc(clip)}”</div>`
            : `<div class="clip-note warn">เสียงนี้ยังไม่มีคลิปอารมณ์นี้ (ตัวอย่างจะฟังเหมือนไม่ใส่แท็ก) · เพิ่มคลิปในคลังเสียงโดยตั้งชื่อ ${t.clips.map(c => `“${esc(c)}”`).join(" หรือ ")}</div>`;
        }
        return `<div class="tcard" data-key="${t.key}">
          <div class="tcard-head"><code class="tcode" data-copy="${esc(tag)}" title="คลิกเพื่อคัดลอก">${esc(tag)}</code>
            <span class="tth">${esc(t.th)}</span><span class="badge ${bcls}">${blabel}</span></div>
          <div class="small">${esc(t.desc)} <span class="muted">· มีผล${KIND_SCOPE[t.kind] || ""}</span></div>
          ${aliases ? `<div class="muted small">ใช้แทนกันได้: ${aliases}</div>` : ""}
          ${sample ? `<div class="tsample">${markTags(sample).replace(/\n+/g, "<br>")}</div>` : ""}
          ${note}
          ${sample ? `<div class="row tplay">
            <button class="btn small" data-play="plain">▶ ไม่ใส่แท็ก</button>
            <button class="btn small primary" data-play="tagged">▶ ใส่แท็ก</button>
            <span class="muted small tstate"></span></div>` : ""}
        </div>`;
      }).join("")}</div></section>`;
  }).join("") + sfxGuideSection();
  markGuideReady();
}

async function refreshGuideStatus() {
  const sel = guideSel();
  if (!sel.voice) return;
  try { guide.ready = await api("/api/tag-samples/status", { json: sel }); } catch (_) { guide.ready = {}; }
  markGuideReady();
}
function markGuideReady() {
  const sel = guideSel();
  $$(".tcard").forEach(c => {
    const r = guide.ready[c.dataset.key] || {}, st = $(".tstate", c);
    const local = k => guide.urls[`${sel.voice}|${sel.other}|${c.dataset.key}|${k}`];
    if (st && !st.dataset.busy) st.textContent = (r.tagged || local("tagged")) && (r.plain || local("plain")) ? "✓ พร้อมฟัง" : "";
  });
  const all = Object.values(guide.ready), done = all.filter(r => r.tagged && r.plain).length;
  if (!guide.busy) $("#g-progress").textContent = all.length ? `พร้อมฟัง ${done}/${all.length} แท็ก` : "";
}

async function guideClip(key, variant) {
  const sel = guideSel();
  const id = `${sel.voice}|${sel.other}|${key}|${variant}`;
  if (!guide.urls[id]) {
    const blob = await api(`/api/tag-samples/${encodeURIComponent(key)}/${variant}`, { json: sel });
    guide.urls[id] = URL.createObjectURL(blob);
    (guide.ready[key] = guide.ready[key] || {})[variant] = true;
  }
  return guide.urls[id];
}

$("#g-groups").addEventListener("click", async e => {
  const code = e.target.closest(".tcode");
  if (code) {
    try { await navigator.clipboard.writeText(code.dataset.copy); toast(`คัดลอก ${code.dataset.copy} แล้ว`); }
    catch (_) { toast("คัดลอกไม่ได้ ลองเลือกข้อความแล้วกด ⌘C", true); }
    return;
  }
  const b = e.target.closest("[data-play]");
  if (!b) return;
  const card = b.closest(".tcard"), st = $(".tstate", card);
  if (guide.playing === b) { guide.audio.pause(); return; }
  if (!guideSel().voice) return toast("ยังไม่มีเสียงในคลังเสียง", true);
  const label = b.textContent;
  b.disabled = true; st.dataset.busy = "1"; st.textContent = "กำลังสร้างเสียง…";
  try {
    const url = await guideClip(card.dataset.key, b.dataset.play);
    st.textContent = "";
    delete st.dataset.busy;
    guide.audio.pause();
    $$(".tplay .playing").forEach(x => { x.classList.remove("playing"); x.textContent = x.dataset.label || x.textContent; });
    guide.audio.src = url;
    guide.playing = b; b.dataset.label = label; b.classList.add("playing"); b.textContent = "■ หยุด";
    guide.audio.onended = guide.audio.onpause = () => { b.classList.remove("playing"); b.textContent = label; if (guide.playing === b) guide.playing = null; };
    await guide.audio.play();
  } catch (err) { st.textContent = ""; delete st.dataset.busy; toast(err.message, true); }
  finally { b.disabled = false; markGuideReady(); }
});
$("#g-toc").addEventListener("click", e => {
  const a = e.target.closest("[data-goto]");
  if (!a) return;
  e.preventDefault();
  document.getElementById(a.dataset.goto)?.scrollIntoView({ behavior: "smooth", block: "start" });
});
["#g-voice", "#g-other"].forEach(id => $(id).onchange = () => {
  try { localStorage.setItem(id === "#g-voice" ? "guideVoice" : "guideOther", $(id).value); } catch (_) {}
  renderGuideCards(); refreshGuideStatus();
});
$("#g-make-all").onclick = async () => {
  if (guide.busy || !guideSel().voice) return;
  const keys = state.presets.tags.tags.filter(t => t.sample).map(t => t.key);
  const todo = [];
  for (const k of keys) for (const v of ["plain", "tagged"]) if (!(guide.ready[k] || {})[v]) todo.push([k, v]);
  if (!todo.length) { toast("เสียงตัวอย่างครบแล้ว"); return; }
  guide.busy = true; guide.stop = false;
  $("#g-make-all").disabled = true; $("#g-stop").classList.remove("hidden");
  let n = 0, failed = 0;
  for (const [k, v] of todo) {
    if (guide.stop) break;
    $("#g-progress").textContent = `กำลังสร้าง ${++n}/${todo.length} · ${state.presets.tags.tags.find(t => t.key === k).tag}`;
    try { await guideClip(k, v); } catch (err) {
      failed++;
      if (/โหลด|พร้อม|busy|ไม่ว่าง|503/i.test(err.message) || failed >= 3) { toast(err.message, true); break; }
    }
    markGuideReady();
  }
  guide.busy = false;
  $("#g-make-all").disabled = false; $("#g-stop").classList.add("hidden");
  markGuideReady();
  if (!guide.stop && !failed) toast("สร้างเสียงตัวอย่างครบแล้ว กด ▶ ฟังได้เลย");
};
$("#g-stop").onclick = () => { guide.stop = true; };


// ------------------------------------------------------------------ sound effects
async function loadSfx() {
  try { state.sfx = await api("/api/sfx"); } catch (_) { state.sfx = []; }
  return state.sfx;
}
function sfxChips(s) {
  const n = s.sfx_names || {};
  const chip = (name, where) => `<span class="meta-chip sfx-chip" title="เสียงประกอบ ${where}ประโยคนี้">${where === "ก่อน" ? "🔊 " + esc(name) + " ▸" : "▸ 🔊 " + esc(name)}</span>`;
  return (n.before || []).map(x => chip(x, "ก่อน")).join("") + (n.after || []).map(x => chip(x, "หลัง")).join("");
}
const sfxPlayer = new Audio();
function playSfx(id) { sfxPlayer.pause(); sfxPlayer.src = `/api/sfx/${id}/audio?t=${Date.now()}`; sfxPlayer.play().catch(() => {}); }

async function loadSfxLib() {
  await loadSfx();
  const list = $("#sfx-list");
  if (!state.sfx.length) { list.innerHTML = `<div class="empty">ยังไม่มีเสียงประกอบ อัปโหลดไฟล์ทางซ้ายเพื่อเริ่ม</div>`; return; }
  list.innerHTML = state.sfx.map(f => `
    <div class="voice-card sfx-card" data-id="${f.id}">
      <div class="head">
        <code class="tcode" data-copy="[${esc(f.name)}]" title="คลิกเพื่อคัดลอกแท็ก">[${esc(f.name)}]</code>
        <span class="muted small">${f.seconds} วินาที${f.file_name ? " · " + esc(f.file_name) : ""}</span>
        <div class="spacer"></div>
        <button class="btn small primary sfx-play">▶ ฟัง</button>
        <button class="icon-btn sfx-del" title="ลบ">🗑</button>
      </div>
      <div class="grid2">
        <label class="field">ชื่อแท็ก <input class="sfx-name" value="${esc(f.name)}"></label>
        <label class="field">ชื่ออื่น (คั่นด้วย ,) <input class="sfx-aliases" value="${esc((f.aliases || []).join(", "))}"></label>
        <label class="field">ความดัง <span class="val">${f.volume_db > 0 ? "+" : ""}${f.volume_db} dB</span>
          <input type="range" class="sfx-vol" min="-24" max="12" step="1" value="${f.volume_db}"></label>
        <label class="field">ความยาวสูงสุด (วินาที, 0 = ทั้งไฟล์${f.original_seconds ? " · ไฟล์ยาว " + f.original_seconds + " วิ" : ""})
          <input type="number" class="sfx-max" min="0" max="60" step="0.5" value="${f.max_seconds || 0}"></label>
      </div>
      <label class="field">ใช้ตอนไหน (บอก AI ใน Prompt Master) <input class="sfx-desc" maxlength="300" value="${esc(f.desc || "")}" placeholder="เช่น ประตูไม้เก่าเปิดช้าๆ ฉากผี บ้านร้าง"></label>
      <div class="row"><button class="btn small sfx-save">บันทึกการแก้ไข</button><span class="muted small sfx-state"></span></div>
    </div>`).join("");
}
$("#sfx-list").addEventListener("input", e => {
  if (e.target.classList.contains("sfx-vol")) {
    const v = +e.target.value;
    e.target.previousElementSibling.textContent = `${v > 0 ? "+" : ""}${v} dB`;
  }
  const card = e.target.closest(".sfx-card");
  if (card) $(".sfx-state", card).textContent = "ยังไม่ได้บันทึก";
});
$("#sfx-list").addEventListener("click", async e => {
  const card = e.target.closest(".sfx-card");
  if (!card) return;
  const id = card.dataset.id;
  if (e.target.closest(".tcode")) {
    const t = e.target.closest(".tcode").dataset.copy;
    try { await navigator.clipboard.writeText(t); toast(`คัดลอก ${t} แล้ว`); } catch (_) {}
  } else if (e.target.closest(".sfx-play")) {
    playSfx(id);
  } else if (e.target.closest(".sfx-save")) {
    const b = e.target.closest(".sfx-save");
    b.disabled = true;
    try {
      await api(`/api/sfx/${id}`, { method: "PUT", json: { name: $(".sfx-name", card).value, aliases: $(".sfx-aliases", card).value,
        volume_db: +$(".sfx-vol", card).value, max_seconds: +$(".sfx-max", card).value, desc: $(".sfx-desc", card).value } });
      toast("บันทึกแล้ว");
      await loadSfxLib();
      playSfx(id);
    } catch (err) { toast(err.message, true); b.disabled = false; }
  } else if (e.target.closest(".sfx-del")) {
    const f = state.sfx.find(x => x.id === id);
    if (!confirm(`ลบเสียงประกอบ “${f?.name}”?\nแท็ก [${f?.name}] ในบทจะกลับไปเป็นแท็กที่แอปข้าม`)) return;
    try { await api(`/api/sfx/${id}`, { method: "DELETE" }); toast("ลบแล้ว"); loadSfxLib(); }
    catch (err) { toast(err.message, true); }
  }
});
$("#sfx-form").volume_db.oninput = e => { const v = +e.target.value; $("#sfx-vol-val").textContent = `${v > 0 ? "+" : ""}${v} dB`; };
$("#sfx-form").onsubmit = async e => {
  e.preventDefault();
  const f = e.target, b = $("button[type=submit]", f);
  b.disabled = true; b.textContent = "กำลังเพิ่ม…";
  try {
    const m = await api("/api/sfx", { method: "POST", body: new FormData(f) });
    toast(`เพิ่ม [${m.name}] แล้ว ใช้ในบทได้เลย`);
    f.reset(); $("#sfx-vol-val").textContent = "0 dB";
    await loadSfxLib();
    playSfx(m.id);
  } catch (err) { toast(err.message, true); }
  finally { b.disabled = false; b.textContent = "เพิ่มเสียงประกอบ"; }
};
function sfxGuideSection() {
  const fx = state.sfx || [];
  return `<section class="guide-group" id="g-sfx">
    <h2>เสียงประกอบ (Sound effects)</h2>
    <p class="muted small">เสียงจากไฟล์ที่อัปโหลดในแท็บ <a href="#sfx">เสียงประกอบ</a> · วางแท็กตรงจุดที่ต้องการ แอปจะหยุดพูด เล่นเสียง แล้วพูดต่อ (เว้นจังหวะสั้นๆ ก่อนและหลัง) · วางบรรทัดเดียวโดดๆ ก็ได้ · รวมกับแท็กอื่นได้ เช่น <code>[thunder rumbling, slowly]</code></p>
    ${fx.length ? `<div class="tcards">${fx.map(f => `<div class="tcard">
        <div class="tcard-head"><code class="tcode" data-copy="[${esc(f.name)}]" title="คลิกเพื่อคัดลอก">[${esc(f.name)}]</code>
          <span class="muted small">${f.seconds} วิ</span><span class="badge v4-close">แนวเดียวกับ v4</span></div>
        ${f.aliases?.length ? `<div class="muted small">ใช้แทนกันได้: ${f.aliases.map(a => `<code>[${esc(a)}]</code>`).join(" ")}</div>` : ""}
        <div class="tsample">ประตูไม้ค่อยๆ เปิดออก <mark>[${esc(f.name)}]</mark> แล้วเขาก็เดินเข้ามา</div>
        <div class="row tplay"><button class="btn small primary" data-sfx="${f.id}">▶ ฟังเสียงนี้</button></div>
      </div>`).join("")}</div>`
      : `<div class="empty">ยังไม่มีเสียงประกอบในคลัง · <a href="#sfx">อัปโหลดไฟล์ WAV/MP3</a></div>`}
  </section>`;
}
$("#g-groups").addEventListener("click", e => { const b = e.target.closest("[data-sfx]"); if (b) playSfx(b.dataset.sfx); });

// ------------------------------------------------------------------ start
refreshEngine();
route();


// ------------------------------------------------- draft read-through (PyThaiTTS)
const draft = { status: null, timeline: [], audio: null };
async function draftStatus() {
  if (!draft.status) { try { draft.status = await api("/api/draft/status"); } catch (_) { draft.status = { available: false, reason: "ติดต่อโปรแกรมด้านหลังไม่ได้" }; } }
  return draft.status;
}
async function draftReady() {
  const st = await draftStatus();
  if (!st.available) { toast(st.reason, true); return false; }
  return true;
}
function unsavedScript() {
  if (state.project && state.project.script !== state.savedScript && $("#p-script").value !== state.savedScript) {
    toast("บทด้านซ้ายมีการแก้ไขที่ยังไม่บันทึก กด “บันทึกและแบ่งประโยค” ก่อน", true);
    return true;
  }
  return false;
}
$("#btn-draft").onclick = async () => {
  if (!(await draftReady()) || unsavedScript()) return;
  const btn = $("#btn-draft");
  btn.disabled = true; btn.textContent = "กำลังอ่านร่าง…";
  try {
    const r = await api(`/api/projects/${state.project.id}/draft`, { method: "POST" });
    draft.timeline = r.timeline;
    const box = $("#draft-result");
    box.innerHTML = `<b>ร่างเสียงทั้งตอน</b>
      <span>${fmtTime(r.seconds)} · ${r.count} ประโยค · สร้างใน ${r.gen_seconds} วินาที (เร็วกว่าเวลาจริง ${r.realtime_x}×)</span>
      <audio controls src="${r.url}?t=${Date.now()}"></audio>
      <a class="btn small" href="${r.url}" download>ดาวน์โหลด</a>
      <button class="icon-btn" id="draft-close" title="ปิด">✕</button>
      <span class="muted small">เสียงร่าง (MakHam) ไม่ใช่เสียงที่โคลนไว้ ไม่มีอารมณ์และเสียงหัวเราะ ใช้เช็กจังหวะ ความยาว และคำที่อ่านผิดชัด ๆ ก่อนสร้างเสียงจริง · ความยาวใกล้เคียงเสียงจริง</span>
      <span class="draft-now muted"></span>`;
    box.classList.remove("hidden");
    draft.audio = $("audio", box);
    draft.current = null;
    draft.audio.addEventListener("timeupdate", draftFollow);
    draft.audio.addEventListener("ended", () => { $$(".seg.draft-now").forEach(e => e.classList.remove("draft-now")); });
    $("#draft-close").onclick = () => { draft.audio?.pause(); box.classList.add("hidden"); $$(".seg.draft-now").forEach(e => e.classList.remove("draft-now")); };
    // start from the focused sentence, like "play continuously"
    const start = typeof playStartId === "function" ? playStartId() : null;
    const t = draft.timeline.find(x => x.id === start);
    if (t && t.n > 1) draft.audio.currentTime = t.start;
    draft.audio.play().catch(() => {});
  } catch (e) { toast(e.message, true); }
  finally { btn.disabled = false; btn.textContent = "ฟังร่างด่วน"; }
};
function draftFollow() {
  const now = draft.audio.currentTime;
  const t = draft.timeline.find(x => now >= x.start && now < x.end + 0.6);
  const label = $("#draft-result .draft-now");
  if (!t) return;
  if (draft.current === t.id) return;
  draft.current = t.id;
  $$(".seg.draft-now").forEach(e => e.classList.remove("draft-now"));
  const row = $(`.seg[data-id="${t.id}"]`);
  if (row) { row.classList.add("draft-now"); row.scrollIntoView({ block: "nearest", behavior: "smooth" }); }
  const seg = state.project.segments.find(s => s.id === t.id);
  if (label && seg) label.textContent = `กำลังอ่านประโยคที่ ${t.n}: ${seg.text.slice(0, 80)}${seg.text.length > 80 ? "…" : ""}`;
}
// click a sentence while the draft is open -> jump there
document.addEventListener("click", e => {
  const row = e.target.closest?.(".seg");
  if (!row || !draft.audio || $("#draft-result").classList.contains("hidden")) return;
  if (e.target.closest("button, select, input, audio, a")) return;
  const t = draft.timeline.find(x => x.id === row.dataset.id);
  if (t && e.altKey) { draft.audio.currentTime = t.start; draft.audio.play().catch(() => {}); }
});

$("#btn-dict-draft").onclick = async () => {
  const text = $("#dict-test").value.trim();
  if (!text) return toast("พิมพ์ข้อความในช่องทดลองก่อน", true);
  if (!(await draftReady())) return;
  const btn = $("#btn-dict-draft");
  btn.disabled = true;
  try {
    const blob = await api("/api/draft/speak", { json: { text, entries: dictEntriesFromTable() } });
    const a = $("#dict-audio");
    a.src = URL.createObjectURL(blob); a.classList.remove("hidden"); a.play();
  } catch (e) { toast(e.message, true); }
  finally { btn.disabled = false; }
};

$("#dict-import").onchange = async e => {
  const f = e.target.files[0];
  if (!f) return;
  if (dictDirty()) { e.target.value = ""; return toast("มีคำที่แก้ไว้แต่ยังไม่ได้บันทึก — กดบันทึกพจนานุกรมก่อนนำเข้าไฟล์", true); }
  const fd = new FormData(); fd.append("file", f);
  try {
    const r = await api("/api/dictionary/import", { method: "POST", body: fd });
    let msg = `นำเข้าแล้ว: เพิ่ม ${r.added} คำ · แก้ ${r.updated} คำ`;
    if (r.skipped_ipa.length) msg += ` · ข้าม ${r.skipped_ipa.length} คำที่เป็น IPA (${r.skipped_ipa.slice(0, 5).join(", ")}${r.skipped_ipa.length > 5 ? " …" : ""})`;
    toast(msg, r.skipped_ipa.length > 0);
    loadDictionary();
  } catch (err) { toast(err.message, true); }
  e.target.value = "";
};

// ----------------------------------------------------------------- word check
$("#btn-wordcheck").onclick = async () => {
  if (unsavedScript()) return;
  const btn = $("#btn-wordcheck");
  btn.disabled = true; btn.textContent = "กำลังตรวจ…";
  try {
    const r = await api(`/api/projects/${state.project.id}/word-check`, { method: "POST" });
    renderWordCheck(r.items, r);
  } catch (e) { toast(e.message, true); }
  finally { btn.disabled = false; btn.textContent = "ตรวจคำอ่าน"; }
};
function renderWordCheck(items, info = {}) {
  const box = $("#wordcheck-result");
  const head = `<div class="col-head"><h2>คำที่ควรเช็กก่อนสร้างเสียง (${items.length})</h2><button class="icon-btn" id="wc-close" title="ปิด">✕</button></div>`;
  // which of the two checks ran (each is an optional install)
  const off = [info.words, info.names].filter(x => x && !x.available && x.reason)
    .map(x => `<p class="muted small wc-off">ⓘ ${esc(x.reason)}</p>`).join("");
  const row = (it, i) => `<tr data-i="${i}">
        <td>${it.kind === "name"
    ? `<input class="wc-word" value="${esc(it.word)}" title="แก้ได้ ถ้าขอบของชื่อเกินหรือขาด คำในช่องนี้คือคำที่จะเพิ่มลงพจนานุกรม"><br><span class="wc-label" title="${esc(it.name || it.word)}">${esc(it.label_th)}${it.name && it.name !== it.word ? " · " + esc(it.name) : ""}</span>`
    : `<b>${esc(it.word)}</b>`}</td>
        <td><span class="wc-jump" data-id="${esc(it.segment_id)}" title="ประโยคที่ ${it.segments.join(", ")}">${it.count}× (ประโยค ${it.first})</span></td>
        <td class="wc-guess">${esc(it.syllables)}<br><span class="muted">${esc(it.roman)}</span></td>
        <td class="ctx">${esc(it.before)}<b>${esc(it.word)}</b>${esc(it.after)}</td>
        <td><input class="wc-read" placeholder="${it.syllables ? "เช่น " + esc(it.syllables.replace(/ · /g, "-")) : "คำอ่าน"}"></td>
        <td><button class="btn small wc-listen">ฟัง</button> <button class="btn small primary wc-add">เพิ่ม</button></td>
      </tr>`;
  if (!items.length) {
    box.innerHTML = head + `<p class="muted">ไม่พบคำแปลก ๆ ทุกคำอยู่ในคลังคำภาษาไทย หรือมีในพจนานุกรมแล้ว</p>` + off;
  } else {
    // names made only of ordinary words come last, under their own heading
    const plain = it => it.kind === "name" && !it.unknown;
    const cols = `<thead><tr><th>คำ</th><th>พบ</th><th>ระบบเดา</th><th>ตัวอย่าง</th><th>ให้อ่านว่า</th><th></th></tr></thead>`;
    const rows = pick => items.map((it, i) => pick(it) ? row(it, i) : "").join("");
    const nPlain = items.filter(plain).length;
    box.innerHTML = head + `<p class="muted small">คำเหล่านี้ไม่อยู่ในคลังคำของ PyThaiTTS / PyThaiNLP มักเป็นชื่อเฉพาะ คำทับศัพท์ หรือคำที่สะกดผิด ช่อง “ระบบเดา” คือการแยกพยางค์ตามกฎการสะกด ถ้าเดาผิดแปลว่าโมเดลก็มีโอกาสอ่านผิด ใส่คำอ่านแล้วกด “ฟัง” (เสียงร่าง) หรือ “เพิ่ม” ลงพจนานุกรม ชื่อเฉพาะที่อยู่ในช่องแก้ไขได้ ถ้าขอบของชื่อไม่ตรง</p>` + off
      + (items.length > nPlain ? `<table>${cols}<tbody>${rows(it => !plain(it))}</tbody></table>` : "")
      + (nPlain ? `<details class="wc-plain"${items.length > nPlain ? "" : " open"}><summary>ชื่อเฉพาะอื่นที่ประกอบจากคำทั่วไป (${nPlain}) มักอ่านถูก ดูเฉพาะชื่อที่ไม่แน่ใจ</summary><table>${cols}<tbody>${rows(plain)}</tbody></table></details>` : "");
  }
  box.classList.remove("hidden");
  box.dataset.items = JSON.stringify(items);
  $("#wc-close").onclick = () => box.classList.add("hidden");
}
$("#wordcheck-result").addEventListener("click", async e => {
  const box = $("#wordcheck-result");
  const jump = e.target.closest(".wc-jump");
  if (jump) { const row = $(`.seg[data-id="${jump.dataset.id}"]`); if (row) { row.scrollIntoView({ block: "center", behavior: "smooth" }); setFocusSeg?.(jump.dataset.id); } return; }
  const tr = e.target.closest("tr[data-i]");
  if (!tr) return;
  const it = JSON.parse(box.dataset.items)[+tr.dataset.i];
  const reading = $(".wc-read", tr).value.trim();
  const word = ($(".wc-word", tr)?.value ?? it.word).trim();  // a name can be edited before it is added
  if (!word) return toast("ช่องคำว่างอยู่", true);
  if (e.target.closest(".wc-listen")) {
    if (!(await draftReady())) return;
    const user = (await api("/api/dictionary")).user;
    const entries = reading ? { ...user, [word]: reading } : user;
    try {
      const blob = await api("/api/draft/speak", { json: { text: it.before.replace(/^…/, "") + it.word + it.after.replace(/…$/, ""), entries } });
      const a = new Audio(URL.createObjectURL(blob)); a.play();
    } catch (err) { toast(err.message, true); }
  } else if (e.target.closest(".wc-add")) {
    if (!reading) return toast("ใส่คำอ่านก่อน", true);
    try {
      await api("/api/dictionary/add", { json: { word, reading } });
      toast(`เพิ่ม “${word}” → “${reading}” ในพจนานุกรมแล้ว ประโยคที่มีคำนี้ต้องสร้างเสียงใหม่`);
      tr.remove();
      await reloadProject();
    } catch (err) { toast(err.message, true); }
  }
});


// ------------------------------------------------- listen-back check (Whisper) + takes
const VERDICT = { ok: ["ok", "✓ ฟังตรง"], warn: ["warn", "⚠ ควรฟัง"], bad: ["bad", "✗ อาจอ่านผิด"],
  skip: ["skip", "– ไม่ได้ตรวจ"], error: ["error", "? ตรวจไม่ได้"] };
const pct = x => x === null || x === undefined ? "" : `${Math.round(x * 100)}%`;
function checkChip(s) {
  const c = s.check;
  if (!c) return "";
  if (c.approved) return `<span class="vchip ok" title="คุณฟังแล้วยืนยันว่าถูกต้อง (Whisper ได้ยินว่า: ${esc(c.heard || "")})">✓ ผ่าน (ฟังแล้ว)</span>`;
  const [cls, label] = VERDICT[c.verdict] || VERDICT.error;
  const tip = c.verdict === "error" ? c.note : `Whisper ได้ยินต่างจากบท ${pct(c.cer)} (ตัวอักษร) · ยาว ${c.ratio ?? "-"}× ของบท${c.note ? " · " + c.note : ""}`;
  return `<span class="vchip ${cls}" title="${esc(tip)}">${label}</span>`;
}
const markWords = ws => (ws || []).map(([w, bad]) => bad ? `<mark>${esc(w)}</mark>` : esc(w)).join("");
function checkDetail(s) {
  const c = s.check;
  if (!c || !["warn", "bad"].includes(c.verdict)) return takesRow(s);
  if (c.approved) return `<div class="seg-heard"><button class="btn small act-unapprove">ยกเลิก “ผ่าน”</button></div>${takesRow(s)}`;
  return `<div class="seg-heard">
      <div class="approve-row"><button class="btn small primary act-approve" title="ฟังแล้วเสียงถูกต้อง Whisper ฟังผิดเอง · แอปจะจำคู่คำนี้ไว้ ประโยคอื่นที่ Whisper ฟังผิดแบบเดียวกันจะไม่ถูกเตือนอีก">✓ ฟังแล้ว ถูกต้อง</button>
        <span class="muted small">ถ้าอ่านผิดจริง กด ⧉ สร้างหลายรอบ หรือ ↻ สร้างใหม่</span></div>
      <div>ได้ยินว่า: ${markWords(c.heard_words) || esc(c.heard)}</div>
      <div class="exp">บทเขียนว่า: ${markWords(c.ref_words)}</div>
      ${c.note ? `<div>${esc(c.note)}</div>` : ""}
    </div>${takesRow(s)}`;
}
function takesRow(s) {
  const t = s.takes || [];
  if (t.length < 2) return "";
  return `<div class="takes">${t.map(k => {
    const [cls] = VERDICT[k.verdict] || VERDICT.error, cur = k.n === (s.take || 0);
    return `<span class="take ${cur ? "current" : ""}" title="${esc(k.heard || "")}">รอบ ${k.n + 1}
      <span class="vchip ${cls}">${pct(k.cer)}</span>
      <button class="icon-btn take-play" data-n="${k.n}" title="ฟังรอบนี้">▶</button>
      ${cur ? "<b>ใช้อยู่</b>" : `<button class="btn small take-use" data-n="${k.n}">ใช้รอบนี้</button>`}</span>`;
  }).join("")}</div>`;
}
function renderCheckBar() {
  const p = state.project, bar = $("#check-bar");
  const c = p.check_counts || {}, done = p.counts.done;
  if (!done || (p.settings?.verify || "off") === "off") { bar.classList.add("hidden"); return; }
  const flagged = (c.warn || 0) + (c.bad || 0) + (c.quick_warn || 0);
  const riskyUnheard = p.segments.filter(s => s.state === "done" && !s.check && (s.risks || []).length).length;
  bar.innerHTML = `<b>ตรวจเสียง</b>
    <span class="vchip ok" title="Whisper ฟังแล้วตรงบท หรือคุณกดผ่าน">✓ ${c.ok || 0}</span><span class="vchip warn">⚠ ${c.warn || 0}</span><span class="vchip bad">✗ ${c.bad || 0}</span>
    ${c.quick_warn ? `<span class="vchip warn" title="ตรวจเร็วจากตัวเสียง: ความยาวผิดปกติ ช่วงเงียบยาว หรือเสียงขาด">ตรวจเร็ว ⚠ ${c.quick_warn}</span>` : ""}
    ${c.unchecked ? `<span class="vchip unchecked">Whisper ยังไม่ฟัง ${c.unchecked}</span>` : ""}
    <span class="spacer"></span>
    ${c.risky ? `<button class="btn small primary" id="btn-risk-review" title="ฟังเฉพาะคำที่มีโอกาสอ่านผิด คำละไม่กี่วินาที">ฟังคำเสี่ยง (${c.risky} ประโยค)</button>` : ""}
    ${riskyUnheard ? `<button class="btn small" id="btn-verify-risky" title="ให้ Whisper ฟังเฉพาะประโยคที่มีคำเสี่ยง และหาตำแหน่งคำให้แม่นขึ้น">Whisper ฟังประโยคคำเสี่ยง (${riskyUnheard})</button>` : ""}
    ${c.unchecked ? `<button class="btn small" id="btn-verify-unchecked">Whisper ฟังทุกประโยคที่ยังไม่ฟัง (${c.unchecked})</button>` : ""}
    ${c.bad ? `<button class="btn small" id="btn-retake-bad">สร้างหลายรอบเฉพาะ ✗ (${c.bad})</button>` : ""}
    ${c.warn ? `<button class="btn small" id="btn-approve-warn" title="ใช้เมื่อฟังครบทุกประโยค ⚠ แล้วว่าถูกต้อง">ผ่านทั้งหมดที่ ⚠ (${c.warn})</button>` : ""}
    ${c.approved ? `<span class="muted small">ฟังแล้วผ่าน ${c.approved}</span>` : ""}
    ${flagged ? `<label class="small"><input type="checkbox" id="only-flagged" ${state.onlyFlagged ? "checked" : ""}> แสดงเฉพาะที่ควรฟัง</label>` : ""}`;
  bar.classList.remove("hidden");
  $("#segments").classList.toggle("only-flagged", !!state.onlyFlagged && flagged > 0);
  $("#btn-verify-unchecked") && ($("#btn-verify-unchecked").onclick = () => startJob("verify", { mode: "unchecked" }));
  $("#btn-verify-risky") && ($("#btn-verify-risky").onclick = () => startJob("verify", { mode: "risky" }));
  $("#btn-risk-review") && ($("#btn-risk-review").onclick = openRiskReview);
  $("#btn-retake-bad") && ($("#btn-retake-bad").onclick = () => startJob("retake", { mode: "flagged_bad" }));
  $("#btn-approve-warn") && ($("#btn-approve-warn").onclick = async () => {
    if (!confirm(`ทำเครื่องหมาย “ผ่าน” ทั้ง ${c.warn} ประโยคที่ขึ้น ⚠ ? (กดยกเลิกทีละประโยคได้ภายหลัง)`)) return;
    try {
      const r = await api(`/api/projects/${p.id}/approve`, { json: { verdict: "warn" } });
      state.project = r.project; renderProject();
      toast(`ผ่านแล้ว ${r.approved} ประโยค${r.learned ? ` · จำคำที่ Whisper ฟังผิด ${r.learned} คู่` : ""}`);
    } catch (e) { toast(e.message, true); }
  });
  $("#only-flagged") && ($("#only-flagged").onchange = e => { state.onlyFlagged = e.target.checked; renderProject(); });
}
async function startJob(kind, body) {
  try {
    if (body.mode === "flagged_bad") body = { mode: "ids", ids: state.project.segments.filter(s => s.check?.verdict === "bad").map(s => s.id) };
    const r = await api(`/api/projects/${state.project.id}/${kind}`, { json: body });
    if (!r.job) { toast(r.message); return; }
    state.project.job = r.job;
    renderProject();
    startPolling();
  } catch (e) { toast(e.message, true); }
}


// ------------------------------------------------------ risk-word review (ฟังคำเสี่ยง)
// Each risky word gets short clips of where it is spoken; ✓ is remembered per
// episode, ✗ saves a reading to the dictionary and re-makes those sentences.
function riskChip(s) {
  const r = s.risks || [];
  if (!r.length) return "";
  return `<span class="meta-chip risk" title="คำที่มีโอกาสอ่านผิด: ${esc(r.map(x => x.word).join(", "))}">คำเสี่ยง ${esc(r.map(x => x.word).slice(0, 3).join(" "))}${r.length > 3 ? " …" : ""}</span>`;
}
let rrAudio = null;
async function openRiskReview() {
  try {
    const r = await api(`/api/projects/${state.project.id}/risk-review`);
    renderRiskReview(r.items, r.confirm_episodes);
  } catch (e) { toast(e.message, true); }
}
function renderRiskReview(items, need) {
  const box = $("#riskreview-result");
  const head = `<div class="col-head"><h2>ฟังคำเสี่ยง (${items.length} คำ)</h2><button class="icon-btn" id="rr-close" title="ปิด">✕</button></div>`;
  if (!items.length) {
    box.innerHTML = head + `<p class="muted">ไม่มีคำเสี่ยงในประโยคที่สร้างเสียงแล้ว</p>`;
  } else {
    box.innerHTML = head + `<p class="muted small">กด ▶ ฟังเฉพาะคำนั้นในแต่ละประโยค · ปุ่มเส้นประ = ตำแหน่งโดยประมาณ (ให้ Whisper ฟังก่อนจะแม่นขึ้น) · กด ✓ ถ้าอ่านถูก คำที่ถูกครบ ${need} ตอนจะไม่ถูกถามอีก · กด ✗ ถ้าอ่านผิด แล้วใส่คำอ่าน ระบบจะจำคำอ่านนี้ไว้ใช้ทุกตอน</p>
      <table><thead><tr><th>คำ</th><th>ทำไมเสี่ยง</th><th>ฟัง</th><th></th></tr></thead><tbody>
      ${items.map((it, i) => `<tr data-i="${i}" class="${it.ok_here ? "done-ok" : ""}">
        <td><b>${esc(it.word)}</b>${it.dictionary ? `<br><span class="muted small">อ่านว่า ${esc(it.dictionary)}</span>` : ""}</td>
        <td class="small">${esc(it.reason_label)}${it.ok_episodes ? `<br><span class="muted">ผ่านแล้ว ${it.ok_episodes}/${need} ตอน</span>` : ""}</td>
        <td><div class="rr-places">${it.places.map((pl, k) => `<button class="rr-play ${pl.approx ? "approx" : ""}" data-k="${k}" title="ประโยคที่ ${pl.n}${pl.approx ? " (ตำแหน่งโดยประมาณ)" : ""}">▶ ${pl.n}</button>`).join("")}</div></td>
        <td><button class="btn small rr-ok" title="อ่านถูก">✓ ถูก</button> <button class="btn small danger rr-bad" title="อ่านผิด">✗ ผิด</button>
          <div class="rr-fix"><input class="wc-read rr-read" placeholder="ให้อ่านว่า เช่น ตวน-สะ-เลง" value="${esc(it.dictionary || "")}">
            <button class="btn small primary rr-save" title="บันทึกคำอ่านลงพจนานุกรม แล้วสร้างประโยคที่มีคำนี้ใหม่">บันทึก + สร้างใหม่</button>
            <button class="btn small rr-retake" title="ไม่แก้คำอ่าน สร้างหลายรอบแล้วเลือกรอบที่ดีที่สุด">สร้างหลายรอบ</button></div></td>
      </tr>`).join("")}</tbody></table>`;
  }
  box.classList.remove("hidden");
  box.dataset.items = JSON.stringify(items);
  $("#rr-close").onclick = () => box.classList.add("hidden");
  box.scrollIntoView({ block: "nearest", behavior: "smooth" });
}
$("#riskreview-result").addEventListener("click", async e => {
  const box = $("#riskreview-result"), tr = e.target.closest("tr[data-i]");
  if (!tr) return;
  const it = JSON.parse(box.dataset.items)[+tr.dataset.i], pid = state.project.id;
  const play = e.target.closest(".rr-play");
  if (play) {
    const pl = it.places[+play.dataset.k];
    if (rrAudio) rrAudio.pause();
    rrAudio = new Audio(`/api/projects/${pid}/segments/${pl.id}/clip?start=${pl.start}&end=${pl.end}`);
    rrAudio.play().catch(err => toast(err.message, true));
    return;
  }
  const mark = async (ok, reading) => {
    const r = await api(`/api/projects/${pid}/risk-review`, { json: { word: it.word, ok, reading: reading || null } });
    state.project = r.project; renderProject();
    return r;
  };
  try {
    if (e.target.closest(".rr-ok")) {
      await mark(true);
      tr.classList.add("done-ok"); tr.classList.remove("fixing");
    } else if (e.target.closest(".rr-bad")) {
      tr.classList.toggle("fixing");
      $(".rr-read", tr).focus();
    } else if (e.target.closest(".rr-save")) {
      const reading = $(".rr-read", tr).value.trim();
      if (!reading) return toast("ใส่คำอ่านก่อน", true);
      const r = await mark(false, reading);
      toast(`จำคำอ่าน “${it.word}” → “${reading}” แล้ว กำลังสร้างใหม่ ${r.affected.length} ประโยค`);
      tr.remove();
      if (r.affected.length) await startJob("generate", { mode: "ids", ids: r.affected });
    } else if (e.target.closest(".rr-retake")) {
      const r = await mark(false);
      tr.remove();
      const ids = r.affected.filter(id => state.project.segments.find(s => s.id === id)?.state === "done");
      if (ids.length) await startJob("retake", { mode: "ids", ids });
    }
  } catch (err) { toast(err.message, true); }
});


// -------------------------------------------------------------- prompt master
// The prompt is built by the server from the tag list, the voice library and the
// sound-effect library as they are now, so it never goes stale.
const pm = { templates: [], lengths: {}, loaded: false };
const pmStore = {
  get(k, d = "") { try { return localStorage.getItem("pm." + k) ?? d; } catch (_) { return d; } },
  set(k, v) { try { localStorage.setItem("pm." + k, v); } catch (_) {} },
};
const pmBody = () => ({
  template_id: $("#pm-template").value,
  template_text: $("#pm-editor").classList.contains("hidden") ? null : $("#pm-t-text").value,
  narrator: $("#pm-narrator").value,
  length: $("#pm-length").value,
  notes: $("#pm-notes").value,
  story: $("#pm-story").value,
});

async function loadPromptMaster() {
  const [t, voices] = await Promise.all([api("/api/prompt-master/templates"), api("/api/voices")]);
  state.voices = voices;
  pm.templates = t.templates; pm.lengths = t.lengths;
  fillPmSelects();
  if (!pm.loaded) {
    $("#pm-notes").value = pmStore.get("notes");
    $("#pm-story").value = pmStore.get("story");
    $("#pm-check").value = pmStore.get("check");
    pm.loaded = true;
  }
  await pmBuild(true);
}
function fillPmSelects() {
  const keepT = $("#pm-template").value || pmStore.get("template", "viral");
  $("#pm-template").innerHTML = pm.templates.map(t => `<option value="${esc(t.id)}">${esc(t.title)}${t.modified ? " (แก้ไขแล้ว)" : ""}</option>`).join("");
  $("#pm-template").value = pm.templates.some(t => t.id === keepT) ? keepT : pm.templates[0]?.id;
  const keepN = $("#pm-narrator").value || pmStore.get("narrator", state.voices.find(v => v.name === "Aroon2")?.id || "");
  const sorted = [...state.voices].sort((a, b) => a.name.localeCompare(b.name));
  $("#pm-narrator").innerHTML = `<option value="">(ไม่ระบุ · ใช้เสียงของตอน)</option>` +
    sorted.map(v => `<option value="${v.id}">${esc(v.name)}${voiceMoods(v).length ? " · " + voiceMoods(v).length + " อารมณ์" : ""}</option>`).join("");
  $("#pm-narrator").value = state.voices.some(v => v.id === keepN) ? keepN : "";
  const keepL = $("#pm-length").value || pmStore.get("length", "medium");
  $("#pm-length").innerHTML = Object.entries(pm.lengths).map(([k, v]) => `<option value="${k}">${esc(v)}</option>`).join("");
  $("#pm-length").value = keepL in pm.lengths ? keepL : "medium";
  fillPmEditor();
}
function fillPmEditor() {
  const t = pm.templates.find(x => x.id === $("#pm-template").value);
  if (!t) return;
  $("#pm-t-title").value = t.title;
  $("#pm-t-text").value = t.text;
  $("#pm-t-reset").textContent = t.builtin ? "คืนค่าเดิม" : "ลบแม่แบบนี้";
  $("#pm-t-reset").disabled = t.builtin && !t.modified;
  $("#pm-t-state").textContent = "";
}
async function pmBuild(quiet = false) {
  const b = pmBody();
  pmStore.set("template", b.template_id); pmStore.set("narrator", b.narrator); pmStore.set("length", b.length);
  pmStore.set("notes", b.notes); pmStore.set("story", b.story);
  try {
    const r = await api("/api/prompt-master/build", { json: b });
    $("#pm-out").value = r.text;
    $("#pm-chars").textContent = `${r.chars.toLocaleString()} ตัวอักษร`;
    $("#pm-info").textContent = `แท็กเวอร์ชัน ${r.version} · เสียง ${r.counts.voices} · เสียงประกอบ ${r.counts.sfx}`;
    const q = new URLSearchParams({ template: b.template_id, length: b.length, ...(b.narrator ? { narrator: b.narrator } : {}) });
    $("#pm-url").textContent = `${location.origin}/api/prompt-master.txt?${q}`;
    if (!quiet) toast("สร้าง Prompt แล้ว");
  } catch (e) { toast(e.message, true); }
}
async function copyText(text, what) {
  try { await navigator.clipboard.writeText(text); toast(`คัดลอก${what}แล้ว`); }
  catch (_) { toast("คัดลอกไม่ได้ ลองเลือกข้อความแล้วกด ⌘C", true); }
}
$("#pm-build").onclick = () => pmBuild();
$("#pm-copy").onclick = async () => { await pmBuild(true); copyText($("#pm-out").value, " Prompt "); };
["#pm-template", "#pm-narrator", "#pm-length"].forEach(s => $(s).addEventListener("change", () => {
  if (s === "#pm-template") fillPmEditor();
  pmBuild(true);
}));
$("#pm-edit-toggle").onclick = () => {
  const ed = $("#pm-editor");
  ed.classList.toggle("hidden");
  $("#pm-edit-toggle").textContent = ed.classList.contains("hidden") ? "แก้ไขแม่แบบ" : "ปิดตัวแก้ไข";
  if (ed.classList.contains("hidden")) fillPmEditor();
};
$("#pm-t-text").addEventListener("input", () => { $("#pm-t-state").textContent = "ยังไม่ได้บันทึก (กด “สร้าง Prompt” เพื่อลองก่อนได้)"; });
async function pmAfterSave(t, msg) {
  const r = await api("/api/prompt-master/templates");
  pm.templates = r.templates;
  $("#pm-template").value = t?.id || $("#pm-template").value;
  fillPmSelects();
  toast(msg);
  pmBuild(true);
}
$("#pm-t-save").onclick = async () => {
  try {
    const t = await api(`/api/prompt-master/templates/${encodeURIComponent($("#pm-template").value)}`,
      { method: "PUT", json: { title: $("#pm-t-title").value, text: $("#pm-t-text").value } });
    await pmAfterSave(t, "บันทึกแม่แบบแล้ว");
  } catch (e) { toast(e.message, true); }
};
$("#pm-t-new").onclick = async () => {
  const title = prompt("ชื่อแม่แบบใหม่", $("#pm-t-title").value + " (สำเนา)");
  if (!title) return;
  try {
    const t = await api("/api/prompt-master/templates", { json: { title, text: $("#pm-t-text").value } });
    $("#pm-template").innerHTML += `<option value="${esc(t.id)}"></option>`;
    await pmAfterSave(t, `สร้างแม่แบบ “${title}” แล้ว`);
  } catch (e) { toast(e.message, true); }
};
$("#pm-t-reset").onclick = async () => {
  const t = pm.templates.find(x => x.id === $("#pm-template").value);
  if (!t || !confirm(t.builtin ? `คืนแม่แบบ “${t.title}” เป็นค่าเดิมของแอป? ที่แก้ไว้จะหายไป` : `ลบแม่แบบ “${t.title}”?`)) return;
  try {
    await api(`/api/prompt-master/templates/${encodeURIComponent(t.id)}`, { method: "DELETE" });
    if (!t.builtin) $("#pm-template").value = "viral";
    await pmAfterSave(null, t.builtin ? "คืนค่าเดิมแล้ว" : "ลบแม่แบบแล้ว");
  } catch (e) { toast(e.message, true); }
};

// ------------------------------------------------- tag check (shared by the editor and Prompt Master)
function renderLint(box, r, ta, onFix) {
  const fixable = r.issues.filter(i => i.suggest);
  const sum = !r.issues.length
    ? `<div class="lint-sum">✓ แท็กทั้ง ${r.tags} ตัว แอปรู้จักทั้งหมด และเสียงที่พูดมีคลิปอารมณ์ครบ</div>`
    : `<div class="lint-sum">พบ <b>${r.errors}</b> จุดที่แอปจะข้ามหรืออ่านผิด และ <b>${r.warnings}</b> จุดที่ควรดู (จากแท็ก ${r.tags} ตัว)</div>`;
  box.innerHTML = sum + `<div class="lint-list">${r.issues.map((i, n) => `
    <div class="lint-item ${i.level}" data-n="${n}">
      <span class="ln" data-line="${i.line}" title="ไปที่บรรทัดนี้">บรรทัด ${i.line}</span>
      <code>${esc(i.tag)}</code><span class="msg">${esc(i.message)}</span>
      ${i.suggest ? `<button class="btn small lint-fix">แก้เป็น ${esc(i.suggest)}</button>` : ""}
    </div>`).join("")}</div>`;
  box.onclick = e => {
    const ln = e.target.closest(".ln");
    if (ln) return selectLine(ta, +ln.dataset.line);
    const fix = e.target.closest(".lint-fix");
    if (fix) { applyFix(ta, r.issues[+fix.closest(".lint-item").dataset.n]); onFix(); }
  };
  return fixable.length;
}
function selectLine(ta, line) {
  const lines = ta.value.split("\n");
  const start = lines.slice(0, line - 1).reduce((a, l) => a + l.length + 1, 0);
  ta.focus();
  ta.setSelectionRange(start, start + (lines[line - 1] || "").length);
  const lh = parseFloat(getComputedStyle(ta).lineHeight) || 20;
  ta.scrollTop = Math.max(0, (line - 3) * lh);
}
function applyFix(ta, issue) {
  const lines = ta.value.split("\n");
  const i = issue.line - 1;
  if (lines[i] === undefined || !issue.suggest) return;
  // [voice V99, sad] -> [voice V09, sad]: only the bad part changes
  const fixed = issue.part && issue.part !== issue.tag.slice(1, -1).trim()
    ? issue.tag.replace(issue.part, issue.suggest.slice(1, -1))
    : issue.suggest;
  lines[i] = lines[i].replace(issue.tag, fixed);
  ta.value = lines.join("\n");
  ta.dispatchEvent(new Event("input"));
}
async function pmLint() {
  const ta = $("#pm-check");
  pmStore.set("check", ta.value);
  if (!ta.value.trim()) return toast("วางบทที่ได้จาก AI ก่อน", true);
  try {
    const r = await api("/api/script/lint", { json: { text: ta.value, narrator: $("#pm-narrator").value } });
    const n = renderLint($("#pm-lint-result"), r, ta, pmLint);
    $("#pm-fix-all").classList.toggle("hidden", !n);
    $("#pm-fix-all").onclick = () => { r.issues.filter(i => i.suggest).forEach(i => applyFix(ta, i)); pmLint(); };
  } catch (e) { toast(e.message, true); }
}
$("#pm-lint").onclick = pmLint;
$("#pm-copy-check").onclick = () => copyText($("#pm-check").value, "บท");

$("#btn-taglint").onclick = async () => {
  const ta = $("#p-script"), box = $("#taglint-result");
  const run = async () => {
    const r = await api("/api/script/lint", { json: { text: ta.value, narrator: state.project?.voice_id || "" } });
    box.innerHTML = `<div class="col-head"><h2>ตรวจแท็ก</h2><button class="icon-btn" id="tl-close" title="ปิด">✕</button></div><div class="tl-body"></div>`;
    renderLint($(".tl-body", box), r, ta, () => { ta.oninput?.(); run(); });
    const wasHidden = box.classList.contains("hidden");
    box.classList.remove("hidden");
    if (wasHidden) box.scrollIntoView({ block: "start", behavior: "smooth" });
    $("#tl-close").onclick = () => box.classList.add("hidden");
  };
  try { await run(); } catch (e) { toast(e.message, true); }
};
