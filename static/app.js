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
}
$$(".tabs button").forEach(b => b.onclick = () => { location.hash = b.dataset.view; });
window.addEventListener("hashchange", route);
function route() {
  const h = location.hash.slice(1) || "projects";
  if (h.startsWith("p/")) openProject(h.slice(2));
  else if (h.startsWith("s/")) openSeries(h.slice(2));
  else show(["projects", "voices", "dictionary"].includes(h) ? h : "projects");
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
  sel.title = mlx.disabled ? (s.backends?.mlx_hint || "MLX ใช้ไม่ได้") : "ตัวประมวลผลเสียง";
  sel.disabled = !!s.mock || s.engine === "loading";
}
$("#backend").onchange = async e => {
  const want = e.target.value;
  try {
    await api("/api/engine/backend", { json: { backend: want } });
    toast(want === "mlx" ? "เปลี่ยนเป็น MLX กำลังโหลดโมเดล…" : "เปลี่ยนเป็น PyTorch กำลังโหลดโมเดล…");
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

function renderTagbar() {
  const pr = state.presets;
  const moods = voiceMoods(projectVoice());
  const missing = pr.suggested_moods.filter(m => !moods.includes(m));
  const others = state.voices.filter(v => v.id !== state.project?.voice_id);
  const btn = (tag, cls = "", title = "") => `<button class="tagbtn ${cls}" data-tag="${esc(tag)}" title="${esc(title)}">${esc(tag)}</button>`;
  $("#tagbar").innerHTML = `
    <div class="tag-group"><span>อารมณ์</span>${moods.map(m => btn(`[${m}]`, "mood", "เปลี่ยนอารมณ์จนจบย่อหน้า")).join("")}${missing.map(m => btn(`[${m}]`, "mood missing", "เสียงนี้ยังไม่มีคลิปอารมณ์นี้ (เพิ่มได้ในคลังเสียง) ระหว่างนี้จะใช้คลิปหลัก")).join("")}</div>
    <div class="tag-group"><span>เสียงประกอบ</span>${Object.keys(pr.sounds).map(s => btn(`[${s}]`, "", "เสียง [" + pr.sounds[s] + "] ใส่ในประโยค")).join("")}</div>
    ${others.length ? `<div class="tag-group"><span>เสียงตัวละคร</span>${others.map(v => btn(`[เสียง ${voiceTagName(v)}]`, "voice", `อ่านด้วยเสียง “${v.name}” จนจบย่อหน้า${voiceMoods(v).length ? " · อารมณ์ที่มี: " + voiceMoods(v).join(" ") : " · ยังไม่มีคลิปอารมณ์"}`)).join("")}${btn("[เสียงหลัก]", "voice", "กลับไปใช้เสียงหลักของตอน")}</div>` : ""}
    <div class="tag-group"><span>จังหวะ</span>${Object.keys(pr.speeds).map(s => btn(`[${s}]`, "", "ความเร็ว ×" + pr.speeds[s] + " จนจบย่อหน้า")).join("")}${btn("[หยุด 1]", "", "เว้นเงียบ 1 วินาที")}${btn("[หยุด 2]", "", "เว้นเงียบ 2 วินาที")}${btn("[ปกติ]", "", "กลับเป็นอารมณ์และความเร็วปกติ")}</div>`;
}
$("#tagbar").addEventListener("click", e => {
  const b = e.target.closest(".tagbtn");
  if (!b) return;
  const ta = $("#p-script");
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
  $("#s-chars").value = s.target_chars; $("#v-chars").textContent = `${s.target_chars} ตัวอักษร ≈ ${Math.round(s.target_chars / 13)} วินาที`;
  $("#s-lufs").value = String(s.target_lufs);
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
      html += `<div class="seg ${running ? "running" : ""}" data-id="${s.id}">
        <div class="seg-num">${i + 1}</div>
        <div>
          <div class="seg-text" title="ดับเบิลคลิกเพื่อแก้ไข">${esc(s.text)}</div>
          ${showTts ? `<div class="seg-tts">อ่านว่า: ${esc(s.tts_text)}</div>` : ""}
          <div class="seg-meta">${voiceSelect(s)}${moodSelect(s)}${s.speed && s.speed !== 1 ? `<span class="meta-chip">ความเร็ว ×${s.speed}</span>` : ""}${s.extra_pause ? `<span class="meta-chip">หยุดเพิ่ม ${s.extra_pause} วิ</span>` : ""}</div>
          ${s.voice_warning ? `<div class="seg-warn">⚠ ${esc(s.voice_warning)}</div>` : ""}
          ${s.mood_warning ? `<div class="seg-warn">⚠ ${esc(s.mood_warning)}</div>` : ""}
          ${s.tag_warning ? `<div class="seg-warn">⚠ ${esc(s.tag_warning)}</div>` : ""}
          ${s.state === "error" && s.error ? `<div class="seg-err">${esc(s.error)}</div>` : ""}
        </div>
        <div class="seg-side">
          <span class="chip ${st}">${STATE_LABEL[st]}</span>
          <span class="seg-dur">${s.state === "done" ? s.duration.toFixed(1) + " วิ" : "~" + s.est_seconds + " วิ"}</span>
          <button class="icon-btn act-play" title="ฟัง" ${s.state === "done" || s.state === "stale" ? "" : "disabled"}>▶</button>
          <button class="icon-btn act-regen" title="สร้างประโยคนี้ใหม่">↻</button>
          <button class="icon-btn act-edit" title="แก้ข้อความ">✎</button>
        </div>
      </div>`;
      if (s.pause === "paragraph") html += `<div class="para-gap"></div>`;
    });
    wrap.innerHTML = html;
    markFocus();
  }
  renderOutline();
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
  const scriptLabel = s.voice ? `🎙 [เสียง ${s.voice}] จากบท` : `🎙 เสียงหลัก${main ? " (" + main.name + ")" : ""}`;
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
  $(".progress-text", box).textContent = job.message ||
    `${job.done}/${job.total} ประโยค${job.failed ? ` · ผิดพลาด ${job.failed}` : ""}${eta !== null ? ` · เหลืออีกราว ${fmtTime(eta)}` : ""}`;
}

// segment actions (event delegation)
$("#segments").addEventListener("click", async e => {
  const row = e.target.closest(".seg");
  if (!row) return;
  const id = row.dataset.id;
  if (e.target.closest(".act-play")) return playFrom(id, false);
  if (e.target.closest(".act-regen")) return regenerate([id]);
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
        const failed = p.counts.error;
        toast(p.job?.state === "cancelled" ? "หยุดแล้ว" : failed ? `เสร็จ แต่มี ${failed} ประโยคผิดพลาด` : "สร้างเสียงเสร็จแล้ว", !!failed);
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
        <div class="mood-hint">อัดเสียงเดียวกันด้วยไมค์และห้องเดิม แต่พูดด้วยอารมณ์ต่างกัน แล้วใช้แท็ก เช่น [ตื่นเต้น] ในบทเพื่อสลับอารมณ์</div>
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
      await api(`/api/voices/${id}`, { method: "PUT", json: { name: $(".name", card).value, ref_text: $(".ref", card).value } });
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
async function loadDictionary() {
  state.dict = await api("/api/dictionary");
  state.voices = await api("/api/voices");
  $("#dict-voice").innerHTML = state.voices.map(v => `<option value="${v.id}">${esc(v.name)}</option>`).join("") || `<option value="">ยังไม่มีเสียง</option>`;
  const rows = Object.entries(state.dict.user);
  $("#dict-rows").innerHTML = (rows.length ? rows : [["", ""]]).map(([k, v]) => dictRow(k, v)).join("");
  $("#dict-defaults").innerHTML = Object.entries(state.dict.defaults).map(([k, v]) => `<div><b>${esc(k.trim())}</b> → ${esc(v.trim())}</div>`).join("");
  runDictTest();
}
const dictRow = (k = "", v = "") => `<tr><td><input class="dk" value="${esc(k)}" placeholder="เช่น ราศีตุลย์"></td><td><input class="dv" value="${esc(v)}" placeholder="เช่น ราสีตุน"></td><td><button class="icon-btn act-rm">✕</button></td></tr>`;
$("#btn-dict-add").onclick = () => { $("#dict-rows").insertAdjacentHTML("beforeend", dictRow()); $$("#dict-rows .dk").pop().focus(); };
$("#dict-rows").addEventListener("click", e => { if (e.target.closest(".act-rm")) e.target.closest("tr").remove(); });
$("#btn-dict-save").onclick = async () => {
  const entries = {};
  $$("#dict-rows tr").forEach(tr => { const k = $(".dk", tr).value.trim(); if (k) entries[k] = $(".dv", tr).value.trim(); });
  try { await api("/api/dictionary", { method: "PUT", json: { entries } }); toast("บันทึกพจนานุกรมแล้ว (ประโยคที่คำอ่านเปลี่ยนจะต้องสร้างใหม่)"); runDictTest(); }
  catch (e) { toast(e.message, true); }
};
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

// ------------------------------------------------------------------ start
refreshEngine();
route();
