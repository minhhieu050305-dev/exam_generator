/* exam_generator — single-page client.
 *
 * No framework. Renders the paper inside #cards, drives the sidebar
 * palette, runs the exam timer off Date.now() (not setInterval drift),
 * binds keyboard shortcuts, persists theme + a "prefersKeyboard" flag.
 *
 * State is a single mutable object — every event mutates it then calls
 * the relevant render*() function. Keep it boring; the goal is a tool
 * you can stare at for 2 hours during a mock exam, not a SPA showcase.
 */
"use strict";

// ============================================================
// Tiny helpers
// ============================================================
const $  = (id) => document.getElementById(id);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
const escHtml = (s) => (s ?? "").replace(/[&<>"']/g, (c) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
}[c]));


// ============================================================
// Content rendering — markdown + sanitise + KaTeX + hljs
// ============================================================
// All four libraries are loaded with `defer`, so they may not exist
// yet when the user clicks the very first button. Each helper checks
// `typeof X !== "undefined"` and falls back to plain text — slow
// connections still get a working app.
//
// renderMarkdownSafe(text, target)
//   - parse markdown -> HTML via `marked`
//   - sanitise via DOMPurify (refuses <script>, on* handlers, etc.)
//   - inject into `target.innerHTML`
//   - then run KaTeX auto-render so $...$ becomes math
//   - then highlight any <pre><code class="language-python">
function renderMarkdownSafe(text, target) {
  if (typeof marked === "undefined" || typeof DOMPurify === "undefined") {
    target.textContent = text;   // libs not loaded yet — degrade safely
    return;
  }
  const rawHtml = marked.parse(text || "", { mangle: false, headerIds: false });
  // DOMPurify config: no <script>, no <iframe>, no event handlers. We
  // allow math-related classes that KaTeX needs to keep working.
  const clean = DOMPurify.sanitize(rawHtml, {
    USE_PROFILES: { html: true },
    ALLOW_DATA_ATTR: false,
  });
  target.innerHTML = clean;
  renderMathIn(target);
  renderCodeIn(target);
  renderMermaidIn(target);
}

// Find every <pre><code class="language-mermaid">...</code></pre> that the
// markdown pipeline produced, swap it for the <pre class="mermaid">{text}</pre>
// shape Mermaid expects, and render. We read the code block via textContent
// (never innerHTML) so the mermaid source can never carry HTML — Mermaid
// parses the string itself, generates SVG, and injects it.
let _mermaidConfigured = false;
function renderMermaidIn(el) {
  if (typeof mermaid === "undefined") return;
  const blocks = el.querySelectorAll("pre > code.language-mermaid");
  if (!blocks.length) return;
  if (!_mermaidConfigured) {
    try {
      const dark = document.documentElement.getAttribute("data-theme") === "dark";
      mermaid.initialize({
        startOnLoad: false,
        securityLevel: "strict",     // disable inline HTML / click handlers in diagrams
        theme: dark ? "dark" : "default",
        fontFamily: "inherit",
      });
      _mermaidConfigured = true;
    } catch (e) { /* fall through — render attempt will surface errors */ }
  }
  const targets = [];
  blocks.forEach((code) => {
    const pre = code.parentElement;
    if (!pre) return;
    const src = code.textContent || "";
    const host = document.createElement("pre");
    host.className = "mermaid";
    host.textContent = src;          // textContent: source string only
    pre.replaceWith(host);
    targets.push(host);
  });
  try {
    mermaid.run({ nodes: targets, suppressErrors: true });
  } catch (e) { /* never block the surrounding render on a diagram error */ }
}

function renderMathIn(el) {
  if (typeof renderMathInElement !== "function") return;
  try {
    renderMathInElement(el, {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "$",  right: "$",  display: false },
        { left: "\\[", right: "\\]", display: true },
        { left: "\\(", right: "\\)", display: false },
      ],
      throwOnError: false,
    });
  } catch (e) { /* never block the UI on math errors */ }
}

function renderCodeIn(el) {
  if (typeof hljs === "undefined") return;
  el.querySelectorAll("pre code").forEach((block) => {
    if (!block.classList.contains("language-python")) {
      block.classList.add("language-python");   // we only ship the python lang pack
    }
    try { hljs.highlightElement(block); } catch (e) { /* ignore */ }
  });
}


// ============================================================
// State
// ============================================================
const state = {
  paper: null,
  course: "examples/demo",
  mode: "exam",
  questions: [],         // flat [q...] across all sections in display order
  currentIdx: 0,
  grades: {},            // question_id -> GradeResult
  flagged: new Set(),    // question_ids
  filterFlagged: false,
  endsAt: null,           // ms epoch, set when paper builds in exam mode
  durationMs: null,
  timerId: null,
  buildTimerId: null,
  buildStartedAt: null,
  lastBuildElapsedMs: null,
  lastTitleUpdate: 0,
  backendProfiles: [],
  activeProfile: null,
};


// ============================================================
// Theme toggle (persisted)
// ============================================================
function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  try { localStorage.setItem("theme", theme); } catch (e) {}
}
$("theme-toggle").addEventListener("click", () => {
  const cur = document.documentElement.getAttribute("data-theme");
  applyTheme(cur === "dark" ? "light" : "dark");
});


// ============================================================
// Course picker (populated from /api/courses)
// ============================================================
function courseLabel(course) {
  return course.display_name || course.name || course.path;
}

function selectedCourseLabel() {
  const sel = $("course-select");
  if (!sel) return state.course;
  const opt = sel.options[sel.selectedIndex];
  return opt ? opt.textContent : state.course;
}

function selectedProfile() {
  const sel = $("backend-select");
  return sel && sel.value ? sel.value : null;
}

function activeBackendProfile() {
  const filename = selectedProfile();
  if (filename && state.backendProfiles.length) {
    return state.backendProfiles.find((p) => p.filename === filename)
      || state.activeProfile;
  }
  return state.activeProfile;
}

async function loadCourses(preferredPath = null) {
  try {
    const r = await fetch("/api/courses");
    const courses = await r.json();
    const sel = $("course-select");
    const wanted = preferredPath || sel.value || state.course;
    sel.innerHTML = "";
    // Disambiguate duplicates: when several uploads share a display name
    // (e.g. re-uploading the same bundle several times), append the folder
    // name in parens so the dropdown isn't a wall of identical labels.
    const labelCounts = new Map();
    for (const c of courses) {
      const base = courseLabel(c);
      labelCounts.set(base, (labelCounts.get(base) || 0) + 1);
    }
    for (const c of courses) {
      const opt = document.createElement("option");
      opt.value = c.path;
      const base = courseLabel(c);
      opt.textContent = labelCounts.get(base) > 1
        ? `${base} (${c.name})`
        : base;
      sel.appendChild(opt);
    }
    if (courses.length) {
      const match = courses.find((c) => c.path === wanted) || courses[0];
      state.course = match.path;
      sel.value = match.path;
    }
  } catch (e) {
    console.warn("could not load courses:", e);
  }
}

const SUPPORTED_UPLOAD_EXTS = [
  ".yaml", ".yml", ".json", ".pdf", ".docx", ".doc", ".zip",
];

function fileExt(name) {
  const i = name.lastIndexOf(".");
  return i < 0 ? "" : name.slice(i).toLowerCase();
}

function renderUploadFileList(files, results) {
  const list = $("course-upload-files");
  if (!list) return;
  if (!files.length) {
    list.hidden = true;
    list.innerHTML = "";
    return;
  }
  list.hidden = false;
  list.innerHTML = "";
  const byName = new Map();
  (results || []).forEach((r) => byName.set(r.filename, r));
  Array.from(files).forEach((f) => {
    const li = document.createElement("li");
    const meta = byName.get(f.name);
    const cls = meta ? (meta.ok ? "ok" : "bad") : "";
    if (cls) li.className = cls;
    const kindLabel = meta && meta.kind ? meta.kind : fileExt(f.name).replace(".", "") || "file";
    const nameEl = document.createElement("span");
    nameEl.textContent = f.name;
    const kindEl = document.createElement("span");
    kindEl.className = "file-kind";
    kindEl.textContent = kindLabel;
    li.appendChild(nameEl);
    li.appendChild(kindEl);
    list.appendChild(li);
  });
}

async function importCourseBundle() {
  const input = $("course-upload-input");
  const status = $("course-upload-status");
  const button = $("course-upload-btn");
  const files = Array.from((input.files || []));
  if (!files.length) {
    status.textContent = "Pick at least one file to upload.";
    status.className = "import-status bad";
    renderUploadFileList([]);
    return;
  }

  for (const f of files) {
    const ext = fileExt(f.name);
    if (!SUPPORTED_UPLOAD_EXTS.includes(ext)) {
      status.textContent = `Unsupported file: ${f.name} (${ext || "no extension"}). Allowed: ${SUPPORTED_UPLOAD_EXTS.join(", ")}`;
      status.className = "import-status bad";
      renderUploadFileList(files);
      return;
    }
  }

  renderUploadFileList(files);
  button.disabled = true;
  status.textContent = `Uploading ${files.length} file${files.length === 1 ? "" : "s"}…`;
  status.className = "import-status";

  // Single .zip → keep the legacy bundle endpoint so old bundles still work.
  if (files.length === 1 && fileExt(files[0].name) === ".zip") {
    try {
      const resp = await fetch("/api/courses/upload", {
        method: "POST",
        headers: { "Content-Type": "application/zip" },
        body: files[0],
      });
      if (!resp.ok) throw new Error(await readApiError(resp));
      const course = await resp.json();
      await loadCourses(course.path);
      status.textContent = `Imported: ${course.display_name || "Imported course"}`;
      status.className = "import-status ok";
      input.value = "";
      renderUploadFileList([]);
    } catch (err) {
      status.textContent = "Import failed: " + err.message;
      status.className = "import-status bad";
    } finally {
      button.disabled = false;
    }
    return;
  }

  // Multi-file / non-zip path → new /api/upload (multipart).
  const form = new FormData();
  files.forEach((f) => form.append("files", f, f.name));
  try {
    const resp = await fetch("/api/upload", { method: "POST", body: form });
    if (!resp.ok) throw new Error(await readApiError(resp));
    const result = await resp.json();
    renderUploadFileList(files, result.files);
    await loadCourses(result.path);
    const bits = [];
    if (result.bank_seed_count) bits.push(`${result.bank_seed_count} bank entries`);
    if (result.document_seed_count) bits.push(`${result.document_seed_count} passages from documents`);
    const seedDesc = bits.length ? ` — ${bits.join(", ")}` : "";
    const defaultTag = result.used_default_config ? " (default DL config applied)" : "";
    const warn = (result.warnings || []).length ? ` ⚠ ${result.warnings.join("; ")}` : "";
    status.textContent = `Built course: ${result.display_name}${seedDesc}${defaultTag}.${warn}`;
    status.className = "import-status ok";
    input.value = "";
  } catch (err) {
    status.textContent = "Upload failed: " + err.message;
    status.className = "import-status bad";
  } finally {
    button.disabled = false;
  }
}


// ============================================================
// Backend picker (populated from /api/profile)
// ============================================================
function setBackendStatus(profile) {
  const wrap = $("backend-status");
  if (!wrap) return;
  const dot = wrap.querySelector(".backend-status__dot");
  const text = wrap.querySelector(".backend-status__text");
  if (!profile) {
    if (dot) dot.setAttribute("data-state", "bad");
    if (text) text.textContent = "no backend";
    return;
  }

  const missing = profile.env_missing || [];
  const ready = missing.length === 0;
  if (dot) dot.setAttribute("data-state", ready ? "ok" : "warn");
  if (text) {
    const models = modelLabel(profile);
    text.textContent = ready
      ? `${profile.label} · ${models}`
      : `needs ${missing.join(", ")} in .env`;
  }
}

function modelLabel(profile) {
  const models = profile.models || [];
  if (models.length) return models.join(" + ");
  return (profile.providers || []).join(" + ") || "configured model";
}

function backendBuildLabel(profile = activeBackendProfile()) {
  if (!profile) return "selected backend";
  return `${profile.label} (${modelLabel(profile)})`;
}

function backendBuildHint() {
  const profile = activeBackendProfile();
  if (!profile) return "Using selected backend.";
  const providers = (profile.providers || []).map((p) => String(p).toLowerCase());
  const isLocal = providers.some((p) => ["ollama", "lmstudio", "vllm"].includes(p));
  const label = backendBuildLabel(profile);
  return isLocal
    ? `${label} can take several minutes for large papers.`
    : `Using ${label}.`;
}

async function loadProfiles() {
  const select = $("backend-select");
  if (!select) return;
  try {
    const resp = await fetch("/api/profile");
    if (!resp.ok) throw new Error(await readApiError(resp));
    const data = await resp.json();
    applyProfilePayload(data);
  } catch (err) {
    setBackendStatus(null);
    setStatus(`<b>Could not load backend profiles.</b><br>${escHtml(err.message)}`, "error");
  }
}

function applyProfilePayload(data) {
  const select = $("backend-select");
  if (!select) return;
  const profiles = data.profiles || [];
  state.backendProfiles = profiles;
  select.innerHTML = "";

  for (const profile of profiles) {
    const missing = profile.env_missing || [];
    const option = document.createElement("option");
    option.value = profile.filename;
    option.textContent = `${missing.length ? "needs env" : "ready"} - ${profile.label} (${modelLabel(profile)})`;
    if (missing.length) {
      option.disabled = true;
      option.title = `Set ${missing.join(", ")} in .env, then reload`;
    }
    select.appendChild(option);
  }

  let active = profiles.find((p) => p.filename === data.active);
  if (!active || (active.env_missing || []).length) {
    active = profiles.find((p) => !(p.env_missing || []).length);
  }
  if (active) select.value = active.filename;
  state.activeProfile = active || null;
  setBackendStatus(state.activeProfile);
}

async function selectProfile(filename) {
  $("build-btn").disabled = true;
  try {
    const resp = await fetch("/api/profile", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filename }),
    });
    if (!resp.ok) throw new Error(await readApiError(resp));
    const data = await resp.json();
    applyProfilePayload(data);
    const active = (data.profiles || []).find((p) => p.filename === data.active);
    state.activeProfile = active || null;
    setBackendStatus(state.activeProfile);
    try { localStorage.setItem("llm.profile", filename); } catch (e) {}
    toast(`Backend switched to ${active ? active.label : filename}.`);
  } catch (err) {
    setStatus(`<b>Could not switch backend.</b><br>${escHtml(err.message)}`, "error");
    await loadProfiles();
  } finally {
    $("build-btn").disabled = false;
  }
}

async function reloadEnv() {
  const button = $("env-reload-btn");
  if (button) button.disabled = true;
  try {
    const resp = await fetch("/api/env/reload", { method: "POST" });
    if (!resp.ok) throw new Error(await readApiError(resp));
    const data = await resp.json();
    applyProfilePayload(data);
    const keyCount = (data.env_keys || []).length;
    toast(data.loaded
      ? `.env reloaded (${keyCount} setting${keyCount === 1 ? "" : "s"}).`
      : "No .env file found.");
  } catch (err) {
    setStatus(`<b>Could not reload .env.</b><br>${escHtml(err.message)}`, "error");
  } finally {
    if (button) button.disabled = false;
  }
}


// ============================================================
// Building a paper
// ============================================================
function formatElapsed(ms) {
  const total = Math.max(0, Math.floor(ms / 1000));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  if (h > 0) {
    return `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  }
  return `${m}:${String(s).padStart(2, "0")}`;
}

async function readApiError(resp) {
  const text = await resp.text();
  try {
    const parsed = JSON.parse(text);
    if (parsed && parsed.detail) return String(parsed.detail);
  } catch (e) {}
  return text || resp.statusText || "Unknown error";
}

function setStatus(html, kind = "idle") {
  const el = $("status");
  el.hidden = false;
  el.className = `status-line ${kind}`;
  el.innerHTML = html;
}

function stopBuildProgress() {
  if (state.buildTimerId) clearInterval(state.buildTimerId);
  state.buildTimerId = null;
  const elapsed = state.buildStartedAt ? Date.now() - state.buildStartedAt : 0;
  state.buildStartedAt = null;
  $("build-btn").disabled = false;
  return elapsed;
}

function startBuildProgress(label, detail = backendBuildHint()) {
  stopBuildProgress();
  state.buildStartedAt = Date.now();
  $("build-btn").disabled = true;
  const update = () => {
    const elapsed = Date.now() - state.buildStartedAt;
    setStatus(`
      <div class="build-status">
        <span class="build-spinner" aria-hidden="true"></span>
        <div class="build-copy">
          <strong>${escHtml(label)}</strong>
          <span>Elapsed <b>${formatElapsed(elapsed)}</b> - ${escHtml(detail)}</span>
        </div>
      </div>
    `, "building");
  };
  update();
  state.buildTimerId = setInterval(update, 500);
}

async function buildPaper() {
  state.course = $("course-select").value || state.course;
  state.mode = $("mode-select").value;
  const seedRaw = $("seed-input").value.trim();
  const seed = seedRaw === "" ? null : parseInt(seedRaw, 10);
  if (seedRaw !== "" && Number.isNaN(seed)) {
    setStatus("<b>Seed must be a number.</b>", "error");
    return;
  }

  state.lastBuildElapsedMs = null;
  startBuildProgress(`Generating ${state.mode} paper for ${selectedCourseLabel()}`);
  $("cards").innerHTML = "";
  $("palette-grid").innerHTML = "";

  let resp;
  try {
    resp = await fetch("/api/paper", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        course: state.course,
        mode: state.mode,
        seed,
        profile: selectedProfile(),
      }),
    });
  } catch (e) {
    const elapsed = stopBuildProgress();
    setStatus(`<b>Network error after ${formatElapsed(elapsed)}.</b><br>${escHtml(e.message)}`, "error");
    return;
  }
  if (!resp.ok) {
    const elapsed = stopBuildProgress();
    const detail = await readApiError(resp);
    setStatus(`<b>Error ${resp.status} after ${formatElapsed(elapsed)}.</b><br>${escHtml(detail)}`, "error");
    return;
  }
  state.paper = await resp.json();
  state.lastBuildElapsedMs = stopBuildProgress();
  state.questions = [
    ...state.paper.mcq,
    ...state.paper.short,
    ...state.paper.programming,
  ];
  state.grades = {};
  state.flagged = new Set();
  state.currentIdx = 0;
  $("status").hidden = true;
  toast(`Paper ready in ${formatElapsed(state.lastBuildElapsedMs)}.`, false);

  // Timer for exam mode only.
  if (state.mode === "exam" && state.paper.config?.duration_minutes) {
    state.durationMs = state.paper.config.duration_minutes * 60 * 1000;
    state.endsAt = Date.now() + state.durationMs;
    $("timer").hidden = false;
    $("end-exam-btn").hidden = false;
    startTimer();
  } else {
    $("timer").hidden = true;
    $("end-exam-btn").hidden = true;
  }
  renderHeader();
  renderPalette();
  renderCurrent();
}


// ============================================================
// Rendering — header, palette, current card
// ============================================================
function renderHeader() {
  const total = state.questions.length;
  const score = sumScore();
  const max = totalMaxMarks();
  $("meta-course").innerHTML =
    `<b>${escHtml(state.paper.config.course_name)}</b> &middot; ${escHtml(state.mode)}`;
  $("meta-position").hidden = false;
  $("meta-position").innerHTML =
    `Q <b>${state.currentIdx + 1}</b>/<b>${total}</b>`;
  $("meta-score").hidden = false;
  $("meta-score").innerHTML = `Score <b>${score}</b>/<b>${max}</b>`;
  $("meta-build-time").hidden = state.lastBuildElapsedMs === null;
  if (state.lastBuildElapsedMs !== null) {
    $("meta-build-time").innerHTML =
      `Built in <b>${formatElapsed(state.lastBuildElapsedMs)}</b>`;
  }
}


function renderPalette() {
  const grid = $("palette-grid");
  grid.innerHTML = "";
  state.questions.forEach((q, i) => {
    if (state.filterFlagged && !state.flagged.has(q.id)) return;
    const btn = document.createElement("button");
    btn.className = "pq";
    btn.textContent = String(i + 1);
    if (i === state.currentIdx) btn.classList.add("current");
    if (state.flagged.has(q.id)) btn.classList.add("flagged");
    const g = state.grades[q.id];
    if (g) {
      if (g.correct) btn.classList.add("answered");
      else if (g.score > 0) btn.classList.add("partial");
      else btn.classList.add("wrong");
    }
    btn.addEventListener("click", () => { goTo(i); });
    grid.appendChild(btn);
  });
}


function renderCurrent() {
  const cards = $("cards");
  cards.innerHTML = "";
  const q = state.questions[state.currentIdx];
  if (!q) return;

  const card = document.createElement("div");
  card.className = "card";
  card.dataset.section = q.section;
  card.dataset.qid = q.id;
  const g = state.grades[q.id];
  if (g) {
    if (g.correct) card.classList.add("state-correct");
    else if (g.score > 0) card.classList.add("state-partial");
    else card.classList.add("state-wrong");
  } else {
    card.classList.add("state-pending");
  }

  // Meta line. Every interpolated field that traces back to the course
  // bundle (q.section, q.marks, q.topic_id, q.id) or to the LLM grade
  // (g.score, g.max_score) is run through escHtml before it lands in
  // innerHTML — a malicious bundle could otherwise inject attribute
  // handlers through a crafted q.id / q.marks / q.topic_id.
  const meta = document.createElement("div");
  meta.className = "card-meta";
  const scoreChipCls = g
    ? (g.correct ? " correct" : g.score > 0 ? " partial" : " wrong")
    : "";
  const scoreChipBody = g
    ? `${escHtml(String(g.score))}/${escHtml(String(g.max_score))}`
    : `--/${escHtml(String(q.marks))}`;
  meta.innerHTML = `
    <span class="chip">${escHtml(q.section)}</span>
    <span>Q${state.currentIdx + 1} of ${state.questions.length}</span>
    <span>${escHtml(String(q.marks))} marks · Topic ${escHtml(String(q.topic_id))}</span>
    <span class="score-chip${scoreChipCls}" aria-live="polite">
      ${scoreChipBody}
    </span>
  `;
  card.appendChild(meta);

  // Prompt rendering rules, in order:
  //  - If the prompt contains a fenced code block (``` ... ```), the LLM is
  //    using markdown — most commonly to embed a mermaid diagram for a DSA
  //    question. Route through renderMarkdownSafe so marked + DOMPurify +
  //    mermaid all run; plain text without fences keeps the old textContent
  //    path so we don't change behaviour for non-diagram questions.
  //  - If the bank entry asked for latex, run KaTeX on the textContent.
  //  - Otherwise: textContent, no parsing.
  const prompt = document.createElement("div");
  prompt.className = "prompt";
  const promptText = q.prompt || "";
  if (promptText.includes("```")) {
    renderMarkdownSafe(promptText, prompt);
  } else if (q.latex) {
    prompt.textContent = promptText;
    renderMathIn(prompt);
  } else {
    prompt.textContent = promptText;
  }
  card.appendChild(prompt);

  // Body — section-specific
  const body = document.createElement("div");
  body.className = "body";
  if (q.section === "MCQ") {
    const opts = document.createElement("div");
    opts.className = "options";
    for (const o of q.options) {
      const id = `${q.id}-${o.label}`;
      const lbl = document.createElement("label");
      lbl.setAttribute("for", id);
      // q.id and o.label flow from question_bank.json, so a crafted course
      // bundle could otherwise inject attribute handlers via the unescaped
      // template. Build the input + label DOM imperatively so the values
      // can only ever land as attribute text, not parsed HTML.
      const input = document.createElement("input");
      input.type = "radio";
      input.name = q.id;
      input.value = o.label;
      input.id = id;
      const labelTxt = document.createElement("span");
      labelTxt.className = "label-txt";
      const labelMark = document.createElement("b");
      labelMark.textContent = `${o.label}.`;
      const labelBody = document.createElement("span");
      labelBody.textContent = o.text;
      labelTxt.append(labelMark, " ", labelBody);
      lbl.append(input, labelTxt);
      opts.appendChild(lbl);
    }
    body.appendChild(opts);
  } else if (q.section === "SHORT") {
    body.innerHTML = `<textarea placeholder="Type your answer..."></textarea>`;
  } else if (q.section === "PROGRAMMING") {
    const pre = document.createElement("pre");
    const code = document.createElement("code");
    code.className = "language-python";
    code.textContent = q.code;
    pre.appendChild(code);
    body.appendChild(pre);
    renderCodeIn(body);    // python syntax highlight via hljs
    const bug = document.createElement("input");
    bug.type = "text";
    bug.className = "bug";
    bug.placeholder = "Bug location (line + description)";
    bug.style.width = "100%";
    bug.style.marginTop = "10px";
    body.appendChild(bug);
    const fix = document.createElement("textarea");
    fix.className = "fix";
    fix.placeholder = "Your fix...";
    fix.style.marginTop = "8px";
    body.appendChild(fix);
  }
  card.appendChild(body);

  // Actions row
  const actions = document.createElement("div");
  actions.className = "actions";
  const submit = document.createElement("button");
  submit.className = "primary submit";
  submit.textContent = g ? "Resubmit" : "Submit";
  submit.addEventListener("click", () => submitCurrent());
  const reveal = document.createElement("button");
  reveal.className = "reveal";
  reveal.textContent = "Reveal explanation";
  reveal.disabled = !g;
  reveal.addEventListener("click", () => revealCurrent());
  const flag = document.createElement("button");
  flag.className = "flag" + (state.flagged.has(q.id) ? " on" : "");
  flag.textContent = state.flagged.has(q.id) ? "Flagged ⚑" : "Flag for review";
  flag.addEventListener("click", () => toggleFlag(q.id));
  const prev = document.createElement("button");
  prev.textContent = "← Prev";
  prev.disabled = state.currentIdx === 0;
  prev.addEventListener("click", () => goTo(state.currentIdx - 1));
  const next = document.createElement("button");
  next.textContent = "Next →";
  next.disabled = state.currentIdx === state.questions.length - 1;
  next.addEventListener("click", () => goTo(state.currentIdx + 1));

  actions.append(prev, submit, reveal, flag);
  const spacer = document.createElement("div");
  spacer.className = "spacer";
  actions.append(spacer, next);
  card.appendChild(actions);

  // Explanation slot (filled on reveal)
  const exp = document.createElement("div");
  exp.className = "explanation";
  exp.hidden = true;
  exp.id = "explanation-slot";
  card.appendChild(exp);

  // "Why am I seeing this?" expander — debug info about the generation
  // path. Useful when a question feels weak and you want to inspect
  // mode/seed_id before flagging it.
  const why = document.createElement("details");
  why.className = "why-expander";
  why.innerHTML = `
    <summary>Why am I seeing this?</summary>
    <div class="why-content">
      Topic <code>${escHtml(String(q.topic_id))}</code> · seed
      <code>${escHtml(q.source_seed_id || "—")}</code> · mode
      <code>${escHtml(q.generation_mode || "—")}</code>
    </div>
  `;
  card.appendChild(why);

  cards.appendChild(card);

  // Restore prior submission state + post-submit decorations on revisit.
  if (g) {
    if (q.section === "MCQ" && g.chosen_label) {
      const radio = card.querySelector(`input[value="${g.chosen_label}"]`);
      if (radio) radio.checked = true;
      decorateMcqAfterSubmit(card, q, g);
    }
    // Animate score chip in from `--/--` if this is the first reveal.
    animateScoreChip(card, g);
  }
}


// ============================================================
// Post-submit decorations on the MCQ card
// ============================================================
// After grading, show:
//   - a green checkmark on the correct option
//   - red highlight on the wrong picked option
//   - italic distractor_reason under each wrong option the user is now
//     reading the explanation for (only the picked-wrong one to start;
//     full reveal happens on R / "Reveal explanation")
function decorateMcqAfterSubmit(card, q, grade) {
  if (q.section !== "MCQ" || !q.options) return;
  card.querySelectorAll(".options label").forEach((lbl) => {
    const input = lbl.querySelector("input");
    if (!input) return;
    const opt = q.options.find((o) => o.label === input.value);
    if (!opt) return;
    lbl.classList.toggle("option-correct", opt.is_correct);
    lbl.classList.toggle("option-wrong",
      input.value === grade.chosen_label && !opt.is_correct);
    // Existing reason (if any) is removed first so a re-submit doesn't dupe.
    const existing = lbl.querySelector(".distractor-reason");
    if (existing) existing.remove();
    if (!opt.is_correct && opt.distractor_reason
        && input.value === grade.chosen_label) {
      const r = document.createElement("span");
      r.className = "distractor-reason";
      r.textContent = "↳ " + opt.distractor_reason;
      lbl.appendChild(r);
    }
  });
}


// ============================================================
// Score-chip animation — tween from --/-- to actual score
// ============================================================
function animateScoreChip(card, grade) {
  const chip = card.querySelector(".score-chip");
  if (!chip) return;
  // If we've already animated for this submission, leave it alone.
  if (chip.dataset.animatedFor === grade.question_id + ":" + grade.score) return;
  chip.dataset.animatedFor = grade.question_id + ":" + grade.score;

  const target = grade.score;
  const max = grade.max_score;
  const duration = 350;
  const start = performance.now();
  function frame(now) {
    const t = Math.min(1, (now - start) / duration);
    // ease-out cubic
    const eased = 1 - Math.pow(1 - t, 3);
    const v = Math.round(target * eased * 10) / 10;
    chip.textContent = `${v}/${max}`;
    if (t < 1) requestAnimationFrame(frame);
    else chip.textContent = `${target}/${max}`;
  }
  chip.textContent = `0/${max}`;
  requestAnimationFrame(frame);
}


// ============================================================
// Submitting / revealing
// ============================================================
async function submitCurrent() {
  const q = state.questions[state.currentIdx];
  const card = $("cards").querySelector(".card");
  let body;
  if (q.section === "MCQ") {
    const sel = card.querySelector(`input[name="${q.id}"]:checked`);
    body = { course: state.course, question: q,
             student_answer: sel ? sel.value : "", student_fix: "",
             profile: selectedProfile() };
  } else if (q.section === "SHORT") {
    body = { course: state.course, question: q,
             student_answer: card.querySelector("textarea").value,
             student_fix: "", profile: selectedProfile() };
  } else {
    body = { course: state.course, question: q,
             student_answer: card.querySelector(".bug").value,
             student_fix: card.querySelector(".fix").value,
             profile: selectedProfile() };
  }
  const resp = await fetch("/api/grade", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!resp.ok) {
    toast("Grade failed: " + resp.status, true);
    return;
  }
  state.grades[q.id] = await resp.json();
  renderHeader();
  renderPalette();
  renderCurrent();
  maybeRenderScorecard();
}


async function revealCurrent() {
  const q = state.questions[state.currentIdx];
  const grade = state.grades[q.id];
  if (!grade) return;
  const resp = await fetch("/api/explain", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      course: state.course,
      question: q,
      grade,
      profile: selectedProfile(),
    }),
  });
  const exp = await resp.json();
  const slot = $("explanation-slot");
  slot.hidden = false;
  slot.className = "explanation " + (exp.correct ? "correct" : "wrong");

  // Build the explanation block as a single HTML string, then run it
  // through the sanitiser before injecting. KaTeX + hljs run on the
  // resulting DOM via renderMarkdownSafe.
  let md = `#### ${exp.correct ? "Correct" : "Incorrect"}\n\n`;
  md += `${exp.explanation || ""}\n\n`;
  md += `*${exp.topic_pointer || ""}*\n\n`;
  if (!exp.correct) {
    if (exp.reference_answer)
      md += `**Reference:** ${exp.reference_answer}\n\n`;
    if (exp.why_wrong)
      md += `**Why wrong:** ${exp.why_wrong}\n\n`;
    if (exp.rubric && exp.rubric.length) {
      md += `**Rubric:**\n`;
      exp.rubric.forEach((b) => { md += `- ${b}\n`; });
      md += "\n";
    }
    if (exp.bug_location)
      md += `**Bug:** ${exp.bug_location}\n\n`;
  }
  renderMarkdownSafe(md, slot);

  // SHORT-answer diff view — render the student's answer alongside the
  // reference with a token-level diff so they can SEE what they missed.
  if (q.section === "SHORT" && exp.reference_answer && !exp.correct) {
    const studentAnswer = getStudentAnswer(q) || "";
    const diff = renderTextDiff(studentAnswer, exp.reference_answer);
    if (diff) {
      const diffWrap = document.createElement("div");
      diffWrap.innerHTML = `
        <div style="margin-top: 8px; font-weight: 600; font-size: 13px;">
          Diff: your answer vs reference
        </div>
        ${diff}
        <p class="diff-legend">
          <span class="diff-add" style="padding: 0 4px;">green</span> = in reference but not yours,
          <span class="diff-del" style="padding: 0 4px;">red strike</span> = in yours but not reference.
        </p>
      `;
      slot.appendChild(diffWrap);
    }
  }
}


function getStudentAnswer(q) {
  const card = $("cards").querySelector(".card");
  if (!card) return "";
  if (q.section === "SHORT") return (card.querySelector("textarea") || {}).value;
  return "";
}


// ============================================================
// SHORT-answer diff (uses diff-match-patch served from jsdelivr)
// ============================================================
// Returns an HTML string with three diff segment types:
//    diff-eq    same text     (unchanged styling)
//    diff-add   in reference, missing from student (green)
//    diff-del   in student, not in reference (red strike)
function renderTextDiff(student, reference) {
  if (typeof diff_match_patch === "undefined") return "";
  const dmp = new diff_match_patch();
  const diffs = dmp.diff_main(student, reference);
  dmp.diff_cleanupSemantic(diffs);
  const html = diffs.map(([op, text]) => {
    const safe = escHtml(text);
    if (op === 0)  return `<span class="diff-eq">${safe}</span>`;
    if (op === 1)  return `<span class="diff-add">${safe}</span>`;
    if (op === -1) return `<span class="diff-del">${safe}</span>`;
    return safe;
  }).join("");
  return `<div class="diff-view">${html}</div>`;
}


// ============================================================
// Navigation + flagging
// ============================================================
function goTo(i) {
  if (i < 0 || i >= state.questions.length) return;
  state.currentIdx = i;
  renderHeader();
  renderPalette();
  renderCurrent();
}

function toggleFlag(qid) {
  if (state.flagged.has(qid)) state.flagged.delete(qid);
  else state.flagged.add(qid);
  renderPalette();
  renderCurrent();
}


// ============================================================
// Timer
// ============================================================
function formatMs(ms) {
  if (ms < 0) ms = 0;
  const total = Math.floor(ms / 1000);
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

const TIMER_WARN_AT_MS = [
  { at: 30 * 60_000, msg: "30 minutes remaining.",  cls: "" },
  { at: 15 * 60_000, msg: "15 minutes remaining.",  cls: "" },
  { at:  5 * 60_000, msg: "5 minutes remaining — wrap up.", cls: "crit" },
];
const _toastsFired = new Set();

function startTimer() {
  if (state.timerId) clearInterval(state.timerId);
  _toastsFired.clear();
  tickTimer();
  state.timerId = setInterval(tickTimer, 500);
}

function tickTimer() {
  if (state.endsAt === null) return;
  const remaining = state.endsAt - Date.now();
  const el = $("timer");
  el.textContent = formatMs(remaining);
  el.classList.toggle("warn", remaining <= 15 * 60_000 && remaining > 5 * 60_000);
  el.classList.toggle("crit", remaining <= 5 * 60_000);

  // Tab-title nudge every 10s so background tabs see the timer too.
  if (Date.now() - state.lastTitleUpdate > 10_000) {
    document.title = `(${formatMs(remaining)}) Exam Generator`;
    state.lastTitleUpdate = Date.now();
  }

  for (const t of TIMER_WARN_AT_MS) {
    if (remaining <= t.at && remaining > t.at - 1000 && !_toastsFired.has(t.at)) {
      _toastsFired.add(t.at);
      toast(t.msg, t.cls === "crit");
    }
  }

  if (remaining <= 0) {
    clearInterval(state.timerId);
    state.timerId = null;
    state.endsAt = null;
    autoEndExam();
  }
}

function autoEndExam() {
  toast("Time up — submitting unanswered questions and revealing all explanations.", true);
  // Auto-submit anything still pending. Best-effort sequential to keep
  // the rate limiter happy.
  (async () => {
    const saved = state.currentIdx;
    for (let i = 0; i < state.questions.length; i++) {
      const q = state.questions[i];
      if (state.grades[q.id]) continue;
      state.currentIdx = i;
      renderCurrent();
      try { await submitCurrent(); } catch (e) { /* keep going */ }
    }
    state.currentIdx = saved;
    renderHeader();
    renderPalette();
    renderCurrent();
    maybeRenderScorecard();
  })();
}


// ============================================================
// Toasts
// ============================================================
function toast(text, crit = false) {
  const stack = $("toasts");
  const t = document.createElement("div");
  t.className = "toast" + (crit ? " crit" : "");
  t.textContent = text;
  stack.appendChild(t);
  setTimeout(() => { t.remove(); }, 6000);
}


// ============================================================
// Help overlay
// ============================================================
function toggleHelp(force) {
  const el = $("help-overlay");
  const open = force !== undefined ? force : !el.classList.contains("open");
  el.classList.toggle("open", open);
}
$("help-button").addEventListener("click", () => toggleHelp());
$("help-overlay").addEventListener("click", (e) => {
  if (e.target === $("help-overlay")) toggleHelp(false);
});


// ============================================================
// Keyboard shortcuts
// ============================================================
const KEY_BINDINGS = Object.freeze({
  "1": "select-A",
  "2": "select-B",
  "3": "select-C",
  "4": "select-D",
  "Enter": "submit",
  "r": "reveal",
  "R": "reveal",
  "n": "next",
  "N": "next",
  "ArrowRight": "next",
  "p": "prev",
  "P": "prev",
  "ArrowLeft": "prev",
  "f": "flag",
  "F": "flag",
  "?": "help",
  "Escape": "close-dialog",
});

function isTypingTarget(target) {
  if (!target) return false;
  const tag = target.tagName;
  return tag === "INPUT" && target.type === "text"
      || tag === "TEXTAREA"
      || target.isContentEditable;
}

document.addEventListener("keydown", (e) => {
  // Esc closes dialogs regardless of focus.
  if (e.key === "Escape") {
    toggleHelp(false);
    return;
  }
  // Ignore shortcut keys while typing into a text field. Number keys are
  // also blocked because they collide with input.
  if (isTypingTarget(e.target)) return;

  const action = KEY_BINDINGS[e.key];
  if (!action) return;
  if (action.startsWith("select-")) {
    const label = action.split("-")[1];
    const card = $("cards").querySelector(".card");
    if (!card || card.dataset.section !== "MCQ") return;
    const r = card.querySelector(`input[value="${label}"]`);
    if (r) { r.checked = true; r.dispatchEvent(new Event("change")); }
    e.preventDefault();
  } else if (action === "submit") {
    submitCurrent();
    e.preventDefault();
  } else if (action === "reveal") {
    revealCurrent();
    e.preventDefault();
  } else if (action === "next") {
    goTo(state.currentIdx + 1);
    e.preventDefault();
  } else if (action === "prev") {
    goTo(state.currentIdx - 1);
    e.preventDefault();
  } else if (action === "flag") {
    const q = state.questions[state.currentIdx];
    if (q) toggleFlag(q.id);
    e.preventDefault();
  } else if (action === "help") {
    toggleHelp();
    e.preventDefault();
  }

  // Persist a flag that the user has used the keyboard at least once,
  // so future visits don't pester them with the help overlay.
  try { localStorage.setItem("prefersKeyboard", "true"); } catch (err) {}
});


// ============================================================
// Score totals
// ============================================================
function finiteNumber(value, fallback = 0) {
  const number = Number(value);
  return Number.isFinite(number) ? number : fallback;
}

function safeMark(value) {
  return Math.max(0, finiteNumber(value, 0));
}

function safeScore(value, maxScore = null) {
  const score = Math.max(0, finiteNumber(value, 0));
  if (maxScore === null) return score;
  const max = safeMark(maxScore);
  return max > 0 ? Math.min(score, max) : score;
}

function sumScore() {
  return Object.values(state.grades).reduce((acc, g) => acc + safeScore(g && g.score), 0);
}
function totalMaxMarks() {
  return state.questions.reduce((acc, q) => acc + safeMark(q.marks), 0);
}


// ============================================================
// End-exam button
// ============================================================
$("end-exam-btn").addEventListener("click", () => {
  if (confirm("End the exam now? Unanswered questions will auto-submit.")) {
    state.endsAt = Date.now();
    tickTimer();
  }
});


// ============================================================
// Scorecard — bar chart per section + topic heatmap + buttons
// ============================================================
function sectionBuckets() {
  const buckets = {
    MCQ: { s: 0, m: 0, count: 0, answered: 0 },
    SHORT: { s: 0, m: 0, count: 0, answered: 0 },
    PROGRAMMING: { s: 0, m: 0, count: 0, answered: 0 },
  };
  for (const q of state.questions) {
    if (!buckets[q.section]) {
      buckets[q.section] = { s: 0, m: 0, count: 0, answered: 0 };
    }
    const grade = state.grades[q.id];
    const max = safeMark(q.marks);
    const score = grade ? safeScore(grade.score, max) : 0;
    buckets[q.section].s += score;
    buckets[q.section].m += max;
    buckets[q.section].count += 1;
    if (grade) buckets[q.section].answered += 1;
  }
  return buckets;
}

function topicBuckets() {
  const buckets = {};
  for (const q of state.questions) {
    const key = String(q.topic_id);
    if (!buckets[key]) buckets[key] = { s: 0, m: 0, count: 0, answered: 0 };
    const grade = state.grades[q.id];
    const max = safeMark(q.marks);
    const score = grade ? safeScore(grade.score, max) : 0;
    buckets[key].s += score;
    buckets[key].m += max;
    buckets[key].count += 1;
    if (grade) buckets[key].answered += 1;
  }
  return buckets;
}

// Called from autoEndExam after every question has been graded.
function maybeRenderScorecard() {
  if (!state.paper) return;
  const total = state.questions.length;
  const answered = Object.keys(state.grades).length;
  if (answered !== total) return;
  renderScorecard();
}


function renderScorecard() {
  const root = $("scorecard");
  root.hidden = false;
  root.scrollIntoView({ behavior: "smooth", block: "start" });

  // ---- 1. bar chart per section -----------------------------------
  const buckets = sectionBuckets();
  const sections = Object.keys(buckets).filter((k) => buckets[k].m > 0);
  const scoredBySection = sections.map((s) => safeScore(buckets[s].s, buckets[s].m));
  const remainingBySection = sections.map((s, i) => {
    const max = safeMark(buckets[s].m);
    return Math.max(0, max - scoredBySection[i]);
  });
  const maxPossible = Math.max(1, ...sections.map((s) => safeMark(buckets[s].m)));

  if (typeof Chart !== "undefined") {
    // Destroy previous instance if the user reruns an exam.
    if (window._scorecardChart) window._scorecardChart.destroy();
    const ctx = $("scorecard-bar").getContext("2d");
    const fg = getComputedStyle(document.documentElement).getPropertyValue("--fg").trim();
    window._scorecardChart = new Chart(ctx, {
      type: "bar",
      data: {
        labels: sections,
        datasets: [
          {
            label: "Score",
            data: scoredBySection,
            backgroundColor: ["#79c0ff", "#d29922", "#d2a8ff"],
          },
          {
            label: "Possible",
            data: remainingBySection,
            backgroundColor: ["#30363d", "#30363d", "#30363d"],
          },
        ],
      },
      options: {
        indexAxis: "y",
        animation: false,
        plugins: { legend: { labels: { color: fg } } },
        scales: {
          x: {
            stacked: true,
            beginAtZero: true,
            min: 0,
            suggestedMax: maxPossible,
            ticks: { color: fg, precision: 0 },
          },
          y: { stacked: true, ticks: { color: fg } },
        },
        responsive: true,
        maintainAspectRatio: false,
      },
    });
  } else {
    // Chart.js not loaded — fall back to a plain text summary.
    $("scorecard-bar").outerHTML =
      `<pre>${sections.map((s) =>
        `${s}: ${buckets[s].s}/${buckets[s].m}`).join("\n")}</pre>`;
  }

  // ---- 2. topic heatmap -------------------------------------------
  const heatmap = $("topic-heatmap");
  heatmap.innerHTML = "";
  const byTopic = topicBuckets();
  // Render one cell per topic that appeared in the paper.
  // (Topics not represented are skipped — keeps the grid compact.)
  const topicEntries = Object.entries(byTopic).sort(
    (a, b) => parseInt(a[0], 10) - parseInt(b[0], 10),
  );
  for (const [tid, { s, m, answered }] of topicEntries) {
    const cell = document.createElement("div");
    cell.className = "cell";
    cell.textContent = `T${tid}`;
    if (answered === 0) {
      cell.classList.add("unanswered");
      cell.title = `Topic ${tid}: no graded answer`;
      heatmap.appendChild(cell);
      continue;
    }
    const pct = m === 0 ? 0 : s / m;
    // 0 -> red 0.30, 0.5 -> amber 0.40, 1 -> green 0.55. Linear blend.
    const r = Math.round(248 + (63 - 248) * pct);
    const g = Math.round(81 + (185 - 81) * pct);
    const b = Math.round(73 + (80 - 73) * pct);
    cell.style.background = `rgba(${r},${g},${b},${0.20 + pct * 0.35})`;
    cell.title = `Topic ${tid}: ${s}/${m} (${(pct * 100).toFixed(0)}%)`;
    heatmap.appendChild(cell);
  }
}


// Practice-wrong-topics: re-build a paper sampling only the topics
// where the user scored < 50%.
$("practice-wrong-btn").addEventListener("click", async () => {
  const byTopic = topicBuckets();
  const weakTopics = Object.entries(byTopic)
    .filter(([, { s, m, answered }]) => answered > 0 && m > 0 && s / m < 0.5)
    .map(([tid]) => parseInt(tid, 10));
  if (!weakTopics.length) {
    toast("No weak topics — nothing scored < 50%.", false);
    return;
  }
  toast(`Rebuilding paper on weak topics: ${weakTopics.join(", ")}`, false);
  // The current /api/paper takes a single topic filter. Send multiple
  // calls if the user has more than one weak topic; for now restrict
  // to the worst one. (Multi-topic filter is a Phase F enhancement.)
  $("mode-select").value = "practice";
  // Pick the topic with the worst proportion of marks.
  const worst = Object.entries(byTopic)
    .map(([tid, b]) => ({ tid: parseInt(tid, 10), pct: b.s / b.m }))
    .sort((a, b) => a.pct - b.pct)[0];
  state.paper = null;
  state.lastBuildElapsedMs = null;
  $("scorecard").hidden = true;
  $("seed-input").value = "";
  startBuildProgress(`Generating practice paper on Topic ${worst.tid}`);
  // Reuse buildPaper but override topic in the body.
  const resp = await fetch("/api/paper", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      course: state.course,
      mode: "practice",
      topic: worst.tid,
      seed: null,
      profile: selectedProfile(),
    }),
  });
  if (resp.ok) {
    state.paper = await resp.json();
    state.lastBuildElapsedMs = stopBuildProgress();
    state.questions = [
      ...state.paper.mcq, ...state.paper.short, ...state.paper.programming,
    ];
    state.grades = {};
    state.flagged = new Set();
    state.currentIdx = 0;
    $("status").hidden = true;
    toast(`Practice paper ready in ${formatElapsed(state.lastBuildElapsedMs)}.`, false);
    renderHeader();
    renderPalette();
    renderCurrent();
  } else {
    const elapsed = stopBuildProgress();
    const detail = await readApiError(resp);
    setStatus(`<b>Error ${resp.status} after ${formatElapsed(elapsed)}.</b><br>${escHtml(detail)}`, "error");
  }
});


// Print / export-as-PDF: rely on the @media print stylesheet that hides
// header / palette / actions so the printed page is just questions + scorecard.
$("print-btn").addEventListener("click", () => window.print());

$("build-btn").addEventListener("click", buildPaper);
$("course-upload-btn").addEventListener("click", importCourseBundle);
$("course-upload-input").addEventListener("change", (e) => {
  renderUploadFileList(Array.from(e.target.files || []));
});

// Drag-and-drop on the upload panel.
// We listen on both the dropzone (precise target) and the whole import panel
// (forgiving target — users often drop a few pixels past the dropzone).
(function wireDragAndDrop() {
  const input = $("course-upload-input");
  const panel = $("import-panel");
  const zone = $("course-upload-dropzone");
  const status = $("course-upload-status");
  if (!input || !panel || !zone) return;

  function acceptFiles(fileList) {
    if (!fileList || !fileList.length) return;
    const files = Array.from(fileList).filter((f) => {
      const ext = fileExt(f.name);
      return SUPPORTED_UPLOAD_EXTS.includes(ext);
    });
    const rejected = Array.from(fileList).length - files.length;
    if (!files.length) {
      status.textContent = `No supported files in the drop. Allowed: ${SUPPORTED_UPLOAD_EXTS.join(", ")}`;
      status.className = "import-status bad";
      return;
    }
    const dt = new DataTransfer();
    files.forEach((f) => dt.items.add(f));
    input.files = dt.files;
    renderUploadFileList(files);
    if (rejected > 0) {
      status.textContent = `Accepted ${files.length} file${files.length === 1 ? "" : "s"}; skipped ${rejected} unsupported.`;
      status.className = "import-status";
    } else {
      status.textContent = `Ready: ${files.length} file${files.length === 1 ? "" : "s"}. Click "Upload & build course".`;
      status.className = "import-status";
    }
  }

  let dragDepth = 0;
  function onDragEnter(e) {
    if (!e.dataTransfer || !Array.from(e.dataTransfer.types || []).includes("Files")) return;
    e.preventDefault();
    dragDepth += 1;
    panel.classList.add("is-drag-over");
    zone.classList.add("is-drag-over");
  }
  function onDragOver(e) {
    if (!e.dataTransfer || !Array.from(e.dataTransfer.types || []).includes("Files")) return;
    e.preventDefault();                      // required to allow drop
    e.dataTransfer.dropEffect = "copy";
  }
  function onDragLeave() {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) {
      panel.classList.remove("is-drag-over");
      zone.classList.remove("is-drag-over");
    }
  }
  function onDrop(e) {
    e.preventDefault();
    dragDepth = 0;
    panel.classList.remove("is-drag-over");
    zone.classList.remove("is-drag-over");
    acceptFiles(e.dataTransfer && e.dataTransfer.files);
  }

  panel.addEventListener("dragenter", onDragEnter);
  panel.addEventListener("dragover", onDragOver);
  panel.addEventListener("dragleave", onDragLeave);
  panel.addEventListener("drop", onDrop);

  // Outside the panel, suppress the browser's default "open file" behaviour
  // so an off-target drop doesn't navigate away from the app.
  ["dragover", "drop"].forEach((evt) => {
    document.addEventListener(evt, (e) => {
      const inPanel = e.target && e.target.closest && e.target.closest("#import-panel");
      if (!inPanel) e.preventDefault();
    });
  });
})();
$("backend-select").addEventListener("change", (e) => selectProfile(e.target.value));
$("env-reload-btn").addEventListener("click", reloadEnv);
$("filter-flagged").addEventListener("change", (e) => {
  state.filterFlagged = e.target.checked;
  renderPalette();
});

loadProfiles();
loadCourses();
