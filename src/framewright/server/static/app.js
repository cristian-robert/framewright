// Live viewer. It changes nothing in a project: every edit comes from Claude Code. What a person does here is point at things and leave notes.

const $ = (id) => document.getElementById(id);
const still = $("still"), video = $("video"), scroll = $("scroll"), ruler = $("ruler"), tip = $("tip");

const S = {
  projects: [], pid: null, doc: null, sid: null,
  t: 0, sel: null, playing: false, rate: 1,
  point: null, draft: "", auto: false,  // the place clicked in the picture [x, y] 0..1, a note not sent yet, and whether the page itself is moving things
  pps: 40, fitted: true,
  jobs: new Map(), pane: { left: "media", side: "activity" },
  follow: localStorage.getItem("follow") !== "off", fold: localStorage.getItem("fold") !== "off", muted: false,
};

/* ------------------------------------------------------------------ helpers */

function h(tag, props, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "style") for (const [p, q] of Object.entries(v)) el.style.setProperty(p, q);
    else if (k in el && typeof v !== "string") el[k] = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  el.append(...kids.flat(3).filter((x) => x !== null && x !== undefined && x !== false));
  return el;
}

const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const seq = () => S.doc?.sequences[S.sid];
const fps = () => seq()?.fps || 30;
const end = () => seq()?.end || 0;
const frameOf = (t) => Math.round(t * fps());
const lastFrame = () => Math.max(0, frameOf(end()) - 1);
const api = (path) => `/api/projects/${encodeURIComponent(S.pid)}${path}`;
const sum = (n, one, many = one + "s") => `${n} ${n === 1 ? one : many}`;

function timecode(t) {
  const f = fps(), base = Math.round(f), n = Math.max(0, frameOf(t));
  const p = (x) => String(x).padStart(2, "0");
  const s = Math.floor(n / base);
  return `${p(Math.floor(s / 3600))}:${p(Math.floor(s / 60) % 60)}:${p(s % 60)}:${p(n % base)}`;
}
function clock(t) {
  const m = Math.floor(t / 60), s = t - m * 60;
  return `${m}:${s < 10 ? "0" : ""}${Number.isInteger(+s.toFixed(2)) ? s.toFixed(0) : s.toFixed(2).replace(/0$/, "")}`;
}
const secs = (d) => `${+d.toFixed(2)} s`;
function size(b) {
  return b > 1e9 ? `${(b / 1e9).toFixed(2)} GB` : b > 1e6 ? `${(b / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(b / 1e3))} KB`;
}
const day = new Intl.DateTimeFormat(undefined, { weekday: "long", day: "numeric", month: "long" });
const hour = new Intl.DateTimeFormat(undefined, { hour: "2-digit", minute: "2-digit" });
const both = new Intl.DateTimeFormat(undefined, { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });

async function get(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    const d = await r.json().catch(() => ({}));
    throw new Error(d.error || `The server answered ${r.status}`);
  }
  return r.json();
}

/* ------------------------------------------------------------------ clips in words */

const KIND = {
  video: ["Video", "footage"], sequence: ["Nested sequence", "footage"], html: ["Web page", "footage"], image: ["Picture", "still"], svg: ["Drawing", "still"],
  text: ["Text", "text"], captions: ["Captions", "captions"], shape: ["Shape", "graphics"], chart: ["Chart", "graphics"], slide: ["Slide", "text"], compare: ["Before and after", "footage"], solid: ["Colour", "graphics"], gradient: ["Gradient", "graphics"],
  generator: ["Generator", "graphics"], adjustment: ["Adjustment layer", "effect"], null: ["Null", "effect"], audio: ["Sound", "audio"],
};
function clipName(c) {
  if (c.kind === "text") return (c.text?.text || "Empty text").replace(/\s+/g, " ");
  if (c.asset) return c.name || S.doc.assets[c.asset]?.name || c.asset;
  if (c.sequence) return c.name || S.doc.sequences[c.sequence]?.name || c.sequence;
  if (c.kind === "captions") return c.name || "Captions";
  return c.name || KIND[c.kind]?.[0] || c.kind;
}
const allClips = (s = seq()) => (s ? s.tracks.flatMap((t) => t.clips) : []);
const findClip = (id) => allClips().find((c) => c.id === id);

function clipFacts(c) {
  const out = [`${KIND[c.kind]?.[0] || c.kind}, ${clock(c.start)} to ${clock(c.start + c.duration)} (${secs(c.duration)})`];
  if (c.asset && c.name && S.doc.assets[c.asset]) out.push(`From ${S.doc.assets[c.asset].name}`);
  const r = c.retime || {};
  if (r.freeze != null) out.push("Frozen frame");
  else if (r.ramp || r.remap) out.push("Speed ramp");
  else if (r.speed && r.speed !== 1) out.push(`Speed ${+r.speed.toFixed(3)}×`);
  if (r.reverse) out.push("Reversed");
  if (c.effects?.length) out.push(`Effects: ${c.effects.map((e) => plain(e.type) + (e.enabled === false ? " (off)" : "")).join(", ")}`);
  if (c.masks?.length) out.push(sum(c.masks.length, "mask"));
  if (c.blend && c.blend !== "normal") out.push(`Blend: ${plain(c.blend)}`);
  if (c.captions) out.push(`Caption style: ${plain(c.captions.style)}`);
  if (c.audio?.mute) out.push("Sound off");
  if (c.group) { const n = allClips().filter((q) => q.group === c.group).length; if (n > 1) out.push(`Moves with ${sum(n - 1, "other clip")}`); }
  if (c.enabled === false) out.push("Turned off");
  if (c.note) out.push(c.note);
  return out;
}
const plain = (s) => String(s).replace(/[_-]+/g, " ");

/* ------------------------------------------------------------------ loading and live updates */

async function loadProjects() {
  S.projects = await get("/api/projects");
  if (!S.pid) renderHome();
}

let loading = 0;
async function loadProject(pid, { live = false } = {}) {
  const mine = ++loading;
  const doc = await get(`/api/projects/${encodeURIComponent(pid)}`);
  if (mine !== loading) return;
  const before = live && S.doc?.id === doc.id ? S.doc : null;
  S.doc = doc;
  if (!doc.sequences[S.sid]) S.sid = doc.sequences[doc.active] ? doc.active : Object.keys(doc.sequences)[0];
  S.jobs = new Map(doc.jobs.map((j) => [j.job, { ...S.jobs.get(j.job), ...j }]));
  const news = before && before.rev !== doc.rev ? whatChanged(before, doc) : null;
  if (news && S.follow && !S.playing && !S.point && !S.draft) {  // never pull the picture away from someone who is pointing at it or writing about it
    if (!news.clips.has(S.sid) && news.clips.size) S.sid = [...news.clips.keys()][0];
    const hit = firstChange(news);
    if (hit) S.t = Math.floor((hit.start + hit.duration / 2) * fps()) / fps();
  }
  S.t = clamp(S.t, 0, lastFrame() / fps());
  if (S.sel && !findClip(S.sel)) S.sel = null;
  S.auto = true;  // the edit moved the playhead, not the person
  render(news);
  S.auto = false;
}

function whatChanged(a, b) {
  const clips = new Map();
  let added = 0, changed = 0, removed = 0;
  for (const s of Object.values(b.sequences)) {
    const old = new Map(allClips(a.sequences[s.id]).map((c) => [c.id, JSON.stringify(c)]));
    const ids = new Set();
    for (const c of allClips(s)) {
      const was = old.get(c.id);
      if (was === undefined) added++, ids.add(c.id);
      else if (was !== JSON.stringify(c)) changed++, ids.add(c.id);
      old.delete(c.id);
    }
    removed += old.size;
    if (ids.size) clips.set(s.id, ids);
  }
  return { clips, added, changed, removed, label: b.history.at(-1)?.label };
}
function firstChange(news) {
  const ids = news.clips.get(S.sid);
  if (!ids) return null;
  const list = allClips().filter((c) => ids.has(c.id)).sort((x, y) => x.start - y.start);
  return list.find((c) => c.kind !== "captions" && c.kind !== "audio") || list[0];
}

let events, reload;
function listen() {
  events?.close();
  events = new EventSource("/api/events");
  events.onopen = () => {
    link(true);
    loadProjects().catch(() => {});
    if (S.pid) loadProject(S.pid, { live: true }).catch(fail);
  };
  events.onerror = () => link(false);
  events.onmessage = (m) => {
    const ev = JSON.parse(m.data);
    if (ev.type === "projects") loadProjects().catch(() => {});
    if (ev.type === "project") {
      loadProjects().catch(() => {});
      if (ev.project === S.pid) { clearTimeout(reload); reload = setTimeout(() => loadProject(S.pid, { live: true }).catch(fail), 80); }
    }
    if (ev.type === "notes" && ev.project === S.pid) loadNotes();
    if (ev.type === "job" && (ev.project === S.pid || S.jobs.has(ev.job))) {
      S.jobs.set(ev.job, { ...S.jobs.get(ev.job), ...ev });
      previewJob(ev);
      if (ev.status === "done" && ev.kind !== "preview" && S.pid) loadProject(S.pid, { live: true }).catch(fail);
      renderActivity();
    }
    if (ev.type === "progress" && S.jobs.has(ev.job)) {
      const j = Object.assign(S.jobs.get(ev.job), { progress: ev.progress, message: ev.message });
      previewJob(j);
      const bar = document.querySelector(`[data-job="${CSS.escape(ev.job)}"]`);
      if (bar) { bar.querySelector("progress").value = j.progress; bar.querySelector(".pct").textContent = percent(j); }
      else renderActivity();
    }
  };
}
/** A daemon that is shutting down keeps old event streams open but silent, so ask who is answering now. */
let server = null;
async function pulse() {
  try {
    const d = await get("/api/health", { signal: AbortSignal.timeout(8000) });
    if ((server && d.pid !== server) || events.readyState === EventSource.CLOSED) listen();
    server = d.pid;
  } catch { link(false); server = -1; }
  setTimeout(pulse, 4000);
}
function link(ok) {
  $("link").textContent = ok ? "Live" : "Reconnecting";
  $("link").dataset.state = ok ? "on" : "off";
  $("link").title = ok ? "Edits appear here as they happen" : "Framewright is not answering. It starts again when Claude Code uses it.";
}

function fail(e) {
  if (e instanceof TypeError) return link(false);  // the network, not the project
  $("home").hidden = $("work").hidden = true;
  $("problem").hidden = false;
  $("problem-title").textContent = "This project can't be opened";
  $("problem-text").textContent = e.message.split("Hint:")[0].trim() + ".";
}

/* ------------------------------------------------------------------ address: #/p/<project>/<sequence> */

function route() {
  const [, p, pid, sid] = location.hash.split("/").map(decodeURIComponent);
  stop();
  $("problem").hidden = true;
  hideTip();
  if (p === "p" && pid) {
    const same = S.pid === pid && S.doc;
    S.pid = pid;
    if (sid) S.sid = sid;
    $("home").hidden = true;
    $("work").hidden = false;
    S.point = null;
    if (same) { S.t = clamp(S.t, 0, lastFrame() / fps()); S.sel = null; S.fitted = true; render(); }
    else { Object.assign(S, { doc: null, t: 0, sel: null, draft: "", fitted: true, sid: sid || null }); clearPicture(); loadProject(pid).catch(fail); }
  } else {
    Object.assign(S, { pid: null, doc: null, sid: null });
    $("work").hidden = true;
    $("home").hidden = false;
    for (const id of ["crumb"]) $(id).hidden = true;
    $("seqs").replaceChildren();
    $("format").textContent = "";
    document.title = "Framewright";
    renderHome();
    loadProjects().catch(() => link(false));
  }
}
const go = (sid) => { location.hash = `#/p/${encodeURIComponent(S.pid)}/${encodeURIComponent(sid)}`; };

/* ------------------------------------------------------------------ project list */

const posters = new IntersectionObserver((es) => {
  for (const e of es) if (e.isIntersecting) { posters.unobserve(e.target); queue.push(e.target); pump(); }
}, { rootMargin: "200px" });
const queue = [];
let pumping = false;
async function pump() {  // one at a time: each poster is a real render
  if (pumping) return;
  pumping = true;
  while (queue.length) {
    const box = queue.shift();
    if (!box.isConnected) continue;
    await new Promise((done) => {
      const img = h("img", { alt: "", src: box.dataset.src });
      img.onload = () => { box.replaceChildren(img); done(); };
      img.onerror = () => { box.textContent = box.dataset.none || "No picture"; done(); };
    });
  }
  pumping = false;
}

function renderHome() {
  const box = $("projects");
  if (!S.projects.length) {
    box.replaceChildren(h("li", { class: "empty" }, h("p", {}, "No projects yet. Ask Claude Code to start one, for example: “Make a one-minute film from the clips in ~/Movies/Porto”. It shows up here by itself.")));
    return;
  }
  const known = new Map([...box.querySelectorAll("li[data-id]")].map((li) => [li.dataset.id + li.dataset.at, li]));
  box.replaceChildren(...S.projects.map((p) => {
    const old = known.get(p.id + p.modified);
    if (old) return old;
    const poster = h("div", { class: "poster", "data-src": `/api/projects/${encodeURIComponent(p.id)}/frame?t=2&w=384`, "data-none": "Empty timeline" });
    posters.observe(poster);
    return h("li", { "data-id": p.id, "data-at": p.modified }, h("a", { href: `#/p/${encodeURIComponent(p.id)}` },
      poster,
      h("div", {}, h("h3", {}, p.name), h("p", { class: "sub" }, p.kind === "photo" ? "Photo" : "Video")),
      h("time", { datetime: p.modified }, both.format(new Date(p.modified)))));
  }));
}

/* ------------------------------------------------------------------ drawing the page */

function render(news) {
  const s = seq();
  if (!s) return;
  document.title = `${S.doc.name}, Framewright`;
  $("crumb").hidden = false;
  $("project-name").textContent = S.doc.name;
  $("format").textContent = `${s.width} × ${s.height}, ${+s.fps.toFixed(3)} fps`;
  renderSequences();
  arrange();
  layoutPicture();
  renderTimeline();
  if (news) announce(news);
  seek(S.t, { force: true });
}

function renderSequences() {
  const list = Object.values(S.doc.sequences), box = $("seqs");
  if (list.length < 2) return box.replaceChildren();
  if (list.length > 4) {
    const pick = h("select", { "aria-label": "Sequence", onchange: (e) => go(e.target.value) }, list.map((s) => h("option", { value: s.id, selected: s.id === S.sid }, s.name)));
    return box.replaceChildren(pick);
  }
  box.replaceChildren(...list.map((s) => h("button", { type: "button", "aria-pressed": String(s.id === S.sid), onclick: () => go(s.id) }, s.name)));
}

const PANES = {
  clip: ["Clip", renderClip], notes: ["Notes", renderNotes], activity: ["Activity", renderHistory], media: ["Media", renderMedia], exports: ["Exports", renderExports],
};
const narrow = matchMedia("(max-width: 1239px)");
narrow.addEventListener("change", () => S.doc && arrange());

function arrange() {
  const left = narrow.matches ? [] : ["media", "exports"];
  const side = narrow.matches ? ["clip", "notes", "activity", "media", "exports"] : ["clip", "notes", "activity"];
  if (!side.includes(S.pane.side)) S.pane.side = "activity";
  panel($("left"), "left", left);
  panel($("side"), "side", side);
}
function panel(root, slot, ids) {
  if (!ids.length) return root.replaceChildren();
  const counts = { media: Object.keys(S.doc.assets).length, exports: S.doc.exports.length, notes: openNotes().length };
  const typing = document.activeElement?.id === "note-text" ? [$("note-text").selectionStart, $("note-text").selectionEnd] : null;
  const now = S.pane[slot];
  const old = root.querySelector(".pane"), top = old?.dataset.pane === now ? old.scrollTop : 0;
  const pane = h("div", { class: "pane", role: "tabpanel", id: `pane-${slot}`, "aria-labelledby": `tab-${now}`, "data-pane": now, tabindex: "0" });
  const tabs = h("div", { class: "tabs", role: "tablist", onkeydown: (e) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!step) return;
    e.stopPropagation(); e.preventDefault();
    S.pane[slot] = ids[(ids.indexOf(now) + step + ids.length) % ids.length];
    panel(root, slot, ids);
    $(`tab-${S.pane[slot]}`).focus();
  } }, ids.map((id) => h("button", {
    type: "button", role: "tab", id: `tab-${id}`, "aria-selected": String(id === now), "aria-controls": `pane-${slot}`, tabindex: id === now ? "0" : "-1",
    onclick: () => { S.pane[slot] = id; panel(root, slot, ids); $(`tab-${id}`).focus(); },
  }, PANES[id][0], counts[id] ? h("span", { class: "n" }, counts[id]) : null)));
  const kept = old?.dataset.pane === now && document.activeElement?.closest(".tabs") === root.querySelector(".tabs") ? document.activeElement.id : null;
  root.replaceChildren(tabs, pane);
  PANES[now][1](pane);
  pane.scrollTop = top;
  if (kept) $(kept)?.focus();
  if (typing && $("note-text")) { $("note-text").focus({ preventScroll: true }); $("note-text").setSelectionRange(...typing); }
}
const paneFor = (id) => document.querySelector(`.pane[data-pane="${id}"]`);

/* ------------------------------------------------------------------ media and exports */

const RATIO = (a) => (a.width ? `${a.width} × ${a.height}` : "");
function renderMedia(box) {
  const list = Object.values(S.doc.assets);
  if (!list.length) return box.replaceChildren(h("p", { class: "empty" }, "No media in this project yet."));
  const uses = {};
  for (const s of Object.values(S.doc.sequences)) for (const c of allClips(s)) if (c.asset) uses[c.asset] = (uses[c.asset] || 0) + 1;
  const old = new Map([...box.querySelectorAll(".thumb")].map((t) => [t.dataset.id, t]));
  box.replaceChildren(h("ul", { class: "assets" }, list.map((a) => {
    const facts = [RATIO(a), a.fps ? `${+a.fps.toFixed(2)} fps` : ""].filter(Boolean).join(", ") || label(a.kind);
    const use = uses[a.id] ? `used ${uses[a.id] === 1 ? "once" : `${uses[a.id]} times`}` : "not used";
    let pic = old.get(a.id);
    if (!pic) {
      pic = h("div", { class: "thumb", "data-id": a.id, "data-kind": a.kind }, plain(a.kind));
      if (["video", "image", "audio", "svg", "matte", "psd"].includes(a.kind)) {
        pic.dataset.src = api(`/thumb/${a.id}`);
        pic.dataset.none = plain(a.kind);
        posters.observe(pic);
      }
    }
    return h("li", { title: a.path }, pic, h("div", {}, h("p", { class: "name" }, a.name), h("p", { class: "meta" }, facts), h("p", { class: "meta" }, a.duration ? `${clock(Math.round(a.duration))}, ${use}` : tidyLabel(use))));
  })));
}

function renderExports(box) {
  if (!S.doc.exports.length) return box.replaceChildren(h("p", { class: "empty" }, "Nothing exported yet. Finished files are listed here and can be played."));
  const open = box.querySelector("[data-open]")?.dataset.open;
  box.replaceChildren(h("ul", { class: "files" }, S.doc.exports.map((f) => {
    const url = api(`/files/exports/${encodeURIComponent(f.name)}`);
    const li = h("li", {});
    const show = () => {
      const player = playerFor(f.name, url);
      if (!player) return window.open(url, "_blank");
      if (li.dataset.open) { delete li.dataset.open; li.lastElementChild.remove(); return; }
      stop();
      li.dataset.open = f.name;
      li.append(player);
    };
    li.append(h("div", { class: "line" }, h("button", { type: "button", class: "name", onclick: show, title: `Show ${f.name}` }, f.name), h("a", { href: url, download: f.name }, "Save")),
      h("p", { class: "meta" }, `${size(f.size)}, ${both.format(new Date(f.at * 1000))}`));
    if (open === f.name) show();
    return li;
  })));
}
function playerFor(name, url) {
  const ext = name.split(".").pop().toLowerCase();
  if (["mp4", "mov", "webm", "m4v"].includes(ext)) return h("video", { src: url, controls: true, preload: "metadata" });
  if (["m4a", "mp3", "wav", "aac", "flac"].includes(ext)) return h("audio", { src: url, controls: true });
  if (["png", "jpg", "jpeg", "gif", "webp", "avif", "svg"].includes(ext)) return h("img", { src: url, alt: name });
  return null;
}

/* ------------------------------------------------------------------ activity */

const jobName = (j) => { const s = j.title || plain(j.kind); return s.charAt(0).toUpperCase() + s.slice(1); };
const percent = (j) => (j.status === "queued" ? "Waiting" : `${Math.round((j.progress || 0) * 100)}%`);
function renderActivity() { const p = paneFor("activity"); if (p) renderHistory(p); }
function renderHistory(box) {
  const jobs = [...S.jobs.values()].filter((j) => j.kind !== "preview" && ["queued", "running", "failed"].includes(j.status)).reverse();
  const out = [];
  if (jobs.length) {
    out.push(h("h3", {}, "Working on"), h("ul", { class: "jobs" }, jobs.slice(0, 6).map((j) => h("li", { "data-job": j.job },
      h("div", { class: "line" }, h("span", { class: "name" }, jobName(j)), h("span", { class: j.status === "failed" ? "failed" : "pct" }, j.status === "failed" ? "Failed" : percent(j))),
      j.status === "failed" ? h("p", { class: "meta" }, j.error) : [h("progress", { max: "1", value: String(j.progress || 0), "aria-label": `Progress: ${jobName(j)}` }), j.message && !(j.status === "running" && j.message.startsWith("waiting")) ? h("p", { class: "meta" }, j.message) : null]))));
  }
  out.push(...lastChange());
  const edits = [...S.doc.history].reverse();
  out.push(h("h3", {}, "Edits"));
  if (!edits.length) out.push(h("p", { class: "empty" }, "No edits yet. Each change Claude makes is listed here."));
  else {
    const items = [];
    let last = "";
    edits.forEach((e, i) => {
      const at = new Date(e.at), d = day.format(at);
      if (d !== last) items.push(h("li", { class: "day" }, d));
      last = d;
      items.push(h("li", {}, h("time", { datetime: e.at }, hour.format(at)), h("p", { class: i === 0 ? "now" : null }, tidyLabel(e.label))));
    });
    out.push(h("ul", { class: "history" }, items));
  }
  box.replaceChildren(...out);
}
function tidyLabel(s) { const t = plain(s).replace("1 file(s)", "1 file").replace("file(s)", "files"); return t.charAt(0).toUpperCase() + t.slice(1); }

/** The latest edit, also after a reload: which clips it touched and what about them. */
const changedIds = () => { const q = S.doc.last?.sequences[S.sid]; return q ? [...q.added, ...Object.keys(q.changed)] : []; };
const FIELD = { start: "moved", duration: "length", transform: "position or size", src_in: "source", retime: "speed", chart: "numbers or look", compare: "sides", text: "words or style", audio: "sound", anim_in: "arrival", anim_out: "exit" };
function lastChange() {
  const last = S.doc.last;
  if (!last || !Object.keys(last.sequences).length) return [];
  const rows = [];
  for (const [sid, q] of Object.entries(last.sequences)) {
    const s = S.doc.sequences[sid];
    if (!s) continue;
    const list = allClips(s).filter((c) => q.added.includes(c.id) || q.changed[c.id]).sort((a, b) => a.start - b.start);
    if (Object.keys(last.sequences).length > 1) rows.push(h("li", { class: "in" }, s.name));
    rows.push(...list.slice(0, 8).map((c) => h("li", {}, h("button", { type: "button", onclick: () => jump(sid, c) }, h("span", { class: "name" }, clipName(c)),
      h("span", { class: "kind" }, q.added.includes(c.id) ? "new" : q.changed[c.id].map((k) => FIELD[k] || plain(k)).slice(0, 3).join(", "))))));
    if (list.length > 8) rows.push(h("li", { class: "meta" }, `and ${list.length - 8} more`));
    if (q.removed) rows.push(h("li", { class: "meta" }, `${sum(q.removed, "clip")} removed`));
  }
  return [h("h3", {}, "Changed last"), h("p", { class: "meta" }, `${tidyLabel(last.label)}, ${hour.format(new Date(last.at))}`), h("ul", { class: "latest-list" }, rows)];
}
function jump(sid, c) {
  const then = () => { select(c.id); seek(KIND[c.kind]?.[1] === "footage" ? c.start : c.start + c.duration / 2); };
  if (sid === S.sid) return then();
  S.sid = sid; S.t = 0; S.point = null;
  history.replaceState(null, "", `#/p/${encodeURIComponent(S.pid)}/${encodeURIComponent(sid)}`);
  render(); then();
}

/* ------------------------------------------------------------------ pointing and notes */

const openNotes = () => (S.doc?.remarks || []).filter((n) => n.state === "open");
const post = (body) => get(api("/point"), { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
const spotNow = () => ({ sequence: S.sid, t: S.t, clip: S.sel, point: S.point });
/** Where a note belongs now: it goes along when its clip was moved. */
function noteTime(n) {
  const c = n.clip && allClips(S.doc.sequences[n.sequence]).find((q) => q.id === n.clip);
  const t = c && n.in_clip !== undefined ? c.start + n.in_clip : n.t;
  return c && (t < c.start || t >= c.start + c.duration) ? c.start : t;
}

let telling;
/** Let Claude Code know what is selected, so that "this one" means something. Only what the person did counts, not what an edit moved. */
function tell() {
  if (S.auto || !S.doc) return;
  clearTimeout(telling);
  telling = setTimeout(() => S.doc && post({ do: "look", ...spotNow() }).catch(() => {}), 350);
}
async function pointAt(x, y) {
  if (!seq() || end() <= 0) return;
  const at = S.t, place = [clamp(x, 0, 1), clamp(y, 0, 1)];
  S.point = place;
  drawPins();
  S.pane.side = "notes";
  arrange();
  const d = await get(`${api("/at")}?s=${encodeURIComponent(S.sid)}&t=${S.t.toFixed(4)}&x=${place[0].toFixed(4)}&y=${place[1].toFixed(4)}`).catch(() => null);
  if (S.point !== place || S.t !== at) return;
  select(d?.clips[0] || null, { here: true });
}
function compose() { S.pane.side = "notes"; arrange(); $("note-text")?.focus(); }
async function loadNotes() {
  const list = await get(api("/notes")).catch(() => null);
  if (!list || !S.doc) return;
  S.doc.remarks = list;
  arrange(); drawPins();
  if (seq()) renderTimeline();
}
async function send(e) {
  e.preventDefault();
  const text = S.draft.trim();
  if (!text) return $("note-text").focus();
  try {
    const n = await post({ do: "add", text, ...spotNow() });
    S.draft = "";
    S.doc.remarks = [...(S.doc.remarks || []).filter((q) => q.id !== n.id), n];
    S.point = null;
    arrange(); drawPins(); renderTimeline();
  } catch (err) { $("note-error").textContent = err.message.split("Hint:")[0].trim(); }
}
function visit(n) {
  if (n.sequence !== S.sid) {
    if (!S.doc.sequences[n.sequence]) return;
    S.sid = n.sequence; S.t = 0;
    history.replaceState(null, "", `#/p/${encodeURIComponent(S.pid)}/${encodeURIComponent(n.sequence)}`);
    render();
  }
  if (S.playing) stop();
  S.pane.side = "notes";
  select(n.clip && findClip(n.clip) ? n.clip : null);
  seek(noteTime(n));
  S.point = null;
  drawPins();
}
function renderNotes(box) {
  const c = S.sel && findClip(S.sel);
  const about = h("p", { class: "about" }, c ? [h("b", {}, clipName(c)), ` at ${timecode(S.t)}`] : S.point ? ["This place", ` at ${timecode(S.t)}`] : ["This moment, ", timecode(S.t)]);
  const area = h("textarea", { id: "note-text", rows: "3", placeholder: "What should change here?", "aria-label": "Note for Claude Code", oninput: (e) => { S.draft = e.target.value; }, onkeydown: (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) send(e); if (e.key === "Escape") { e.stopPropagation(); e.target.blur(); } } });
  area.value = S.draft;
  const all = [...(S.doc.remarks || [])].reverse(), open = all.filter((n) => n.state === "open"), done = all.filter((n) => n.state !== "open");
  const item = (n) => {
    const s = S.doc.sequences[n.sequence], q = n.clip && s && allClips(s).find((k) => k.id === n.clip);
    const where = [s ? timecode(noteTime(n)) : "Removed sequence", q ? clipName(q) : n.clip ? "clip removed since" : null, s && n.sequence !== S.sid ? s.name : null].filter(Boolean).join(", ");
    return h("li", { class: n.state }, h("button", { type: "button", class: "go", onclick: () => visit(n) }, h("span", { class: "words" }, n.text), h("span", { class: "meta" }, where)),
      n.reply ? h("p", { class: "reply" }, n.reply) : null,
      h("div", { class: "acts" }, h("button", { type: "button", onclick: () => post({ do: "change", id: n.id, state: n.state === "open" ? "done" : "open" }).catch(fail) }, n.state === "open" ? "Mark as done" : "Open again"),
        h("button", { type: "button", onclick: () => post({ do: "remove", id: n.id }).catch(fail), "aria-label": `Delete the note: ${n.text}` }, "Delete")));
  };
  box.replaceChildren(
    h("form", { class: "compose", onsubmit: send }, about, area, h("div", { class: "acts" }, h("button", { type: "submit", class: "btn small" }, "Leave note"), h("p", { class: "error", id: "note-error", role: "alert" }))),
    h("p", { class: "meta hint" }, open.length ? "In the chat, say “look at my notes”." : "Click on the picture or select a clip, then write. Claude Code also sees what you have selected when you say “this one”."),
    ...(open.length ? [h("h3", {}, "Open"), h("ul", { class: "notes" }, open.map(item))] : []),
    ...(done.length ? [h("h3", {}, "Done"), h("ul", { class: "notes" }, done.slice(0, 30).map(item))] : []));
}
/** Rings on the picture: the place just clicked, and notes left at this moment. */
function drawPins() {
  if (!S.doc || !seq()) return $("pins").replaceChildren();
  const near = S.playing ? [] : openNotes().filter((n) => n.sequence === S.sid && n.point && Math.abs(noteTime(n) - S.t) < 0.5);
  const ring = (p, props, ...kids) => h("button", { type: "button", ...props, class: `pin ${props.class || ""}`, style: { left: `${p[0] * 100}%`, top: `${p[1] * 100}%` } }, ...kids);
  $("pins").replaceChildren(
    ...near.map((n) => hint(ring(n.point, { "aria-label": `Note: ${n.text}`, onclick: (e) => { e.stopPropagation(); visit(n); } }), () => [n.text, "Your note"])),
    ...(S.point ? [ring(S.point, { class: "now", "aria-label": "The place you point at", onclick: (e) => { e.stopPropagation(); compose(); } })] : []));
}

/* ------------------------------------------------------------------ clip inspector */

const LABEL = {
  src_in: "Source in", anim_in: "Arrives with", anim_out: "Leaves with", anim_loop: "Keeps moving", retime: "Speed and time", transform: "Position", transition_in: "Transition in",
  transition_out: "Transition out", gain_db: "Volume (dB)", rotate_x: "Tilt", rotate_y: "Turn", x: "X", y: "Y", z: "Depth", w: "Width", h: "Height", sw: "Width", d: "Path", fx: "Sound effects",
  max_width: "Wrap at", dx: "Offset X", dy: "Offset Y", pad_x: "Padding X", pad_y: "Padding Y", anchor: "Pivot", motion_blur: "Motion blur",
};
const label = (k) => LABEL[k] || (plain(k).charAt(0).toUpperCase() + plain(k).slice(1));
const HIDE = new Set(["id", "track", "end", "kind", "name", "start", "duration", "note", "group", "asset", "sequence", "ok"]);
let inspecting = 0;

async function renderClip(box) {
  const c = S.sel && findClip(S.sel);
  if (!c) return box.replaceChildren(h("p", { class: "empty" }, "Select a clip in the timeline to see its settings. Only what differs from the default is listed."));
  const track = seq().tracks.find((t) => t.clips.includes(c));
  const head = [
    h("h3", { class: "clip-title" }, clipName(c)),
    h("p", { class: "clip-sub" }, `${KIND[c.kind]?.[0] || c.kind} on track ${track.name || track.id}, `, h("code", {}, c.id)),
    c.note ? h("p", { class: "note" }, c.note) : null,
    h("button", { type: "button", class: "ghost", onclick: () => compose() }, "Leave a note about this"),
    h("div", { class: "group" }, h("h3", {}, "Time"), h("dl", { class: "set" },
      row("Start", timecode(c.start)), row("End", timecode(c.start + c.duration)), row("Length", secs(c.duration)),
      c.asset ? row("File", S.doc.assets[c.asset]?.name || c.asset) : null,
      c.asset && ["video", "audio"].includes(c.kind) ? row("Source in", secs(c.src_in || 0)) : null)),
  ];
  const family = c.group ? allClips().filter((q) => q.group === c.group) : [];
  if (family.length > 1) head.push(h("div", { class: "group parts" }, h("h3", {}, "Parts of this title"), family.map((q) => h("button", { type: "button", "aria-current": String(q === c), onclick: () => select(q.id) },
    h("span", { class: "name" }, clipName(q)), h("span", { class: "kind" }, KIND[q.kind]?.[0] || q.kind)))));
  const mine = ++inspecting;
  box.replaceChildren(...head.filter(Boolean));
  let d;
  try {
    const r = await get("/api/call", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ tool: "project_get", args: { project: S.pid, sequence: S.sid, clip: c.id } }) });
    d = r.ok ? JSON.parse(r.content[0].text) : null;
  } catch { d = null; }
  if (mine !== inspecting || !box.isConnected) return;
  if (!d) return box.append(h("p", { class: "empty" }, "The settings could not be read. Select the clip again to retry."));
  const simple = [], groups = [];
  for (const [k, v] of Object.entries(d)) {
    if (HIDE.has(k) || k === "src_in") continue;
    if (k === "effects" || k === "masks") groups.push(...v.map((e) => section(`${k === "effects" ? "Effect" : "Mask"}: ${plain(e.type)}`, { ...e.params, ...omit(e, ["id", "type", "params"]) }, c, e.enabled === false)));
    else if (v && typeof v === "object" && !Array.isArray(v) && !moving(v)) groups.push(section(label(k) + (v.type && k !== "gradient" ? `: ${plain(v.type)}` : ""), k.startsWith("anim") || k.startsWith("transition") ? { ...omit(v, ["type", "params"]), ...v.params } : v, c));
    else simple.push(value(k, v, c));
  }
  if (simple.length) box.append(h("div", { class: "group" }, h("h3", {}, "Clip"), h("dl", { class: "set" }, simple)));
  box.append(...groups);
  if (!simple.length && !groups.length) box.append(h("p", { class: "empty" }, "Everything else is at its default."));
}
const omit = (o, ks) => Object.fromEntries(Object.entries(o).filter(([k]) => !ks.includes(k)));
const row = (k, v) => [h("dt", {}, k), h("dd", {}, v)];
const moving = (v) => v && typeof v === "object" && ("kf" in v || "expr" in v);
const isColour = (v) => typeof v === "string" && /^#([0-9a-f]{3,4}|[0-9a-f]{6}|[0-9a-f]{8})$/i.test(v);
function section(title, obj, c, off) {
  const entries = Object.entries(obj).filter(([k]) => k !== "id");
  return h("div", { class: "group" }, h("h3", {}, title, off ? h("span", { class: "kind" }, " (off)") : null),
    entries.length ? h("dl", { class: "set" }, entries.map(([k, v]) => value(k, v, c))) : h("p", { class: "off" }, "Default settings"));
}
function value(k, v, c) {
  if (moving(v)) return [h("dt", {}, label(k)), h("dd", {}, movement(v, c))];
  if (isColour(v)) return row(label(k), [h("span", { class: "swatch", style: { background: v } }), v]);
  if (typeof v === "boolean") return row(label(k), v ? "Yes" : "No");
  if (typeof v === "number") return row(label(k), String(+v.toFixed(3)));
  if (v === null) return row(label(k), "None");
  if (Array.isArray(v)) {
    if (!v.length) return null;
    if (k === "words" || k === "cues") { const s = v.map((q) => q.text).join(" "); return row(label(k), `${v.length}: “${s.length > 220 ? s.slice(0, 220) + "…" : s}”`); }
    if (v.every(isColour)) return row(label(k), v.map((q) => h("span", { class: "swatch", style: { background: q }, title: q })));
    if (v.every((q) => typeof q === "number")) return row(label(k), v.map((q) => +q.toFixed(3)).join(", "));
    if (v.every((q) => typeof q === "string")) return row(label(k), v.join(", "));
    if (v.every((q) => q && typeof q === "object" && !Array.isArray(q))) return v.map((q, i) => [h("dt", {}, v.length > 1 ? `${label(k)} ${i + 1}` : label(k)), h("dd", { class: "sub" }, h("dl", { class: "set" }, Object.entries(q).filter(([n]) => n !== "id").map(([n, x]) => value(n, x, c))))]);
    return row(label(k), h("code", {}, JSON.stringify(v).slice(0, 160)));
  }
  if (typeof v === "object") return [h("dt", {}, label(k)), h("dd", { class: "sub" }, h("dl", { class: "set" }, Object.entries(v).map(([n, x]) => value(n, x, c))))];
  const s = String(v);
  return row(label(k), k === "d" || k === "code" || k === "path" ? h("code", {}, s.slice(0, 120) + (s.length > 120 ? "…" : "")) : S.doc.assets[s]?.name || s);
}
function movement(v, c) {
  if ("expr" in v) return h("code", {}, v.expr);
  const ks = v.kf, nums = ks.map((q) => (Array.isArray(q.v) ? q.v[0] : parseFloat(q.v)));
  const text = `${sum(ks.length, "keyframe")}, ${short(ks[0].v)} to ${short(ks.at(-1).v)}`;
  const lo = Math.min(...nums), hi = Math.max(...nums);
  if (nums.some(Number.isNaN) || hi === lo) return text;
  const y = (n) => 24 - (22 * (n - lo)) / (hi - lo), x = (t) => (100 * clamp(t, 0, c.duration)) / c.duration;
  const d = `M0 ${y(nums[0])}` + ks.map((q, i) => (i && ks[i - 1].ease === "hold" ? ` L${x(q.t)} ${y(nums[i - 1])}` : "") + ` L${x(q.t)} ${y(nums[i])}`).join("") + ` L100 ${y(nums.at(-1))}`;
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 100 26"); svg.setAttribute("preserveAspectRatio", "none"); svg.setAttribute("class", "curve"); svg.setAttribute("aria-hidden", "true");
  svg.innerHTML = `<path d="${d}"/>`;
  return [svg, text];
}
const short = (v) => (typeof v === "number" ? String(+v.toFixed(2)) : Array.isArray(v) ? v.map((q) => (typeof q === "number" ? +q.toFixed(2) : q)).join(", ") : String(v));

/* ------------------------------------------------------------------ timeline */

function renderTimeline() {
  const s = seq(), grid = $("grid");
  const pictures = s.tracks.filter((t) => t.type === "video").reverse(), sounds = s.tracks.filter((t) => t.type === "audio");
  const solo = s.tracks.some((t) => t.solo);
  const titles = titleBlocks(), inTitle = new Set(titles.flatMap((b) => b.clips.map((c) => c.id)));
  const rows = [];
  let placed = !titles.length;
  for (const t of pictures) {
    const own = t.clips.filter((c) => !inTitle.has(c.id));
    if (!placed && own.length < t.clips.length) { rows.push(...lanes(titles)); placed = true; }
    // Rows left empty, by folding or above the last used track, would only push the footage out of view
    if (own.length || (!t.clips.length && rows.length) || (t === pictures.at(-1) && !titles.length)) rows.push({ ...t, clips: own });
  }
  grid.style.setProperty("--dur", end() || 10);
  $("rows").replaceChildren(...[...rows, ...sounds].map((t) => {
    if (t.blocks) return h("div", { class: "row video" }, h("div", { class: "th" }, h("span", { class: "name" }, "Titles")), h("div", { class: "lane" }, t.blocks.map(titleBox)));
    const states = [t.hidden && "Hidden", t.muted && "Muted", t.solo && "Solo", t.locked && "Locked"].filter(Boolean).join(", ");
    const clips = [...t.clips].sort((a, b) => a.start - b.start);
    return h("div", { class: `row ${t.type}${t === sounds[0] ? " first-audio" : ""}${t.hidden || t.muted || (solo && !t.solo) ? " dim" : ""}` },
      h("div", { class: "th" }, h("span", { class: "name", title: `${t.name || t.id} (${t.id})` }, t.name || t.id), states ? h("span", { class: "state" }, states) : null),
      h("div", { class: "lane" }, clips.map(clipBox), clips.flatMap((c, i) => cuts(c, clips[i - 1]))));
  }));
  $("flags").replaceChildren(...[...s.markers].sort((a, b) => a.t - b.t).map((m) => {
    const b = h("button", { type: "button", class: "flag", style: { "--s": m.t, "--flag": m.color }, onclick: () => seek(m.t) }, m.name || plain(m.kind));
    return hint(b, () => [m.name || "Marker", `${label(m.kind)} at ${clock(m.t)}`, m.note]);
  }));
  $("flags").append(...openNotes().filter((n) => n.sequence === S.sid).map((n) => hint(h("button", { type: "button", class: "flag ask", "aria-label": `Note: ${n.text}`, style: { "--s": noteTime(n) }, onclick: () => visit(n) }), () => [n.text, "Your note"])));
  const fresh = new Set(changedIds());
  for (const el of $("rows").querySelectorAll(".clip")) if ((el.dataset.ids || el.dataset.id).split(" ").some((id) => fresh.has(id))) el.classList.add("latest");
  $("total").textContent = timecode(end());
  ruler.setAttribute("aria-valuemax", end().toFixed(2));
  if (S.fitted) fit(); else setZoom(S.pps, null);
}

/** Titles are made of several clips that share a group. Folded, each shows as one block. */
function titleBlocks() {
  if (!S.fold) return [];
  const groups = new Map();
  for (const t of seq().tracks) if (t.type === "video") for (const c of t.clips) if (c.group) groups.set(c.group, [...(groups.get(c.group) || []), c]);
  return [...groups.values()].filter((g) => g.length > 1 && g.every((c) => !["footage", "still", "audio"].includes(KIND[c.kind]?.[1]))).map((clips) => {
    const texts = clips.filter((c) => c.kind === "text"), big = (c) => (typeof c.text?.size === "number" ? c.text.size : 0);
    const main = texts.sort((a, b) => big(b) - big(a))[0] || clips[0];
    const start = Math.min(...clips.map((c) => c.start));
    return { clips, main, start, duration: Math.max(...clips.map((c) => c.start + c.duration)) - start };
  }).sort((a, b) => a.start - b.start);
}
function lanes(blocks) {
  const out = [];
  for (const b of blocks) {
    const free = out.find((r) => r.end <= b.start + 1e-4);
    if (free) { free.blocks.push(b); free.end = b.start + b.duration; }
    else out.push({ type: "video", blocks: [b], end: b.start + b.duration });
  }
  return out.reverse();
}
function titleBox(b) {
  const name = b.clips.filter((c) => c.kind === "text").sort((x, y) => (x === b.main ? -1 : y === b.main ? 1 : 0)).map(clipName).join(", ") || clipName(b.main);
  const el = h("button", {
    type: "button", class: "clip", "data-ids": b.clips.map((c) => c.id).join(" "), "aria-pressed": String(b.clips.some((c) => c.id === S.sel)), tabindex: "-1",
    "aria-label": `Title: ${name}, ${clock(b.start)} to ${clock(b.start + b.duration)}`, style: { "--s": b.start, "--d": b.duration, "--k": "var(--k-text)" },
    onclick: (e) => { const at = e.detail ? b.start + (e.clientX - el.getBoundingClientRect().left) / S.pps : b.start; select(b.main.id); seek(at); },
  }, h("span", { class: "what" }, name));
  return hint(el, () => [name, `Title made of ${b.clips.length} clips, ${clock(b.start)} to ${clock(b.start + b.duration)} (${secs(b.duration)})`]);
}
const holds = (el, id) => el.dataset.id === id || el.dataset.ids?.split(" ").includes(id);

function clipBox(c) {
  const a = c.asset && S.doc.assets[c.asset];
  const el = h("button", {
    type: "button", class: `clip${c.enabled === false ? " disabled" : ""}`, "data-id": c.id, "aria-pressed": String(c.id === S.sel), tabindex: c.id === S.sel ? "0" : "-1",
    "aria-label": `${clipName(c)}, ${KIND[c.kind]?.[0] || c.kind}, ${clock(c.start)} to ${clock(c.start + c.duration)}`,
    style: { "--s": c.start, "--d": c.duration, "--k": `var(--k-${KIND[c.kind]?.[1] || "graphics"})` },
    onclick: (e) => {
      const at = e.detail ? c.start + ((e.clientX - el.getBoundingClientRect().left) / S.pps) : c.start;
      select(c.id);
      seek(at);
    },
  });
  if (a && ["video", "image"].includes(c.kind) && c.duration * S.pps > 60) el.append(h("img", { class: "pic", src: api(`/thumb/${a.id}`), alt: "", loading: "lazy", decoding: "async", onerror: (e) => e.target.remove() }));
  el.append(h("span", { class: "what" }, clipName(c)));
  const f = c.audio || {};
  if (f.fade_in > 0) el.append(h("i", { class: "fade in", style: { width: `calc(${f.fade_in} * var(--pps) * 1px)` } }));
  if (f.fade_out > 0) el.append(h("i", { class: "fade out", style: { width: `calc(${f.fade_out} * var(--pps) * 1px)` } }));
  return hint(el, () => [clipName(c), ...clipFacts(c)]);
}
function cuts(c, prev) {
  const out = [];
  const add = (t, start, where) => out.push(hint(h("div", { class: "cut", style: { "--s": Math.max(0, start), "--d": t.duration } }), () => [tidyLabel(t.type), `Transition ${where}, ${secs(t.duration)}`]));
  if (c.transition_in) {
    const joined = prev && Math.abs(prev.start + prev.duration - c.start) < 1.5 / fps();
    add(c.transition_in, c.start - (joined ? c.transition_in.duration * (c.transition_in.align ?? 0.5) : 0), joined ? "between two clips" : "at the start");
  }
  if (c.transition_out) add(c.transition_out, c.start + c.duration - c.transition_out.duration, "at the end");
  return out;
}

const track0 = () => parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--track-head"));
const room = () => Math.max(120, scroll.clientWidth - track0());
const fitScale = () => (room() - 24) / (end() > 0 ? Math.max(end(), 0.5) : 10);
function fit() { S.fitted = true; setZoom(fitScale(), null); scroll.scrollLeft = 0; }
/** Keep the playhead (or the given time) where it is on screen while zooming. */
function setZoom(pps, about = S.t) {
  const lo = fitScale(), hi = Math.max(lo * 1.01, fps() * 14);
  const x = about === null ? 0 : about * S.pps - scroll.scrollLeft;
  S.pps = clamp(pps, lo, hi);
  if (about !== null) S.fitted = S.pps <= lo * 1.001;
  $("grid").style.setProperty("--pps", S.pps);
  if (about !== null) scroll.scrollLeft = about * S.pps - clamp(x, 0, room());
  $("z").value = (100 * Math.log(S.pps / lo)) / Math.log(hi / lo);
  drawRuler();
}

const STEPS = [0.04, 0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800];
function drawRuler() {
  if (!seq()) return;
  const w = room(), hgt = 40, dpr = devicePixelRatio || 1;
  if (ruler.width !== Math.round(w * dpr) || ruler.height !== hgt * dpr) {
    ruler.width = Math.round(w * dpr); ruler.height = hgt * dpr;
    ruler.style.width = `${w}px`;
  }
  const g = ruler.getContext("2d"), css = getComputedStyle(document.documentElement);
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, hgt);
  const x0 = scroll.scrollLeft, major = STEPS.find((q) => q * S.pps >= 74) || 3600, minor = major / (major === 15 ? 3 : 5);
  g.font = '500 11px -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif';
  g.textBaseline = "alphabetic";
  const ink = css.getPropertyValue("--ink-3"), line = css.getPropertyValue("--line-strong");
  for (let i = Math.floor(x0 / S.pps / minor); i * minor * S.pps < x0 + w; i++) {
    const t = i * minor, x = Math.round(t * S.pps - x0) + 0.5, big = Math.abs(t / major - Math.round(t / major)) < 1e-6;
    if (x < 0) continue;
    g.strokeStyle = line; g.lineWidth = 1;
    g.beginPath(); g.moveTo(x, hgt); g.lineTo(x, hgt - (big ? 9 : 4)); g.stroke();
    if (big) { g.fillStyle = ink; g.fillText(major < 1 ? t.toFixed(major < 0.1 ? 2 : 1) : clock(t), x + 4, hgt - 6); }
  }
  const x = S.t * S.pps - x0;
  if (x >= -6 && x <= w + 6) {
    g.fillStyle = css.getPropertyValue("--accent");
    g.beginPath(); g.moveTo(x - 5.5, 21); g.lineTo(x + 6.5, 21); g.lineTo(x + 6.5, 30); g.lineTo(x + 0.5, 37); g.lineTo(x - 5.5, 30); g.closePath(); g.fill();
    g.fillRect(Math.round(x), 30, 1, 10);
  }
}

function announce(news) {
  const bits = [news.added && `${news.added} added`, news.changed && `${news.changed} changed`, news.removed && `${news.removed} removed`].filter(Boolean);
  const name = h("b", { class: "fresh" }, tidyLabel(news.label || "Edited"));
  $("news").replaceChildren(name, bits.length ? `: ${bits.join(", ")}` : "");
  setTimeout(() => name.classList.remove("fresh"), 4000);
  for (const id of news.clips.get(S.sid) || []) {
    const el = [...$("rows").querySelectorAll(".clip")].find((q) => holds(q, id));
    if (!el || el.classList.contains("changed")) continue;
    el.classList.add("changed");
    setTimeout(() => el.classList.remove("changed"), 2600);
  }
}

function select(id, { focus = false, here = false } = {}) {
  if (!here && S.point) { S.point = null; drawPins(); }
  S.sel = id;
  for (const el of $("rows").querySelectorAll(".clip")) {
    const on = Boolean(id) && holds(el, id);
    el.setAttribute("aria-pressed", String(on));
    el.tabIndex = on ? 0 : -1;
    if (on && focus) { el.focus({ preventScroll: true }); el.scrollIntoView({ block: "nearest", inline: "nearest" }); }
  }
  if (S.pane.side !== "notes") S.pane.side = id ? "clip" : S.pane.side === "clip" ? "activity" : S.pane.side;
  arrange();
  tell();
}

/* ------------------------------------------------------------------ picture */

function layoutPicture() {
  const s = seq();
  if (!s) return;
  const box = $("picture").getBoundingClientRect(), k = Math.min(box.width / s.width, box.height / s.height);
  $("frame").style.width = `${Math.floor(s.width * k)}px`;
  $("frame").style.height = `${Math.floor(s.height * k)}px`;
}
new ResizeObserver(() => { layoutPicture(); if (seq()) { if (S.fitted) fit(); else setZoom(S.pps, null); } }).observe($("work"));

function clearPicture() { still.removeAttribute("src"); still.hidden = true; video.hidden = true; note("Loading the project"); }
function note(text) { $("stage-note").hidden = !text; $("stage-note").textContent = text || ""; }

const shots = new Map();  // small cache so stepping back and forth is instant
let want = null, fetching = false;
function shotKey(q) { return `${q.pid}|${q.sid}|${q.rev}|${q.f}|${q.w}`; }
function ask(w) {
  want = { pid: S.pid, sid: S.sid, rev: S.doc.rev, f: frameOf(S.t), t: S.t, w };
  if (!fetching) pull();
}
async function pull() {
  fetching = true;
  while (want) {
    const q = want;
    want = null;
    try {
      let url = shots.get(shotKey(q));
      if (!url) {
        const r = await fetch(`/api/projects/${encodeURIComponent(q.pid)}/frame?t=${(q.f / fps()).toFixed(5)}&w=${q.w}&s=${encodeURIComponent(q.sid)}`);
        if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || "This frame could not be drawn");
        url = URL.createObjectURL(await r.blob());
        shots.set(shotKey(q), url);
        for (const [k, u] of shots) { if (shots.size <= 90) break; shots.delete(k); URL.revokeObjectURL(u); }
      }
      if (q.pid !== S.pid || q.sid !== S.sid || S.playing) continue;
      const img = new Image();
      img.src = url;
      await img.decode();
      if (S.playing || q.pid !== S.pid) continue;
      still.src = url;
      still.alt = `Frame at ${timecode(q.f / fps())}`;
      still.hidden = false;
      video.hidden = true;
      note("");
    } catch (e) {
      if (e instanceof TypeError) link(false);
      else if (!want) { still.hidden = true; note(e.message); }
    }
  }
  fetching = false;
}

let settle;
/** Move the playhead. While dragging, small frames keep up; the sharp one follows when it rests. */
function seek(t, { drag = false, force = false, quiet = false } = {}) {
  const f = clamp(frameOf(t), 0, lastFrame());
  if (S.playing && !quiet) stop({ still: false });
  const moved = f !== frameOf(S.t);
  S.t = f / fps();
  if (moved && !quiet) { S.point = null; tell(); }
  drawPins();
  head();
  if (!moved && !force) return;
  if (!quiet) reveal();
  clearTimeout(settle);
  if (end() <= 0) { still.hidden = true; video.hidden = true; return note("This sequence is empty."); }
  const full = Math.min(1920, Math.ceil(($("frame").clientWidth * Math.min(2, devicePixelRatio || 1)) / 160) * 160) || 960;
  if (drag) { ask(Math.min(640, full)); settle = setTimeout(() => ask(full), 160); }
  else ask(full);
}
function head() {
  $("grid").style.setProperty("--t", S.t);
  $("tc").textContent = timecode(S.t);
  ruler.setAttribute("aria-valuenow", S.t.toFixed(2));
  ruler.setAttribute("aria-valuetext", timecode(S.t));
  drawRuler();
}
function reveal() {
  const x = S.t * S.pps, a = scroll.scrollLeft, w = room();
  if (x < a + 8) scroll.scrollLeft = x - w * 0.15;
  else if (x > a + w - 8) scroll.scrollLeft = x - w * (S.playing ? 0.08 : 0.85);
}

/* ------------------------------------------------------------------ playback: a small file made from the timeline */

const P = { key: null, src: null, job: null, jobKey: null, go: 0 };
const now = () => `${S.pid}|${S.sid}|${S.doc.rev}`;
const spot = () => `${S.pid}|${S.sid}|`;

function toggle() { S.playing || P.go ? stop() : play(1); }
async function play(rate) {
  if (!seq() || end() <= 0) return;
  P.go = rate;
  if (P.key === now()) return start();
  making(0, "Preparing playback");
  if (P.job && P.jobKey === now()) return;
  try {
    P.jobKey = now();
    const j = await get(`${api("/preview")}?s=${encodeURIComponent(S.sid)}`, { method: "POST" });
    P.job = j.job;
    S.jobs.set(j.job, { ...j, ...S.jobs.get(j.job) });
    previewJob(S.jobs.get(j.job));
    watch(j.job);
  } catch (e) { P.go = 0; making(null); note(e.message); }
}
/** Events can be missed while a tab sleeps, so the job is also looked up now and then. */
async function watch(id) {
  while (P.job === id) {
    await new Promise((r) => setTimeout(r, 1500));
    if (P.job !== id || !S.pid) return;
    const d = await get(api("")).catch(() => null);
    const j = d?.jobs.find((q) => q.job === id);
    if (j) previewJob(j);
  }
}
function previewJob(j) {
  if (j.job !== P.job) return;
  if (j.status === "done") {
    P.key = P.jobKey; P.job = null;
    const [pid, sid, rev] = P.key.split("|");
    P.src = `/api/projects/${encodeURIComponent(pid)}/files/preview/${encodeURIComponent(sid)}.mp4?rev=${rev}-${Date.now()}`;
    making(null);
    if (P.go && P.key.startsWith(spot())) start();
  } else if (j.status === "failed" || j.status === "cancelled") {
    P.job = null; P.go = 0;
    making(null);
    note(j.error ? `Playback could not be prepared. ${j.error}` : "Playback was cancelled.");
  } else if (P.go) making(j.progress || 0, j.status === "queued" ? "Waiting for another job" : "Preparing playback");
}
function making(p, text) {
  $("making").hidden = p === null;
  if (p !== null) { $("making-bar").value = p; $("making-text").textContent = p > 0 ? `${text}, ${Math.round(p * 100)}%` : text; }
  button();
}
async function start() {
  const rate = P.go;
  if (video.dataset.src !== P.src) { video.dataset.src = P.src; video.src = P.src; }
  if (S.t >= lastFrame() / fps() && rate > 0) S.t = 0;
  video.muted = S.muted;
  video.currentTime = S.t;
  S.playing = true; S.rate = rate;
  button();
  try {
    if (rate > 0) { video.playbackRate = rate; await video.play(); } else video.pause();
  } catch (e) {
    if (e.name === "AbortError") return;
    S.playing = false; P.go = 0; button();
    return note("The browser could not play this preview.");
  }
  video.hidden = false; note("");
  last = performance.now();
  requestAnimationFrame(tick);
}
let last = 0;
function tick(ts) {
  if (!S.playing) return;
  if (S.rate < 0) {
    const t = S.t + ((ts - last) / 1000) * S.rate;
    if (!video.seeking) video.currentTime = Math.max(0, t);
    S.t = Math.max(0, t);
    if (S.t <= 0) return stop();
  } else {
    S.t = Math.min(video.currentTime, end());
    if (video.ended) return stop();
  }
  last = ts;
  head(); reveal();
  requestAnimationFrame(tick);
}
function stop({ still: draw = true } = {}) {
  const was = S.playing;
  S.playing = false; S.rate = 1; P.go = 0;
  video.pause();
  making(null);
  if (was && draw && S.doc) { S.t = clamp(frameOf(S.t), 0, lastFrame()) / fps(); seek(S.t, { force: true }); }
}
function shuttle(dir) {
  const next = S.playing && Math.sign(S.rate) === dir ? clamp(S.rate * 2, -8, 8) : dir;
  if (S.playing) { P.go = next; start(); } else play(next);
}
function button() {
  const on = S.playing || P.go !== 0;
  $("b-play").setAttribute("aria-label", on ? "Pause" : "Play");
  $("b-play").querySelector("use").setAttribute("href", on ? "#i-pause" : "#i-play");
  $("rate").hidden = !S.playing || S.rate === 1;
  $("rate").textContent = `${S.rate}×`.replace("-", "−");
}
function mute() {
  S.muted = video.muted = !S.muted;
  $("b-mute").setAttribute("aria-pressed", String(S.muted));
  $("b-mute").setAttribute("aria-label", S.muted ? "Unmute" : "Mute");
  $("b-mute").querySelector("use").setAttribute("href", S.muted ? "#i-mute" : "#i-sound");
}
function full() { document.fullscreenElement ? document.exitFullscreen() : $("picture").requestFullscreen?.(); }
document.addEventListener("fullscreenchange", () => setTimeout(layoutPicture, 60));

function cut(dir) {
  const eps = 0.5 / fps();
  const pts = [...new Set([0, lastFrame() / fps(), ...allClips().flatMap((c) => [c.start, c.start + c.duration])])].sort((a, b) => a - b);
  const to = dir > 0 ? pts.find((p) => p > S.t + eps) : pts.findLast((p) => p < S.t - eps);
  if (to !== undefined) seek(to);
}
function hop(dir) {
  const rows = [...seq().tracks];
  const blocks = titleBlocks(), twin = new Map(blocks.flatMap((b) => b.clips.map((c) => [c.id, b.main])));  // a folded title counts once
  const list = rows.flatMap((t, i) => t.clips.map((c) => ({ c, i }))).filter((q) => (twin.get(q.c.id) || q.c) === q.c).sort((a, b) => a.c.start - b.c.start || a.i - b.i).map((q) => q.c);
  if (!list.length) return;
  const here = twin.get(S.sel)?.id || S.sel, i = list.findIndex((c) => c.id === here);
  const c = i < 0 ? list.find((q) => q.start + q.duration > S.t) || list[0] : list[clamp(i + dir, 0, list.length - 1)];
  select(c.id, { focus: true });
  // Footage is judged from its first frame; a title is still arriving there, so show it in the middle
  if (S.t < c.start || S.t >= c.start + c.duration) seek(KIND[c.kind]?.[1] === "footage" ? c.start : c.start + c.duration / 2);
}

/* ------------------------------------------------------------------ hover details */

function hint(el, lines) {
  const show = (x, y) => {
    const [a, ...rest] = lines().filter(Boolean);
    tip.replaceChildren(h("b", {}, a.length > 140 ? a.slice(0, 140) + "…" : a), ...rest.map((r) => h("span", {}, r)));
    tip.hidden = false;
    const b = tip.getBoundingClientRect();
    tip.style.left = `${clamp(x + 14, 8, innerWidth - b.width - 8)}px`;
    tip.style.top = `${y - b.height - 14 > 8 ? y - b.height - 14 : y + 22}px`;
  };
  el.addEventListener("pointermove", (e) => e.pointerType !== "touch" && show(e.clientX, e.clientY));
  el.addEventListener("pointerleave", hideTip);
  el.addEventListener("focus", () => { if (el.matches(":focus-visible")) { const b = el.getBoundingClientRect(); show(Math.max(b.left, track0()), b.top); } });
  el.addEventListener("blur", hideTip);
  return el;
}
function hideTip() { tip.hidden = true; }

/* ------------------------------------------------------------------ input */

$("b-play").onclick = toggle;
$("b-first").onclick = () => seek(0);
$("b-last").onclick = () => seek(end());
$("b-prev").onclick = () => seek(S.t - 1 / fps());
$("b-next").onclick = () => seek(S.t + 1 / fps());
$("b-mute").onclick = mute;
$("b-full").onclick = full;
$("z-in").onclick = () => setZoom(S.pps * 1.5);
$("z-out").onclick = () => setZoom(S.pps / 1.5);
$("z-fit").onclick = fit;
$("z").oninput = (e) => { const lo = fitScale(), hi = Math.max(lo * 1.01, fps() * 14); setZoom(lo * (hi / lo) ** (e.target.value / 100)); };
$("follow").checked = S.follow;
$("follow").onchange = (e) => { S.follow = e.target.checked; localStorage.setItem("follow", S.follow ? "on" : "off"); };
$("fold").checked = S.fold;
$("fold").onchange = (e) => { S.fold = e.target.checked; localStorage.setItem("fold", S.fold ? "on" : "off"); if (seq()) renderTimeline(); };
$("keys-btn").onclick = () => $("keys").showModal();
$("keys-close").onclick = () => $("keys").close();
$("keys").onclick = (e) => { if (e.target === $("keys")) $("keys").close(); };
$("frame").onclick = (e) => {
  if (S.playing || P.go) return stop();
  const b = $("frame").getBoundingClientRect();
  pointAt((e.clientX - b.left) / b.width, (e.clientY - b.top) / b.height);
};

scroll.addEventListener("scroll", () => { hideTip(); drawRuler(); }, { passive: true });
scroll.addEventListener("wheel", (e) => {
  if (!e.ctrlKey && !e.metaKey) return;
  e.preventDefault();
  const x = e.clientX - scroll.getBoundingClientRect().left - track0();
  setZoom(S.pps * Math.exp(-e.deltaY * 0.006), (scroll.scrollLeft + x) / S.pps);
}, { passive: false });

const timeAt = (e) => (e.clientX - scroll.getBoundingClientRect().left - track0() + scroll.scrollLeft) / S.pps;
function scrub(e) {
  if (e.button !== 0 || !seq()) return;
  e.preventDefault();
  ruler.focus({ preventScroll: true });
  ruler.setPointerCapture(e.pointerId);
  seek(timeAt(e), { drag: true });
  const move = (q) => seek(timeAt(q), { drag: true });
  ruler.addEventListener("pointermove", move);
  ruler.addEventListener("lostpointercapture", () => ruler.removeEventListener("pointermove", move), { once: true });
}
ruler.addEventListener("pointerdown", scrub);
$("rows").addEventListener("pointerdown", (e) => { if (e.target.classList.contains("lane")) { select(null); scrub(e); } });

function height(px) {
  const v = clamp(px, 140, innerHeight - 320);
  document.documentElement.style.setProperty("--tl-h", `${v}px`);
  $("grip").setAttribute("aria-valuenow", Math.round(v));
  localStorage.setItem("timeline", Math.round(v));
}
$("grip").addEventListener("pointerdown", (e) => {
  e.preventDefault();
  $("grip").setPointerCapture(e.pointerId);
  const move = (q) => height(innerHeight - q.clientY - 4);
  $("grip").addEventListener("pointermove", move);
  $("grip").addEventListener("lostpointercapture", () => $("grip").removeEventListener("pointermove", move), { once: true });
});
$("grip").addEventListener("keydown", (e) => {
  const d = { ArrowUp: 24, ArrowDown: -24 }[e.key];
  if (!d) return;
  e.preventDefault(); e.stopPropagation();
  height(document.querySelector(".timeline").clientHeight + d);
});
height(+localStorage.getItem("timeline") || clamp(innerHeight * 0.31, 210, 340));

addEventListener("keydown", (e) => {
  if (!seq() || $("keys").open || e.metaKey || e.ctrlKey || e.altKey) return;
  const el = e.target;
  if (el.matches("select, textarea, input:not([type=range]):not([type=checkbox])") || el.closest("video[controls], audio[controls]")) return;
  if (el.matches("input[type=range]") && e.key.startsWith("Arrow")) return;
  if (e.key === " " && el.matches("button:not(.clip), a, input[type=checkbox]") && el !== $("b-play")) return;
  const f = 1 / fps();
  const act = {
    " ": toggle, k: () => stop(), l: () => shuttle(1), j: () => shuttle(-1),
    ArrowLeft: () => seek(S.t - (e.shiftKey ? 1 : f)), ArrowRight: () => seek(S.t + (e.shiftKey ? 1 : f)),
    ArrowUp: () => cut(-1), ArrowDown: () => cut(1), Home: () => seek(0), End: () => seek(end()),
    "[": () => hop(-1), "]": () => hop(1), "-": () => setZoom(S.pps / 1.5), "+": () => setZoom(S.pps * 1.5), "=": () => setZoom(S.pps * 1.5), 0: fit,
    m: mute, n: () => compose(), f: full, Escape: () => { S.point = null; drawPins(); select(null); },
  }[e.key.length === 1 ? e.key.toLowerCase() : e.key];
  if (!act) return;
  e.preventDefault();
  hideTip();
  act();
});

addEventListener("hashchange", route);
route();
listen();
pulse();
