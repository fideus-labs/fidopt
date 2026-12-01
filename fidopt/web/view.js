// Small pieces of HTML that every page is made of.
const esc = text => String(text ?? "").replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const attrs = object => Object.entries(object).filter(([, v]) => v != null && v !== false)
  .map(([k, v]) => v === true ? ` ${k}` : ` ${k}="${esc(v)}"`).join("");

// A method by its name, linked to its page. A model run two ways ("…, the authors' package", "…, KonfAI app") keeps
// the model as its name and says how it is run in a tag.
const methodLink = (method, dataset) => { if (method === "identity") return esc(title(method, dataset));
  const full = title(method), cut = RUNNERS.has(METHODS[base(method)]?.variant) ? full.lastIndexOf(", ") : -1;
  return `<a href="#/method/${esc(base(method))}" title="${esc(METHODS[base(method)]?.title ?? "")}: ${esc(full)}">${esc(cut < 0 ? full : full.slice(0, cut))}</a>`
    + (cut < 0 ? "" : tag(full.slice(cut + 2))); };
const setLink = (dataset, text) => `<a href="#/dataset/${esc(dataset)}">${esc(text ?? SETS[dataset].title)}</a>`;
// A link that opens the viewer where it is; the address it carries reopens it from anywhere.
const viewLink = (dataset, pair = SETS[dataset].cases[0], method = "identity") => `#/dataset/${dataset}/view/${pair}/${method}`;
const viewAttrs = (dataset, pair = SETS[dataset].cases[0], method = "identity") =>
  attrs({href: viewLink(dataset, pair, method), "data-view": [dataset, pair, method].join("|")});
const links = urls => (urls || []).map(url =>
  `<a href="${esc(url)}" rel="noopener">${esc(url.replace(/^https?:\/\//, "").replace(/\/$/, ""))}</a>`).join("<br>");
const facts = pairs => `<dl class="facts">${pairs.filter(([, value]) => value)
  .map(([key, value]) => `<div><dt>${esc(key)}</dt><dd>${value}</dd></div>`).join("")}</dl>`;
const tag = (text, tone = "", tip) => `<span class="tag ${tone}"${attrs({title: tip})}>${esc(text)}</span>`;
const pos = p => p == null ? "" : `<span class="pos p${Math.min(p, 4)}">${p}</span>`;
// A dataset its licence keeps out of the leaderboards: shown with its results, ranked nowhere.
const apart = dataset => SETS[dataset].admitted ? ""
  : tag(RESEARCH ? SETS[dataset].use ?? "restricted" : "research only", "warn", `${SETS[dataset].licence ?? "Its licence"}: ranked on the research board, not the official one.`);
const getApp = method => { const a = appOf(method); return a ? `<a class="app" href="${esc(a.url)}" rel="noopener" title="Get the KonfAI app`
  + `${a.private ? " (private for now: a Hugging Face token with access opens it)" : ""}">app</a>` : ""; };
// A method's apps on Hugging Face, as a button.
const getApps = method => {  // an app method's repository; an adapter's app, or its first configuration's
  const repo = APP_REPOS[method], own = configurations(method).map(([, m]) => appOf(m)).find(Boolean);
  const url = repo ? `https://huggingface.co/${repo}` : own?.url, closed = repo ? repo.startsWith("fideus-labs/fidopt-") : own?.private;
  return url ? `<a class="btn primary" href="${esc(url)}" rel="noopener"${closed ? ` title="Private for now: a Hugging Face token with access opens it"` : ""}>Get the app${repo ? "s" : ""}</a>` : "";
};
const copyable = text => `<div class="copyable"><pre>${esc(text)}</pre><button class="chip copy" type="button">Copy</button></div>`;
const device = method => method === "identity" ? "" : `<span class="dev">${esc(METHODS[base(method)]?.device.toUpperCase() ?? "")}</span>`;
const scroll = (table, cls = "") => `<div class="scroll"><table${attrs({class: cls || null})}>${table}</table></div>`;
const list = items => `<ul class="plain">${items.map(item => `<li>${item}</li>`).join("")}</ul>`;

// The change against the reference (no registration, the source as given): green when the method did better, red when it did worse, "=" when it is the same.
function change(dataset, key, value) {
  const reference = zero(dataset)?.[key], diff = gain(dataset, key, value), digits = METRIC[key].digits;
  if (diff == null) return "";
  const same = Math.abs(diff) < 0.5 * 10 ** -digits, raw = value - reference;
  return `<span class="d ${same ? "" : diff > 0 ? "up" : "dn"}" title="${esc(title("identity", dataset))}: ${shown(key, reference)}">`
    + `${same ? "=" : (raw > 0 ? "+" : "−") + Math.abs(raw).toFixed(digits)}</span>`;
}

// Who or what made the annotations a dataset is checked against, as badges.
const GRADE = {expert: "by experts", "semi-automatic": "by a program, verified by people", automatic: "by a program", synthetic: "a known deformation", provider: "as released"};
const KIND = {labels: "contours", landmarks: "landmarks", target: "target image"};
const grades = dataset => Object.entries(SETS[dataset].truth.quality || {}).map(([kind, grade]) =>
  `<span class="gt ${esc(grade)}" title="${esc(SETS[dataset].truth[kind + "_about"] ?? SETS[dataset].truth[kind])}">${KIND[kind] ?? esc(kind)} ${GRADE[grade] ?? esc(grade)}</span>`).join(" ");

// The task a reader is in: chosen with the same tabs on the leaderboards, the datasets, the methods and the
// inspection, and kept from one of these sections to the next, and from one visit to the next. None: every task.
let inTask = null;
try { inTask = localStorage.getItem("fidopt-task"); } catch {}
if (!TASKS[inTask]) inTask = null;
function enter(task) {
  inTask = TASKS[task] ? task : null;
  try { inTask ? localStorage.setItem("fidopt-task", inTask) : localStorage.removeItem("fidopt-task"); } catch {}
}
// The bar of sections: each task's leaderboards, the datasets, the methods, the inspection, the rules (a dataset's page
// lights the leaderboards or the datasets, whichever it was opened from: app.js). A section opens on the task the reader is in.
const SECTIONS = [{to: () => inTask ?? "registration", text: "Leaderboards", here: [...Object.keys(TASKS), "dataset"]},
  {to: () => inTask ? `datasets/${inTask}` : "datasets", text: "Datasets", here: ["datasets"]},
  {to: () => inTask ? `methods/${inTask}` : "methods", text: "Methods", here: ["methods", "method"]},
  {to: () => inTask ? `scout/${inTask}` : "scout", text: "Inspection", here: ["scout", "reports", "reference", "retouch"]},
  {to: () => "about", text: "About", here: ["about"]}];
const topnav = page => SECTIONS.map(s => `<a href="#/${s.to()}"${s.here.includes(page) ? ` aria-current="page"` : ""}>${s.text}</a>`).join("")
  + `<a href="${LINKS.docs}" rel="noopener">Docs</a>`;
// The tabs of the three tasks, under a section's title: the same on every section, each with what it holds there.
// `every` names the tab of all the tasks together, where a section has one (no ranking mixes two tasks).
const taskTabs = (task, link = t => `#/${t}`, count = null, every = "") => `<nav class="switch tabs" aria-label="Task">${
  [...(every ? [["all", every]] : []), ...Object.entries(TASKS)].map(([t, text]) =>
    `<a class="chip${t === task ? " on" : ""}" href="${esc(link(t))}"${t === task ? ` aria-current="page"` : ""}>${text}${count ? `<small>${count(t)}</small>` : ""}</a>`).join("")}</nav>`;

// The corpus by one of its facets: a bar a value, or one stacked bar; every part opens the datasets it counts.
const TONES = 8;
const bars = facet => { const rows = tally(facet), top = rows[0]?.n || 1; return `<div class="bars">${rows.map(o =>
  `<a href="${browseLink({[facet]: o.value})}"><span>${esc(o.text)}</span><i><u style="width:${(100 * o.n / top).toFixed(1)}%"></u></i><b>${o.n}</b></a>`).join("")}</div>`; };
const stack = facet => { const rows = tally(facet), sum = rows.reduce((n, o) => n + o.n, 0); return `<div class="stack"><div>${rows.map((o, i) =>
  `<a class="t${i % TONES}" style="flex:${o.n}" href="${browseLink({[facet]: o.value})}" title="${esc(o.text)}: ${o.n}"></a>`).join("")}</div>`
  + `<ul>${rows.map((o, i) => `<li><i class="t${i % TONES}"></i><a href="${browseLink({[facet]: o.value})}">${esc(o.text)}</a> <b>${o.n}</b> <small>${Math.round(100 * o.n / sum)}%</small></li>`).join("")}</ul></div>`; };

// A dataset as a card: the first test case's middle slice, what it is, who made its truth.
const picture = dataset => D.thumbs.includes(dataset)
  ? `<img src="thumbs/${esc(dataset)}.webp" alt="${esc(SETS[dataset].title)}, first test case" loading="lazy">`
  : `<span class="blank" aria-hidden="true">${esc(SETS[dataset].modalities.map(m => MODALITY[m] ?? m).join(" · "))}</span>`;
const setCard = dataset => { const set = SETS[dataset]; return `<a class="shot" href="#/dataset/${esc(dataset)}" data-find="${esc(`${dataset} ${set.title} ${set.anatomy} ${set.modalities.join(" ")}`.toLowerCase())}">`
  + picture(dataset) + `<div><b>${esc(set.title)}</b><span>${noun(dataset, set.cases.length)} · ${esc(set.modalities.map(m => MODALITY[m] ?? m).join(" – "))} · ${esc(set.anatomy)}</span>`
  + `<span class="tags">${tag(TASKS[set.task])}${set.admitted ? "" : tag("restricted licence", "warn", set.licence)}</span><span>${grades(dataset)}</span></div></a>`; };

const banner = (eyebrow, heading, lede, extra = "") => `<div class="sub"><div class="wrap">`
  + (eyebrow ? `<div class="eyebrow">${eyebrow}</div>` : "") + `<h1>${heading}</h1>`
  + (lede ? `<p class="lede">${lede}</p>` : "") + extra + `</div></div>`;

// A task's leaderboards, one per kind of problem: the choice on the left of its pages. The open one lists its datasets;
// the current page, a leaderboard or a dataset, is marked.
function subnav(task, open, dataset) {
  const at = (href, current, text) => `<a href="${esc(href)}"${current ? ` aria-current="page"` : ""}>${text}</a>`;
  const datasets = list => `<ul>${list.map(d => `<li>${at(`#/dataset/${d}`, d === dataset, esc(SETS[d].title))}</li>`).join("")}</ul>`;
  const item = t => `<li>${at(trackLink(t), t === open && !dataset, `${esc(TRACKS[t].title)}<span>${TRACKS[t].datasets.length}</span>`)}`
    + (t === open ? datasets(TRACKS[t].datasets) : "") + `</li>`;
  const group = (heading, items, tip) => items.length ? `<div><h2${attrs({title: tip})}>${heading}</h2><ul>${items.join("")}</ul></div>` : "";
  const others = loose.filter(d => SETS[d].task === task);
  return `<nav class="subnav" aria-label="${TASKS[task]} leaderboards">`
    + group(TASKS[task], [`<li>${at(`#/${task}`, !open && !dataset, "Every problem")}</li>`, ...MAIN.filter(t => taskOf(t) === task).map(item)])
    + group("Ranked apart", APART.filter(t => taskOf(t) === task).map(item), "A truth a program made, a known deformation, or one too thin to rank on: each leaderboard says why")
    + group("Other datasets", others.length ? [datasets(others)] : [])
    + `</nav>`;
}
const split = (nav, content) => `<div class="wrap"><div class="split">${nav}<div>${content}</div></div></div>`;

// A note box, folded when it would push the results down.
// What a page says only when asked: a quiet line that opens. The first sight of a page is what answers its question;
// how to read it, what its measures are, its finer choices wait here.
const fold = (summary, body, open = false) => `<details class="more"${open ? " open" : ""}><summary>${summary}</summary><div class="read">${body}</div></details>`;
const notesBox = (notes, folded) => !notes.length ? "" : folded
  ? `<details class="notes"><summary>Read before comparing (${notes.length})</summary><ul>${notes.map(n => `<li>${esc(n)}</li>`).join("")}</ul></details>`
  : `<div class="callout"><h2>Read before comparing</h2><ul>${notes.map(n => `<li>${esc(n)}</li>`).join("")}</ul></div>`;
