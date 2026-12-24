// Small pieces of HTML that every page is made of.
const esc = text => String(text ?? "").replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const attrs = object => Object.entries(object).filter(([, v]) => v != null && v !== false)
  .map(([k, v]) => v === true ? ` ${k}` : ` ${k}="${esc(v)}"`).join("");

// A method by its name, linked to its page when it has one (an app of this machine alone has none), how it is run in a tag
// but in a ranking (`runner` false: the method's page says it).
const methodLink = (method, dataset, runner = true) => { if (method === "identity") return esc(title(method, dataset));
  const [name, how] = named(method);
  return (KNOWN.includes(known(method)) ? `<a href="#/method/${esc(known(method))}" title="${esc(title(method))}">${esc(name)}</a>` : esc(name))
    + (how && runner ? tag(how) : ""); };
const setLink = dataset => `<a href="#/dataset/${esc(dataset)}">${esc(SETS[dataset].title)}</a>`;
// A link that opens the viewer where it is; the address it carries reopens it from anywhere.
const viewLink = (dataset, pair = SETS[dataset].cases[0], method = "identity") => `#/dataset/${dataset}/view/${slug(pair ?? "")}/${methodSlug(method)}`;
const viewAttrs = (dataset, pair = SETS[dataset].cases[0], method = "identity") =>
  attrs({href: viewLink(dataset, pair, method), "data-view": [dataset, pair, method].join("|")});
// Only a web address is a link: a value from elsewhere (an app.json's source, a list on Hugging Face)
// may be javascript:, shown as text.
const web = url => /^https?:\/\//i.test(url ?? "");
const links = urls => (urls || []).map(url => web(url)
  ? `<a href="${esc(url)}" rel="noopener">${esc(url.replace(/^https?:\/\//, "").replace(/\/$/, ""))}</a>` : esc(url)).join("<br>");
const facts = pairs => `<dl class="facts">${pairs.filter(([, value]) => value)
  .map(([key, value]) => `<div><dt>${esc(key)}</dt><dd>${value}</dd></div>`).join("")}</dl>`;
const tag = (text, tone = "", tip) => `<span class="tag ${tone}"${attrs({title: tip})}>${esc(text)}</span>`;
// What is marked beside a method: its license, or that of the data it learned from, when it is not an open one.
const unopen = why => why ? tag(why, "warn", "Its license, or the license of the data it learned from, is not among the open ones.") : "";
// A place, in its color.
const pos = p => p == null ? "" : `<span class="pos p${Math.min(p, 4)}">${p}</span>`;
// A license in words, each part linked to its text, and what its holders say where that does not tell it.
const licenseOf = info => info.license.split(" AND ").map(part => D.licenses[part] ?? {name: part})
  .map(l => web(l.url) ? `<a href="${esc(l.url)}" rel="noopener">${esc(l.name)}</a>` : esc(l.name)).join(" and ");
// What keeps a dataset off the official board, the research one ranking it: its license, or the maintainers' word to come.
const apart = dataset => SETS[dataset].admitted ? "" : isOpen(dataset) ? tag("unofficial", "warn", "Brought to the benchmark, not accepted yet: ranked on the research board only.")
  : tag(SETS[dataset].restriction, "warn", "Not an open license: ranked on the research board only.");
const copyable = (text, shown = esc(text)) => `<div class="copyable"><pre>${shown}</pre><button class="chip copy" type="button" data-script>Copy</button></div>`;
const scroll = (table, cls = "") => `<div class="scroll"><table${attrs({class: cls || null})}>${table}</table></div>`;
// Names in a sentence: "A", "A and B", "A, B and C".
const series = items => new Intl.ListFormat("en-GB").format(items);
const list = items => `<ul class="plain">${items.map(item => `<li>${item}</li>`).join("")}</ul>`;

// The change against the reference (no registration, the source as given; its mean unless a case's value is given):
// green when the method did better, red when it did worse, "=" when it is the same.
function change(dataset, key, value, reference = zero(dataset)?.[key]) {
  if (value == null || reference == null) return "";
  const digits = digitsOf(key, value), raw = value - reference, same = Math.abs(raw) < 0.5 * 10 ** -digits;
  return `<span class="d ${same ? "" : METRIC[key].better * raw > 0 ? "up" : "dn"}" title="${esc(title("identity", dataset))}: ${shown(key, reference)}">`
    + `${same ? "=" : (raw > 0 ? "+" : "−") + Math.abs(raw).toFixed(digits)}</span>`;
}

// Who or what made the annotations a dataset is checked against, as badges.
const GRADE = {expert: "by people", "semi-automatic": "by a program, verified by people", automatic: "by a program", synthetic: "a known deformation", provider: "as released"};
const KIND = {labels: "contours", landmarks: "landmarks", target: "target image"};
const grades = dataset => Object.entries(SETS[dataset].truth.quality || {}).map(([kind, grade]) =>
  `<span class="gt ${esc(grade)}" title="${esc(SETS[dataset].truth[kind + "_about"] ?? (what => typeof what === "object" ? Object.values(what).join(", ") : what)(SETS[dataset].truth[kind]))}">${KIND[kind] ?? esc(kind)} ${GRADE[grade] ?? esc(grade)}</span>`).join(" ");
// What a dataset's results are checked against, in its provider's words.
const checkedAgainst = d => { const {truth, unit = "mm"} = SETS[d];
  return `<p class="small"><b>Checked against</b> ${grades(d)} ${esc([truth.labels_about ?? (typeof truth.labels === "string" ? truth.labels : ""), truth.landmarks, truth.target,
    truth.tolerance_mm != null && `surface Dice within ${typeof truth.tolerance_mm === "number" ? `${truth.tolerance_mm} ${unit}` : series(Object.entries(truth.tolerance_mm).map(([name, within]) => `${within} ${unit} for ${name.replaceAll("_", " ")}`))}`].filter(Boolean).join(" · "))}</p>`; };

// The task a reader is in: chosen with the same tabs on the leaderboards, the datasets and the methods, and kept from
// one of these sections to the next, and from one visit to the next. None: every task.
let inTask = null;
try { inTask = localStorage.getItem("fidopt-task"); } catch {}
if (!TASKS[inTask]) inTask = null;
function enter(task) {
  inTask = TASKS[task] ? task : null;
  try { inTask ? localStorage.setItem("fidopt-task", inTask) : localStorage.removeItem("fidopt-task"); } catch {}
}
// The datasets a reader keeps as favorites: their names, in this browser only; none where it keeps nothing.
const FAVORITES = new Set();
try { for (const d of JSON.parse(localStorage.getItem("fidopt-favorites")) ?? []) FAVORITES.add(d); } catch {}
function favor(dataset) {
  FAVORITES.has(dataset) ? FAVORITES.delete(dataset) : FAVORITES.add(dataset);
  try { localStorage.setItem("fidopt-favorites", JSON.stringify([...FAVORITES])); } catch {}
}
// The challenges a reader ticks on a task's gallery to rank together: in the page only, kept from one address to the
// next and gone with a reload; the together page's address keeps them once opened.
const PICKED = new Set();
// A dataset's star, on its card and beside its title: a toggle (app.js), named once, pressed while it is a favorite.
const star = d => `<button class="star" type="button" data-star="${esc(d)}" aria-pressed="${FAVORITES.has(d)}" aria-label="Favorite" title="Favorite">`
  + `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3.6l2.6 5.3 5.8.8-4.2 4.1 1 5.8L12 16.9l-5.2 2.7 1-5.8-4.2-4.1 5.8-.8z"/></svg></button>`;
// The bar of sections, then the documentation (a dataset's page lights the leaderboards or the datasets, whichever it
// was opened from: app.js). A section opens on the task the reader is in.
const SECTIONS = [{to: () => inTask ?? "registration", text: "Leaderboards", here: [...Object.keys(TASKS), "dataset"]},
  {to: () => inTask ? `datasets/${inTask}` : "datasets", text: "Datasets", here: ["datasets"]},
  {to: () => inTask ? `methods/${inTask}` : "methods", text: "Methods", here: ["methods", "method"]},
  {to: () => "contribute", text: "Contribute", here: ["contribute"]},
  {to: () => "about", text: "About", here: ["about"]}];
const topnav = page => SECTIONS.map(s => `<a href="#/${s.to()}"${s.here.includes(page) ? ` aria-current="page"` : ""}>${s.text}</a>`).join("")
  + `<a href="${LINKS.docs}" rel="noopener">Docs</a>`;
// The tabs of the three tasks, under a section's title: the same on every section, each with what it holds there.
// `every` names the tab of all the tasks together, where a section has one (no ranking mixes two tasks).
const taskTabs = (task, link = t => `#/${t}`, count, every = "") => `<nav class="tabs" aria-label="Task">${
  [...(every ? [["all", every]] : []), ...Object.entries(TASKS)].map(([t, text]) =>
    `<a href="${esc(link(t))}"${t === task ? ` aria-current="page"` : ""}>${text}<small>${count(t)}</small></a>`).join("")}</nav>`;

// The corpus by one of its facets: a bar a value, or one stacked bar; every part opens the datasets it counts.
const bars = facet => { const rows = tally(facet), top = rows[0]?.n || 1; return `<div class="bars">${rows.map(o =>
  `<a href="${browseLink({[facet]: o.value})}"><span>${esc(o.text)}</span><i><u style="width:${(100 * o.n / top).toFixed(1)}%"></u></i><b>${o.n}</b></a>`).join("")}</div>`; };
const stack = facet => { const rows = tally(facet), sum = rows.reduce((n, o) => n + o.n, 0); return `<div class="stack"><div>${rows.map((o, i) =>
  `<a class="t${i}" style="flex:${o.n}" href="${browseLink({[facet]: o.value})}" title="${esc(o.text)}: ${o.n}"></a>`).join("")}</div>`
  + `<ul>${rows.map((o, i) => `<li><i class="t${i}"></i><a href="${browseLink({[facet]: o.value})}">${esc(o.text)}</a> <b>${o.n}</b> <small>${Math.round(100 * o.n / sum)}%</small></li>`).join("")}</ul></div>`; };

// A dataset as a card: the first test case's middle slice, what it is, who made its ground truth.
const picture = dataset => D.thumbs.includes(dataset)
  ? `<img src="thumbs/${esc(dataset)}.webp" alt="${esc(SETS[dataset].title)}, first test case" loading="lazy">`
  : `<span class="blank" aria-hidden="true">${esc(SETS[dataset].modalities.map(m => MODALITY[m] ?? m).join(" · "))}</span>`;
// A dataset's thumbnail, said in words; none without one. A problem's: that of its first dataset that has one.
const thumb = (d, lazy = false) => { const task = SETS[d]?.task;
  return !D.thumbs.includes(d) ? "" : `<img class="face" src="thumbs/${esc(d)}.webp" width="512" height="512"${lazy ? ` loading="lazy"` : ""} alt="${esc(SETS[d].title)}: the `
    + `${task === "segmentation" ? "" : `${IMAGES[task][0]} `}image of its first test ${NOUN[task]}">`; };
const methodTags = name => { const m = about(name), [, how] = named(appAt(name));
  return tag(TASKS[m.task ?? "registration"]) + tag(m.device.toUpperCase()) + (how ? tag(how) : ""); };
// A method's picture under a line the reader moves: a result as its app shows it on one side, what it was made from on
// the other (preview_input.webp; the same result in gray for an app that carries one picture).
const ACROSS = {registration: ["Aligned", "Before"], synthesis: ["Result", "Input"]};
const scene = (name, lazy = "") => { const ref = D.known[name].app;
  if (!(ref in D.previews)) return "";
  const src = `thumbs/${esc(ref.replace(":", "/"))}`, sides = D.previews[ref] && ACROSS[about(name).task ?? "registration"];
  return `<div class="scene${sides ? " both" : ""}"><span><img src="${src}.webp"${lazy} alt="${esc(named(ref)[0])}: one of its results"><img src="${src}${sides ? ".input" : ""}.webp"${lazy} alt="${sides ? "The same case, before" : ""}">`
    + `${sides ? sides.map(side => `<b>${side}</b>`).join("") : ""}<input type="range" value="56" aria-label="Move the line across the picture"></span></div>`; };
// How a method is run: its app as it is or one of its presets and, for the one chosen, where to run it: in the browser with
// KonfAI Edge, in a terminal, in Python, or in 3D Slicer with the SlicerKonfAI extension. Beside it, its picture. The
// box stands first on the method's page; `over`, it is the window a card of the catalog opens, under the method's
// name and with a link to its page.
const WHERE = {edge: "Browser", slicer: "3D Slicer", terminal: "Terminal", python: "Python"};
// In the browser, for an app KonfAI Edge runs from Hugging Face (D.edge), in three steps: an image (the reader's, or the
// first case of a dataset the method is ranked on), the run, then the app's evaluation of what it made against that
// case's truth; what was given and what the run made in a viewer of the box, to save (viewer.js, edge). KonfAI Edge's elements run
// it, unseen: the app, or a registration run with no graph by <impact-reg>.
const NIFTI = "One file: .nii.gz, .nii, .mha or .nrrd. A DICOM series: open it in 3D Slicer and save it as .nii.gz first.";
const inBrowser = (method, task, repo) => { const named = Object.values(METHODS[base(method)].labels ?? {}), ranked = ORDER.filter(d => SETS[d].board.some(l => l.method === method));
  const dataset = ranked.find(d => Object.values(SETS[d].truth?.labels ?? {}).some(n => named.includes(n))) ?? ranked[0], pair = task === "registration";
  const file = (key, text) => `<label class="chip">${text}<input type="file" data-edge-file="${key}" accept=".nii,.gz,.mha,.nrrd"></label>`;
  return `<div class="edge" data-task="${esc(task)}"><p class="small">KonfAI Edge runs the model in this browser: your images stay on this machine. The first run downloads the model, often hundreds of megabytes, and this browser keeps it.</p><ol class="flow">`
    + `<li><b>Image</b><div class="picks">${dataset ? `<button class="chip" type="button" data-edge-case="${esc(dataset)}" data-script>First case of ${esc(SETS[dataset].title)}</button>` : ""}`
    + (pair ? file("fixed", "Your fixed image") + file("moving", "Your moving image") : file("image", "Your image")) + `</div><small data-edge-given>${NIFTI}</small></li>`
    + `<li><b>Run</b><div class="picks"><button class="btn primary" type="button" data-edge-run disabled data-script>Run</button></div><small data-edge-hint>Choose an image first</small></li>`
    + (pair ? "" : `<li><b>Evaluation</b><div class="picks">${file("truth", "Your truth")}<details><summary>Mask, optional</summary>${file("mask", "Mask of the scored pixels")}</details></div>`
      + `<small data-edge-score>Against the case's truth when the image is a case of the dataset, or against yours</small></li>`)
    + `</ol><div class="progress"><progress data-edge-bar hidden></progress><small data-edge-line></small></div>`
    + `<div class="view" hidden><div class="viewer"><canvas data-edge-canvas></canvas></div><label hidden><span>Result</span><input type="range" min="0" max="1" step="0.02" value="0.5" data-edge-blend aria-label="How much of the result shows"></label><details class="small" data-edge-key hidden></details><p class="picks" data-edge-save></p></div>`
    + (pair ? `<impact-reg id="edge-run" repo="${esc(repo)}" preset="${esc(method.slice(repo.length + 1))}" hidden></impact-reg>`
      : `<konfai-inference id="edge-run" ref="${esc(method)}" hidden></konfai-inference><konfai-evaluation for="edge-run" hidden></konfai-evaluation>`)
    + `</div>`; };
// An environment of its own: a system's Python refuses pip.
const VENV = "python3 -m venv env && . env/bin/activate\npip install konfai-apps";
const runBox = (name, config, way = "terminal", over = false) => {
  const configs = configurations(name), [, method] = configs.find(([, m]) => m === config) ?? configs[0];
  const info = about(name), app = appOf(method), asked = factsOf(method).protocols ?? [], [repo, folder] = app.ref.split(":"), n = rankedSets(name);
  const press = (key, value, text) => { const on = value === {way, config: method}[key];
    return `<button class="chip${on ? " on" : ""}" type="button" data-${key}="${esc(value)}" aria-pressed="${on}" data-script>${esc(text)}</button>`; };
  const door = (text, href, go) => `<div class="to"><p>${text}</p><a class="btn primary" href="${esc(href)}" rel="noopener">${go}</a></div>`;
  return `<section class="run" id="run" data-method="${esc(name)}" data-config="${esc(method)}" data-way="${esc(way)}">${scene(name)}<div class="how">`
    + (over ? `<div class="tags">${methodTags(name)}</div><h2 id="over-title" tabindex="-1" autofocus>${esc(named(appAt(name))[0])}</h2><p>${esc(info.summary)}</p>`
      : `<h2>Run it <span class="dim">With its KonfAI app, at the benchmark's settings.</span></h2>`)
    // the presets its app.json offers: ways to run the app, each a list of settings it applies
    + (configs.length > 1 ? `<div class="picks" role="group" aria-label="Preset">${configs.map(([text, m]) => press("config", m, text)).join("")}</div>`
      + (method.includes("#") ? `<p class="small">${esc(presetOf(method).summary)}</p>` : "") : "")
    + (over ? `<h3>Where do you want to run it?</h3>` : "")
    + `<div class="picks where" role="group" aria-label="Where to run it">${Object.entries(WHERE).filter(([k]) => k !== "edge" || D.edge.includes(app.ref)).map(([k, text]) => press("way", k, text)).join("")}</div>`
    + (way === "edge" ? inBrowser(method, info.task, repo)
      : way === "slicer" ? door(`The KonfAI extension runs it in 3D Slicer, beside your images: install <b>PyTorch</b> and <b>KonfAI</b> from Slicer's Extensions Manager; in its panel, <b>+</b>, then <b>Add from Hugging Face…</b>, <code>${esc(repo)}</code> and <code>${esc(folder)}</code>.`,
        "https://github.com/vboussot/SlicerKonfAI#-quick-start", "How to install it")
      : way === "python" ? copyable(`# pip install konfai-apps\n${app.python}`)
      : copyable(`${VENV}\n${app.command}`, esc(VENV) + "\n" + esc(app.command).replace(/ (-[^ ]+ ?[^ -][^ ]*|-[^ ]+)/g, " <span>$1</span>")))
    + `<p class="small">${app.command.includes("--gpu") && ["terminal", "python"].includes(way) ? `Without an NVIDIA GPU, leave out <code>${way === "python" ? "gpu=[0]," : "--gpu 0"}</code>. ` : ""}${info.task === "registration" ? "<b>Fixed</b> is the image that stays, <b>moving</b> the one brought onto it. The two must already overlap when opened together: the benchmark gives each pair such a start. " : ""}${asked.length ? `<b>points.fcsv</b> says where the structure is: points of 3D Slicer, each named ${[asked.includes("click") && "<code>positive</code> (on it) or <code>negative</code> (off it)", asked.includes("box") && "<code>box</code> (two opposite corners around it)"].filter(Boolean).join(", or ")}. ` : ""}<a href="${DOCS("read", "using-a-method")}" rel="noopener">What it needs, and what to do with its result</a>.</p>`
    + (over ? `<p class="ends"><a class="btn" href="#/method/${esc(name)}">${n ? `Its results on ${n} dataset${n > 1 ? "s" : ""}` : "Its page"}</a><a href="${esc(app.url)}" rel="noopener">Its files on Hugging Face</a></p>` : "")
    + `</div></section>`;
};
// What a dataset is, in a line: its cases, its modalities, its region.
const kind = d => `${noun(d, SETS[d].cases.length)} · ${esc(SETS[d].modalities.map(m => MODALITY[m] ?? m).join(" – "))} · ${esc(SETS[d].anatomy.join(", "))}`;
const setCard = dataset => { const set = SETS[dataset]; return `<a class="shot" href="#/dataset/${esc(dataset)}" data-find="${esc(wordsOf(dataset))}">`
  + picture(dataset) + `<div><b>${esc(set.title)}</b><span>${kind(dataset)}</span>`
  + `<span class="tags">${tag(TASKS[set.task])}${apart(dataset)}</span><span>${grades(dataset)}</span></div></a>`; };

// `beside`: what stands beside the title (a dataset's star).
const banner = (eyebrow, heading, lede, extra = "", beside = "") => `<div class="sub"><div class="wrap">`
  + (eyebrow ? `<div class="eyebrow">${eyebrow}</div>` : "") + (beside ? `<div class="titled"><h1>${heading}</h1>${beside}</div>` : `<h1>${heading}</h1>`)
  + (lede ? `<p class="lede">${lede}</p>` : "") + extra + `</div></div>`;

// A page's sections, one under the other.
const sections = content => `<div class="wrap"><div class="rows">${content}</div></div>`;

// What a page says only when asked: a quiet line that opens. The first sight of a page is what answers its question;
// how to read it, what its measures are, its finer choices wait here.
const fold = (summary, body) => `<details class="more"><summary>${summary}</summary><div class="read">${body}</div></details>`;
// A note box, folded: unfolded, it would push the results down.
const notesBox = notes => !notes.length ? ""
  : `<details class="notes"><summary><span>Read before comparing (${notes.length}) <small>${esc(notes.map(n => n.split(".")[0]).filter(topic => topic.length < 30).join(" · "))}</small></span></summary><ul>${notes.map(n => `<li>${esc(n)}</li>`).join("")}</ul></details>`;
