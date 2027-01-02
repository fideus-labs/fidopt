// Small pieces of HTML that every page is made of.
const esc = text => String(text ?? "").replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const attrs = object => Object.entries(object).filter(([, v]) => v != null && v !== false)
  .map(([k, v]) => v === true ? ` ${k}` : ` ${k}="${esc(v)}"`).join("");

// A method by its name, linked to its page when it has one (an app of this machine alone has none), how it is run in a tag
// but in a ranking (`runner` false: the method's page says it).
const methodLink = (method, dataset, runner = true) => { if (method === "identity") return esc(title(method, dataset));
  const [name, how] = named(method);
  return (KNOWN.includes(known(method)) ? `<a href="#/method/${esc(known(method))}"${method.includes("#") ? ` data-to="${esc(method)}"` : ""} title="${esc(title(method))}">${esc(name)}</a>` : esc(name))
    + (how && runner ? tag(how) : ""); };
const LINKED = {};  // by method, the preset its page opens on: that of the line it was reached from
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
// A text whose addresses are links.
const linked = text => text.split(/(https?:\/\/[^\s),"'<>]+)/).map((part, i) => i % 2 ? `<a href="${esc(part)}" rel="noopener">${esc(part.replace(/^https?:\/\//, "").replace(/\/$/, ""))}</a>` : esc(part)).join("");
const tag = (text, tone = "", tip) => `<span class="tag ${tone}"${attrs({title: tip})}>${esc(text)}</span>`;
// What is marked beside a method: its license, or that of the data it learned from, when it is not an open one.
const unopen = why => why ? tag(restricted(why), "warn", `Not open: ${why}.`) : "";
// A few words of it, for a table: its page says the rest.
const restricted = why => why.startsWith("trained on") ? "trained on restricted data" : why.length > 22 ? "restricted" : why;
// A place, in its color.
const pos = p => p == null ? "" : `<span class="pos p${Math.min(p, 4)}">${p}</span>`;
// A license in words, each part linked to its text, and what its holders say where that does not tell it.
const licenseOf = info => info.license.split(" AND ").map(part => D.licenses[part] ?? {name: part})
  .map(l => web(l.url) ? `<a href="${esc(l.url)}" rel="noopener">${esc(l.name)}</a>` : esc(l.name)).join(" and ");
// What keeps a dataset off the official board, the research one ranking it: its license, or the maintainers' word to come.
const apart = dataset => SETS[dataset].admitted ? "" : isOpen(dataset) ? tag("unofficial", "warn", "Brought to the benchmark, not accepted yet: ranked on the research board only.")
  : tag(restricted(SETS[dataset].restriction), "warn", `Not an open license (${SETS[dataset].restriction}): ranked on the research board only.`);
const copyable = (text, shown = esc(text)) => `<div class="copyable"><pre>${shown}</pre><button class="chip copy" type="button" data-script>Copy</button></div>`;
const scroll = (table, cls = "") => `<div class="scroll"><table${attrs({class: cls || null})}>${table}</table></div>`;
// A table wider than its box shows each line as a block, every value under its column's name: nothing is read sideways.
const fitted = globalThis.ResizeObserver && new ResizeObserver(boxes => { for (const {target: box} of boxes) {
  if (box.dataset.width === String(box.offsetWidth)) continue;  // its height alone changed
  box.dataset.width = box.offsetWidth;
  box.classList.remove("stacked");
  if (box.scrollWidth <= box.clientWidth) continue;
  const names = [...box.querySelectorAll("thead tr:last-child th")].map(th => th.innerText.replace(/\s+/g, " ").trim());
  for (const cell of box.querySelectorAll("tbody td")) cell.dataset.label = names[cell.cellIndex] ?? "";
  box.classList.add("stacked");
} });
const fit = () => document.querySelectorAll("#page .scroll").forEach(box => { delete box.dataset.width; fitted.unobserve(box); fitted.observe(box); });
globalThis.document?.fonts?.addEventListener("loadingdone", fit);  // a table is as wide as its font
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
const GRADE = {expert: "by people", "semi-automatic": "by a program, verified by people", automatic: "by a program", synthetic: "simulated, so known", provider: "as released"};
const KIND = {labels: "contours", landmarks: "landmarks", target: "target image"};
const grades = dataset => Object.entries(SETS[dataset].truth.quality || {}).map(([kind, grade]) =>
  `<span class="gt ${esc(grade)}" title="${esc(SETS[dataset].truth[kind + "_about"] ?? (what => typeof what === "object" ? Object.values(what).join(", ") : what)(SETS[dataset].truth[kind]))}">${KIND[kind] ?? esc(kind)} ${GRADE[grade] ?? esc(grade)}</span>`).join(" ");
const surfaceWithin = d => { const {truth: {tolerance_mm: given = 1}, unit = "mm"} = SETS[d];
  return `surface Dice within ${typeof given === "number" ? `${given} ${unit}` : series(Object.entries(given).map(([name, within]) => `${within} ${unit} for ${name.replaceAll("_", " ")}`))}`; };
// What a dataset's results are checked against, in its provider's words.
const checkedAgainst = d => { const {truth} = SETS[d];
  return `<p class="small"><b>Checked against</b> ${grades(d)} ${esc([truth.labels_about ?? (typeof truth.labels === "string" ? truth.labels : ""), truth.landmarks, truth.target,
    truth.tolerance_mm != null && surfaceWithin(d)].filter(Boolean).join(" · "))}</p>`; };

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
const star = d => `<button class="star" type="button" data-star="${esc(d)}" aria-pressed="${FAVORITES.has(d)}" aria-label="Favorite: ${esc(SETS[d].title)}" title="Favorite">`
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
// A method's picture under a line the reader moves: a result as its app shows it on one side, what it was made from on
// the other (preview_input.webp; the same result in gray for an app that carries one picture).
const ACROSS = {registration: ["Aligned", "Before"], synthesis: ["Result", "Input"]};
const scene = (name, lazy = "") => { const ref = D.known[name].app;
  if (!(ref in D.previews)) return "";
  const src = `thumbs/${esc(ref.replace(":", "/"))}`, task = about(name).task ?? "registration", sides = D.previews[ref] && ACROSS[task];
  return `<div class="scene${sides ? " both" : ""}" data-task="${esc(task)}"><span><img src="${src}.webp"${lazy} alt="${esc(named(ref)[0])}: one of its results"><img src="${src}${sides ? ".input" : ""}.webp"${lazy} alt="${sides ? "The same case, before" : ""}">`
    + `${sides ? sides.map(side => `<b>${side}</b>`).join("") : ""}<input type="range" value="56" aria-label="Move the line across the picture"></span></div>`; };
// In the browser, for an app KonfAI Edge runs from Hugging Face (D.edge): KonfAI Edge's block (<konfai-app>), its fields,
// its example and Run on the left, its result on the right in the place of the method's picture. Its other tasks are on
// KonfAI's page of the app.
const APPS = "https://fideus-labs.github.io/KonfAI/apps.html?app=";
// The marks a prompted app takes on the image: one that takes no correction reads its first prompt alone.
const marksOf = ({protocols, corrections, strokes}) => !protocols?.length ? "" : ` prompts="${[...protocols.map(p => p !== "click" ? p : corrections === false ? "positive" : "positive negative"), ...strokes ? ["stroke"] : []].join(" ")}"`;
// JSPI, by which the engine waits on the graphics card: a page drawn ahead has no browser to ask, and links to the one that has.
const RUNS = typeof document === "undefined" || "Suspending" in WebAssembly;
const runHere = name => `<a class="btn primary" href="#/method/${esc(name)}/run" data-here>Run it in your browser</a>`;
const REFUSAL = `<p class="needs" data-script><b>KonfAI Edge cannot run here</b> It needs a computer, with a recent Chrome, Edge or Firefox. Elsewhere, use 3D Slicer, a terminal or Python, below.</p>`;
const inBrowser = (name, method) => { const cases = caseChoice(method); return `<div class="edge">${cases}<konfai-app${cases && " no-example"} ref="${esc(method)}" data-title="${esc(named(appAt(name))[0])}" chain="inference"${marksOf(factsOf(method))}></konfai-app>${scene(name)}`
    + `<p class="small" data-edge-line role="status"></p></div>`; };
// An environment of its own: a system's Python refuses pip.
const venv = pip => `python3 -m venv env && . env/bin/activate\npip install ${pip}`;
// A method's run box: on its page, its picture and what runs it; in the window `over` the page, the app at work alone.
const runBox = (name, config, over = false) => {
  const configs = configurations(name), [, method] = configs.find(([, m]) => m === config) ?? configs[0];
  const info = about(name), app = appOf(method), said = factsOf(method), asked = said.protocols ?? [], [repo, folder] = app.ref.split(":");
  const here = D.edge.includes(app.ref), box = body => `<section class="run"${over ? "" : ` id="run"`} data-method="${esc(name)}" data-config="${esc(method)}">${body}</section>`;
  if (over) return box(`<header class="who"><h2 tabindex="-1" autofocus>${esc(named(appAt(name))[0])}</h2></header>${inBrowser(name, method)}`);
  // the presets its app.json offers: ways to run the app, each a list of settings it applies
  const presets = configs.length > 1 ? `<select class="which" aria-label="Preset" data-script>${configs.map(([text, m]) => `<option value="${esc(m)}"${m === method ? " selected" : ""}>${esc(text)}</option>`).join("")}</select>` : "";
  const processor = text => app.command.includes("--gpu") ? `<p class="small">Without an NVIDIA GPU, leave out <code>${text}</code>.</p>` : "";
  const ways = {
    ...(here && RUNS && {Browser: `<div class="to"><p><b>KonfAI Edge</b> runs it in your browser${info.device === "gpu" ? ", on your graphics card" : ""}: nothing to install, and your images stay on your computer.</p>${runHere(name)}</div>`}),
    Terminal: copyable(`${venv(app.pip)}\n${app.command}`, esc(venv(app.pip)) + "\n" + esc(app.command).replace(/ (-[^ ]+ ?[^ -][^ ]*|-[^ ]+)/g, " <span>$1</span>")) + processor("--gpu 0"),
    Python: copyable(`# pip install konfai-apps\n${app.python}`) + processor("gpu=[0]"),
    "3D Slicer": `<div class="to"><p>The KonfAI extension runs it in 3D Slicer, beside your images: install <b>PyTorch</b> and <b>KonfAI</b> from Slicer's Extensions Manager; in its panel, <b>+</b>, then <b>Add from Hugging Face…</b>, <code>${esc(repo)}</code> and <code>${esc(folder)}</code>.${info.task === "registration" ? " It gives back the alignment: in Transforms, put the moving image under it." : ""}</p>`
      + `<a class="btn" href="https://github.com/vboussot/SlicerKonfAI#-quick-start" rel="noopener">How to install it</a></div>`};
  return box(`${scene(name)}<div class="how"><div class="who"><h2>Run it</h2>${presets}</div>${method.includes("#") ? `<p>${esc(presetOf(method).summary)} License: ${licenseOf(said)}${said.restriction?.startsWith("trained on") ? ` ${unopen(said.restriction)}` : ""}</p>` : ""}${here && !RUNS ? REFUSAL : ""}`
    + `<div class="ways">${Object.entries(ways).map(([text, body], i) => `<details name="way"${i ? "" : " open"}><summary>${text}</summary>${body}</details>`).join("")}</div>`
    + `<p class="small">${rich(told(info, true))}</p><p class="small">${info.task === "registration" ? "<b>Fixed</b> is the image that stays, <b>moving</b> the one brought onto it. " : ""}${asked.length ? `<b>points.fcsv</b> says where the structure is: points of 3D Slicer, each named ${[asked.includes("click") && "<code>positive</code> (on it) or <code>negative</code> (off it)", asked.includes("box") && "<code>box</code> (two opposite corners around it)"].filter(Boolean).join(", or ")}. ` : ""}${said.set?.some(x => x.includes("{modality}")) ? "The command reads a CT: for another image, write its modality in place of <code>CT</code>, <code>MR</code> say. " : ""}<a href="${DOCS("read", "using-a-method")}" rel="noopener">What it needs, and what to do with its result</a>.</p></div>`);
};
// What a dataset is, in a line: its cases, its modalities, its region.
const kind = d => `${noun(d, SETS[d].cases.length)} · ${esc(SETS[d].modalities.map(m => MODALITY[m] ?? m).join(" – "))} · ${esc(SETS[d].anatomy.join(", "))}`;
const setCard = dataset => { const set = SETS[dataset]; return `<a class="shot" href="#/dataset/${esc(dataset)}" data-set="${esc(dataset)}" data-find="${esc(wordsOf(dataset))}">`
  + picture(dataset) + `<div><b>${esc(set.title)}</b><span>${kind(dataset)}</span>`
  + `<span class="tags">${tag(TASKS[set.task])}${apart(dataset)}</span><span>${grades(dataset)}</span></div></a>`; };

// `beside`: what stands beside the title (a dataset's star).
const banner = (eyebrow, heading, lede, extra = "", beside = "") => `<div class="sub"><div class="wrap">`
  + (eyebrow ? `<div class="eyebrow">${eyebrow}</div>` : "") + (beside ? `<div class="titled"><h1>${heading}</h1>${beside}</div>` : `<h1>${heading}</h1>`)
  + (lede ? `<p class="lede">${lede}</p>` : "") + extra + `</div></div>`;

// What an app says of itself at length, in the HTML of its app.json: words in bold, in italics or in code, line breaks and
// https links are kept, any other markup shows as it is written.
const rich = html => esc(html).replace(/&lt;(\/?(?:b|i|cite|code)|br) ?\/?&gt;/g, "<$1>")
  .replace(/&lt;a href=(&quot;|')(https:\/\/[^\s'<>]+?)\1&gt;(.*?)&lt;\/a&gt;/gis, `<a href="$2" rel="noopener">$3</a>`).replace(/&amp;(#?\w+;)/g, "&$1");
// What a method asks before it runs, a paragraph of its text, said where it is run; the rest is told under About.
const NEEDS = "<b>Before you run it.</b>";
const told = (m, needs) => (m.about ?? "").split("<br><br>").filter(part => part.startsWith(NEEDS) === needs).join("<br><br>");
// Whose method it is and what to cite, as its app.json says; an arXiv number or a DOI in it is a link.
const reference = m => m.paper.split(/(arXiv[:\s]+(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[a-z]{2})?\/\d{7})(?:v\d+)?|(?:doi[:\s]+|https:\/\/doi\.org\/)?10\.\d{4,}\/\S*[^\s.,;)])/i).map((text, i) => { if (!(i % 2)) return esc(text);
  const id = encodeURIComponent(text.replace(/^(?:arXiv|doi)[:\s]+/i, "")).replaceAll("%2F", "/"), at = /^arXiv/i.test(text) ? "arxiv.org/abs" : "doi.org";
  return `<a href="${/^https:/i.test(text) ? esc(text) : `https://${at}/${id}`}" rel="noopener">${esc(text)}</a>`; }).join("");
const credit = m => `<p class="by">${[m.paper && `By ${reference(m)}`, web(m.source) && `<a href="${esc(m.source)}" rel="noopener">${/github|gitlab/.test(m.source) ? "Their code" : "Its source"} ↗</a>`].filter(Boolean).join(" · ")}</p>`;

// A page's sections, one under the other.
const sections = content => `<div class="wrap"><div class="rows">${content}</div></div>`;

// What a page says only when asked: a quiet line that opens. The first sight of a page is what answers its question;
// how to read it, what its measures are, its finer choices wait here.
const fold = (summary, body, open = false) => `<details class="more"${open ? " open" : ""}><summary>${summary}</summary><div class="read">${body}</div></details>`;
// A note box, folded: unfolded, it would push the results down. What the truth says, and does not, is read before any
// number: it alone stays in sight.
const notesBox = notes => {
  const {truth = [], rest = []} = Object.groupBy(notes, n => n.startsWith("Truth. ") ? "truth" : "rest");
  return truth.map(n => `<p class="truth"><b>What is measured.</b> ${esc(n.slice("Truth. ".length))}</p>`).join("") + (!rest.length ? ""
    : `<details class="notes"><summary><span>Read before comparing (${rest.length}) <small>${esc(rest.map(n => n.split(".")[0]).filter(topic => topic.length < 30).join(" · "))}</small></span></summary><ul>${rest.map(n => `<li>${esc(n)}</li>`).join("")}</ul></details>`);
};
