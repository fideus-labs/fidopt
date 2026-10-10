// Small pieces of HTML that every page is made of.
const esc = text => String(text ?? "").replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const attrs = object => Object.entries(object).filter(([, v]) => v != null && v !== false)
  .map(([k, v]) => v === true ? ` ${k}` : ` ${k}="${esc(v)}"`).join("");

const methodLink = method => method === "identity" ? esc(title(method))
  : `<a href="#/method/${esc(base(method))}" title="${esc(title(method))}">${esc(title(method))}</a>`;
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
const device = method => method === "identity" ? "" : `<span class="dev">${esc(METHODS[base(method)]?.device.toUpperCase() ?? "")}</span>`;
const scroll = (table, cls = "") => `<div class="scroll"><table${attrs({class: cls || null})}>${table}</table></div>`;
const list = items => `<ul class="plain">${items.map(item => `<li>${item}</li>`).join("")}</ul>`;

// The change against no registration: green when the method did better, red when it did worse, "=" when it is the same.
function change(dataset, key, value) {
  const reference = zero(dataset)?.[key], diff = gain(dataset, key, value), digits = METRIC[key].digits;
  if (diff == null) return "";
  const same = Math.abs(diff) < 0.5 * 10 ** -digits, raw = value - reference;
  return `<span class="d ${same ? "" : diff > 0 ? "up" : "dn"}" title="No registration: ${shown(key, reference)}">`
    + `${same ? "=" : (raw > 0 ? "+" : "−") + Math.abs(raw).toFixed(digits)}</span>`;
}

// Who or what made the annotations a dataset is checked against, as badges.
const GRADE = {expert: "by experts", "semi-automatic": "by a program, verified by people", automatic: "by a program", synthetic: "a known deformation", provider: "as released"};
const KIND = {labels: "contours", landmarks: "landmarks"};
const grades = dataset => Object.entries(SETS[dataset].truth.quality || {}).map(([kind, grade]) =>
  `<span class="gt ${esc(grade)}" title="${esc(SETS[dataset].truth[kind])}">${KIND[kind] ?? esc(kind)} ${GRADE[grade] ?? esc(grade)}</span>`).join(" ");

// The bar of sections, the band under it, the list on the left.
const SECTIONS = [
  {to: () => "explore/all+all+all+people", text: "Leaderboards", pages: ["explore", "track", "dataset", "coverage"]},
  {to: () => "corpus", text: "Datasets", pages: ["corpus"]},
  {to: () => "images", text: "Images", pages: ["images"]},
  {to: () => "methods", text: "Methods", pages: ["methods", "method"]},
  {to: () => "submit", text: "Submit", pages: ["submit"]},
  {to: () => "about", text: "About", pages: ["about", "protocol", "machines"]},
];
const topnav = page => SECTIONS.map(s => `<a href="#/${s.to()}"${s.pages.includes(page) ? ` aria-current="page"` : ""}>${s.text}</a>`).join("");

const banner = (eyebrow, heading, lede, extra = "") => `<div class="sub"><div class="wrap">`
  + (eyebrow ? `<div class="eyebrow">${eyebrow}</div>` : "") + `<h1>${heading}</h1>`
  + (lede ? `<p class="lede">${lede}</p>` : "") + extra + `</div></div>`;

function subnav(page, name) {
  const here = (kind, key) => page === kind && (key === undefined || key === name) ? ` aria-current="page"` : "";
  const open = page === "track" ? name : page === "dataset" ? trackOf(name) : null;
  const datasets = list => `<ul>${list.map(d => `<li><a href="#/dataset/${esc(d)}"${here("dataset", d)}>${esc(SETS[d].title)}</a></li>`).join("")}</ul>`;
  const item = t => `<li><a href="#/track/${esc(t)}"${here("track", t)}>${esc(TRACKS[t].title)}<span>${TRACKS[t].datasets.length}</span></a>`
    + (open === t ? datasets(TRACKS[t].datasets) : "") + `</li>`;
  const group = (heading, items, tip) => items.length ? `<div><h2${attrs({title: tip})}>${heading}</h2><ul>${items.join("")}</ul></div>` : "";
  return `<nav class="subnav" aria-label="Leaderboards">`
    + group("Explore", [`<li><a href="#/explore/all+all+all+people"${page === "explore" ? ` aria-current="page"` : ""}>By setting, modalities and region</a></li>`])
    + group("Leaderboards", MAIN.map(item))
    + group("No human annotation", APART.map(item), "Nobody annotated these datasets by hand: results are checked against the output of a program")
    + group("Other datasets", loose.length ? [datasets(loose)] : [])
    + group("Overview", [`<li><a href="#/coverage"${here("coverage")}>What has been run</a></li>`])
    + `</nav>`;
}
const split = (page, name, content) => `<div class="wrap"><div class="split">${subnav(page, name)}<div>${content}</div></div></div>`;
const tabs = items => `<nav class="tabs" aria-label="Parts of the page">${items.map(([href, text, current, count]) =>
  `<a href="${href}"${current ? ` aria-current="page"` : ""}>${esc(text)}${count != null ? `<span>${count}</span>` : ""}</a>`).join("")}</nav>`;

// A note box, folded when it would push the results down.
const notesBox = (notes, folded) => !notes.length ? "" : folded
  ? `<details class="notes"><summary>Read before comparing (${notes.length})</summary><ul>${notes.map(n => `<li>${esc(n)}</li>`).join("")}</ul></details>`
  : `<div class="callout"><h2>Read before comparing</h2><ul>${notes.map(n => `<li>${esc(n)}</li>`).join("")}</ul></div>`;
