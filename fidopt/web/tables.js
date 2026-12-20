// The tables: a leaderboard, a dataset's results, its results case by case, what has been run.

// A cell coloured by a method's place in a dataset's table: the darker, the better.
// The case of a dataset to open a method's result on: the first whose image is kept, else the first.
const firstSeen = (dataset, method) => { const l = SETS[dataset].board.find(l => l.method === method); return SETS[dataset].cases.find(pair => l?.rows?.[pair] && !l.rows[pair].error) ?? SETS[dataset].cases[0]; };
function placeCell(dataset, line, cls) {
  const set = SETS[dataset], lines = ranked(dataset), p = place(lines, line), key = mainMetric(dataset);
  const tip = `${title(line.method)} on ${set.title}: ${label(key, dataset)} ${shown(key, line[key])}`;
  const look = viewAttrs(dataset, firstSeen(dataset, line.method), line.method);  // a place opens that result's images
  if (p == null) return `<td class="${cls} part" title="${esc(tip)}, ${line.cases} of ${noun(dataset, line.of)}: look at it"><a${look}>${line.cases}/${line.of}</a></td>`;
  const strength = lines.length > 1 ? 1 - (p - 1) / (lines.length - 1) : 1;
  return `<td class="${cls}${strength > 0.62 ? " hi" : ""}" style="--s:${(8 + 74 * strength).toFixed(0)}%" title="${esc(tip)}, place ${p} of ${lines.length}`
    + `${line.failed ? `, ${line.failed} failed` : ""}: look at it"><a${look}>${p}</a>${line.failed ? `<i class="fail"></i>` : ""}</td>`;
}
const emptyCell = (dataset, method, cls) => METHODS[base(method)] && !SETS[dataset].applicable.includes(method)
  ? `<td class="${cls} na" title="${esc(title(method))} does not apply to ${esc(SETS[dataset].title)}">n/a</td>`
  : `<td class="${cls}" title="${esc(title(method))}: not run on ${esc(SETS[dataset].title)} yet"></td>`;
const cellFor = (dataset, method, cls) => {
  const line = lineOf(dataset, method);
  return line ? placeCell(dataset, line, cls) : emptyCell(dataset, method, cls);
};
// A method's score on a dataset's main measure, in a problem's ranking, in bold where it is the best of the column
// (`top`, bestOf's): it leads to the dataset's page, its whole table.
function scoreCell(dataset, method, top) {
  const line = lineOf(dataset, method), key = mainMetric(dataset), go = attrs({href: `#/dataset/${dataset}`});
  if (!line) return emptyCell(dataset, method, "pl");
  const tip = `${title(line.method)} on ${SETS[dataset].title}: ${label(key, dataset)} ${shown(key, line[key])}`;
  if (line.rank == null) return `<td class="pl part" title="${esc(tip)}, ${line.cases} of ${noun(dataset, line.of)}: the dataset's whole table"><a${go}>${line.cases}/${line.of}</a></td>`;
  return `<td class="pl${isBest(top, key, line) ? " best" : ""}" title="${esc(tip)}${line.failed ? `, ${line.failed} failed` : ""}: the dataset's whole table">`
    + `<a${go}>${shown(key, line[key])}</a>${line.failed ? `<i class="fail"></i>` : ""}</td>`;
}

// A leaderboard: one row a method, its mean rank, its score on each dataset. While no method has run on every
// dataset, a provisional order: the methods that cover the most datasets first, then by their mean place on those.
const covered = line => Object.keys(line.ranks || {}).length;
const meanPlace = line => line.rank ?? Object.values(line.ranks || {}).reduce((a, b) => a + b, 0) / (covered(line) || 1);
// The uncertainty at this number of cases: a mean's 95% interval, the places a line tied with its neighbours could
// hold, and over several datasets the mean of those places, low and high (PROTOCOL 5).
const ci = (l, k) => l.ci?.[k] == null ? "" : `<small class="ci"> ±${shown(k, l.ci[k])}</small>`;
const tied = l => l.places && l.places[0] !== l.places[1];
// A line's place, or the places it could hold where it is tied ("2–4"), coloured by the place it holds.
const heldPlace = (lines, l) => pos(place(lines, l), tied(l) ? `${l.places[0]}–${l.places[1]}` : undefined);
const spread = l => tied(l) ? `<small class="ci" title="Tied with its neighbours: it could hold any of these places">${l.places[0]}–${l.places[1]}</small>` : "";
function range(datasets, line) {
  const held = datasets.map(d => lineOf(d, line.method)?.places).filter(Boolean);
  const mean = i => held.reduce((a, p) => a + p[i], 0) / held.length;
  return held.length === datasets.length && mean(0) !== mean(1) ? `${num(mean(0), 1)}–${num(mean(1), 1)}` : "";
}
// Which way a measure is better, beside its name.
const arrow = better => `<span role="img" aria-label="${better > 0 ? "higher" : "lower"} is better" title="${better > 0 ? "Higher" : "Lower"} is better">${better > 0 ? "↑" : "↓"}</span>`;

// The measures a dataset's order averages the ranks of (tables.ranked): those every ranked line has, less the ones
// only shown and those the dataset does not rank.
const orderedOn = d => Object.keys(METRIC).filter(k => !SHOWN.has(k) && !(SETS[d].unranked || []).includes(k)
  && ranked(d).length && ranked(d).every(l => l[k] != null));
// What a dataset's ranked measures check, in a few words; a registration's SDlogJ adds the smoothness of its deformation.
const AIM = {registration: "accuracy", segmentation: "how well the outlines match the ground truth", synthesis: "how close the image is to its target"};
// What a case a method fails on counts as, task by task.
const FAILS = {registration: "A failed pair counts as not registered.", segmentation: "A failed case counts as an empty label map.",
               synthesis: "No image stands in for a failed case: the line is incomplete and not ranked."};
// What keeps a line off a ranking, in a few words.
const why = (d, l) => l.tier === 2 ? "challenge settings" : l.cases < l.of ? `${l.cases} of ${noun(d, l.of)}` : "";
const notRanked = items => !items.length ? "" : `<details class="more"><summary>${items.length} method${items.length > 1 ? "s" : ""} not ranked here yet</summary>`
  + `<div class="read">${list(items)}</div></details>`;

// Who leads a ranking, in a sentence: the lines in first place and, on one dataset, those tied with them (whose places
// start at 1); over several datasets (`over`), the best mean rank.
function answer(lines, dataset, over) {
  const name = l => `<b>${esc(named(l.method, dataset)[0])}</b>`, first = lines.filter(l => place(lines, l) === 1), one = first.length === 1;
  if (!first.length) return "";
  if (over) return `<p class="answer">${series(first.map(name))} ${one ? "leads, with" : "share"} the best mean rank over the ${over} datasets.</p>`;
  const close = lines.filter(l => !first.includes(l) && l.places?.[0] === 1);
  return `<p class="answer">${series(first.map(name))} ${one ? "leads" : "share first place"}${close.length ? `; ${series(close.map(name))} `
    + `${close.length > 1 ? "are" : "is"} tied with ${one ? "it" : "them"}: the test cannot tell them apart` : ""}.</p>`;
}

// How a dataset's table is ordered, in a sentence: the measures whose ranks it averages, and what they check.
const orderedBy = d => { const keys = orderedOn(d), names = series(keys.map(k => METRIC[k].name));
  return `<p class="small">Ordered by ${keys.length > 1 ? `the mean of each method's ranks on ${names}` : names}: `
    + `${AIM[SETS[d].task]}${keys.includes("sdlogj") ? ", and a smooth deformation" : ""}.</p>`; };
// Under a table whose lines can be tied: what the places of a tied line say.
const tieLine = lines => { const first = lines.find(tied);
  return first ? `<p class="small">${first.places[0]}–${first.places[1]}: tied, the test cannot tell these apart; each could hold any of these places.</p>` : ""; };

// A challenge, one dataset, in a problem's ranking: its methods in their order, with the measures that order averages
// the ranks of. The dataset's own page has the whole table.
function oneDataset(d, scope, here) {
  const set = SETS[d], lines = ranked(d).toSorted((a, b) => a.rank - b.rank), keys = orderedOn(d), top = bestOf(lines, keys), reference = zero(d);
  const word = NOUN[set.task];
  const row = l => `<tr${attrs({class: l.rank == null ? "ref" : null})}>`
    + `<td class="c">${heldPlace(lines, l)}</td>`
    + `<td class="name">${methodLink(l.method, d, false)}${l.rank == null ? tag("reference", "", "Not ranked: what a method is measured against") : ""}${scoutMark(scope, l.method)}</td>`
    + keys.map(k => `<td class="n${l.rank != null && isBest(top, k, l) ? " best" : ""}">${shown(k, l[k])}</td>`).join("")
    + `<td><a class="see"${viewAttrs(d, firstSeen(d, l.method), l.method)} aria-label="Images: ${esc(title(l.method, d))}">Images</a></td></tr>`;
  const listed = new Set(lines.map(l => l.method)), rest = set.board.filter(l => l.rank == null && l.method !== "identity" && !listed.has(l.method));
  const waiting = notRanked([...new Map(rest.map(l => [l.method, `${methodLink(l.method, d, false)} <span class="small">${esc(why(d, l))}</span>`])).values()]);
  if (!lines.length) return `<p class="answer">Waiting for a method: none has a result on every ${word} here yet.</p>${boardLink(here)}${waiting}`;
  return orderedBy(d) + answer(lines, d)
    + scroll(`<thead><tr><th class="c">Place</th><th>Method</th>${keys.map(k => `<th class="n">${esc(label(k, d))} ${arrow(METRIC[k].better)}</th>`).join("")}<th></th></tr></thead>`
      + `<tbody>${[...lines, ...(reference && reference.rank == null ? [reference] : [])].map(row).join("")}</tbody>`, "ranking")
    + tieLine(lines) + boardLink(here) + waiting
    + fold("How it is ranked", `<p class="small">A method's rank on a measure is its place among the methods here on that measure; the order is the mean `
      + `of those ranks, so the first is not always the best in every column. The best value of each column is in bold. Two neighbours are tied when a paired `
      + `Wilcoxon test on the ${word}s does not find the upper one better on ${esc(label(mainMetric(d), d))} (5%). `
      + `A method is ranked once it has a result on every ${word}. ${FAILS[set.task]}</p>`
      + `<p class="small">${setLink(d, "The dataset's page")} has the whole table: the 95% intervals, `
      + `${reference && reference.rank == null ? `the change against ${esc(title("identity", d).toLowerCase())}, ` : ""}the time and the memory.</p>`
      + `<p class="small">${legend(lines)}</p>` + (readOn(scope).length ? INSPECTED : ""));
}

// A problem on several datasets: each method's mean rank and its score on each; while no method has run on every
// dataset, a provisional order: the methods that cover the most datasets first, then by their mean place on those.
function placesTable(datasets, lines, scope) {
  const top = lines.filter(l => l.rank != null);
  const provisional = !top.length, shownLines = provisional
    ? lines.filter(covered).sort((a, b) => covered(b) - covered(a) || meanPlace(a) - meanPlace(b)) : top;
  const best = Object.fromEntries(datasets.map(d => [d, bestOf(shownLines.map(l => lineOf(d, l.method)).filter(l => l?.rank != null), [mainMetric(d)])]));
  const head = `<thead><tr><th class="c">Place</th><th class="name">Method</th><th class="n" title="The mean of the method's ranks on the datasets; beside it, the mean of the places it could hold on each, low and high">Mean rank ${arrow(-1)}</th>`
    + (provisional ? `<th class="n" title="The datasets this method has a complete result on">Datasets</th>` : "")
    + datasets.map(d => `<th class="wrap">${setLink(d)}<br>${esc(label(mainMetric(d), d))} ${arrow(METRIC[mainMetric(d)].better)}${SETS[d].admitted ? "" : `<br>${SETS[d].unofficial ? tag("unofficial", "warn", "Brought to the benchmark; the maintainers have not accepted it yet.") : tag(SETS[d].use ?? "restricted", "warn", SETS[d].licence)}`}</th>`).join("") + `</tr></thead>`;
  const row = (line, i) => { const r = provisional ? "" : range(datasets, line);
    return `<tr><td class="c">${provisional ? `<span class="pos">${i + 1}</span>` : pos(place(lines, line))}</td>`
      + `<td class="name">${methodLink(line.method, datasets[0], false)}${scoutMark(scope, line.method)}</td><td class="n${provisional ? " soft" : ""}">${num(meanPlace(line), 2)}${r ? ` <small class="range">${r}</small>` : ""}</td>`
      + (provisional ? `<td class="n soft">${covered(line)} of ${datasets.length}</td>` : "")
      + datasets.map(d => scoreCell(d, line.method, best[d])).join("") + `</tr>`; };
  const table = rows => scroll(head + `<tbody>${rows.map(row).join("")}</tbody>`, "places");
  if (provisional)
    return (shownLines.length ? `<div class="note small">Provisional: no method has run on every dataset here yet. The methods `
      + `that cover the most datasets come first, then the lower mean place on those.</div>${table(shownLines)}`
      : `<p class="small">No method has a complete result on any dataset here yet.</p>`);
  const example = top.map(l => range(datasets, l)).find(Boolean);
  return `<p class="small">Ordered by the mean rank over the ${datasets.length} datasets; on each, a method's rank is the mean of its ranks on that dataset's measures.</p>`
    + answer(top, datasets[0], datasets.length) + table(top)
    + (example ? `<p class="small">${example} beside a mean rank: the mean of the places the method could hold on each dataset, lowest and highest, where the test cannot tell it from its neighbours.</p>` : "");
}
// The ranking of one kind of problem over its datasets, how it is ranked, and the way to the other board from `here`,
// the page's address.
const ranking = (datasets, lines, here) => { const scope = datasets.join("+");
  if (datasets.length === 1) return oneDataset(datasets[0], scope, here);
  const task = SETS[datasets[0]]?.task, word = NOUN[task];  // none: every dataset of the problem kept off this board
  return placesTable(datasets, lines, scope) + boardLink(here) + (lines.some(l => l.rank != null) ? fold("How it is ranked", `<p class="small">Under each dataset, `
    + `the method's score on that dataset's main measure, the best of the column in bold. A score is not a rank: a method's rank on a dataset is the mean of its `
    + `ranks on every measure the dataset ranks, so the best score there does not always hold the best rank. The mean rank averages those ranks over the `
    + `${datasets.length} datasets. A method is ranked once it has a result on every ${word} of every one of them. ${FAILS[task]} A red dot beside a score: `
    + `some ${word}s failed there.</p><p class="small">A score opens that dataset's page: every measure, the ties, the 95% intervals, the time, the memory and the images.</p>`
    + `<p class="small">${legend(datasets.flatMap(ranked))}</p>` + (readOn(scope).length ? INSPECTED : "")) : ""); };
// Official or research: the same page under the other board, as a link under a ranking or a gallery.
const boardLink = path => !path ? "" : `<p class="small">${RESEARCH
  ? `The research board: it also ranks the datasets whose licence does not allow a public leaderboard. <a href="${esc(path)}?official">Official board</a>`
  : `<a href="${esc(path)}?research">Research board</a>: also ranks the datasets whose licence does not allow a public leaderboard.`}</p>`;

// A choice among datasets or methods: one row a facet, each option with the number it would leave; `first`, a row of
// another kind before them.
function facetRows(choice, facets, link, count, first = "") {
  return `<div class="facets">${first}` + Object.entries(facets).map(([f, facet]) => {
    const options = [["all", "All"], ...Object.entries(facet.options)];
    return `<div class="facet"><span>${facet.title}</span><div>` + options.map(([value, text]) => {
      const next = {...choice, [f]: value}, n = count(next), here = choice[f] === value;
      return n || here ? `<a class="chip${here ? " on" : ""}" href="${esc(link(next))}"${here ? ` aria-current="true"` : ""}>${esc(text)}<small>${n}</small></a>` : "";
    }).join("") + `</div></div>`;
  }).join("") + `</div>`;
}

// The first lines of a dataset's ranking, as a list: each with the place it holds (the places it could hold where the
// test cannot tell it from its neighbours), its name (how it runs the model, where two of them run it) and its score
// on the main measure, the best of the ranked lines marked as in the dataset's table.
function podium(d, n) {
  const lines = ranked(d).toSorted((a, b) => a.rank - b.rank), key = mainMetric(d), top = bestOf(lines, [key]), first = lines.slice(0, n).map(l => [l, ...named(l.method, d)]);
  const who = (name, how) => esc(name) + (how && first.filter(x => x[1] === name).length > 1 ? `<small>${esc(how)}</small>` : "");
  return `<ol class="podium">${first.map(([l, name, how]) => `<li>${heldPlace(lines, l)}<span class="who">${who(name, how)}</span><b${isBest(top, key, l) ? ` class="best"` : ""}>${shown(key, l[key])}</b></li>`).join("")}</ol>`;
}
// The measure a dataset's scores are in, and which way is better.
const measure = d => `${esc(label(mainMetric(d), d))} ${arrow(METRIC[mainMetric(d)].better)}`;
// A challenge at a glance, in the home page's window: its name, what it is, its first five lines; the whole card opens
// its leaderboard.
function glance(d) {
  const n = ranked(d).length;
  // its title an h2: the window follows the page's h1, and a heading's level says its place, not its size
  return `<article class="card linked"><header><h2><a href="#/dataset/${esc(d)}">${esc(SETS[d].title)}</a></h2><span>${kind(d)} · ${measure(d)}</span></header>${podium(d, 5)}`
    + `<footer><span>${n > 5 ? `${n - 5} more ranked` : ""}</span><span class="go">Full leaderboard</span></footer></article>`;
}
// A challenge, as a card on its task's page: its picture, what it is, and its first three lines under how many are
// ranked. Its title opens the dataset's page from anywhere on the card; its star and its Compare box (ticked to rank
// it with others, app.js) stay controls of their own.
function challengeCard(d, hidden = false) {
  const n = ranked(d).length;
  return `<article class="shot challenge" data-dataset="${esc(d)}"${hidden ? " hidden" : ""}>${thumb(d, true)}<div><b><a class="card-link" href="#/dataset/${esc(d)}">${esc(SETS[d].title)}</a></b><span>${kind(d)}${apart(d)}</span>`
    + (!n ? `<span class="wait">Waiting for a method</span>` : `<span class="of"><span>${n} ranked</span><span>${measure(d)}</span></span>${podium(d, 3)}`)
    + `<label class="compare" data-script><input type="checkbox" name="compare" value="${esc(d)}"${PICKED.has(d) ? " checked" : ""}>Compare</label></div>${star(d)}</article>`;
}
function datasetCard(dataset) {
  const set = SETS[dataset], key = mainMetric(dataset), lines = ranked(dataset), reference = zero(dataset);
  const more = set.board.filter(l => l.rank == null && l.method !== "identity").length;
  const keys = [key, ...(lines.some(l => l.sdlogj != null) ? ["sdlogj"] : [])], top = bestOf(lines, keys);
  const cell = (l, k) => `<td class="n${isBest(top, k, l) ? " best" : ""}">${shown(k, l[k])}</td>`;
  return `<article class="card"><header><h3>${setLink(dataset)}</h3><span>${noun(dataset, set.cases.length)} · ordered on ${keys.map(k => METRIC[k].name).join(" and ")} ${apart(dataset)}</span></header>`
    + (lines.length ? `<table class="mini"><thead><tr><th class="c">#</th><th>Method</th><th class="n">${esc(label(key, dataset))}</th>${reference ? `<th class="n">Change</th>` : ""}`
      + (keys[1] ? `<th class="n">SDlogJ</th>` : "") + `</tr></thead><tbody>`
      + lines.map(l => `<tr><td class="c">${pos(place(lines, l))}</td><td class="name">${methodLink(l.method, dataset, false)}</td>${cell(l, key)}`
        + `${reference ? `<td class="n">${l === reference ? "" : change(dataset, key, l[key])}</td>` : ""}${keys[1] ? cell(l, "sdlogj") : ""}</tr>`).join("")
      + (reference && reference.rank == null ? `<tr class="ref"><td></td><td>${esc(title("identity", dataset))}</td><td class="n">${shown(key, reference[key])}</td><td></td>`
        + (keys[1] ? `<td class="n">${shown("sdlogj", reference.sdlogj)}</td>` : "") + `</tr>` : "") + `</tbody></table>`
      : `<p class="none">No method has a result on every ${NOUN[set.task]} here yet.</p>`)
    + `<footer><span>${more ? more + " more, not ranked" : ""}</span>${setLink(dataset, "Full table")}</footer></article>`;
}

// The datasets' own tables, as cards: those with a ranked method; the others named on one line, not as empty cards.
function scoresByDataset(datasets, intro = "") {
  const done = datasets.filter(d => ranked(d).length), waiting = datasets.filter(d => !ranked(d).length);
  return `<section>` + (done.length ? fold(`By dataset: the scores (${done.length})`, `${intro}<div class="cards">${done.map(datasetCard).join("")}</div>`) : "")
    + (waiting.length ? fold(`${waiting.length} dataset${waiting.length > 1 ? "s" : ""} without a ranked method yet`, `<p class="small">${waiting.map(d => setLink(d)).join(", ")}.</p>`) : "") + `</section>`;
}

// The best value of each measure among lines, as shown: the highest Dice, the lowest of the others. A value that more
// than two lines share once rounded marks nothing (five 0.00 folds say no more than one).
const FORMAT = {sdlogj: v => num(v, 3), folds: v => num(100 * v, 2), seconds: v => num(v, 0), ram_mb: v => num(v / 1024, 1), vram_mb: v => num(v / 1024, 1)};
const formatted = (k, v) => v == null ? "" : (FORMAT[k] ?? (x => shown(k, x)))(v);
function bestOf(lines, keys) {
  const better = {seconds: -1, ram_mb: -1, vram_mb: -1, folds: -1};
  return Object.fromEntries(keys.map(k => {
    const values = lines.map(l => l[k]).filter(v => v != null && (k !== "vram_mb" || v > 0));
    if (!values.length) return [k, undefined];
    const top = formatted(k, (METRIC[k]?.better ?? better[k]) > 0 ? Math.max(...values) : Math.min(...values));
    return [k, values.filter(v => formatted(k, v) === top).length > 2 ? undefined : top];
  }));
}
const isBest = (top, k, l) => top[k] !== undefined && formatted(k, l[k]) === top[k];

// What has been run: every method on every dataset of a task.
function coverageTable(task) {
  const groups = groupsByTrack(task), columns = groups.flatMap(g => g[1]);
  const methods = [...new Set(columns.flatMap(d => SETS[d].board.map(l => l.method)))].filter(m => m !== "identity");
  const count = m => columns.filter(d => lineOf(d, m)?.rank != null).length;
  methods.sort((a, b) => count(b) - count(a) || title(a).localeCompare(title(b)));
  return scroll(`<thead><tr><th class="row" rowspan="2"></th>${groups.map(([t, ds]) => `<th class="grp" colspan="${ds.length}">${esc(t)}</th>`).join("")}</tr>`
      + `<tr>${columns.map(d => `<th class="col"><a href="#/dataset/${esc(d)}" title="${esc(SETS[d].title)}">${esc(d)}</a></th>`).join("")}</tr></thead><tbody>`
      + methods.map(m => `<tr><th class="row">${methodLink(m)}</th>${columns.map(d => cellFor(d, m, "")).join("")}</tr>`).join("") + `</tbody>`, "matrix")
    + PLACES_LEGEND;
}
const PLACES_LEGEND = `<div class="legend"><span><i style="background:var(--accent);color:var(--accent-ink)">1</i> place in that table, 1 is best</span>`
  + `<span><i style="color:var(--warn)">2/10</i> cases done, not ranked yet</span><span><i>n/a</i> does not apply</span><span><i></i> not run</span>`
  + `<span><i><b style="display:block;width:5px;height:5px;border-radius:50%;background:var(--bad)"></b></i> some cases failed</span></div>`;

// A dataset's results: grouped by what the numbers say, no registration under them; apart, the results run with a
// challenge's settings, and folded, those that are not ranked (pairs still missing). A line that failed everywhere is not on the site (site.py). An older
// run of a method, once a later one is ranked, is not shown: a board says where a method stands, not where it stood.
// KonfAI Scout's reports on a method's results of a dataset, or on one of its cases: a
// result is read once a structure, so a case may have several.
const readBy = (dataset, method, name) => (D.scout ?? []).filter(r => r.dataset === dataset && r.method === method && (name == null || r.case === name));
// The same reports over a ranking's datasets (`scope`: a dataset, or datasets joined by +).
const readOn = (scope, method) => (D.scout ?? []).filter(r => scope.split("+").includes(r.dataset) && (!method || r.method === method));
// What Scout made of a method's results there, under the method's name in a dataset's table: it opens the reports.
const inspected = (scope, method) => { const read = readOn(scope, method), bad = read.filter(r => r.verdict === "defective").length;
  return !read.length ? "" : `<a class="read${bad ? " found" : ""}" href="#/method/${esc(known(method))}/scout" title="KonfAI Scout, a vision model, read ${read.length} of its results here and calls ${bad} defective: read what it wrote">`
    + `Scout ${bad ? `<b>${bad}</b> of ${read.length} defective` : `${read.length} read, none defective`}</a>`; };
// The same, in a ranking: one quiet word beside the name, which opens what Scout wrote on the method.
const scoutMark = (scope, method) => { const read = readOn(scope, method), bad = read.filter(r => r.verdict === "defective").length;
  return !read.length ? "" : `<a class="read mark${bad ? " found" : ""}" href="#/method/${esc(known(method))}/scout" title="KonfAI Scout, a vision model, read ${read.length} of its results here and calls ${bad} defective">Scout</a>`; };
const INSPECTED = `<p class="small"><b>Scout</b>, with a method's name: KonfAI Scout, a vision model, read its results here and wrote what it found. It opens what Scout wrote.</p>`;

function resultsTable(name) {
  const set = SETS[name], lines = set.board, main = mainMetric(name), skipped = set.unranked || [], reg = set.task === "registration", word = NOUN[set.task];
  const others = Object.keys(METRIC).filter(k => k !== main && k !== "sdlogj" && lines.some(l => l[k] != null));
  const top = lines.filter(l => l.rank != null), tuned = lines.filter(l => l.tier === 2);
  const older = l => l.cases === l.of;  // whole and unranked: a later run of the method holds its place
  const placed = new Set(top.map(l => l.method));  // a whole unranked run is left out only where the method has a ranked line
  const rest = lines.filter(l => l.rank == null && l.tier !== 2 && l.method !== "identity" && !(older(l) && placed.has(l.method))), reference = zero(name);
  const machines = [...new Set(top.map(l => l.machine))], short = m => (D.machines[m]?.title ?? m).split(/[ ,]/)[0];
  const smooth = reg ? ["sdlogj", "folds"] : [];  // a registration's regularity; a label map or an image has none
  const top3 = bestOf(top, [main, ...others, ...smooth, "seconds", "ram_mb", "vram_mb"]);
  const mark = (l, k) => top.includes(l) && isBest(top3, k, l) ? " best" : "";
  const failTip = FAILS[set.task];

  const head = byMachine => `<thead><tr class="grp"><th colspan="3"></th><th colspan="${1 + (reference ? 1 : 0) + others.length}">Accuracy</th>${reg ? `<th colspan="2">Smoothness</th>` : ""}`
    + `<th colspan="3">Cost</th>${byMachine ? `<th></th>` : ""}</tr><tr><th class="c" title="Place by the mean of the method's ranks">#</th><th>Images</th>`
    + `<th data-key="method">Method</th><th data-key="${main}" class="n">${esc(label(main, name))} ${arrow(METRIC[main].better)}</th>${reference ? `<th class="n" title="Against ${esc(title("identity", name).toLowerCase())}">Change</th>` : ""}`
    + others.map(k => `<th data-key="${k}" class="n">${esc(label(k, name))} ${arrow(METRIC[k].better)}${skipped.includes(k) ? " *" : ""}</th>`).join("")
    + (reg ? `<th data-key="sdlogj" class="n">SDlogJ ${arrow(-1)}</th><th data-key="folds" class="n">Folds %</th>` : "") + `<th data-key="seconds" class="n">Time s</th>`
    + `<th data-key="ram_mb" class="n" title="Peak RAM of the method's processes, mean over the cases">RAM GB</th><th data-key="vram_mb" class="n" title="Peak GPU memory of the method's processes, mean over the cases">GPU GB</th>${byMachine ? `<th data-key="machine">Machine</th>` : ""}</tr></thead>`;
  const tags = l => [
    l.cases < l.of && tag(`${l.cases}/${noun(name, l.of)}`, "warn"),
    l.tier === 2 && tag("challenge settings", "", presetOf(l.method)?.summary),
    l.licence && tag(l.licence, "warn", "Its licence, or the licence of the data it learnt from, is not among the open ones."),
    l.coverage && l.coverage[0] < l.coverage[1] && tag(`${l.coverage[0]} of ${l.coverage[1]} structures`, "", "Scored on the structures it writes; the dataset's others are left out of its score, not counted at 0."),
    l.failed && tag(`${l.failed} failed`, "bad", failTip),
    l.notes.length && tag("note", "warn", l.notes.map(n => n.note).join(" ")),
  ].filter(Boolean).join("");
  const row = byMachine => l => {
    const identity = l.method === "identity", image = set.cases.find(pair => l.rows?.[pair] && !l.rows[pair].error) ?? set.cases[0];  // a result whose image is not kept still opens its case
    return `<tr class="${identity ? "ref" : l.rank == null && l.tier !== 2 ? "off" : ""}">`
      + `<td class="c">${pos(place(lines, l))}${spread(l)}</td><td>${image ? `<a class="see"${viewAttrs(name, image, l.method)}>View</a>` : ""}</td>`
      + `<td class="name">${methodLink(l.method, name, false)}${tags(l)}${inspected(name, l.method)}</td>`
      + `<td class="n${mark(l, main)}">${shown(main, l[main])}${ci(l, main)}</td>${reference ? `<td class="n">${identity ? "" : change(name, main, l[main])}</td>` : ""}`
      + others.map(k => `<td class="n${mark(l, k)}">${shown(k, l[k])}${ci(l, k)}</td>`).join("")
      + (reg ? `<td class="n${mark(l, "sdlogj")}">${num(l.sdlogj, 3)}</td><td class="n${mark(l, "folds")}">${l.folds == null ? "" : num(100 * l.folds, 2)}</td>` : "")
      + `<td class="n${mark(l, "seconds")}">${num(l.seconds, 0)}</td><td class="n${mark(l, "ram_mb")}">${l.ram_mb ? num(l.ram_mb / 1024, 1) : ""}</td><td class="n${mark(l, "vram_mb")}">${l.vram_mb ? num(l.vram_mb / 1024, 1) : ""}</td>`
      + (byMachine ? `<td class="small" title="${esc(D.machines[l.machine]?.title ?? "")}">${identity ? "" : esc(short(l.machine))}</td>` : "") + `</tr>`;
  };
  const table = (rows, byMachine) => scroll(head(byMachine) + `<tbody>${rows.map(row(byMachine)).join("")}</tbody>`, "sortable").replace("<table", `<table data-set="${esc(name)}"`);
  const several = machines.length > 1, rankedOnto = Object.keys(METRIC).filter(k => !SHOWN.has(k) && !skipped.includes(k) && top.some(l => l[k] != null));
  return (top.length ? table([...top, ...(reference && reference.rank == null ? [reference] : [])], several) + tieLine(top)
      : `<p class="small">No method has a result on every ${word} of this dataset yet.</p>` + (reference ? table([reference], false) : ""))
    + boardLink(`#/dataset/${name}`)
    + (top.length ? fold("How it is ranked", `<p class="small">A method's rank on a measure is its place among the methods here on that measure; the order is `
      + `the mean of its ranks on ${rankedOnto.map(k => label(k, name)).join(", ")}, so the first one is not always the best in every column. The best value of `
      + `each column is in colour. ± is the 95% interval of the mean over the ${noun(name, set.cases.length)}. Two neighbours are tied when a paired Wilcoxon `
      + `test on the shared ${word}s does not find the upper one better on ${esc(label(main, name))} (5%): the places a method could hold are then shown under `
      + `its own. A method is ranked once it has a result on every ${word}. ${FAILS[set.task]}</p>`
      + `<p class="small">View opens a result's images; a column title sorts by it.${several ? "" : ` Time and memory measured on <span title="${esc(D.machines[machines[0]]?.title ?? "")}">${esc(short(machines[0] ?? ""))}</span>.`}</p>`
      + (skipped.length ? `<p class="small">* shown, not ranked: on this dataset it is checked against the output of a program.</p>` : "")
      + set.board.flatMap(l => l.notes.map(n => `<p class="small"><b>${esc(title(l.method))}.</b> ${esc(n.note)}</p>`)).join("")
      + `<p class="small">${legend(set.board)}</p>` + (readOn(name).length ? INSPECTED : "")) : "")
    + (tuned.length ? `<h3 style="margin-top:8px">With the settings of the challenge</h3><p class="small">Settings the challenge or the authors chose for this task: shown, not ranked.</p>${table(tuned, false)}` : "")
    + (rest.length ? `<details class="more"><summary>${rest.length} result${rest.length > 1 ? "s" : ""} not ranked: ${word}s still missing, or a failure on every ${word}</summary>${table(rest, true)}</details>` : "");
}

// A board of segmentation from prompts: the methods given the same box or click on each lesion, then corrective
// clicks (PROTOCOL.md), ranked on their own, never with the dataset's other methods.
const PROMPTS = {box: "From a box", click: "From a click"};
function promptedTables(name) {
  const boards = SETS[name].prompted ?? {}, keys = ["dice_auc", "dice_first", "dice", "sdice_auc", "sdice"];
  return Object.entries(boards).map(([protocol, lines]) => {
    const columns = keys.filter(k => lines.some(l => l[k] != null));
    const head = `<thead><tr><th class="c">#</th><th>Method</th>${columns.map(k => `<th class="n">${esc(label(k, name))} ${arrow(METRIC[k].better)}</th>`).join("")}`
      + `<th class="n">Time s</th><th class="n">RAM GB</th><th class="n">GPU GB</th></tr></thead>`;
    const row = l => `<tr class="${l.rank == null ? "off" : ""}"><td class="c">${pos(place(lines, l))}${spread(l)}</td>`
      + `<td class="name">${methodLink(l.method, name, false)}${l.cases < l.of ? tag(`${l.cases}/${noun(name, l.of)}`, "warn") : ""}`
      + `${l.licence ? tag(l.licence, "warn") : ""}${l.failed ? tag(`${l.failed} failed`, "bad") : ""}</td>`
      + columns.map(k => `<td class="n">${shown(k, l[k])}${ci(l, k)}</td>`).join("")
      + `<td class="n">${num(l.seconds, 0)}</td><td class="n">${l.ram_mb ? num(l.ram_mb / 1024, 1) : ""}</td><td class="n">${l.vram_mb ? num(l.vram_mb / 1024, 1) : ""}</td></tr>`;
    return `<h3 style="margin-top:8px">${esc(PROMPTS[protocol] ?? protocol)}</h3><p class="small">Each lesion segmented from its own `
      + `${protocol === "box" ? "box" : "click"}, then five corrective clicks where the last mask is most wrong; the measures are the means over the lesions of a case. `
      + `${legend(lines)}</p>${scroll(head + `<tbody>${lines.map(row).join("")}</tbody>`)}${tieLine(lines.filter(l => l.rank != null))}`;
  }).join("");
}

// A dataset of a challenge: its board scored with the challenge's own measures (a Learn2Reg task), then each of the
// challenge's own leaderboards, as the challenge shows it (leaderboards.json beside its descriptor): its columns, its
// rows, a cell's link kept.
function challengeTables(name) {
  const set = SETS[name], lines = set.board.filter(l => l.official && l.cases === l.of);
  const keys = set.official ? Object.keys(Object.assign({}, ...lines.map(l => l.official))) : [];
  const ours = keys.length && lines.length ? `<section><h2>Scored the way the challenge scores</h2>`
    + `<p class="small">The same results with the ${esc(set.official.board)} challenge's own measures, on its validation pairs: mean ± standard deviation.</p>`
    + scroll(`<thead><tr><th>Method</th>${keys.map(k => `<th class="n">${esc(k)}</th>`).join("")}</tr></thead>`
      + `<tbody>${lines.map(l => `<tr class="${l.method === "identity" ? "ref" : ""}"><td class="name">${methodLink(l.method)}</td>`
      + keys.map(k => `<td class="n">${l.official[k] ? `${num(l.official[k].mean, 3)} ± ${num(l.official[k].std, 3)}` : ""}</td>`).join("") + `</tr>`).join("")}</tbody>`) + `</section>` : "";
  const cell = c => c && typeof c === "object" ? (web(c.url) ? `<a href="${esc(c.url)}" rel="noopener">${esc(c.text)}</a>` : esc(c.text)) : esc(c);
  const theirs = (set.leaderboards ?? []).filter(b => b.rows).map(b => `<section><h2>${esc(b.title)}</h2>`
    + `<p class="small">The challenge's own results${b.on ? `, on ${esc(b.on)}` : ""}: its pairs, its measures and its entries, some trained or tuned for the task. These are not results of this benchmark.`
    + `${b.fetched ? ` Read on ${esc(b.fetched)}.` : ""}${b.note ? ` ${esc(b.note)}` : ""}</p>`
    + scroll(`<thead><tr>${b.columns.map(c => `<th>${cell(c)}</th>`).join("")}</tr></thead>`
      + `<tbody>${b.rows.map(r => `<tr>${r.map(c => `<td>${cell(c)}</td>`).join("")}</tr>`).join("")}</tbody>`)
    + `<p class="small">Source: ${web(b.url) ? `<a href="${esc(b.url)}" rel="noopener">${esc(b.source ?? b.url)}</a>` : esc(b.source ?? "")}.</p></section>`).join("");
  return ours + theirs;
}

// Pair by pair: one cell a pair, tinted by what the method gained (green) or lost (red); a click opens the viewer.
function pairTable(name, key) {
  const set = SETS[name], reference = zero(name), {better, digits} = METRIC[key];
  const diff = (line, pair) => line.rows[pair]?.[key] != null && reference?.rows[pair]?.[key] != null ? line.rows[pair][key] - reference.rows[pair][key] : 0;
  const top = Math.max(...set.board.flatMap(l => set.cases.map(pair => Math.abs(diff(l, pair)))), 1e-9);
  const cell = (line, pair) => {
    const result = line.rows[pair];
    if (!result) return `<td class="n"></td>`;
    const open = viewAttrs(name, pair, line.method);
    if (result.error) return `<td class="n"><a${open} title="${esc(pair)}: ${esc(result.error)}"><span class="tag bad" style="margin:0">failed</span></a></td>`;
    const g = key === "sdlogj" || line.method === "identity" ? 0 : better * diff(line, pair);
    const reports = readBy(name, line.method, pair), bad = reports.filter(r => r.verdict === "defective").length;
    const said = !reports.length ? "" : bad ? ". KonfAI Scout calls it defective" : ". KonfAI Scout read it and calls it acceptable";
    return `<td class="n h${bad ? " flag" : ""}" style="--tone:var(--${g >= 0 ? "good" : "bad"});--a:${(55 * Math.abs(g) / top).toFixed(0)}%">`
      + `<a${open} title="${esc(pair)}${open ? ": look at this result" : ""}${said}">${num(result[key], digits)}</a></td>`;
  };
  const rows = set.board.filter(l => l.rank != null || l.cases < l.of || l.tier === 2 || l.method === "identity");
  return scroll(`<thead><tr><th>${esc(label(key, name))}</th>${set.cases.map((pair, i) => `<th class="n" title="${esc(pair)}">${i + 1}</th>`).join("")}</tr></thead><tbody>`
    + rows.map(l => `<tr class="${l.method === "identity" ? "ref" : ""}"><td class="name">${methodLink(l.method, name)}</td>${set.cases.map(pair => cell(l, pair)).join("")}</tr>`).join("")
    + `</tbody>`, "heat");
}

// Sorting a dataset's results by a column: the table is drawn again, its order kept in the data.
function sortable() {
  document.querySelectorAll("table.sortable th[data-key]").forEach(th => th.onclick = () => {
    const name = th.closest("table").dataset.set, key = th.dataset.key, down = th.getAttribute("aria-sort") === "ascending";
    SETS[name].board.sort((a, b) => {
      const [x, y] = [a[key], b[key]];
      if (x == null || y == null) return (x == null) - (y == null);
      return (typeof x === "string" ? x.localeCompare(y) : x - y) * (down ? -1 : 1);
    });
    const host = document.getElementById("results");
    host.innerHTML = resultsTable(name);
    host.querySelectorAll(`th[data-key="${key}"]`).forEach(cell => cell.setAttribute("aria-sort", down ? "descending" : "ascending"));
    sortable();
  });
}
