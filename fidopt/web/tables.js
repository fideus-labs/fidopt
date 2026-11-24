// The tables: a leaderboard, a dataset's results, its results case by case, what has been run.

// A cell coloured by a method's place in a dataset's table: the darker, the better.
// The case of a dataset to open a method's result on: the first whose image is kept, else the first.
const firstSeen = (dataset, method) => SETS[dataset].cases.find(pair => seen(dataset, pair, method)) ?? SETS[dataset].cases[0];
// `byRank`: the cell says the line's rank there (the mean of its ranks on the measures), the number a mean rank
// averages, and its place colours it; otherwise it says the place.
function placeCell(dataset, line, cls, byRank) {
  const set = SETS[dataset], lines = ranked(dataset), p = place(lines, line), key = mainMetric(dataset);
  const tip = `${title(line.method)} on ${set.title}: ${label(key, dataset)} ${shown(key, line[key])}`;
  const look = viewAttrs(dataset, firstSeen(dataset, line.method), line.method);  // a place opens that result's images
  if (p == null) return `<td class="${cls} part" title="${esc(tip)}, ${line.cases} of ${noun(dataset, line.of)}: look at it"><a${look}>${line.cases}/${line.of}</a></td>`;
  const strength = lines.length > 1 ? 1 - (p - 1) / (lines.length - 1) : 1;
  return `<td class="${cls}${strength > 0.62 ? " hi" : ""}" style="--s:${(8 + 74 * strength).toFixed(0)}%" title="${esc(tip)}, place ${p} of ${lines.length}`
    + `${line.failed ? `, ${line.failed} failed` : ""}: look at it"><a${look}>${!byRank ? p : Number.isInteger(line.rank) ? line.rank : num(line.rank, 2)}</a>${line.failed ? `<i class="fail"></i>` : ""}</td>`;
}
const emptyCell = (dataset, method, cls) => SETS[dataset].not_applicable.includes(base(method))
  ? `<td class="${cls} na" title="${esc(title(method))} does not apply to ${esc(SETS[dataset].title)}">n/a</td>`
  : `<td class="${cls}" title="${esc(title(method))}: not run on ${esc(SETS[dataset].title)} yet"></td>`;
const cellFor = (dataset, method, cls, byRank) => {
  const line = lineOf(dataset, method);
  return line ? placeCell(dataset, line, cls, byRank) : emptyCell(dataset, method, cls);
};

// A leaderboard: one row a method, its mean rank, its place on each dataset. While no method has run on every
// dataset, a provisional order: the methods that cover the most datasets first, then by their mean place on those.
const covered = line => Object.keys(line.ranks || {}).length;
const meanPlace = line => line.rank ?? Object.values(line.ranks || {}).reduce((a, b) => a + b, 0) / (covered(line) || 1);
// The uncertainty at this number of cases: a mean's 95% interval, the places a line tied with its neighbours could
// hold. The dataset's own table shows them; a problem's ranking does not.
const ci = (l, k) => l.ci?.[k] == null ? "" : `<small class="ci"> ±${shown(k, l.ci[k])}</small>`;
const spread = l => l.places && l.places[0] !== l.places[1] ? `<small class="ci" title="Tied with its neighbours: it could hold any of these places">${l.places[0]}–${l.places[1]}</small>` : "";

// The measures a dataset's order averages the ranks of (tables.ranked): those every ranked line has, less the ones
// only shown and those the dataset does not rank.
const orderedOn = d => Object.keys(METRIC).filter(k => !SHOWN.has(k) && !(SETS[d].unranked || []).includes(k)
  && ranked(d).length && ranked(d).every(l => l[k] != null));
// What a case a method fails on counts as, task by task.
const FAILS = {registration: "A failed pair counts as not registered.", segmentation: "A failed case counts as an empty label map.",
               synthesis: "No image stands in for a failed case: the line is incomplete and not ranked."};
// What keeps a line off a ranking, in a few words.
const why = (d, l) => l.tier === 2 ? "challenge settings" : l.apart ? l.apart : l.failed === l.of ? `failed on every ${NOUN[SETS[d].task]}`
  : l.cases < l.of ? `${l.cases} of ${noun(d, l.of)}` : "";
const notRanked = items => !items.length ? "" : `<details class="more"><summary>${items.length} method${items.length > 1 ? "s" : ""} not ranked here yet</summary>`
  + `<div class="read">${list(items)}</div></details>`;

// A problem on one dataset: its methods in their order, with the measures that order averages the ranks of.
function oneDataset(d, scope) {
  const set = SETS[d], lines = ranked(d).toSorted((a, b) => a.rank - b.rank), keys = orderedOn(d), top = bestOf(lines, keys), reference = zero(d);
  const row = l => `<tr${attrs({class: l.rank == null ? "ref" : null, "data-view": [d, firstSeen(d, l.method), l.method].join("|")})}>`
    + `<td class="c">${pos(place(lines, l))}</td><td class="name">${methodLink(l.method, d, false)}${scoutMark(scope, l.method)}</td>`
    + keys.map(k => `<td class="n${l.rank != null && isBest(top, k, l) ? " best" : ""}">${shown(k, l[k])}</td>`).join("") + `</tr>`;
  const held = new Set(lines.map(l => l.method)), rest = set.board.filter(l => l.rank == null && l.method !== "identity" && !held.has(l.method));
  return scroll(`<thead><tr><th class="c">#</th><th>Method</th>${keys.map(k => `<th class="n">${esc(label(k, d))}</th>`).join("")}</tr></thead>`
      + `<tbody>${[...lines, ...(reference && reference.rank == null ? [reference] : [])].map(row).join("")}</tbody>`, "ranking")
    + notRanked([...new Map(rest.map(l => [l.method, `${methodLink(l.method, d, false)} <span class="small">${esc(why(d, l))}</span>`])).values()])
    + fold("How it is ranked", `<p class="small">The order averages each method's ranks on ${keys.map(k => esc(METRIC[k].name)).join(", ")}: its rank among the methods `
      + `here on each measure, then the mean of those ranks. The first is not always the best in every column; the best value of each column is in colour. `
      + `A method is ranked once it has a result on every ${NOUN[set.task]}. ${FAILS[set.task]}</p>`
      + `<p class="small">Click a row to look at that result, case after case. ${setLink(d, "The dataset's page")} has the whole table: the ties, the 95% intervals, `
      + `${reference && reference.rank == null ? `the change against ${esc(title("identity", d).toLowerCase())}, ` : ""}the time and the memory.</p>`
      + `<p class="small">${legend(lines)}</p>` + (readOn(scope).length ? INSPECTED : ""));
}

// A problem on several datasets: each method's mean rank and its place on each; while no method has run on every
// dataset, a provisional order: the methods that cover the most datasets first, then by their mean place on those.
function placesTable(datasets, lines, scope) {
  const top = lines.filter(l => l.rank != null);
  const provisional = !top.length, shownLines = provisional
    ? lines.filter(covered).sort((a, b) => covered(b) - covered(a) || meanPlace(a) - meanPlace(b)) : top;
  const head = `<thead><tr><th class="c">#</th><th>Method</th><th class="n" title="The mean of the method's ranks on the datasets">Mean rank</th>`
    + (provisional ? `<th class="n" title="The datasets this method has a complete result on">Datasets</th>` : "")
    + datasets.map(d => `<th class="wrap">${setLink(d)}${SETS[d].admitted ? "" : `<br>${SETS[d].unofficial ? tag("unofficial", "warn", "Brought to the benchmark; the maintainers have not accepted it yet.") : tag(SETS[d].use ?? "restricted", "warn", SETS[d].licence)}`}</th>`).join("") + `</tr></thead>`;
  const row = (line, i) => `<tr><td class="c">${provisional ? `<span class="pos">${i + 1}</span>` : pos(place(lines, line))}</td>`
    + `<td class="name">${methodLink(line.method, datasets[0], false)}${scoutMark(scope, line.method)}</td><td class="n${provisional ? " soft" : ""}">${num(meanPlace(line), 2)}</td>`
    + (provisional ? `<td class="n soft">${covered(line)} of ${datasets.length}</td>` : "")
    + datasets.map(d => cellFor(d, line.method, "pl", true)).join("") + `</tr>`;
  const table = rows => scroll(head + `<tbody>${rows.map(row).join("")}</tbody>`, "places");
  if (provisional)
    return (shownLines.length ? `<div class="note small">Provisional: no method has run on every dataset here yet. The methods `
      + `that cover the most datasets come first, then the lower mean place on those.</div>${table(shownLines)}`
      : `<p class="small">No method has a complete result on any dataset here yet.</p>`);
  return table(top) + notRanked(lines.filter(l => l.rank == null).map(l => `${methodLink(l.method, datasets[0], false)} <span class="small">on ${covered(l)} of ${datasets.length} datasets</span>`));
}
// The ranking of one kind of problem over its datasets, and how it is ranked.
const ranking = (datasets, lines, scope = datasets.join("+")) => datasets.length === 1 ? oneDataset(datasets[0], scope)
  : placesTable(datasets, lines, scope) + (lines.some(l => l.rank != null) ? fold("How it is ranked", `<p class="small">Under each dataset, a method's rank there: the mean `
    + `of its ranks on that dataset's measures, 1 when it is first on every one; the better its place there, the darker the cell. The mean rank averages these `
    + `ranks over the ${datasets.length} datasets, and a method is ranked once it has a result on every ${NOUN[SETS[datasets[0]].task]} of every one of them. `
    + `Click a place to look at that result, case after case. Each dataset's page has its whole table: the ties, the 95% intervals, the time and the memory.</p>`
    + PLACES_LEGEND.replace("place in that table", "rank on that dataset") + `<p class="small">${legend(datasets.flatMap(ranked))}</p>` + (readOn(scope).length ? INSPECTED : "")) : "");
// Official or research: the same page under the other board.
const boardSwitch = path => `<span class="switch">${[["official", "Official"], ["research", "Research"]].map(([k, text]) =>
  `<a class="chip${(k === "research") === RESEARCH ? " on" : ""}" href="${path}?${k}" title="${k === "research"
    ? "Every dataset of the corpus ranked, each showing its licence" : "Only the datasets whose licence admits a public leaderboard ranked"}">${text}</a>`).join("")}</span>`;

// A choice among datasets or methods: one row a facet, each option with the number it would leave.
function facetRows(choice, facets, link, count) {
  return `<div class="facets">` + Object.entries(facets).map(([f, facet]) => {
    const options = [["all", "All"], ...Object.entries(facet.options)];
    return `<div class="facet"><span>${facet.title}</span><div>` + options.map(([value, text]) => {
      const next = {...choice, [f]: value}, n = count(next), here = choice[f] === value;
      return n || here ? `<a class="chip${here ? " on" : ""}" href="${link(next)}"${here ? ` aria-current="true"` : ""}>${esc(text)}<small>${n}</small></a>` : "";
    }).join("") + `</div></div>`;
  }).join("") + `</div>`;
}

// A leaderboard or a dataset at a glance, as a card.
const trackCard = name => problemCard(name, entered(TRACKS[name].datasets), trackBoard(name));
// One problem at a glance: its leaders over these datasets of its track (all of them, or those a choice keeps).
function problemCard(name, datasets, board = leaderboard(datasets)) {
  const track = TRACKS[name], lines = board.filter(l => l.rank != null), rest = board.length - lines.length;
  const n = datasets.length, all = track.datasets.filter(d => SETS[d]?.cases.length).length;
  return `<article class="card linked"><header><h3><a href="${esc(trackLink(name))}">${esc(track.title)}</a></h3><span>${n} dataset${n === 1 ? "" : "s"}${RESEARCH ? ", research" : n < all ? ` (${all} in research)` : ""} · mean rank</span></header><ol>`
    + (lines.length ? lines.slice(0, 5).map(l => `<li>${pos(place(lines, l))}<span class="who">${esc(named(l.method, datasets[0])[0])}</span><b>${num(l.rank, 2)}</b><span></span></li>`).join("")
      : `<li class="none">No method has results on every dataset here yet.</li>`)
    + `</ol><footer><span>${[lines.length > 5 && `${lines.length - 5} more ranked`, rest && `${rest} incomplete`].filter(Boolean).join(", ")}</span>`
    + `<span class="go">Full leaderboard</span></footer></article>`;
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
// challenge's settings, and folded, those that are not ranked (pairs still missing, a failure everywhere). An older
// run of a method, once a later one is ranked, is not shown: a board says where a method stands, not where it stood.
// KonfAI Scout's reports on a method's results of a dataset, or on one of its cases: a
// result is read once a structure, so a case may have several.
const readBy = (dataset, method, name) => (D.scout ?? []).filter(r => r.dataset === dataset && r.method === method && (name == null || r.case === name));
// The same reports over several datasets: a leaderboard's (`scope`: its name, a dataset's, or datasets joined by +).
const scopeOf = scope => !scope || scope === "all" ? null : TRACKS[scope] ? TRACKS[scope].datasets : scope.split("+").filter(d => SETS[d]);
const readOn = (scope, method) => { const sets = scopeOf(scope); return (D.scout ?? []).filter(r => (!sets || sets.includes(r.dataset)) && (!method || r.method === method)); };
// What Scout made of a method's results there, under the method's name in a dataset's table: it opens the reports.
const inspected = (scope, method) => { const read = readOn(scope, method), bad = read.filter(r => r.verdict === "defective").length;
  return !read.length ? "" : `<a class="read${bad ? " found" : ""}" href="#/reports/${esc(scope)}/${esc(method)}" title="KonfAI Scout, a vision model, read ${read.length} of its results here and calls ${bad} defective: read its reports">`
    + `Scout ${bad ? `<b>${bad}</b> of ${read.length} defective` : `${read.length} read, none defective`}</a>`; };
// The same, in a ranking: one quiet word beside the name, which opens what Scout wrote on the method.
const scoutMark = (scope, method) => { const read = readOn(scope, method), bad = read.filter(r => r.verdict === "defective").length;
  return !read.length ? "" : `<a class="read mark${bad ? " found" : ""}" href="#/method/${esc(base(method))}/scout" title="KonfAI Scout, a vision model, read ${read.length} of its results here and calls ${bad} defective">Scout</a>`; };
const INSPECTED = `<p class="small"><b>Scout</b>, with a method's name: KonfAI Scout, a vision model, read its results here and wrote what it found. It opens what Scout wrote.</p>`;

function resultsTable(name) {
  const set = SETS[name], lines = set.board, main = mainMetric(name), skipped = set.unranked || [], reg = set.task === "registration", word = NOUN[set.task];
  const others = Object.keys(METRIC).filter(k => k !== main && k !== "sdlogj" && lines.some(l => l[k] != null));
  const top = lines.filter(l => l.rank != null), tuned = lines.filter(l => l.tier === 2), apart = lines.filter(l => l.apart && l.tier !== 2);
  const older = l => l.cases === l.of && l.failed < l.of;  // whole and unranked: a later run of the method holds its place
  const rest = lines.filter(l => l.rank == null && l.tier !== 2 && !l.apart && l.method !== "identity" && !older(l)), reference = zero(name);
  const machines = [...new Set(top.map(l => l.machine))], short = m => (D.machines[m]?.title ?? m).split(/[ ,]/)[0];
  const firstImage = method => set.cases.find(pair => seen(name, pair, method));
  const smooth = reg ? ["sdlogj", "folds"] : [];  // a registration's regularity; a label map or an image has none
  const top3 = bestOf(top, [main, ...others, ...smooth, "seconds", "ram_mb", "vram_mb"]);
  const mark = (l, k) => top.includes(l) && isBest(top3, k, l) ? " best" : "";
  const failTip = FAILS[set.task];

  const head = byMachine => `<thead><tr class="grp"><th colspan="3"></th><th colspan="${1 + (reference ? 1 : 0) + others.length}">Accuracy</th>${reg ? `<th colspan="2">Smoothness</th>` : ""}`
    + `<th colspan="3">Cost</th>${byMachine ? `<th></th>` : ""}</tr><tr><th class="c" title="Place by the mean of the method's ranks">#</th><th>Images</th>`
    + `<th data-key="method">Method</th><th data-key="${main}" class="n">${esc(label(main, name))}</th>${reference ? `<th class="n" title="Against ${esc(title("identity", name).toLowerCase())}">Change</th>` : ""}`
    + others.map(k => `<th data-key="${k}" class="n">${esc(label(k, name))}${skipped.includes(k) ? " *" : ""}</th>`).join("")
    + (reg ? `<th data-key="sdlogj" class="n">SDlogJ</th><th data-key="folds" class="n">Folds %</th>` : "") + `<th data-key="seconds" class="n">Time s</th>`
    + `<th data-key="ram_mb" class="n" title="Peak RAM of the method's processes, mean over the cases">RAM GB</th><th data-key="vram_mb" class="n" title="Peak GPU memory of the method's processes, mean over the cases">GPU GB</th>${byMachine ? `<th data-key="machine">Machine</th>` : ""}</tr></thead>`;
  const tags = l => [
    l.cases < l.of && tag(`${l.cases}/${noun(name, l.of)}`, "warn"),
    l.tier === 2 && tag("challenge settings", "", variantOf(l.method)?.summary),
    l.apart && tag(l.apart, "warn", l.apart === "unofficial" ? "Brought to the benchmark and checked to run; the maintainers have not accepted it yet: shown, ranked nowhere."
      : "Its licence, or the licence of the data it learnt from, is not among the open ones: shown, ranked nowhere."),
    l.coverage && l.coverage[0] < l.coverage[1] && tag(`${l.coverage[0]} of ${l.coverage[1]} structures`, "", "Scored on the structures it writes; the dataset's others are left out of its score, not counted at 0."),
    l.failed === l.of && tag(`failed on every ${word}`, "bad", reg ? "No result on any pair: it carries the values of no registration and is not ranked." : "No result on any case: not ranked."),
    l.failed && l.failed < l.of && tag(`${l.failed} failed`, "bad", failTip),
    l.notes.length && tag("note", "warn", l.notes.map(n => n.note).join(" ")),
  ].filter(Boolean).join("");
  const row = byMachine => l => {
    const identity = l.method === "identity", image = firstImage(l.method) ?? set.cases[0];  // a result whose image is not kept still opens its case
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
  return (top.length ? table([...top, ...(reference && reference.rank == null ? [reference] : [])], several)
      : `<p class="small">No method has a result on every ${word} of this dataset yet.</p>` + (reference ? table([reference], false) : ""))
    + (top.length ? fold("How to read this table", `<p class="small">The order averages each method's ranks on ${rankedOnto.map(k => label(k, name)).join(", ")}, so the first one is not always the best in every column. `
      + `± is the 95% interval of the mean over the ${noun(name, set.cases.length)}. Two neighbours are tied when a paired Wilcoxon test on the shared ${word}s `
      + `does not find the upper one better on ${esc(label(main, name))} (5%): the places a method could hold are then shown under its own. `
      + `The best value of each column is in colour. Click a row to see its images, a column title to sort by it.${several ? "" : ` Time and memory measured on <span title="${esc(D.machines[machines[0]]?.title ?? "")}">${esc(short(machines[0] ?? ""))}</span>.`}</p>`
      + (skipped.length ? `<p class="small">* shown, not ranked: on this dataset it is checked against the output of a program.</p>` : "")
      + set.board.flatMap(l => l.notes.map(n => `<p class="small"><b>${esc(title(l.method))}.</b> ${esc(n.note)}</p>`)).join("")
      + `<p class="small">${legend(set.board)}</p>` + (readOn(name).length ? INSPECTED : "")) : "")
    + (tuned.length ? `<h3 style="margin-top:8px">With the settings of the challenge</h3><p class="small">Run with the settings that the challenge's organisers or the method's authors chose for this task. `
      + `Shown beside the table and not ranked with it: the results above use default settings.</p>${table(tuned, false)}` : "")
    + (apart.length ? `<h3 style="margin-top:8px">Under a licence that is not open</h3><p class="small">Methods whose code or weights are released `
      + `for non-commercial use, or under share-alike or custom terms: shown for reference, ranked nowhere.</p>${table(apart, true)}` : "")
    + (rest.length ? `<details class="more"><summary>${rest.length} result${rest.length > 1 ? "s" : ""} not ranked: ${word}s still missing, or a failure on every ${word}</summary>${table(rest, true)}</details>` : "");
}

// A Learn2Reg task: the same results with the challenge's own measures, and what the challenge published.
function challengeTables(name) {
  const set = SETS[name], lines = set.board.filter(l => l.official && l.cases === l.of && l.failed < l.of), out = set.published;
  if (!set.official) return "";
  const keys = ["DSC", "HD95", "TRE", "SDlogJ"].filter(k => lines.some(l => l.official[k]) || out?.rows.some(r => r[k] != null));
  const head = `<thead><tr><th>Method</th>${keys.map(k => `<th class="n">${k}</th>`).join("")}</tr></thead>`;
  const ours = lines.length ? `<section><h2>Scored the way the challenge scores</h2>`
    + `<p class="small">The same results with the ${esc(set.official.board)} challenge's own measures, on its validation pairs: mean ± standard deviation.</p>`
    + scroll(head + `<tbody>${lines.map(l => `<tr class="${l.method === "identity" ? "ref" : ""}"><td class="name">${methodLink(l.method)}</td>`
      + keys.map(k => `<td class="n">${l.official[k] ? `${num(l.official[k].mean, 3)} ± ${num(l.official[k].std, 3)}` : ""}</td>`).join("") + `</tr>`).join("")}</tbody>`) + `</section>` : "";
  const theirs = out ? `<section><h2>What the challenge published</h2>`
    + `<p class="small">On ${esc(out.on)}: other pairs than the ones above, and entries trained or tuned for the task. It shows the level of the challenge; these are not results of this benchmark. ${esc(out.note ?? "")}</p>`
    + scroll(head + `<tbody>${out.rows.map(r => `<tr class="${r.name === "Initial" ? "ref" : ""}"><td class="name">${esc(r.name === "Initial" ? "No registration" : r.name)}</td>`
      + keys.map(k => `<td class="n">${r[k] == null ? "" : num(r[k], k === "TRE" || k === "HD95" ? 2 : 3)}</td>`).join("") + `</tr>`).join("")}</tbody>`)
    + `<p class="small">Source: <a href="${esc(out.url)}" rel="noopener">${esc(out.source)}</a>.</p></section>` : "";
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
    const open = viewAttrs(name, pair, line.method), image = seen(name, pair, line.method) ? " kept" : "";
    if (result.error) return `<td class="n"><a${open} title="${esc(pair)}: ${esc(result.error)}"><span class="tag bad" style="margin:0">failed</span></a></td>`;
    const g = key === "sdlogj" || line.method === "identity" ? 0 : better * diff(line, pair);
    const reports = readBy(name, line.method, pair), bad = reports.filter(r => r.verdict === "defective").length;
    const said = !reports.length ? "" : bad ? ". KonfAI Scout calls it defective" : ". KonfAI Scout read it and calls it acceptable";
    return `<td class="n h${image}${bad ? " flag" : ""}" style="--tone:var(--${g >= 0 ? "good" : "bad"});--a:${(55 * Math.abs(g) / top).toFixed(0)}%">`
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
