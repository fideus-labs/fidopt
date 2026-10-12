// The tables: a leaderboard, a dataset's results, its results pair by pair, what has been run.

// A cell coloured by a method's place in a dataset's table: the darker, the better.
function placeCell(dataset, line, cls = "pl") {
  const set = SETS[dataset], lines = ranked(dataset), p = place(lines, line), key = mainMetric(dataset);
  const tip = `${title(line.method)} on ${set.title}: ${label(key, dataset)} ${shown(key, line[key])}`;
  if (p == null) return `<td class="${cls} part" title="${esc(tip)}, ${line.cases} of ${line.of} pairs"><a href="#/dataset/${esc(dataset)}">${line.cases}/${line.of}</a></td>`;
  const strength = lines.length > 1 ? 1 - (p - 1) / (lines.length - 1) : 1;
  return `<td class="${cls}${strength > 0.62 ? " hi" : ""}" style="--s:${(8 + 74 * strength).toFixed(0)}%" title="${esc(tip)}, place ${p} of ${lines.length}`
    + `${line.failed ? `, ${line.failed} failed` : ""}"><a href="#/dataset/${esc(dataset)}">${p}</a>${line.failed ? `<i class="fail"></i>` : ""}</td>`;
}
const emptyCell = (dataset, method, cls) => SETS[dataset].not_applicable.includes(base(method))
  ? `<td class="${cls} na" title="${esc(title(method))} does not apply to ${esc(SETS[dataset].title)}">n/a</td>`
  : `<td class="${cls}" title="${esc(title(method))}: not run on ${esc(SETS[dataset].title)} yet"></td>`;
const cellFor = (dataset, method, cls) => {
  const line = lineOf(dataset, method);
  return line ? placeCell(dataset, line, cls) : emptyCell(dataset, method, cls);
};

// A leaderboard: one row a method, its mean rank, its place on each dataset. While no method has run on every
// dataset, a provisional order: the methods that cover the most datasets first, then by their mean place on those.
const covered = line => Object.keys(line.ranks || {}).length;
const meanPlace = line => line.rank ?? Object.values(line.ranks || {}).reduce((a, b) => a + b, 0) / (covered(line) || 1);
function placesTable(datasets, lines) {
  const top = lines.filter(l => l.rank != null);
  const provisional = !top.length, shownLines = provisional
    ? lines.filter(covered).sort((a, b) => covered(b) - covered(a) || meanPlace(a) - meanPlace(b)) : top;
  const head = `<thead><tr><th class="c">#</th><th>Method</th><th class="n" title="The mean of the method's places on the datasets">Mean rank</th>`
    + (provisional ? `<th class="n" title="The datasets this method has a complete result on">Datasets</th>` : "")
    + datasets.map(d => `<th class="wrap">${setLink(d)}</th>`).join("") + `</tr></thead>`;
  const row = (line, i) => `<tr><td class="c">${provisional ? `<span class="pos">${i + 1}</span>` : pos(place(lines, line))}</td>`
    + `<td class="name">${methodLink(line.method)}${device(line.method)}</td><td class="n${provisional ? " soft" : ""}">${num(meanPlace(line), 2)}</td>`
    + (provisional ? `<td class="n soft">${covered(line)} of ${datasets.length}</td>` : "")
    + datasets.map(d => cellFor(d, line.method, "pl")).join("") + `</tr>`;
  const table = rows => scroll(head + `<tbody>${rows.map(row).join("")}</tbody>`, "places");
  const rest = lines.filter(l => l.rank == null);
  if (provisional)
    return (shownLines.length ? `<div class="note small">Provisional: no method has run on every dataset here yet. The methods `
      + `that cover the most datasets come first, then the lower mean place on those.</div>${table(shownLines)}`
      : `<p class="small">No method has a complete result on any dataset here yet.</p>`);
  return table(top) + (rest.length ? `<details class="more"><summary>${rest.length} method${rest.length > 1 ? "s" : ""} not ranked here yet: `
    + `a dataset or some pairs are missing</summary>${table(rest)}</details>` : "");
}
const trackTable = name => placesTable(TRACKS[name].datasets, TRACKS[name].board);

// The choice of a problem: one row a facet, each option with the number of datasets it would leave.
function facetRows(choice) {
  const link = next => `#/explore/${Object.keys(FACETS).map(f => next[f]).join("+")}`;
  return `<div class="facets">` + Object.entries(FACETS).map(([f, facet]) => {
    const options = [...(facet.all === false ? [] : [["all", "All"]]), ...Object.entries(facet.options)];
    return `<div class="facet"><span>${facet.title}</span><div>` + options.map(([value, text]) => {
      const next = {...choice, [f]: value}, n = matching(next).length, here = choice[f] === value;
      return n || here ? `<a class="chip${here ? " on" : ""}" href="${link(next)}"${here ? ` aria-current="true"` : ""}>${esc(text)}<small>${n}</small></a>`
        : `<span class="chip off" title="No dataset">${esc(text)}<small>0</small></span>`;
    }).join("") + `</div></div>`;
  }).join("") + `</div>`;
}

// A leaderboard or a dataset at a glance, as a card.
function trackCard(name) {
  const track = TRACKS[name], lines = track.board.filter(l => l.rank != null), rest = track.board.length - lines.length;
  return `<article class="card"><header><h3><a href="#/track/${esc(name)}">${esc(track.title)}</a></h3><span>${track.datasets.length} datasets · mean rank</span></header><ol>`
    + (lines.length ? lines.slice(0, 5).map(l => `<li>${pos(place(lines, l))}${methodLink(l.method)}<b>${num(l.rank, 2)}</b><span></span></li>`).join("")
      : `<li class="none">No method has results on every dataset here yet.</li>`)
    + `</ol><footer><span>${[lines.length > 5 && `${lines.length - 5} more ranked`, rest && `${rest} incomplete`].filter(Boolean).join(", ")}</span>`
    + `<a href="#/track/${esc(name)}">Full leaderboard</a></footer></article>`;
}
function datasetCard(dataset) {
  const set = SETS[dataset], key = mainMetric(dataset), lines = ranked(dataset), reference = zero(dataset);
  const more = set.board.filter(l => l.rank == null && l.method !== "identity").length;
  const keys = [key, ...(lines.some(l => l.sdlogj != null) ? ["sdlogj"] : [])], top = bestOf(lines, keys);
  const cell = (l, k) => `<td class="n${isBest(top, k, l) ? " best" : ""}">${shown(k, l[k])}</td>`;
  return `<article class="card"><header><h3>${setLink(dataset)}</h3><span>${set.cases.length} pairs · ordered on ${keys.map(k => METRIC[k].name).join(" and ")}</span></header>`
    + (lines.length ? `<table class="mini"><thead><tr><th class="c">#</th><th>Method</th><th class="n">${esc(label(key, dataset))}</th><th class="n">Change</th>`
      + (keys[1] ? `<th class="n">SDlogJ</th>` : "") + `</tr></thead><tbody>`
      + lines.map(l => `<tr><td class="c">${pos(place(lines, l))}</td><td class="name">${methodLink(l.method)}</td>${cell(l, key)}`
        + `<td class="n">${change(dataset, key, l[key])}</td>${keys[1] ? cell(l, "sdlogj") : ""}</tr>`).join("")
      + (reference ? `<tr class="ref"><td></td><td>No registration</td><td class="n">${shown(key, reference[key])}</td><td></td>`
        + (keys[1] ? `<td class="n">${shown("sdlogj", reference.sdlogj)}</td>` : "") + `</tr>` : "") + `</tbody></table>`
      : `<p class="none">No method has a result on every pair here yet.</p>`)
    + `<footer><span>${more ? more + " more, not ranked" : ""}</span>${setLink(dataset, "Full table")}</footer></article>`;
}

// The best value of each measure among lines, as shown: the highest Dice, the lowest of the others. A value that more
// than two lines share once rounded marks nothing (five 0.00 folds say no more than one).
const FORMAT = {sdlogj: v => num(v, 3), folds: v => num(100 * v, 2), seconds: v => num(v, 0), vram_mb: v => num(v / 1024, 1)};
const formatted = (k, v) => v == null ? "" : (FORMAT[k] ?? (x => shown(k, x)))(v);
function bestOf(lines, keys) {
  const better = {seconds: -1, vram_mb: -1, folds: -1};
  return Object.fromEntries(keys.map(k => {
    const values = lines.map(l => l[k]).filter(v => v != null && (k !== "vram_mb" || v > 0));
    if (!values.length) return [k, undefined];
    const top = formatted(k, (METRIC[k]?.better ?? better[k]) > 0 ? Math.max(...values) : Math.min(...values));
    return [k, values.filter(v => formatted(k, v) === top).length > 2 ? undefined : top];
  }));
}
const isBest = (top, k, l) => top[k] !== undefined && formatted(k, l[k]) === top[k];

// What has been run: every method on every dataset.
function coverageTable() {
  const groups = [...MAIN, ...APART].map(t => [TRACKS[t].title, TRACKS[t].datasets.filter(d => trackOf(d) === t)]).filter(g => g[1].length);
  if (loose.length) groups.push(["Other", loose]);
  const columns = groups.flatMap(g => g[1]);
  const methods = [...new Set(Object.values(SETS).flatMap(s => s.board.map(l => l.method)))].filter(m => m !== "identity");
  const count = m => columns.filter(d => lineOf(d, m)?.rank != null).length;
  methods.sort((a, b) => count(b) - count(a) || title(a).localeCompare(title(b)));
  return scroll(`<thead><tr><th class="row" rowspan="2"></th>${groups.map(([t, ds]) => `<th class="grp" colspan="${ds.length}">${esc(t)}</th>`).join("")}</tr>`
      + `<tr>${columns.map(d => `<th class="col"><a href="#/dataset/${esc(d)}" title="${esc(SETS[d].title)}">${esc(d)}</a></th>`).join("")}</tr></thead><tbody>`
      + methods.map(m => `<tr><th class="row">${methodLink(m)}</th>${columns.map(d => cellFor(d, m, "")).join("")}</tr>`).join("") + `</tbody>`, "matrix")
    + `<div class="legend"><span><i style="background:var(--accent);color:var(--accent-ink)">1</i> place in that table, 1 is best</span>`
    + `<span><i style="color:var(--warn)">2/10</i> pairs done, not ranked yet</span><span><i>n/a</i> does not apply</span><span><i></i> not run</span>`
    + `<span><i><b style="display:block;width:5px;height:5px;border-radius:50%;background:var(--bad)"></b></i> some pairs failed</span></div>`;
}

// A dataset's results: grouped by what the numbers say, no registration under them; apart, the results run with a
// challenge's settings, and folded, those that are not ranked (an older run, pairs still missing, a failure everywhere).
function resultsTable(name) {
  const set = SETS[name], lines = set.board, main = mainMetric(name), skipped = set.unranked || [];
  const others = ["dice", "hd95", "tre", "rtre"].filter(k => k !== main && lines.some(l => l[k] != null));
  const top = lines.filter(l => l.rank != null), tuned = lines.filter(l => l.tier === 2);
  const rest = lines.filter(l => l.rank == null && l.tier !== 2 && l.method !== "identity"), reference = zero(name);
  const machines = [...new Set(top.map(l => l.machine))], short = m => (D.machines[m]?.title ?? m).split(/[ ,]/)[0];
  const firstImage = method => set.cases.find(pair => seen(name, pair, method));
  const top3 = bestOf(top, [main, ...others, "sdlogj", "folds", "seconds", "vram_mb"]);
  const mark = (l, k) => top.includes(l) && isBest(top3, k, l) ? " best" : "";

  const head = byMachine => `<thead><tr class="grp"><th colspan="2"></th><th colspan="${2 + others.length}">Accuracy</th><th colspan="2">Smoothness</th>`
    + `<th colspan="2">Cost</th><th colspan="${byMachine ? 2 : 1}"></th></tr><tr><th class="c" title="Place by the mean of the method's ranks">#</th>`
    + `<th data-key="method">Method</th><th data-key="${main}" class="n">${esc(label(main, name))}</th><th class="n" title="Against no registration">Change</th>`
    + others.map(k => `<th data-key="${k}" class="n">${esc(label(k, name))}${skipped.includes(k) ? " *" : ""}</th>`).join("")
    + `<th data-key="sdlogj" class="n">SDlogJ</th><th data-key="folds" class="n">Folds %</th><th data-key="seconds" class="n">Time s</th>`
    + `<th data-key="vram_mb" class="n">GPU GB</th>${byMachine ? `<th data-key="machine">Machine</th>` : ""}<th>Images</th></tr></thead>`;
  const tags = l => [
    l.cases < l.of && tag(`${l.cases}/${l.of} pairs`, "warn"),
    l.tier === 2 && tag("challenge settings", "", variantOf(l.method)?.summary),
    l.failed === l.of && tag("failed on every pair", "bad", "No result on any pair: it carries the values of no registration and is not ranked."),
    l.failed && l.failed < l.of && tag(`${l.failed} failed`, "bad", "A failed pair counts as not registered."),
    l.cases === l.of && l.rank == null && l.tier !== 2 && l.failed < l.of && l.method !== "identity" && tag("older run", "", "A later run of this method is the ranked one."),
    l.notes.length && tag("note", "warn", l.notes.map(n => n.note).join(" ")),
  ].filter(Boolean).join("");
  const row = byMachine => l => {
    const identity = l.method === "identity", image = firstImage(l.method);
    return `<tr class="${identity ? "ref" : l.rank == null && l.tier !== 2 ? "off" : ""}"${image ? ` data-view="${esc([name, image, l.method].join("|"))}"` : ""}>`
      + `<td class="c">${pos(place(lines, l))}</td>`
      + `<td class="name">${methodLink(l.method)}${device(l.method)}${tags(l)}</td>`
      + `<td class="n${mark(l, main)}">${shown(main, l[main])}</td><td class="n">${identity ? "" : change(name, main, l[main])}</td>`
      + others.map(k => `<td class="n${mark(l, k)}">${shown(k, l[k])}</td>`).join("")
      + `<td class="n${mark(l, "sdlogj")}">${num(l.sdlogj, 3)}</td><td class="n${mark(l, "folds")}">${l.folds == null ? "" : num(100 * l.folds, 2)}</td>`
      + `<td class="n${mark(l, "seconds")}">${num(l.seconds, 0)}</td><td class="n${mark(l, "vram_mb")}">${l.vram_mb ? num(l.vram_mb / 1024, 1) : ""}</td>`
      + (byMachine ? `<td class="small" title="${esc(D.machines[l.machine]?.title ?? "")}">${identity ? "" : esc(short(l.machine))}</td>` : "")
      + `<td>${image ? `<a class="see"${viewAttrs(name, image, l.method)}>View</a>` : ""}</td></tr>`;
  };
  const table = (rows, byMachine) => scroll(head(byMachine) + `<tbody>${rows.map(row(byMachine)).join("")}</tbody>`, "sortable").replace("<table", `<table data-set="${esc(name)}"`);
  const several = machines.length > 1, rankedOnto = ["dice", "hd95", "tre", "sdlogj"].filter(k => !skipped.includes(k) && top.some(l => l[k] != null));
  return (top.length ? table([...top, ...(reference ? [reference] : [])], several)
      : `<p class="small">No method has a result on every pair of this dataset yet.</p>` + (reference ? table([reference], false) : ""))
    + (top.length ? `<p class="small">The order averages each method's ranks on ${rankedOnto.map(k => label(k, name)).join(", ")}, so the first one is not always the best in every column. `
      + `The best value of each column is in colour. Click a row to see its images, a column title to sort by it.${several ? "" : ` Time and memory measured on <a href="#/machines">${esc(short(machines[0] ?? ""))}</a>.`}</p>` : "")
    + (skipped.length ? `<p class="small">* shown, not ranked: on this dataset it is checked against the output of a program.</p>` : "")
    + (tuned.length ? `<h3 style="margin-top:8px">With the settings of the challenge</h3><p class="small">Run with the settings that the challenge's organisers or the method's authors chose for this task. `
      + `Shown beside the table and not ranked with it: the results above use default settings.</p>${table(tuned, false)}` : "")
    + (rest.length ? `<details class="more"><summary>${rest.length} result${rest.length > 1 ? "s" : ""} not ranked: an older run, pairs still missing, or a failure on every pair</summary>${table(rest, true)}</details>` : "");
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
    return `<td class="n h${image}" style="--tone:var(--${g >= 0 ? "good" : "bad"});--a:${(55 * Math.abs(g) / top).toFixed(0)}%">`
      + `<a${open} title="${esc(pair)}: look at this result">${num(result[key], digits)}</a></td>`;
  };
  const rows = set.board.filter(l => l.rank != null || l.cases < l.of || l.tier === 2 || l.method === "identity");
  return scroll(`<thead><tr><th>${esc(label(key, name))}</th>${set.cases.map((pair, i) => `<th class="n" title="${esc(pair)}">${i + 1}</th>`).join("")}</tr></thead><tbody>`
    + rows.map(l => `<tr class="${l.method === "identity" ? "ref" : ""}"><td class="name">${methodLink(l.method)}</td>${set.cases.map(pair => cell(l, pair)).join("")}</tr>`).join("")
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
