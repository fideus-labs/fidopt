// The tables: a leaderboard, a dataset's results, its results case by case.

// The case of a dataset to look at a line's result on: the first whose image is kept; none when none is. The reference has
// no result of its own: its first case.
const firstSeen = (dataset, line) => line.method === "identity" ? SETS[dataset].cases[0]
  : lineOf(dataset, line.method) === line ? SETS[dataset].cases.find(pair => line.rows?.[pair]?.image) : undefined;  // of a method run twice, the viewer shows one line
const imagesLink = (dataset, line) => { const seen = onHub(dataset) && firstSeen(dataset, line);
  return seen ? `<a class="see"${viewAttrs(dataset, seen, line.method)} aria-label="View ${esc(title(line.method, dataset))}">View</a>` : `<span class="small"${attrs({title: onHub(dataset) ? "The scores are kept, not the images of this result" : "The dataset's terms keep its images off Hugging Face"})}>${onHub(dataset) ? "no image kept" : "not shared"}</span>`; };
const emptyCell = (dataset, method) => METHODS[base(method)] && !SETS[dataset].applicable.includes(method)
  ? `<td class="pl na" title="${esc(title(method))} does not apply to ${esc(SETS[dataset].title)}">n/a</td>`
  : `<td class="pl" title="${esc(title(method))}: not run on ${esc(SETS[dataset].title)} yet"></td>`;
// A method's score on a dataset's main measure, in a problem's ranking, in bold where it is the best of the column
// (`top`, bestOf's): it leads to the dataset's page, its whole table.
function scoreCell(dataset, method, top) {
  const line = lineOf(dataset, method), key = mainMetric(dataset), go = attrs({href: `#/dataset/${dataset}`});
  if (!line) return emptyCell(dataset, method);
  const tip = `${title(line.method)} on ${SETS[dataset].title}: ${label(key, dataset)} ${shown(key, line[key])}`;
  if (line.rank == null) return `<td class="pl part" title="${esc(`${tip}, not ranked: ${why(dataset, line)}`)}">`
    + `<a${go}>${line.cases < line.of ? `${line.cases}/${line.of}` : `(${shown(key, line[key])})`}</a></td>`;
  return `<td class="pl${isBest(top, key, line) ? " best" : ""}" title="${esc(tip)}${line.failed ? `, ${line.failed} failed` : ""}: the dataset's whole table">`
    + `<a${go}>${shown(key, line[key])}</a>${line.failed ? `<i class="fail"></i>` : ""}</td>`;
}

// A leaderboard: one row a method, its mean rank, its score on each dataset. While no method has run on every
// dataset, a provisional order: the methods that cover the most datasets first, then by their mean place on those.
const covered = line => Object.keys(line.ranks || {}).length;
const meanPlace = line => line.rank ?? Object.values(line.ranks || {}).reduce((a, b) => a + b, 0) / (covered(line) || 1);
// The uncertainty at this number of cases: a mean's 95% interval, the places a line could hold, those of the
// lines the test does not tell it from, and over several datasets the mean of those places, low and high (PROTOCOL 5).
const ci = (l, k) => l.ci?.[k] == null ? "" : `<small class="ci" title="The 95% interval of the mean: a single case can lie further"> ±${num(l.ci[k], digitsOf(k, l[k]))}</small>`;
const tied = l => l.places && l.places[0] !== l.places[1];
const TIED = "The places it could hold: a test does not tell it from the methods at both ends";
// A line's place, colored when it is sure of it; or the places it could hold ("2–4"), of no color.
const heldPlace = (lines, l) => tied(l) ? `<span class="pos" title="${TIED}">${l.places[0]}–${l.places[1]}</span>` : lines.length < 2 && l.rank != null ? `<span class="pos">1</span>` : pos(place(lines, l));
const spread = l => tied(l) ? `<small class="ci" title="${TIED}">${l.places[0]}–${l.places[1]}</small>` : "";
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
  && ranked(d).length && ranked(d).every(l => k in l));  // null, a mean that is not finite, is ranked last
// What a dataset's ranked measures check, in a few words; a registration's SDlogJ adds the smoothness of its deformation.
const AIM = {registration: "accuracy", segmentation: "how well the outlines match the ground truth", synthesis: "how close the image is to its target"};
// What a case a method fails on counts as, task by task.
const FAILS = {registration: "A failed pair counts as not registered.", segmentation: "A failed case counts as an empty label map.",
               synthesis: "No image stands in for a failed case: the line is incomplete and not ranked."};
// Where a ranking's rules are told, under each.
const RULES = `<a href="${LINKS.docs}read.html#read-a-line" rel="noopener">How to read a line</a>, <a href="${LINKS.docs}protocol.html#rank" rel="noopener">the rules</a>.`;
// What keeps a line off a ranking, in a few words.
const cause = (d, l) => l.tuned ? "challenge settings" : l.below_zero ? "no better than no registration" : l.cases < l.of ? `${l.cases} of ${noun(d, l.of)}`
  : l.failed === l.of ? `failed on every ${NOUN[SETS[d].task]}` : lacks(d, l).length ? `does not write ${some(lacks(d, l))}, which the methods ranked do` : "";
// The structures the ranked lines are scored on and this one does not write.
const lacks = (d, l) => Object.keys((l.structures && ranked(d).find(o => o.structures)?.structures) ?? {}).filter(s => !(s in l.structures));
// ... or, of the dataset's own, the one or two a line is not scored on, by their names.
const unwritten = (d, l) => { const left = structuresOf(d).filter(s => !Object.keys(l.structures ?? {}).some(k => k.replaceAll("_", " ") === s));
  return l.structures && left.length && left.length < 3 && left.length === l.coverage[1] - l.coverage[0] ? `without ${series(left)}` : null; };
const some = names => series([...names.slice(0, 3).map(s => s.replaceAll("_", " ")), ...(names.length > 3 ? [`${names.length - 3} more`] : [])]);
// ... or another run of the method, on another machine, stands for it, with a reason of its own when it is not ranked either.
const why = (d, l) => { const other = SETS[d].board.find(o => o !== l && o.method === l.method && o.cases === o.of);
  return cause(d, l) || (other?.rank != null ? "another run of it is ranked" : other && cause(d, other)) || "no score on the measure ranked"; };
const notRanked = (items, open = false) => !items.length ? "" : fold(`${items.length} method${items.length > 1 ? "s" : ""} not ranked here`, list(items), open);

// The methods that apply to a dataset and have no line on it, an app's settings under its one name; of one that ran, the setting left.
function notRunYet(name) {
  const {board, applicable} = SETS[name], apps = Map.groupBy(applicable.filter(m => !board.some(l => l.method.replace(/@[^:]*:/, ":") === m)), base);
  return !apps.size ? "" : `<p class="small">No result here yet: ${series([...apps].map(([app, runs]) => methodLink(app, name, false) + (runs.length > 1 ? ` (${runs.length} settings)` : board.some(l => base(l.method) === app) ? ` (${esc(runs[0].split("#")[1] ?? "default")})` : "")))}.</p>`;
}

// Who leads a ranking, in a sentence: the lines in first place and, on one dataset, those the test does not tell from
// them (whose places start at 1); over several datasets (`over`), the best mean rank. One line leads nobody.
function answer(lines, dataset, over) {
  const name = l => `<b>${esc(named(l.method, dataset)[0])}</b>`, first = lines.filter(l => place(lines, l) === 1), one = first.length === 1, ran = lines.filter(l => l.method !== "identity");
  if (!first.length) return "";
  if (!ran.length) return `<p class="answer">No method is ranked here yet, only the source as given.</p>`;  // a synthesis
  if (ran.length === 1) return `<p class="answer">${name(ran[0])} is the only method ranked ${over ? `on all ${over} datasets` : "here"}: nothing to compare it with yet${lines.length > 1 ? " but the source as given" : ""}.</p>`;
  if (!over && dataset && SETS[dataset].cases.length < 6) return `<p class="answer">${series(first.map(name))} ${one ? "comes" : "come"} first, over ${noun(dataset, SETS[dataset].cases.length)}: too few for the test to tell any two methods apart.</p>`;  // Wilcoxon's smallest p-value is then over 2.5%
  if (over) return `<p class="answer">${series(first.map(name))} ${one ? "leads, with" : "share"} the best mean rank over the ${over} datasets.</p>`;
  const close = lines.filter(l => !first.includes(l) && l.places?.[0] === 1), key = dataset && mainMetric(dataset);
  // the order averages several measures: who is the best on the main one, when it is another
  const top = dataset && orderedOn(dataset).length > 1 ? lines.toSorted((a, b) => METRIC[key].better * (b[key] - a[key]))[0] : null;
  return `<p class="answer">${series(first.map(name))} ${one ? "leads" : "share first place"}${close.length ? `; ${series(close.map(name))} `
    + `${close.length > 1 ? "are" : "is"} tied with ${one ? "it" : "them"}: the test does not find ${one ? "it" : "them"} better` : ""}.${top && !first.some(l => shown(key, l[key]) === shown(key, top[key])) ? ` ${name(top)} has the best ${esc(METRIC[key].name)}, ${shown(key, top[key])}.` : ""}</p>`;
}

// The results with every case that beat the leader on the main measure without being ranked, said before the table: over at
// least half of the structures, or a method of one organ would beat them all. Another run of a method ranked here is none.
function beyond(d) {
  const key = mainMetric(d), lines = ranked(d), better = METRIC[key].better, best = Math.max(...lines.map(l => better * l[key]));
  const covers = l => l.coverage ?? [1, 1], half = l => { const [has, of] = covers(l); return 2 * has >= of; };
  const says = l => { const [has, of] = covers(l); return `<p class="answer"><b>${esc(named(l.method, d)[0])}</b> has a better ${esc(label(key, d))}, ${shown(key, l[key])}, `
    + (has < of ? `over the ${has} structures it writes, of ${of} here: the ranking asks for all of them.</p>` : `and is not ranked: ${why(d, l)}.</p>`); };
  return SETS[d].board.filter(l => l.rank == null && l.cases === l.of && half(l) && l[key] != null && better * l[key] > best && !lines.some(o => o.method === l.method))
    .sort((a, b) => better * (b[key] - a[key])).filter((l, i, all) => all.findIndex(o => o.method === l.method) === i).slice(0, 2).map(says).join("");
}

const howToRead = () => `<a href="${DOCS("read", "read-a-line")}" rel="noopener">How to read a line</a>.`;
// How a dataset's table is ordered, in a sentence: the measures whose ranks it averages, and what they check.
const orderedBy = d => { const keys = orderedOn(d), names = series(keys.map(k => METRIC[k].name));
  return `<p class="small">Ordered by ${keys.length > 1 ? `the mean of each method's ranks on ${names}${keys.includes("dice") && keys.includes("dice_organs") ? ", the two Dice as one" : ""}` : names}: `
    + `${AIM[SETS[d].task]}${keys.includes("sdlogj") ? ", and a smooth deformation" : ""}. ± is the 95% interval of the mean. ${howToRead()}</p>`; };
// Under a table whose lines can be tied: what the places of a tied line say.
const tieLine = lines => { const first = lines.find(tied);
  return first ? `<p class="small">${first.places[0]}–${first.places[1]}: the places it could hold, from the first to the last of the methods that a test on their ranks, case by case, does not tell from it.</p>` : ""; };

// How a method learned, as its app.json says it: under its name on a board, with the choice of one way over a board that
// holds several. The others' lines are hidden (learnedSo), and the places stay those among all.
const learned = method => method === "identity" ? null : factsOf(method)?.learning ?? "not declared";
const learnedTag = method => learned(method) ? `<small class="learning">${esc(learned(method))}</small>` : "";
const learnedPick = lines => { const ways = [...new Set(lines.map(l => learned(l.method)).filter(Boolean))].sort();
  return ways.length < 2 ? "" : `<p class="controls" data-script><label>Learning <select id="learning"><option value="">all</option>${ways.map(way => `<option>${esc(way)}</option>`).join("")}</select></label></p>`; };
function learnedSo() {
  const way = pick("learning")?.value;
  for (const line of document.querySelectorAll("tr[data-learning]")) line.hidden = !!way && line.dataset.learning !== way;
}

// A dataset's leaderboard, on its page and on that of a problem it is alone in: how it is ordered, who leads, its results.
const datasetBoard = d => { const lines = ranked(d);
  return (lines.length ? orderedBy(d) + answer(lines, d) + beyond(d) + learnedPick(SETS[d].board) : "") + `<div id="results">${resultsTable(d)}</div>${lines.length ? `<p>${csvLink([d])}</p>` : ""}`; };

// The results of these datasets' boards as a table to keep, or each case's: each number with its method's version and
// license, its machine and its date.
const csvLink = (datasets, byCase) => `<button class="chip" type="button" data-script data-csv="${esc(datasets.join("+"))}"${byCase ? " data-by-case" : ""}>Save as CSV</button>`;
function csvOf(datasets, byCase) {
  const lines = datasets.flatMap(d => SETS[d].board.map(l => [d, l])), measures = Object.keys(METRIC).filter(k => lines.some(([, l]) => l[k] != null || byCase && Object.values(l.rows).some(row => row[k] != null)));
  const cost = Object.keys(COSTS), head = measures.map(k => [...new Set(datasets.map(d => label(k, d)))].join(" or "));
  const who = (d, l, date = l.date) => [d, title(l.method, d), l.method, l.version, [factsOf(l.method)?.license, l.restriction].filter(Boolean).join("; "), D.machines[l.machine]?.title ?? l.machine, date];
  return csvText([["dataset", "name", "method", "version", "license", "machine", "date", ...(byCase ? ["case", ...head, "error"] : ["cases", "of", "place", "could hold", "mean rank", "not ranked", ...head.flatMap(text => [text, `± ${text}`]), ...cost])],
    ...lines.flatMap(([d, l]) => byCase ? SETS[d].cases.filter(pair => l.rows[pair]).map(pair => [...who(d, l, l.rows[pair].date), pair, ...measures.map(k => l.rows[pair][k]), l.rows[pair].error])
      : [[...who(d, l), l.cases, l.of, place(SETS[d].board, l), l.places?.join("–"), l.rank, l.rank == null && l.method !== "identity" ? why(d, l) : "", ...measures.flatMap(k => [l[k], l.ci?.[k]]), ...cost.map(k => l[k])]])]);
}
const csvText = rows => rows.map(row => row.map(v => /[",\n]/.test(v ?? "") ? `"${String(v).replaceAll('"', '""')}"` : v ?? "").join(",")).join("\n") + "\n";

// A problem on several datasets: each method's mean rank and its score on each; while no method has run on every
// dataset, a provisional order: the methods that cover the most datasets first, then by their mean place on those.
function placesTable(datasets, lines) {
  const top = lines.filter(l => l.rank != null);
  const provisional = !top.length, shownLines = provisional
    ? lines.filter(covered).sort((a, b) => covered(b) - covered(a) || meanPlace(a) - meanPlace(b)) : top;
  const best = Object.fromEntries(datasets.map(d => [d, bestOf(shownLines.map(l => lineOf(d, l.method)).filter(l => l?.rank != null), [mainMetric(d)])]));
  const head = `<thead><tr><th class="c">Place</th><th class="name">Method</th><th class="n" title="The mean of the method's ranks on the datasets; beside it, the mean of the places it could hold on each, low and high">Mean rank${provisional ? "" : ` ${arrow(-1)}`}</th>`
    + (provisional ? `<th class="n" title="The datasets this method is ranked on">Datasets ${arrow(1)}</th>` : "")
    + datasets.map(d => `<th class="wrap">${setLink(d)}<br>${esc(label(mainMetric(d), d))} ${arrow(METRIC[mainMetric(d)].better)}${SETS[d].admitted ? "" : `<br>${apart(d)}`}</th>`).join("") + `</tr></thead>`;
  const row = (line, i) => { const r = provisional ? "" : range(datasets, line);
    return `<tr${attrs({"data-learning": learned(line.method)})}><td class="c">${provisional ? `<span class="pos">${i + 1}</span>` : pos(place(lines, line))}</td>`
      + `<td class="name">${methodLink(line.method, datasets[0], false)}${unopen(datasets.map(d => lineOf(d, line.method)?.restriction).find(Boolean))}${learnedTag(line.method)}</td><td class="n${provisional ? " soft" : ""}">${num(meanPlace(line), 2)}${r ? ` <small class="range">${r}</small>` : ""}</td>`
      + (provisional ? `<td class="n soft">${covered(line)} of ${datasets.length}</td>` : "")
      + datasets.map(d => scoreCell(d, line.method, best[d])).join("") + `</tr>`; };
  const table = rows => learnedPick(rows) + scroll(head + `<tbody>${rows.map(row).join("")}</tbody>`, "places")
    + `<p class="small">A number: the method's score there, in brackets when it is not ranked. 6/10: it ran on 6 of the 10 cases. n/a: it does not apply. Blank: not run yet. ${csvLink(datasets)}</p>`;
  if (provisional)
    return (shownLines.length ? `<div class="note small">Provisional: no method has run on every dataset here yet. The methods `
      + `that cover the most datasets come first, then the lower mean place on those.</div>${table(shownLines)}`
      : `<p class="small">No method has a complete result on any dataset here yet.</p>`);
  const example = top.map(l => range(datasets, l)).find(Boolean);
  return `<p class="small">Ordered by the mean rank over the ${datasets.length} datasets: the mean of a method's places on them. ${howToRead()}</p>`
    + answer(top, datasets[0], datasets.length) + table(top)
    + (example ? `<p class="small">${example} beside a mean rank: the mean of the places the method could hold on each dataset, lowest and highest, where it is tied with others.</p>` : "")
    + notRanked(lines.filter(l => l.rank == null && covered(l)).sort((a, b) => covered(b) - covered(a)).map(l => `${methodLink(l.method, datasets[0], false)} `
      + `<span class="small">ranked on ${covered(l)} of the ${datasets.length} datasets</span>`), top.length < 2);  // one method alone: who else ran is what a reader looks for
}
// The ranking of one kind of problem over its datasets, how it is ranked, and the way to the other board from `here`,
// the page's address.
const ranking = (datasets, lines, here) => {
  if (datasets.length === 1) return datasetBoard(datasets[0]) + boardLink(here);
  if (!datasets.length) return `<p class="answer">Its datasets are ranked on the research board only.</p>${boardLink(here)}`;
  const task = SETS[datasets[0]].task, word = NOUN[task];
  return placesTable(datasets, lines) + boardLink(here) + (lines.some(l => l.rank != null) ? fold("How it is ranked", `<p class="small">The mean rank averages a method's `
    + `places over the ${datasets.length} datasets, each from every measure ranked there: the best score of a column, in bold, is not always the best place. `
    + `A red dot: some ${word}s failed there. ${RULES}</p>`
    + `<p class="small">${legend(datasets.flatMap(ranked))}</p>`) : ""); };
// Official or research: the same page under the other board, as a link under a ranking or a gallery.
// The board in force is the whole site's; a heading says when it is the research one (onBoard).
const boardLink = path => {
  const more = Object.keys(SETS).filter(d => SETS[d].task === inTask && SETS[d].cases.length && !SETS[d].admitted).length, held = `${more} ${TASKS[inTask].toLowerCase()} dataset${more === 1 ? "" : "s"}`;
  return !more && !RESEARCH ? "" : `<p class="small">${RESEARCH
    ? `This is the research board: it also ranks the ${held} the official one leaves out, for their license or until they are accepted. <a href="${esc(path)}?official">Back to the official board</a>`
    : `The official board leaves out ${held}, for their license or until they are accepted. <a href="${esc(path)}?research">The research board</a> ranks them too.`}</p>`; };
const onBoard = () => RESEARCH ? ` <span class="dim">Research board</span>` : "";

// A choice among datasets or methods: one row a facet, each option with the number it would leave; `first`, a row of
// another kind before them.
function facetRows(choice, facets, link, count, first = "") {
  return `<div class="facets">${first}` + Object.entries(facets).map(([f, facet]) => {
    const options = [["all", "All"], ...Object.entries(facet.options)].map(([value, text]) => [value, text, count({...choice, [f]: value})]);
    if (choice[f] === "all" && options.filter(([, , n]) => n).length < 3) return "";  // one answer for all: no choice to make
    return `<div class="facet"><span>${facet.title}</span><div>` + options.map(([value, text, n]) => {
      const next = {...choice, [f]: value}, here = choice[f] === value;
      return n || here ? `<a class="chip${here ? " on" : ""}" href="${esc(link(next))}"${here ? ` aria-current="true"` : ""}>${esc(text)}<small>${n}</small></a>` : "";
    }).join("") + `</div></div>`;
  }).join("") + `</div>`;
}

// The first lines of a dataset's ranking, as a list: each with the place it holds (the places it could hold where the
// test does not tell it from others), its name (how it runs the model, where two of them run it) and its score
// on the main measure, the best of the ranked lines marked as in the dataset's table; its license when it is not open.
function podium(d, n) {
  const lines = ranked(d).toSorted((a, b) => a.rank - b.rank), key = mainMetric(d), top = bestOf(lines, [key]), first = lines.slice(0, n).map(l => [l, ...named(l.method, d)]);
  const who = (name, how) => esc(name) + (how && first.filter(x => x[1] === name).length > 1 ? `<small>${esc(how)}</small>` : "");
  return `<ol class="podium">${first.map(([l, name, how]) => `<li>${heldPlace(lines, l)}<span class="who">${who(name, how)}${l.restriction ? `<small title="Not open: ${esc(l.restriction)}.">${esc(restricted(l.restriction))}</small>` : ""}</span><b${isBest(top, key, l) ? ` class="best"` : ""}>${shown(key, l[key])}</b></li>`).join("")}</ol>`;
}
const CLOSE = "1–4: the places it could hold, too close to another method to tell.";
// The measure a dataset's scores are in, and which way is better.
const measure = d => `${esc(label(mainMetric(d), d))} ${arrow(METRIC[mainMetric(d)].better)}`;
// A challenge at a glance, in the home page's window: its name, what it is, its first five lines; the whole card opens
// its leaderboard.
function glance(d) {
  const n = ranked(d).length;
  // its title an h2: the window follows the page's h1, and a heading's level says its place, not its size
  return `<article class="card"><header><h2><a href="#/dataset/${esc(d)}">${esc(SETS[d].title)}</a></h2><span>${kind(d)} · ${measure(d)}${orderedOn(d).length > 1 ? ", ordered on every measure" : ""}</span></header>${podium(d, 5)}${ranked(d).some(tied) ? `<p class="small">${CLOSE}</p>` : ""}`
    + `<footer><span>${n > 5 ? `${n - 5} more ranked` : ""}</span><span class="go">Full leaderboard</span></footer></article>`;
}
// A challenge, as a card on its task's page: its picture, what it is, and its first three lines under how many are
// ranked. Its title opens the dataset's page from anywhere on the card; its star and its box (ticked to rank
// it with others, app.js) stay controls of their own.
function challengeCard(d, hidden = false) {
  const n = ranked(d).length;
  return `<article class="shot challenge" data-dataset="${esc(d)}"${hidden ? " hidden" : ""}>${thumb(d, true)}${star(d)}<div><b><a class="card-link" href="#/dataset/${esc(d)}">${esc(SETS[d].title)}</a></b><span>${kind(d)}${apart(d)}</span>`
    + (!n ? `<span class="wait">Waiting for a method</span>` : `<span class="of"><span>${n} ranked</span><span>${measure(d)}</span></span>${podium(d, 3)}`)
    + `<label class="compare" data-script><input type="checkbox" name="compare" aria-label="Rank ${esc(SETS[d].title)} with others" value="${esc(d)}"${PICKED.has(d) ? " checked" : ""}>Rank with others</label></div></article>`;
}
// The best value of each measure among lines, as shown: the highest Dice, the lowest of the others. A value that more
// than two lines share once rounded marks nothing (five 0.00 folds say no more than one).
const FORMAT = {folds: v => num(100 * v, 2), seconds: v => num(v, v < 10 ? 1 : 0), ram_mb: v => num(v / 1024, 1), vram_mb: v => num(v / 1024, 1)};
const formatted = (k, v) => v == null ? "" : (FORMAT[k] ?? (x => shown(k, x)))(v);
// A value as a table's cell says it: a memory measured at none is left empty.
const cellText = (k, v) => k.endsWith("_mb") && !v ? "" : formatted(k, v);
// What a method took on its largest case, the same three columns on every table.
const COSTS = {seconds: ["Time s"], ram_mb: ["RAM GB", "Peak RAM of the method's processes on its largest case"], vram_mb: ["GPU GB", "Peak GPU memory of the method's processes on its largest case"]};
const extra = k => k === "seconds" ? "" : " extra";  // in a dataset's table, shown with "All columns"
const costHead = Object.entries(COSTS).map(([k, [name, title]]) => `<th data-key="${k}" class="n${extra(k)}"${title ? ` title="${title}"` : ""}>${name}</th>`).join("");
const costCells = l => Object.keys(COSTS).map(k => `<td class="n">${cellText(k, l[k])}</td>`).join("");
// What a method takes beside its authors' own program, on one image and one computer: the `cost` of its app.json.
const SIDES = {authors: "The authors' program", konfai: "KonfAI", edge: "KonfAI Edge", page: "KonfAI Edge, in this page"};
const TAKEN = {seconds: ["One image s", "faster", "slower"], seconds_next: ["Each next s", "faster", "slower"], ram_gb: ["RAM GB", "less", "more"], vram_gb: ["GPU GB", "less", "more"]};
const against = (theirs, ours, better, worse) => !theirs || !ours ? "" : Math.abs(Math.log(theirs / ours)) < 0.05 ? "the same"
  : theirs > ours ? `${num(theirs / ours, 1)}× ${better}` : `${num(ours / theirs, 1)}× ${worse}`;
const besideAuthors = cost => { if (!cost) return "";
  const taken = Object.entries(TAKEN).filter(([k]) => cost.runs.authors[k]);
  return `<section><h2>Beside its authors' program <span class="dim">${esc(cost.case)}, on the same computer: ${esc(cost.machine)}.</span></h2>`
  + scroll(`<thead><tr><th></th>${taken.map(([, [name]]) => `<th class="n">${name}</th>`).join("")}</tr></thead><tbody>`
    + Object.keys(SIDES).filter(side => cost.runs[side]).map(side => `<tr><td class="name">${SIDES[side]}<small class="ci">${cost.runs[side].device === "gpu" ? "graphics card" : "processor"}</small></td>`
      + taken.map(([k, [, better, worse]]) => { const ours = cost.runs[side][k];
        return `<td class="n${side !== "authors" && ours < cost.runs.authors[k] ? " best" : ""}">${num(ours, 1)}${side === "authors" ? "" : `<small class="ci">${against(cost.runs.authors[k], ours, better, worse)}</small>`}</td>`; }).join("") + `</tr>`).join("") + `</tbody>`) + `</section>`; };
function bestOf(lines, keys) {  // a measure fidopt does not rank (folds, time, memory): lower is better
  return Object.fromEntries(keys.map(k => {
    const values = lines.map(l => l[k]).filter(v => v != null && (k !== "vram_mb" || v > 0));
    if (!values.length) return [k, undefined];
    const top = formatted(k, (METRIC[k]?.better ?? -1) > 0 ? Math.max(...values) : Math.min(...values));
    return [k, values.filter(v => formatted(k, v) === top).length > 2 ? undefined : top];
  }));
}
const isBest = (top, k, l) => top[k] !== undefined && formatted(k, l[k]) === top[k];

// A dataset's results: grouped by what the numbers say, no registration under them; apart, the results run with a
// challenge's settings, and folded, those that are not ranked (pairs still missing). A line that failed everywhere is not on the site, unless its cases are past the machine's memory or their time (site.py). An older
// run of a method, once a later one is ranked, is not shown: a board says where a method stands, not where it stood.
function resultsTable(name, lines = SETS[name].board) {
  const set = SETS[name], main = mainMetric(name), skipped = set.unranked || [], reg = set.task === "registration", word = NOUN[set.task];
  const others = Object.keys(METRIC).filter(k => k !== main && k !== "sdlogj" && lines.some(l => l[k] != null));
  const starred = ranked(name).length ? others.filter(k => !orderedOn(name).includes(k)) : [];
  const top = lines.filter(l => l.rank != null), tuned = lines.filter(l => l.tuned);
  const placed = new Set(top.map(l => l.method));  // a whole unranked run is left out where the method has a ranked line, a later run's
  const rest = lines.filter(l => l.rank == null && !l.tuned && l.method !== "identity" && !(l.cases === l.of && placed.has(l.method))), reference = zero(name);
  const machines = [...new Set(top.map(l => l.machine))], short = m => (D.machines[m]?.title ?? m).split(", ").slice(0, 2).join(", ");
  const days = top.map(l => l.date).filter(Boolean).sort();
  const smooth = reg ? ["sdlogj", "folds"] : [];  // a registration's regularity; a label map or an image has none
  const top3 = bestOf(top, [main, ...others, ...smooth, ...(machines.length > 1 ? [] : Object.keys(COSTS))]);  // a cost compares on one machine
  const mark = (l, k) => top.includes(l) && isBest(top3, k, l) ? " best" : "";

  const head = byMachine => `<thead><tr class="grp extra"><th colspan="3"></th><th colspan="${1 + (reference ? 1 : 0) + others.length}">Accuracy</th>${reg ? `<th colspan="2">Smoothness</th>` : ""}`
    + `<th colspan="3">Cost</th>${byMachine ? `<th></th>` : ""}</tr><tr><th class="c" title="Place by the mean of the method's ranks">#</th><th>Images</th>`
    + `<th data-key="method">Method</th><th data-key="${main}" class="n">${esc(label(main, name))} ${arrow(METRIC[main].better)}</th>${reference ? `<th class="n" title="Against ${esc(title("identity", name).toLowerCase())}">Change</th>` : ""}`
    + others.map(k => `<th data-key="${k}" class="n${starred.includes(k) ? " extra" : ""}">${esc(label(k, name))} ${arrow(METRIC[k].better)}${starred.includes(k) ? " *" : ""}</th>`).join("")
    + (reg ? `<th data-key="sdlogj" class="n">SDlogJ ${arrow(-1)}</th><th data-key="folds" class="n extra">Folds %</th>` : "")
    + `${costHead}${byMachine ? `<th data-key="machine" class="extra">Machine</th>` : ""}</tr></thead>`;
  const tags = l => [
    l.cases < l.of && tag(`${l.cases}/${noun(name, l.of)}`, "warn"),
    l.tuned && tag("challenge settings", "", presetOf(l.method)?.summary),
    l.below_zero && tag("no better than no registration", "warn", `Not ranked: its ${label(main, name)} does not beat ${title("identity", name).toLowerCase()}'s.`),
    unopen(l.restriction),
    l.coverage && l.coverage[0] < l.coverage[1] && tag(unwritten(name, l) ?? `${l.coverage[0]} of ${l.coverage[1]} structures`, "", "Scored on the structures it writes; the dataset's others are left out of its score, not counted at 0."),
    l.failed && tag(`${l.failed} failed`, "bad", FAILS[set.task]),
    l.notes.length && tag("note", "warn", l.notes.map(n => n.note).join(" ")),
  ].filter(Boolean).join("");
  const row = byMachine => l => {
    const identity = l.method === "identity";
    return `<tr${attrs({"data-learning": learned(l.method)})} class="${identity ? "ref" : l.rank == null && !l.tuned ? "off" : ""}">`
      + `<td class="c"${attrs({title: l.rank != null && `Mean rank ${num(l.rank, 2)}`})}>${pos(place(lines, l))}${spread(l)}</td><td>${imagesLink(name, l)}</td>`
      + `<td class="name">${methodLink(l.method, name, false)}${tags(l)}${learnedTag(l.method)}</td>`
      + `<td class="n${mark(l, main)}">${shown(main, l[main])}${ci(l, main)}</td>${reference ? `<td class="n">${identity ? "" : change(name, main, l[main])}</td>` : ""}`
      + others.map(k => `<td class="n${mark(l, k)}${starred.includes(k) ? " extra" : ""}">${shown(k, l[k])}${ci(l, k)}</td>`).join("")
      + [...smooth, ...Object.keys(COSTS)].map(k => `<td class="n${mark(l, k)}${k === "sdlogj" ? "" : extra(k)}">${cellText(k, l[k])}</td>`).join("")
      + (byMachine ? `<td class="small extra" title="${esc(D.machines[l.machine]?.title ?? "")}">${identity ? "" : esc(short(l.machine))}</td>` : "") + `</tr>`;
  };
  const table = (rows, byMachine) => scroll(head(byMachine) + `<tbody>${rows.map(row(byMachine)).join("")}</tbody>`, "sortable").replace("<table", `<table data-set="${esc(name)}"`);
  const several = machines.length > 1;
  return (top.length ? `<label class="columns"><input type="checkbox"> All columns</label>` + table([...top, ...(reference && reference.rank == null ? [reference] : [])], several) + tieLine(top)
      + (several || machines[0] === "none" ? "" : `<p class="small">Time is per case; orders of magnitude, as other work could run beside, and a smaller card often needs less. On <span title="${esc(D.machines[machines[0]]?.title ?? "")}">${esc(short(machines[0] ?? ""))}</span>.</p>`)
      : `<p class="small">${set.prompted ? "Every method here starts from a click or a box: their leaderboards are below, under From prompts." : `No method has a result on every ${word} of this dataset yet.`}</p>` + (reference ? table([reference], false) : ""))
    + (set.saw.length ? `<p class="small">Not run here, their weights saw its cases: ${series(set.saw.map(m => methodLink(m, name, false)))}.</p>` : "")
    + notRunYet(name)
    + (top.length ? fold("How it is ranked", `<p class="small">By the mean of a method's ranks on `
      + `${orderedOn(name).map(k => label(k, name)).join(", ")}; tied when a paired test on their ranks case by case does not find the higher of two methods better. ${RULES}${days.length ? ` Run from ${esc(days[0])} to ${esc(days.at(-1))}.` : ""}</p>`
      + starred.map(k => `<p class="small">* ${esc(label(k, name))}, shown and not ranked: ${SHOWN.get(k) ?? (!skipped.includes(k) ? "a method ranked here has no value for it yet"
        : set.task === "segmentation" ? "a structure a method misses has no distance, so its HD95 leaves out its worst errors" : "on this dataset it is checked against the output of a program")}.</p>`).join("")
      + set.board.filter(l => !rest.includes(l)).flatMap(l => l.notes.map(n => `<p class="small"><b>${esc(title(l.method))}.</b> ${esc(n.note)}</p>`)).join("")
      + `<p class="small">${legend(set.board)}</p>`) : "")
    + (tuned.length ? `<h3 style="margin-top:8px">With the settings of the challenge</h3><p class="small">Settings the challenge or the authors chose for this task: shown, not ranked.</p>${table(tuned, false)}` : "")
    + (rest.length ? `<details class="more"><summary>${rest.length} result${rest.length > 1 ? "s" : ""} not ranked</summary>`
      + list([...new Set(rest.map(l => `<b>${esc(title(l.method, name))}</b> <span class="small">${esc([why(name, l), ...l.notes.map(n => n.note)].join(". "))}</span>`))]) + `${table(rest, true)}</details>` : "");
}

// A board of segmentation from prompts: the methods given the same box or click on each lesion, then corrective
// clicks (PROTOCOL.md), ranked on their own, never with the dataset's other methods.
// Its lines, less those a later run of the same method took the place of.
const current = board => board.filter(l => l.rank != null || !board.some(o => o.method === l.method && o.rank != null));
const PROMPTS = {box: "From a box", click: "From a click"};
function promptedTables(name) {
  const boards = SETS[name].prompted ?? {}, keys = ["dice_auc", "dice_first", "dice", "sdice_auc", "sdice"];
  return `<p class="small">Each lesion is segmented from its own click or box, then from five corrective clicks where the last mask is most wrong. The measures are the means over the lesions of a case, then over the cases that have one; a place is by the mean of the ranks over the measures, not by the first column alone.</p>` + Object.entries(boards).map(([protocol, all]) => {
    const lines = current(all);
    const columns = keys.filter(k => lines.some(l => l[k] != null));
    const head = `<thead><tr><th class="c">#</th><th>Method</th>${columns.map(k => `<th class="n">${esc(label(k, name))} ${arrow(METRIC[k].better)}</th>`).join("")}`
      + `${costHead}</tr></thead>`;
    const row = l => `<tr class="${l.rank == null ? "off" : ""}"><td class="c">${pos(place(lines, l))}${spread(l)}</td>`
      + `<td class="name">${methodLink(l.method, name, false)}${l.cases < l.of ? tag(`${l.cases}/${noun(name, l.of)}`, "warn") : ""}`
      + `${factsOf(l.method)?.corrections === false ? tag("no corrective click", "", "It takes the first prompt alone: its first mask is scored at every step.") : ""}`
      + `${unopen(l.restriction)}${l.failed ? tag(`${l.failed} failed`, "bad") : ""}${learnedTag(l.method)}</td>`
      + columns.map(k => `<td class="n">${shown(k, l[k])}${ci(l, k)}</td>`).join("")
      + costCells(l) + `</tr>`;
    return `<h3 style="margin-top:8px">${esc(PROMPTS[protocol] ?? protocol)}</h3>${legend(lines) && `<p class="small">${legend(lines)}</p>`}${scroll(head + `<tbody>${lines.map(row).join("")}</tbody>`)}${tieLine(lines.filter(l => l.rank != null), name)}`;
  }).join("");
}

// A dataset of a challenge: the challenge's own leaderboards as its page shows them (leaderboards.json beside its
// descriptor: its columns, its rows, a cell's link kept), then our lines scored with its measures (a Learn2Reg task), to
// read against them, then the tables of its paper, folded: they hold no entry made since.
function challengeTables(name) {
  const set = SETS[name], lines = set.board.filter(l => l.challenge_measures && l.cases === l.of);
  const keys = Object.keys(Object.assign({}, ...lines.map(l => l.challenge_measures)));
  const ours = keys.length && lines.length ? `<section><h2>Our results with the challenge's measures</h2>`
    + `<p class="small">fidopt's methods, scored as ${esc(set.challenge_measures.board)} scores: mean ± standard deviation over ${set.cases.length} ${NOUN[set.task]}s${set.challenge_measures.sdlogj_in_mask ? ", SDlogJ inside the images' mask alone" : ""}.</p>`
    + scroll(`<thead><tr><th>Method</th>${keys.map(k => `<th class="n">${esc(k)}</th>`).join("")}</tr></thead>`
      + `<tbody>${lines.map(l => `<tr class="${l.method === "identity" ? "ref" : ""}"><td class="name">${methodLink(l.method)}${unopen(l.restriction)}</td>`
      + keys.map(k => `<td class="n">${l.challenge_measures[k]?.mean != null ? `${num(l.challenge_measures[k].mean, 3)} ± ${num(l.challenge_measures[k].std, 3)}` : ""}</td>`).join("") + `</tr>`).join("")}</tbody>`) + `</section>` : "";
  const cell = c => c && typeof c === "object" ? (web(c.url) ? `<a href="${esc(c.url)}" rel="noopener">${esc(c.text)}</a>` : esc(c.text)) : esc(c);
  const rows = b => scroll(`<thead><tr>${b.columns.map(c => `<th>${cell(c)}</th>`).join("")}</tr></thead>`
      + `<tbody>${b.rows.map(r => `<tr>${r.map(c => `<td>${cell(c)}</td>`).join("")}</tr>`).join("")}</tbody>`, "long")
    + `<p class="small">Source: ${web(b.url) ? `<a href="${esc(b.url)}" rel="noopener">${esc(b.source ?? b.url)}</a>` : esc(b.source ?? "")}.</p>`;
  const said = b => `${b.on ? "" : "Its cases and its measures are the challenge's. "}Its entries, some trained or tuned for the task, are not ranked with the lines above.${b.note ? ` ${esc(b.note)}` : ""}</p>`;
  const theirs = (set.leaderboards ?? []).filter(b => b.rows), [live, papers] = [theirs.filter(b => b.fetched), theirs.filter(b => !b.fetched)];
  return live.map(b => `<section>${fold(`<h2>${esc(b.title)} <span class="dim">The challenge's official leaderboard.</span></h2>`,
      `<p class="small">Its ${b.rows.length} entries${b.on ? `, on ${esc(b.on)}` : ""}, copied from its page on ${esc(b.fetched)}. ${said(b)}${rows(b)}`)}</section>`).join("")
    + ours + papers.map(b => `<section>${fold(esc(b.title), `<p class="small">${b.on ? `On ${esc(b.on)}. ` : ""}${said(b)}${rows(b)}`)}</section>`).join("");
}

// Pair by pair: one cell a pair, tinted by what the method gained (green) or lost (red), against no registration, or for
// a rank against the middle one; a click opens the viewer.
function pairTable(name, key) {
  const set = SETS[name], reference = zero(name), {better} = METRIC[key];
  const rank = key === "case_rank", hard = rank ? mainMetric(name) : key;
  const from = pair => rank ? (ranked(name).length + 1) / 2 : reference?.rows[pair]?.[key];
  const diff = (line, pair) => line.rows[pair]?.[key] != null && from(pair) != null ? line.rows[pair][key] - from(pair) : 0;
  const top = Math.max(...set.board.flatMap(l => set.cases.map(pair => Math.abs(diff(l, pair)))), 1e-9);
  const cell = (line, pair) => {
    const result = line.rows[pair];
    if (!result) return `<td class="n"></td>`;
    const open = onHub(name) && (line.method === "identity" || lineOf(name, line.method) === line) ? viewAttrs(name, pair, line.method) : "";  // of a method run twice, the viewer shows one line
    if (result.error) return `<td class="n"><a${open} title="${esc(pair)}: ${esc(result.error)}"><span class="tag bad" style="margin:0">failed</span></a></td>`;
    const g = key === "sdlogj" || line.method === "identity" ? 0 : better * diff(line, pair);
    return `<td class="n h" style="--tone:var(--${g >= 0 ? "good" : "bad"});--a:${(55 * Math.abs(g) / top).toFixed(0)}%">`
      + `<a${open} title="${esc(pair)}${open ? ": look at this result" : ""}">${shown(key, result[key])}</a></td>`;
  };
  const rows = set.board.filter(l => (l.rank != null || l.cases < l.of || l.tuned || l.method === "identity") && Object.values(l.rows).some(row => row.error || row[key] != null));
  const got = pair => { const all = rows.map(l => l.rows[pair]?.[hard]).filter(v => v != null); return all.length ? METRIC[hard].better * all.reduce((a, b) => a + b, 0) / all.length : Infinity; };
  const hardest = set.cases.map((pair, i) => [pair, i + 1, got(pair)]).sort((a, b) => a[2] - b[2] || a[1] - b[1]);
  return scroll(`<thead><tr><th>${esc(label(key, name))}</th>${hardest.map(([pair, n]) => `<th class="n" title="${esc(pair)}">${n}</th>`).join("")}</tr></thead><tbody>`
    + rows.map(l => `<tr class="${l.method === "identity" ? "ref" : ""}"><td class="name">${methodLink(l.method, name)}${unopen(l.restriction)}${l.rank == null && l.method !== "identity" ? tag("not ranked", "", why(name, l)) : ""}</td>${hardest.map(([pair]) => cell(l, pair)).join("")}</tr>`).join("")
    + `</tbody>`, "heat") + (rank ? `<p class="small">The mean of a method's ranks on ${series(orderedOn(name).map(k => METRIC[k].name))}, on each ${NOUN[set.task]} alone: the lower the better. Green: above the middle of the ranking; red: below.</p>` : reference && key !== "sdlogj" ? `<p class="small">Green: better than ${esc(title("identity", name).toLowerCase())}; red: worse.</p>` : "");
}

// A segmentation by structure: each one's Dice, and its HD95 under it, for the methods with a result on every case, a
// method once, on its line ranked or else its first; the structures as the dataset lists them.
function structureTable(name) {
  const full = SETS[name].board.filter(l => l.structures && l.cases === l.of), lines = full.filter(l => l === (full.find(o => o.method === l.method && o.rank != null) ?? full.find(o => o.method === l.method))), wanted = Object.values(SETS[name].truth.labels ?? {}), unit = label("hd95", name);
  const rows = [...new Set(wanted)].filter(s => lines.some(l => l.structures[s]));
  return rows.length < 2 ? "" : fold("Structure by structure", scroll(`<thead><tr><th>Structure</th>${lines.map(l => `<th class="n wrap">${methodLink(l.method, name, false)}</th>`).join("")}</tr></thead><tbody>`
    + rows.map(s => { const best = Math.max(...lines.map(l => l.structures[s]?.[0] ?? 0));
      return `<tr><td class="name">${esc(s.replaceAll("_", " "))}</td>${lines.map(l => { const v = l.structures[s];
        return `<td class="n${v && v[0] === best ? " best" : ""}">${v ? `${shown("dice", v[0])}${v[1] == null ? "" : `<br><small>${shown("hd95", v[1])}</small>`}` : ""}</td>`; }).join("")}</tr>`; }).join("")
    + `</tbody>`) + `<p class="small">Each structure's Dice and, under it, its ${esc(unit)}, their means over the cases that hold it. Empty: the method does not write it.</p>`);
}

// Sorting a dataset's results by a column: the table is drawn again, its order kept in the data.
function sortable() {
  fit();
  learnedSo();
  if (pick("learning")) pick("learning").onchange = learnedSo;
  document.querySelectorAll("table.sortable th[data-key]").forEach(th => {
    const button = document.createElement("button");
    [button.type, button.title] = ["button", "Sort by it"];
    button.append(...th.childNodes);
    th.append(button);
    button.onclick = () => sortBy(th);
  });
}
function sortBy(th) {
  const name = th.closest("table").dataset.set, key = th.dataset.key, down = th.getAttribute("aria-sort") === "ascending";
  const lines = [...SETS[name].board].sort((a, b) => {  // a copy: the page drawn again is in the board's own order
    const [x, y] = [a[key], b[key]];
    if (x == null || y == null) return (x == null) - (y == null);
    return (typeof x === "string" ? x.localeCompare(y) : x - y) * (down ? -1 : 1);
  });
  const host = document.getElementById("results"), at = [...host.querySelectorAll("th")].indexOf(th);
  host.innerHTML = resultsTable(name, lines);
  host.querySelectorAll(`th[data-key="${key}"]`).forEach(cell => cell.setAttribute("aria-sort", down ? "descending" : "ascending"));
  sortable();
  const sorted = host.querySelectorAll("th")[at];
  sorted.closest("details")?.setAttribute("open", "");  // the results not ranked: drawn again closed
  sorted.firstElementChild.focus();
}
