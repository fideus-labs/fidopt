// One function a page: it returns the page's HTML from the data, nothing else. A task has one page, its leaderboards.
const casesOf = list => list.reduce((n, d) => n + SETS[d].cases.length, 0);
const modalities = set => {  // a pair's fixed and moving images, a segmentation's image, a synthesis's source and target
  const m = set.modalities.map(x => esc(x.toUpperCase())), c = (set.contrasts || []).map(esc), [a, b] = IMAGES[set.task];
  return set.task === "segmentation" ? `${a} <b>${m[0]}</b>` : `${a} <b>${c[0] ?? m[0]}</b>, ${b} <b>${c[1] ?? m[1] ?? m[0]}</b>`;
};
// The notes of a dataset, and the one a registration's results add: no method beats doing nothing.
function notesOf(name) {
  const set = SETS[name], reference = zero(name), lines = ranked(name), notes = [...set.notes];
  for (const key of ["dice", "tre"].filter(k => set.task === "registration" && !(set.unranked || []).includes(k)))
    if (reference?.[key] != null && lines.some(l => l[key] != null) && !lines.some(l => gain(name, key, l[key]) > 0))
      notes.push(`No method here does better than no registration on ${METRIC[key].name} (${shown(key, reference[key])}): as far as these annotations can tell, the pairs already match.`);
  return notes;
}

// The leaderboards worth showing first: those that rank three methods or more, those of volumes ahead of those of
// 2D images, as most of the corpus is volumes, then the ones over the most datasets; then by the methods ranked.
const wide = track => entered(TRACKS[track].datasets).length;
const volume = d => (SETS[d].dimension ?? 3) === 3, volumes = track => entered(TRACKS[track].datasets).every(volume);
const foremost = (a, b) => (rankedOn(b) >= 3) - (rankedOn(a) >= 3) || volumes(b) - volumes(a) || wide(b) - wide(a) || rankedOn(b) - rankedOn(a);

// The challenges the home page's window shows in turn (app.js): those of the main leaderboards that rank three methods
// or more, a registration of volumes first, the most contested ahead.
const apartOf = d => !!trackOf(d) && isApart(trackOf(d));
const featured = () => Object.keys(TASKS).flatMap(t => matching(t, {})).filter(d => ranked(d).length >= 3 && !apartOf(d))
  .sort((a, b) => (SETS[b].task === "registration") - (SETS[a].task === "registration") || volume(b) - volume(a) || ranked(b).length - ranked(a).length);
// What a method says its weights saw: the datasets it is never run on, for itself and for each preset that says its own.
// The app against its authors' code (app.json's against_authors): how many times faster, lighter in RAM and in VRAM,
// and each measure before and after.
const portGain = m => {
  const a = m.against_authors, num = v => typeof v === "number" && v > 0 ? v : null;
  const amount = (k, v) => k === "seconds" ? `${v < 10 ? v.toFixed(1) : Math.round(v)} s` : v >= 1024 ? `${(v / 1024).toFixed(1)} GB` : `${Math.round(v)} MB`;
  if (!a?.authors || !a?.app) return "";
  const said = [["seconds", "faster", "slower"], ["ram_mb", "less RAM", "more RAM"], ["vram_mb", "less VRAM", "more VRAM"]].flatMap(([k, better, worse]) => {
    const before = num(a.authors[k]), after = num(a.app[k]);
    if (!before || !after) return [];
    const r = before / after;
    return [`${(r >= 1 ? r : 1 / r).toFixed(1)}× ${r >= 1 ? better : worse} (${amount(k, before)} → ${amount(k, after)}${k === "seconds" ? " a case" : ""})`]; });
  const where = [a.machine && `on ${a.machine}`, a.cases && `${a.cases} cases`].filter(Boolean).join(", ");
  return said.length ? esc(said.join(" · ")) + (where ? ` <span class="dim">(${esc(where)})</span>` : "") : "";
};
const trainedOn = m => [["", m], ...Object.entries(m.presets ?? {}).filter(([, v]) => v.trained_on && `${v.trained_on}` !== `${m.trained_on}`)]
  .filter(([title, {trained_on}]) => trained_on || (!title && !Object.values(m.presets ?? {}).some(v => v.trained_on)))
  .map(([title, {trained_on}]) => (title ? `${esc(title)}: ` : "") + (!trained_on ? "not declared" : !trained_on.length ? "no test case of the corpus, as declared"
    : `saw ${trained_on.map(d => SETS[d] ? setLink(d) : esc(d)).join(", ")}: never run there`)).join("<br>");
const boardName = d => `fidopt · ${SETS[d].title} · ${RESEARCH ? "research" : "official"} board`;

// A task, for the home page: what it asks, what the corpus holds of it in a sentence, three of its problems by name,
// and the way to its leaderboards.
const taskCard = task => { const sets = Object.keys(SETS).filter(d => SETS[d].task === task), tracks = tracksOf(task);
  const named = tracks.filter(rankedOn).sort(foremost).slice(0, 3);
  return `<article><h3>${TASKS[task]}</h3><p>${esc(ASKS[task])}</p>`
    + `<p class="holds"><b>${sets.length}</b> datasets and <b>${casesOf(sets).toLocaleString("en")}</b> test ${NOUN[task]}s, sorted into <b>${tracks.length}</b> kinds of problem. Each kind has its own leaderboard.</p>`
    + (named.length ? `<p class="small">For example: ${named.map(t => `<a href="${esc(trackLink(t))}">${esc(TRACKS[t].title)}</a>`).join(", ")}.</p>` : "")
    + `<a class="btn" href="#/${task}">${TASKS[task]} leaderboards</a></article>`; };

// A task's page: its challenges, one dataset each, as a gallery: those a method is ranked on first, the most contested
// ahead, each card showing its first three lines; then those waiting for a method, small; then the kinds of problem
// whose datasets are also ranked together; what has been run is folded under. A reader ticks the challenges to rank
// together (a bar at the bottom of the screen opens their ranking), or ranks together every one a filter leaves, while
// they are a few.
const TOGETHER = 40;  // the most datasets ranked together from a gallery: a ranking a column a dataset, wider is unread
// A gallery's address: its facets' values and the words of a name (#/TASK/filter/SETTING+MODALITIES+REGION+ANNOTATIONS/
// WORD+WORD), none of either for the whole gallery.
const galleryLink = (task, values, words = []) => { const v = Object.keys(FACETS).map((_, i) => values[i] || "all");
  return v.every(x => x === "all") && !words.length ? `#/${task}` : `#/${task}/filter/${v.join("+")}${words.length ? `/${words.join("+")}` : ""}`; };
// The words of a search by name, as an address keeps them; the datasets whose name holds every one.
// The words searched, from the address: letters, digits, "_", "." and "-" only, so that nothing typed there reaches a link
// or the page as markup.
const typed = text => String(text ?? "").toLowerCase().split(/[^\p{L}\p{N}_.-]+/u).filter(Boolean);
const narrowed = (datasets, words) => datasets.filter(d => words.every(w => `${d} ${SETS[d].title}`.toLowerCase().includes(w)));
// The challenges a gallery shows: those its filter keeps (held by the search's box) whose name holds every word typed.
const shownBy = input => narrowed(input.dataset.list.split("+").filter(Boolean), typed(input.value));
// How many challenges a gallery shows, the way to tick them all, and the link that ranks them together where a filter
// leaves a few.
const shownLine = (task, list, filtered) => `<div class="shown" id="shown"><p><b>${list.length}</b> challenge${list.length === 1 ? "" : "s"} shown</p>`
  + `<button class="link" type="button" id="select-shown" data-script>Select all shown</button>`
  + (filtered && list.length >= 2 && list.length <= TOGETHER ? `<a class="btn" href="#/${task}/together/${esc(list.join("+"))}">Rank these ${list.length} datasets together</a>` : "") + `</div>`;
// The bar of the challenges ticked (PICKED), fixed at the bottom of the screen while there is one: how many, the way to
// rank them together from two of them, and Clear. app.js draws it again at each tick.
const tray = task => { const picked = [...PICKED].filter(d => SETS[d]?.task === task), n = picked.length, ok = n >= 2 && n <= TOGETHER;
  return `<aside class="tray" id="tray" aria-label="Challenges ticked" data-script${n ? "" : " hidden"}><div class="wrap">`
    + `<p><b>${n}</b> selected${n > TOGETHER ? `, ${TOGETHER} at most ranked together` : ""}</p>`
    + `<a class="btn primary"${ok ? ` href="#/${task}/together/${esc(picked.join("+"))}"` : ` role="link" aria-disabled="true"`}>Rank them together</a>`
    + `<button class="btn" type="button" id="tray-clear">Clear</button></div></aside>`; };
// A page that browses: its filter a list on the left of a wide screen, in sight while what it found scrolls, and above
// it on a narrow one (style.css); `under`, what the filter's column says after its choices.
const browse = (what, filter, found, under = "") => `<div class="browse"><section id="filters"><search aria-label="Filter the ${what}">${filter}</search>${under}</section>`
  + `<div class="rows">${found}</div></div>`;
function taskPage(task, name, encoded, said) {
  if (name === "together") return togetherPage(task, encoded);
  if (name && name !== "filter") return TRACKS[name] && taskOf(name) === task ? trackPage(name) : pages.missing();
  enter(task);
  const facets = Object.fromEntries(Object.entries(FACETS).filter(([, f]) => (f.for ?? task) === task)), values = (encoded || "").split("+");
  const choice = Object.fromEntries(Object.keys(FACETS).map((f, i) => [f, facets[f]?.options[values[i]] ? values[i] : "all"]));
  const words = typed(said), link = next => galleryLink(task, Object.values(next), words);
  const all = matching(task, choice), list = narrowed(all, words), filtered = words.length > 0 || Object.values(choice).some(v => v !== "all");
  const named = `<label class="facet" data-script><span>Name</span><input id="named" type="search" value="${esc(words.join(" "))}" placeholder="Part of a dataset's name" `
    + `autocomplete="off" autocorrect="off" autocapitalize="none" spellcheck="false"${attrs({"data-task": task, "data-values": Object.values(choice).join("+"), "data-list": all.join("+")})}></label>`;
  return banner("", `${TASKS[task]} leaderboards`, `${esc(ASKS[task])} One leaderboard a dataset.`,
      taskTabs(task, undefined, t => matching(t, {}).length))
    + `<div class="wrap">${browse("challenges", facetRows(choice, facets, link, next => matching(task, next).length, named),
        shownLine(task, list, filtered) + gallery(task, all, words), `<p class="small">${PICTURED[task]}</p><p class="small" data-script>Tick two or more challenges to rank the methods over them together.</p>${boardLink(link(choice))}`)}`
      + `<section>${fold("What has been run", `<p class="small">Every method on every dataset of the task, with its place in that dataset's table. A cell opens that result's images.</p>${coverageTable(task)}`)}</section></div>`
    + tray(task);
}

// The datasets of one task a reader chose, ranked together as a problem's page ranks its own: #/TASK/together/D1+D2+…,
// an address to keep or share. A name the corpus does not hold, a dataset of another task (two tasks are never ranked
// together) and one the board in force does not rank are said and left out.
function togetherPage(task, encoded) {
  enter(task);
  const asked = [...new Set((encoded || "").split("+").filter(Boolean))], ours = asked.filter(d => SETS[d]?.task === task), on = entered(ours);
  const here = `#/${task}/together/${asked.join("+")}`, word = nounOf(on), one = word.slice(0, -1);
  const left = [...asked.filter(d => !SETS[d]).map(d => `No dataset is called “${esc(d)}”: left out.`),
    ...asked.filter(d => SETS[d] && SETS[d].task !== task).map(d => `${setLink(d)} is a ${esc(SETS[d].task)} dataset: left out, as datasets of two tasks are never ranked together.`),
    ...ours.filter(d => !on.includes(d)).map(d => `${setLink(d)} ${SETS[d].cases.length ? "is ranked on the research board only" : "has no test case yet"}: left out here.`)];
  const faces = on.filter(d => D.thumbs.includes(d)).map(d => `<a href="#/dataset/${esc(d)}" title="${esc(SETS[d].title)}">${thumb(d)}</a>`).join("");
  return banner(`<a href="#/${task}">${TASKS[task]} leaderboards</a>`, on.length > 1 ? `${on.length} datasets ranked together` : "Datasets ranked together",
      `Your choice of ${TASKS[task].toLowerCase()} datasets, ranked as a kind of problem is: ${casesOf(on)} test ${word}, and a method is ranked here once it has a result on every ${one} `
      + `of every one of them. A choice of yours, not one of the benchmark's leaderboards; the address keeps it, to come back to or to share.`,
      faces ? `<div class="faces">${faces}</div>` : "")
    + sections((left.length ? `<div class="note small">${left.map(x => `<p>${x}</p>`).join("")}</div>` : "")
      + `<section><h2>Ranking</h2>${on.length ? ranking(on, leaderboard(on), here) : `<p class="answer">Nothing to rank: none of these is a ${TASKS[task].toLowerCase()} dataset this board ranks.</p>${boardLink(here)}`}</section>`);
}

// The challenges a task's page shows: the reader's favorites first, to find them again; then a card a dataset, those a
// method is ranked on, the most methods first, the ones ranked apart after the others; those waiting for a method, as
// small cards; last the kinds of problem that hold several of the task's datasets, each with who leads its ranking,
// those that rank a method first. A card whose name lacks a word typed is hidden, and a row left without a card with
// it (style.css).
function gallery(task, datasets, words) {
  const kept = new Set(datasets), seen = new Set(narrowed(datasets, words)), has = d => ranked(d).length;
  const cards = (list, small = "") => `<div class="gallery challenges${small}">${list.map(d => challengeCard(d, !seen.has(d))).join("")}</div>`;
  const most = list => list.toSorted((a, b) => has(b) - has(a)), favorites = datasets.filter(d => FAVORITES.has(d));
  const main = most(datasets.filter(d => has(d) && !apartOf(d))), apart = most(datasets.filter(d => has(d) && apartOf(d))), waiting = datasets.filter(d => !has(d));
  const kind = t => { const on = entered(TRACKS[t].datasets);
    return `<li><a href="${esc(trackLink(t))}">${esc(TRACKS[t].title)}</a>${answer(trackBoard(t).filter(l => l.rank != null), on[0], on.length)
      || `<p>No method has a result on all ${on.length} datasets yet.</p>`}</li>`; };
  const kinds = tracksOf(task).filter(t => entered(TRACKS[t].datasets).length > 1 && TRACKS[t].datasets.some(d => kept.has(d))).sort((a, b) => !!rankedOn(b) - !!rankedOn(a));
  return !datasets.length ? `<section><p class="small">No dataset matches this choice.</p></section>`
    : (favorites.length ? `<section><h2>Your favorites</h2>${cards(favorites)}</section>` : "")
    + (main.length ? `<section><h2>Ranked challenges</h2>${cards(main)}</section>` : "")
    + (apart.length ? `<section><h2>Ranked apart</h2><p class="small">Annotations a program made or a known deformation: never mixed with the others.</p>${cards(apart)}</section>` : "")
    + (waiting.length ? `<section><h2>Waiting for a first method</h2><p class="small"><a href="#/submit/method">Bring a method</a>.</p>${cards(waiting, " waiting")}</section>` : "")
    + (kinds.length ? `<section><h2>Leaderboards over several datasets</h2><p class="small">Datasets that pose the same problem, ranked together. A method enters once it has a result on each.</p><ul class="kinds">${kinds.map(kind).join("")}</ul></section>` : "");
}

function trackPage(name) {
  enter(taskOf(name));
  const track = TRACKS[name], task = taskOf(name), on = entered(track.datasets), kept = track.datasets.length - on.length, word = nounOf(on);
  const notes = [
    track.truth === "automatic" && "Nobody annotated these datasets by hand: their organ contours come from a segmentation program run on each image. A method that itself relies on that program is checked against its own view of the anatomy. These leaderboards are ranked apart for that reason.",
    track.truth === "unverified" && "Nobody says who made these annotations or how they were checked: the datasets' own records do not tell. These leaderboards are ranked apart until they do.",
    track.truth === "provider" && "These correspondences come from a transform the dataset's authors estimated, partly by hand and partly by an automatic fit, and nobody checked them afterwards. These leaderboards are ranked apart until people do.",
    track.apart && `Ranked apart: ${track.apart}.`,
    kept && `${kept} dataset${kept > 1 ? "s" : ""} of this kind ${kept > 1 ? "are" : "is"} shown below and not ranked on the official board: a licence that does not allow a public leaderboard, or a dataset the maintainers have not accepted yet. The research board (the link under the ranking) ranks ${kept > 1 ? "them" : "it"} too.`,
    RESEARCH && "The research board: every dataset of this kind is ranked, whatever its licence, each showing it. The official board ranks only those whose licence allows a public leaderboard.",
    ...(task === "registration" ? flat(track.datasets) : []).map(d => `On ${SETS[d].title}, no method does better than no registration: as far as the annotations can tell, the pairs already match.`),
  ].filter(Boolean);
  return banner(`<a href="#/${task}">${TASKS[task]} leaderboards</a>`, esc(track.title), `${on.length} dataset${on.length === 1 ? "" : "s"}, ${casesOf(on)} test ${word}. A method is ranked here when it has a result on every ${word.slice(0, -1)}${on.length === 1 ? "" : " of every one of them"}.`, likeness(name))
    + sections(`${notesBox(notes, true)}${track.note ? `<p class="small">${esc(track.note)}</p>` : ""}
      <section><h2>Ranking</h2>${ranking(on, trackBoard(name), trackLink(name))}</section>
      ${track.datasets.length > 1 || kept ? scoresByDataset(track.datasets, task === "registration" ? `<p class="small">Each score is followed by its change against no registration: green when the method did better, red when it did worse.</p>` : "") : ""}`);
}

const pages = {
  home() {
    const sets = Object.values(SETS), names = Object.keys(SETS);
    // the methods as the Methods page lists them, and those of them with a result; a method runs in one or more configurations
    const methods = KNOWN, run = new Set(sets.flatMap(s => linesOf(s).map(l => known(l.method))));
    const results = sets.reduce((n, s) => n + linesOf(s).filter(l => l.method !== "identity").reduce((m, l) => m + l.cases, 0), 0);
    const count = n => n.toLocaleString("en");
    // a dozen first cases across the corpus: a chosen few, then one of each kind of image and task in turn
    const tiles = SHOWCASE.filter(d => SETS[d] && D.thumbs.includes(d));
    const kinds = Object.values(Object.groupBy(ORDER.filter(d => D.thumbs.includes(d) && !tiles.includes(d)), d => FAMILY[SETS[d].modalities[0]] + SETS[d].task));
    for (let turn = 0; tiles.length < 12 && kinds.some(kind => kind[turn]); turn++) tiles.push(...kinds.map(kind => kind[turn]).filter(Boolean));
    tiles.length = Math.min(tiles.length, 12);
    // the window under the title: a challenge's leaderboard, the first of those featured, beside a dozen of the
    // corpus's images; app.js shows another of them every few seconds
    const shown = featured()[0];
    return `<div class="band"><canvas id="grid" aria-hidden="true"></canvas><div class="wrap">
        <div class="eyebrow">${Object.values(TASKS).join(" · ")}</div>
        <h1>A frictionless research exchange for biomedical imaging</h1>
        <p>Massive shared data corpus, code that re-runs, and continuous open leaderboards, all in one place. Tune your method, or find the very best one for your dataset.</p>
        <div class="actions"><a class="btn primary" href="#/registration">See the leaderboards</a><a class="btn" href="#/datasets">Explore the datasets</a></div>
        <p class="meta"><a href="${LINKS.code}" rel="noopener">Code</a> · <a href="${LINKS.data}" rel="noopener">Datasets on Hugging Face</a> · <a href="${LINKS.docs}">Documentation</a> · Paper, coming</p>
      </div></div>
      <div class="wrap home">
      ${shown || tiles.length ? `<div class="window"><div class="bar"><i></i><i></i><i></i><span id="featured-name">${shown ? esc(boardName(shown)) : "fidopt · the corpus"}</span></div>
        <div class="pane"><div id="featured"${attrs({"data-dataset": shown})}>${shown ? glance(shown) : ""}</div>${tiles.length ? `<div class="mosaic">${tiles.map(d => `<a href="#/dataset/${esc(d)}" title="${esc(SETS[d].title)}">${picture(d)}</a>`).join("")}</div>` : ""}</div></div>` : ""}
      <ul class="figures"><li><b>${count(sets.length)}</b><span>datasets</span><small>${names.filter(d => SETS[d].admitted).length} under an open licence</small></li>
        <li><b>${count(casesOf(names))}</b><span>test cases</span><small>the same for every method</small></li>
        <li><b>${Object.keys(TASKS).length}</b><span>tasks</span><small>${Object.values(TASKS).join(", ").toLowerCase()}</small></li>
        <li><b>${tally("modality").length}</b><span>kinds of image</span><small>from CT and MR to microscopy</small></li>
        <li><b>${count(methods.length)}</b><span>methods</span><small>${methods.filter(m => run.has(m)).length} with results, each a port held to its authors' results</small></li>
        <li><b>${count(results)}</b><span>results scored</span><small>every one open to inspection</small></li></ul>
      <section><h2>How it works <span class="dim">The cases, the method, the score.</span></h2><div class="steps">
        <div><b>1 · The cases</b><h3>The same test cases for everyone</h3><p>Each challenge's official test list where there is one, a published random draw elsewhere. A method never reads what it is scored against.</p></div>
        <div><b>2 · The method</b><h3>Ported, and held to its authors' results</h3><p>A KonfAI app at a fixed version that gives what the authors' own code gives, with their default settings, from the same starting point as every other method.</p></div>
        <div><b>3 · The score</b><h3>One scoring code, every result open</h3><p>Scored the organisers' way where a challenge defines a measure. A failure counts against the method. Click any score to look at the images.</p></div></div></section>
      <section><div class="head"><h2>The corpus at a glance <span class="dim">Every part of a bar opens the datasets it counts.</span></h2><a href="#/datasets">Open the datasets</a></div>
        <div class="glance"><div><h3>By task</h3>${stack("task")}</div><div><h3>By who made the annotations</h3>${stack("truth")}</div><div><h3>By licence</h3>${stack("licence")}</div></div>
        <div class="glance"><div><h3>By kind of image</h3>${bars("modality")}</div><div><h3>By region</h3>${bars("region")}</div></div></section>
      <section><h2>Three tasks <span class="dim">Each has its own datasets, sorted by kind of problem: the same organ, the same kind of image, the same question.</span></h2>
        <div class="tasks">${Object.keys(TASKS).map(taskCard).join("")}</div></section>
      <section><div class="head"><h2>Some of the datasets <span class="dim">The first test case of each, its annotations in colour.</span></h2><a href="#/datasets">All ${sets.length} datasets</a></div>
        <div class="gallery">${(tiles.length ? tiles : ORDER).slice(0, 4).map(setCard).join("")}</div></section>
      <section class="closing"><h2>Put your method on the board <span class="dim">Bring it as a pull request on Hugging Face: scored by the same code, on the same cases as every other.</span></h2>
        <div class="actions"><a class="btn primary" href="#/contribute">Contribute</a><a class="btn" href="${LINKS.docs}">Read the documentation</a></div></section></div>`;
  },

  datasets(encoded) {
    const values = (encoded || "").split("+"), choice = {...EVERY};
    Object.keys(BROWSE).forEach((f, i) => { if (BROWSE[f].options[values[i]]) choice[f] = values[i]; });
    enter(choice.task);
    const {task: _, ...facets} = BROWSE;  // the task is chosen with the tabs, as on every section
    const list = found(choice), named = Object.entries(choice).filter(([, v]) => v !== "all").map(([f, v]) => BROWSE[f].options[v]);
    const status = {"to sort": "warn", "truth to make": "warn", "needs a request": "warn", "needs an account": "warn"};
    const statusWords = {"truth to make": "ground truth to make"};  // the screening lists' status, as the site says it
    const use = {"non-commercial": "warn", ask: "warn", unknown: "warn"};
    const looked = Object.entries(Object.groupBy(D.screening, x => x.domain));
    const lookedRow = x => `<tr><td class="name">${web(x.url) ? `<a href="${esc(x.url)}" rel="noopener">${esc(x.name)}</a>` : esc(x.name)}</td><td class="small wide">${esc(x.problem)}</td>`
      + `<td class="small">${esc(x.pairs ?? "")}</td><td class="small wide">${esc(x.truth ?? "")}${x.both === true ? tag("both images") : x.both === false ? tag("one image", "warn") : ""}</td>`
      + `<td>${esc(x.access ?? "")}</td><td class="small wide">${esc(x.licence ?? "")}${x.use ? tag(x.use, use[x.use]) : ""}</td><td class="small">${tag(statusWords[x.status] ?? x.status, status[x.status] ?? "")}${x.priority ? tag(`priority ${x.priority}`) : ""}${x.reason ? `<div>${esc(x.reason)}</div>` : ""}</td><td class="small wide">${esc(x.note ?? "")}</td><td class="small wide">${esc(x.make ?? "")}</td></tr>`;
    return banner("", "The datasets", "Every dataset of the corpus, by task, kind of image and region.",
        (ORDER.length ? `<div class="actions"><a class="btn"${viewAttrs(ORDER[0])}>Walk through the images</a></div>` : "")
        + taskTabs(choice.task, t => browseLink({...choice, task: t}), t => found({...choice, task: t}).length, "All tasks"))
      + `<div class="wrap">${browse("datasets", facetRows(choice, facets, browseLink, next => found(next).length,
          `<label class="facet" data-script><span>Search</span><input id="find" type="search" placeholder="A name, an organ, a modality" autocomplete="off"></label>`),
        `<section><div class="head"><h2>${esc(named.join(" · ") || "Every dataset")} <span class="count" id="found">${list.length}</span></h2>
            ${named.length ? `<a href="#/datasets">Clear the filters</a>` : ""}</div>
          <p class="small">${casesOf(list)} test cases in ${list.length} dataset${list.length === 1 ? "" : "s"}. Each picture is a slice of the first test case, its annotations in blue.</p>
          ${list.length ? `<div class="gallery" id="sets">${list.map(setCard).join("")}</div>` : `<p class="small">No dataset matches this choice.</p>`}</section>`)}
      <section>${fold("What results are checked against", `<p class="small"><span class="gt expert">by experts</span> drawn or placed by people. <span class="gt semi-automatic">by a program, verified by people</span> found by a program, then checked. <span class="gt automatic">by a program</span> the output of a program: a weaker check, and unfair to a method that relies on the same program. <span class="gt synthetic">a known deformation</span> two images aligned by construction, one of them deformed by a known smooth transform: exact, but on a deformation no body made. <span class="gt provider">as released</span> by a challenge, origin not documented.</p>`)}</section>
      <section${D.screening.length ? "" : " hidden"}><details class="more"><summary>Looked at for registration: ${D.screening.length} public datasets, each with why it is in or out</summary><p class="small">Every public dataset found that could check a registration, ${D.screening.length} so far. A dataset enters the main leaderboards when people drew, placed or verified its annotations, when it can be downloaded without a private agreement, and when no other dataset here already holds its images. Each is sorted, with its reason: to build (priority 1 for those that fill a gap of the corpus), waits for a tool (2D, 2D to 3D, video, meshes, images too large to read whole), ground truth to make, needs an account or a request, or left out.</p>
        ${looked.map(([domain, list]) => `<h3>${esc(domain[0].toUpperCase() + domain.slice(1))} · ${list.length}</h3>${scroll(`<thead><tr><th>Dataset</th><th>Problem</th><th>Pairs</th><th>Checked against</th><th>Access</th><th>Licence</th><th>Status</th><th>Notes</th><th>To make the ground truth</th></tr></thead><tbody>${list.map(lookedRow).join("")}</tbody>`)}`).join("")}</details></section>
      <section><details class="more"><summary>Programs that can make a ground truth</summary><p class="small">Where a dataset has no ground truth, or a weak one: segmenters, landmark and keypoint finders, annotation tools, simulators. A ground truth made by a segmenter is a weaker check, and it favours a method that uses the same program.</p>
        ${scroll(`<thead><tr><th>Program</th><th>What it can make</th><th>Licence</th><th>Notes</th></tr></thead><tbody>${D.tools.map(t => `<tr><td class="name">${web(t.url) ? `<a href="${esc(t.url)}" rel="noopener">${esc(t.name)}</a>` : esc(t.name)}</td><td class="small wide">${esc(t.what)}</td><td class="small wide">${esc(t.licence)}${tag(t.use, use[t.use])}</td><td class="small wide">${esc(t.note ?? "")}</td></tr>`).join("")}</tbody>`)}</details></section></div>`;
  },

  dataset(name, part, pair) {
    const set = SETS[name];
    if (!set) return pages.missing();
    enter(set.task);
    const track = trackOf(name), reg = set.task === "registration";
    const measures = Object.keys(METRIC).filter(k => set.board.some(l => l[k] != null));
    const head = banner(track ? `<a href="${esc(trackLink(track))}">${esc(TRACKS[track].title)}</a>` : `<a href="#/${set.task}">${TASKS[set.task]}</a>`, esc(set.title), esc(set.description),
      `<div class="chips"><span><b>${set.cases.length}</b> test ${NOUN[set.task]}s</span><span>${esc(set.anatomy)}</span>${set.setting ? `<span>${esc(set.setting)}</span>` : ""}<span>${modalities(set)}</span>`
      + (set.dimension === 2 ? `<span>2D, distances in ${esc(set.unit ?? "mm")}</span>` : "")
      + (reg ? `<span>${set.registration === "rigid" ? "rigid registration, from the provider's poses" : set.aligned ? "delivered aligned" : "aligned once by the benchmark"}</span>` : "") + (apart(name) ? `<span>${apart(name)}</span>` : "") + `</div>`
      + `<div class="actions"><a class="btn"${viewAttrs(name)}>Look at the images</a></div>${thumb(name)}`, star(name));
    // its leaderboard, how it is ordered and who leads above every number of its results; then case by case (a click
    // opens the viewer on that result), then what the data is
    const lines = ranked(name);
    const about = () => {
      const dev = set.development?.length ? `<details class="notes"><summary>${noun(name, set.development.length)} for tuning, never tested</summary><p class="small">${esc(set.development.join(", "))}</p></details>` : "";
      return `<section id="data"><h2>About the data</h2><div class="about">${D.thumbs.includes(name) ? `<a class="shot"${viewAttrs(name)}><img src="thumbs/${esc(name)}.webp" alt="The first test case of ${esc(set.title)}"><div><b>The first test case</b><span>Click to look at every case.</span></div></a>` : ""}
        ${facts([[`Test ${NOUN[set.task]}s`, esc(set.split)], ["Source", links(set.origin)], ["Licence", esc(set.licence ?? set.access ?? "")]])}</div>${dev}</section>`;
    };
    return head + sections(`${notesBox(notesOf(name), true)}<section><h2>Leaderboard</h2>${lines.length ? orderedBy(name) + answer(lines, name) : ""}
          <div id="results" style="display:flex;flex-direction:column;gap:12px">${resultsTable(name)}</div></section>${set.prompted ? `<section><h2>From prompts</h2>${promptedTables(name)}</section>` : ""}${challengeTables(name)}
        <section id="cases"><div class="head"><h2>${reg ? "Pair by pair" : "Case by case"}</h2><div class="controls"><label>Measure <select id="pair-metric">${measures.map(k => `<option value="${k}">${esc(label(k, name))}</option>`).join("")}</select></label></div></div>
          <div id="pairs">${measures.length ? pairTable(name, measures[0]) : ""}</div>
          <p class="small"><b>Click a score to look at that result.</b>${readOn(name).length ? " A red corner: KonfAI Scout calls it defective, and its report opens with the result." : ""}</p></section>
        ${about()}${truthSection(name, part === "truth" ? pair : null)}`);
  },

  methods(encoded) {
    const keys = [...Object.keys(METHOD_FACETS), "sort"], values = (encoded || "").split("+");
    const choice = {...Object.fromEntries(Object.keys(METHOD_FACETS).map(f => [f, "all"])), sort: "ranked"};
    keys.forEach((f, i) => { const v = values[i]; if (v && (f === "sort" ? SORTS[v] : v === "all" || METHOD_FACETS[f].options[v] != null)) choice[f] = v; });
    const link = next => `#/methods/${keys.map(f => next[f]).join("+")}`;
    enter(choice.task);
    const {task: _, ...facets} = METHOD_FACETS;  // the task is chosen with the tabs, as on every section
    const found = methodsMatching(choice).sort((a, b) => (choice.sort === "ranked" ? rankedSets(b) - rankedSets(a) : 0) || title(appAt(a)).localeCompare(title(appAt(b))));
    const card = k => { const m = about(k), n = rankedSets(k), [name] = named(appAt(k));
      return `<article class="method" data-method="${esc(k)}">${scene(k, ` loading="lazy"`) || `<div class="scene none"><i>${esc(name)}</i></div>`}`
        + `<div><div class="tags">${methodTags(k)}</div><h3><a href="#/method/${esc(k)}">${esc(name)}</a></h3><p>${esc(m.summary)}</p>`
        + `<footer><span>${n ? `Ranked on ${n} dataset${n > 1 ? "s" : ""}` : "Not ranked yet"}</span><span>${esc(m.licence ?? "")}</span></footer></div></article>`; };
    return banner("", "Methods", "Each one is a KonfAI app at a fixed version, held to its authors' own results. Open one to run it yourself.",
        taskTabs(choice.task, t => link({...choice, task: t}), t => methodsMatching({...choice, task: t}).length, "All tasks"))
      + `<div class="wrap">${browse("methods", facetRows(choice, facets, link, next => methodsMatching(next).length),
        `<section><p class="small sortby">${found.length} method${found.length === 1 ? "" : "s"} · sorted by ${Object.entries(SORTS).map(([k, text]) => `<a class="chip${choice.sort === k ? " on" : ""}" href="${link({...choice, sort: k})}">${text}</a>`).join(" ")}</p>
      <div class="methods">${found.map(card).join("")}</div>
      <p class="small">A method of yours can stand here too: <a href="#/contribute">how to bring it</a>.</p></section>`)}</div>`;
  },

  method(name) {
    if (!KNOWN.includes(name)) return pages.missing();
    const m = about(name), [called, how] = named(appAt(name)), several = D.known[name].runs.length > 1 && "Preset";
    enter(m.task ?? "registration");
    const lines = Object.keys(SETS).flatMap(d => [...new Set(SETS[d].board.filter(l => known(l.method) === name).map(l => l.method))].map(v => [d, lineOf(d, v)]));
    const task = m.task ?? "registration", reg = task === "registration";
    // its standing on each challenge, the best place first: the place it holds there (or could, where it is tied), among how
    // many, and its score on the dataset's main measure
    const standing = lines.map(([d, l]) => [d, l, ranked(d)]).sort((a, b) => (place(a[2], a[1]) ?? Infinity) - (place(b[2], b[1]) ?? Infinity));
    const row = ([d, l, ranks]) => { const key = mainMetric(d); return `<tr class="${l.rank == null ? "off" : ""}"><td class="name">${setLink(d)}${l.cases < l.of ? tag(`${l.cases}/${noun(d, l.of)}`, "warn") : ""}${inspected(d, l.method)}</td>`
      + (several ? `<td>${esc(l.method.split("#")[1] ?? "Default")}</td>` : "")
      + `<td class="c">${heldPlace(ranks, l)}</td><td class="n">${l.rank == null ? "not ranked yet" : `of ${ranks.length}`}</td>`
      + `<td class="n">${shown(key, l[key])}</td><td class="small">${esc(label(key, d))} ${arrow(METRIC[key].better)}</td>`
      + (reg ? `<td class="n">${change(d, key, l[key])}</td><td class="n">${num(l.sdlogj, 3)}</td>` : "")
      + `<td class="n">${l.failed ? tag(l.failed, "bad") : "0"}</td><td class="n">${num(l.seconds, 0)}</td></tr>`; };
    // its lines on the boards of the prompted protocols: its place on each, among the lines ranked there
    const prompted = Object.keys(SETS).flatMap(d => Object.entries(SETS[d].prompted ?? {}).flatMap(([p, board]) =>
      board.filter(l => known(l.method) === name).map(l => [d, p, l, board])));
    const promptedRow = ([d, p, l, board]) => `<tr class="${l.rank == null ? "off" : ""}"><td class="name">${setLink(d)}${l.cases < l.of ? tag(`${l.cases}/${noun(d, l.of)}`, "warn") : ""}</td>`
      + (several ? `<td>${esc(l.method.split("#")[1] ?? "Default")}</td>` : "")
      + `<td>${esc(PROMPTS[p] ?? p)}</td><td class="c">${pos(place(board, l))}</td><td class="n">${l.rank == null ? "not ranked yet" : `of ${board.filter(b => b.rank != null).length}`}</td>`
      + ["dice_auc", "dice_first", "dice"].map(k => `<td class="n">${shown(k, l[k])}</td>`).join("")
      + `<td class="n">${l.failed ? tag(l.failed, "bad") : "0"}</td><td class="n">${num(l.seconds, 0)}</td></tr>`;
    const fromPrompts = prompted.length ? `<section><h2>From prompts <span class="dim">Its place on each protocol's board.</span></h2>${scroll(`<thead><tr><th>Dataset</th>${several ? `<th>${esc(several)}</th>` : ""}<th>Prompt</th><th class="c">Place</th><th class="n">Ranked</th>`
      + ["dice_auc", "dice_first", "dice"].map(k => `<th class="n">${esc(label(k))} ${arrow(METRIC[k].better)}</th>`).join("")
      + `<th class="n">Failed</th><th class="n">Time s</th></tr></thead><tbody>${prompted.map(promptedRow).join("")}</tbody>`)}</section>` : "";
    return banner(`<a href="#/methods">Methods</a>`, esc(called), esc(m.summary),
        `<div class="chips">${m.by === "FidLab" ? `<span>by <b>${madeIn(appAt(name)) ? `<a href="#/contribute/fidlab/${esc(madeIn(appAt(name)).experiment)}">FidLab</a>` : "FidLab"}</b></span>` : ""}<span>${esc(TASKS[task])}</span><span>${esc(m.device.toUpperCase())}</span>${how ? `<span>${esc(how)}</span>` : ""}<span>version <b>${esc(m.version)}</b></span>`
        + `<span>${esc([m.anatomy?.join(", "), m.modalities?.join(", ").toUpperCase()].filter(Boolean).join(" · ") || "every dataset")}</span><span>${esc(m.licence)}</span></div>`
        + `<div class="actions">${getApps(name)}${web(m.source) ? `<a class="btn" href="${esc(m.source)}" rel="noopener">Source</a>` : ""}</div>`)
      + `<div class="wrap">
      ${runBox(name)}
      ${standing.length || !prompted.length ? `<section><h2>On each dataset <span class="dim">Its place and its score. A range is a tie.</span></h2>${standing.length ? scroll(`<thead><tr><th>Dataset</th>${several ? `<th>${esc(several)}</th>` : ""}<th class="c">Place</th><th class="n">Ranked</th><th class="n">Score</th>`
        + `<th>Measure</th>${reg ? `<th class="n">Change</th><th class="n">SDlogJ</th>` : ""}<th class="n">Failed</th><th class="n">Time s</th></tr></thead><tbody>${standing.map(row).join("")}</tbody>`) : `<p class="small">No result yet.</p>`}</section>` : ""}
      ${fromPrompts}
      ${scoutOnMethod(name)}${facts([["Source", links([m.source])], ["Reference", esc(m.paper)], ["Training data", trainedOn(m)], ["Against the authors' code", portGain(m)]])}</div>`;
  },

  submit(what) {
    // #/submit asks what is brought; #/submit/method and #/submit/dataset say how, each one press from the other
    if (what !== "method" && what !== "dataset") return banner("", "Submit", "What do you bring to the benchmark?")
      + `<div class="wrap scout"><section><div class="ways three">
          <div><h3>A method</h3><p>A KonfAI app that gives your method's results: run by the maintainers, scored by the same code, on the same cases as every other method.</p><a class="btn primary" href="#/submit/method">Submit a method</a></div>
          <div><h3>A dataset</h3><p>Images anyone can get, with what checks a result and a licence that lets others use it: methods are then ranked on it.</p><a class="btn primary" href="#/submit/dataset">Propose a dataset</a></div>
          <div><h3>A correction</h3><p>A ground truth a method is scored against, where it is wrong: said in a few words${SCOUT.length ? ", sent as a file, or drawn again" : " and sent as a file"}, at the bottom of its dataset's page.</p><a class="btn" href="#/contribute/audit">Ground truths to audit</a></div>
        </div></section><section><p class="small">A method or a dataset is brought as a pull request on Hugging Face, and decided there: <a href="#/contribute">from a issue to the leaderboards</a>.</p></section></div>`;
    // brought as a pull request on Hugging Face (scout.js, BRING)
    const bring = kind => `<section><h2>Bring it <span class="dim">Open a pull request on Hugging Face: the maintainers decide there.</span></h2>`
      + `<div class="actions"><a class="btn primary" href="${BRING[kind]}" rel="noopener">Open a pull request</a></div></section>`;
    const tabs = `<nav class="tabs" aria-label="What to submit">${[["method", "A method"], ["dataset", "A dataset"]].map(([to, text]) =>
      `<a href="#/submit/${to}"${what === to ? ` aria-current="page"` : ""}>${text}</a>`).join("")}</nav>`;
    if (what === "dataset") return banner("", "Propose a dataset", "A dataset is what methods are ranked on: its images, what results are checked against, and a licence that lets others use it.", tabs)
      + `<div class="wrap">${bring("dataset")}<div class="steps">
        <div><b>1 · What it is</b><h3>Images anyone can get</h3><p>A public dataset of a registration, a segmentation or a synthesis problem, downloadable without a private agreement, with a licence that says what may be done with it. An open licence puts it on the official leaderboards; a restricted one, on the research board only.</p></div>
        <div><b>2 · What checks a result</b><h3>Annotations, and who made them</h3><p>Contours, landmarks or a real target image, and whether people drew or verified them or a program made them. Datasets a program annotated are ranked apart: they favour a method that relies on the same program.</p></div>
        <div><b>3 · Its test cases</b><h3>The official list, or a published draw</h3><p>A challenge's own test list where there is one; a random draw with a published seed elsewhere, the rest kept for development. No image is in two datasets.</p></div></div>
      <section><h2>What to send</h2><p>A descriptor, <code>dataset.json</code>, and the script that prepares the images from the dataset's own files. The descriptor says what the dataset is; the corpus's maintainers review it, draw the test cases and build the dataset.</p>
        <pre>{"title": "…", "description": "one sentence on what a case is",\n "task": "segmentation",                      // or registration, synthesis\n "modalities": ["ct"], "anatomy": "liver",\n "origin": ["the dataset's page", "its paper"],\n "licence": "CC BY 4.0", "use": "open",       // or non-commercial, ask\n "truth": {"labels": "drawn by two radiologists", "quality": {"labels": "expert"}}}</pre>
        <p class="small"><a href="#/datasets">The datasets already in the corpus</a>, each with its descriptor's facts.</p></section>
      <section><h2>What keeps a dataset out</h2>${list(["A licence that forbids redistribution or a public comparison, or none at all.", "Images another dataset of the corpus already holds.",
        "No way to check a result: no annotation, and no program that can make one."])}</section></div>`;
    return banner("", "Submit a method", "A method comes as a KonfAI app. The maintainers run it, and it is scored by the same code, on the same cases as every other.", tabs)
      + `<div class="wrap">${bring("method")}<div class="steps">
        <div><b>1 · Port</b><h3>Make it a KonfAI app</h3><p>Your network, its weights and every step around it, at a fixed version, in one folder. A tool that cannot be ported becomes an app that calls it.</p></div>
        <div><b>2 · Check</b><h3>The same results as your code</h3><p>Run your own code and the app on the same cases: they must agree. <code>konfai-apps check</code> then runs each feature of the app once.</p></div>
        <div><b>3 · Bring</b><h3>Open a pull request</h3><p>The maintainers run the app on the test cases: accuracy, time and memory. Anyone can then run it again with one command.</p></div></div>
      <section><h2>Score it yourself</h2><p>The test and development cases are public with their ground truth: score your results on them as often as you like, for your own eyes. A registration's result is its displacement field. One file per test pair: a float32 image on the fixed image's grid with one component per dimension (3, or 2 on a 2D dataset), the displacement <code>u</code> of each fixed voxel in mm (or the dataset's own unit, pixels for photographs without a pixel size) along the world (ITK, LPS) axes, so that the fixed point <code>x</code> corresponds to <code>x + u(x)</code> in the moving image. Learn2Reg displacements, in voxels, are read too.</p>
        <pre>fidopt score my_method Lung250M --outputs /path/to/fields        # &lt;pair&gt;.nii.gz, in mm\nfidopt score my_method L2R_OASIS --outputs /path/to/disp --voxels # Learn2Reg displacements</pre></section>
      <section><h2>The KonfAI app</h2><pre>MyMethod/model.py           # the network, or the call to your tool; its result is in the benchmark's convention\nMyMethod/Prediction.yml     # its settings\nMyMethod/app.json           # what it is and its licence; a segmentation names its labels\nMyMethod/requirements.txt   # your packages, pinned\n\nkonfai-apps infer MyMethod -i fixed.nii.gz -i moving.nii.gz -o out   # registration: DisplacementField\nkonfai-apps infer MyMethod -i image.nii.gz -o out                    # segmentation: Segmentation, synthesis: Synthetic</pre>
        <p>The method is given the images and the masks the dataset allows, never the annotations. A registration writes its displacement field, from a pair already roughly aligned: run the deformable part. A segmentation writes its label map, its labels named in <code>app.json</code> and matched with the dataset's by name. A synthesis writes the image of the target modality on the input's grid.</p></section>
      <section><h2>What a result must have</h2>${list(["A method is ranked on a dataset when it has a result on every test case. A missing case counts against it.",
        "Settings tuned for a task are stated, with the cases they were tuned on. A method tuned on a dataset's test cases is not ranked there.",
        "The version of the method is fixed and named, so that the result can be reproduced."])}</section></div>`;
  },

  about() {
    const cited = (who, url) => `(<a href="${url}" rel="noopener">${who}</a>)`;
    return banner("", "About", "Why this exchange exists, the principles it holds to, and who keeps it.")
      + `<div class="wrap"><section class="two"><div><h2>Why a frictionless research exchange</h2>
          <p>Every paper that compares a new method with the state of the art rebuilds the comparison: its own choice of cases, its own metrics, and baselines usually run with less care than the new method gets. The cost is documented. In registration, baselines are under-reported and conclusions flip with the evaluation set ${cited("Jena et al., 2024", "https://arxiv.org/abs/2408.05839")}. In segmentation, most claimed improvements over U-Net vanish once the baseline is configured properly ${cited("Isensee et al., 2024", "https://arxiv.org/abs/2404.09556")}. In synthesis, voxel-wise scores reward the way the reference was registered ${cited("Boussot et al., 2026", "https://arxiv.org/abs/2609.29387")}.</p>
          <p>David Donoho credits the pace of empirical machine learning to three practices held together: shared data, shared code that re-executes, and challenges with a fixed metric and a public leaderboard. People bring code, data and results, take code, data and ideas, and the leaderboard tells everyone what works. He calls it a frictionless research exchange ${cited("Donoho, 2024", "https://doi.org/10.1162/99608f92.b91339ef")}.</p>
          <p>Biomedical imaging has all three, rarely together. fidopt puts them in one place for registration, segmentation and synthesis: a corpus built once, each method ported to a KonfAI app that gives its authors' results and that anyone can run again, and challenges that do not close, with one scorer and public leaderboards.</p></div>
        <div><h2>Principles</h2>${list(["<b>The same test for everyone.</b> One corpus built once and one scorer: the same cases, the same starting point and the same measures for every method.",
          "<b>Ground truth made by people.</b> The main leaderboards are scored on what people made: contours and landmarks that experts drew, placed or checked, and for synthesis the real image. Datasets a program annotated are ranked apart, and say so.",
          "<b>Baselines at their best.</b> Each baseline is a KonfAI app at a pinned version, held to its authors' own results and compared with its official configuration. Its authors are invited to check how it runs.",
          "<b>Tuning in plain sight.</b> Defaults compete with defaults. Settings chosen for a task are a line apart, and a method tuned on a dataset's test cases is not ranked there.",
          "<b>Everything in the open.</b> Every number names its method version, its machine and its date. Failures, results worse than doing nothing and ties the test cannot break are shown as they are."])}
          <p>The rules are public and versioned: <a href="${DOCS("protocol")}" rel="noopener">read them in full</a>, or <a href="#/contribute">bring a method</a>.</p></div></section>
      <section class="two"><div><h2>Who keeps it</h2>
          <p>The benchmark is developed by Valentin Boussot and Matt McCormick at <a href="https://fideus.io" rel="noopener">Fideus Labs</a>.</p>
          <p>The code is released under the Apache 2.0 licence; each dataset and each method keeps its own, named on its page. fidopt stands on the work of the teams who released them.</p>
          <p class="small">Preview, fidopt ${esc(D.version)}, generated on ${esc(D.generated)}. The results can still change; the repository opens with the paper that describes the benchmark.</p></div>
        <div><h2>Get in touch</h2>
          <p>Spotted a problem? <a href="${LINKS.code}/issues" rel="noopener">Open an issue</a>: every number can be traced back, so every number can be questioned.</p>
          <p>Wrote one of these methods? Its page links to the app that runs it. If it differs from how you would run it, tell us: we want every baseline at its best.</p></div></section></div>`;
  },

  contact() {
    return banner("", "Contact", "Who keeps fidopt and how to reach them: an issue, a correction, or a message to Fideus Labs.")
      + `<div class="wrap"><section class="two"><div><h2>A number, a dataset or a method</h2>
          <p>A score that looks wrong, a dataset described badly, a method run otherwise than its authors would: <a href="${LINKS.code}/issues" rel="noopener">open an issue</a> on GitHub. Every number names its method version, its machine and its date, so it can be traced back and questioned in the open.</p>
          <p>A reference that is wrong, a label, a landmark or a target: propose a correction, a pull request on the corpus on Hugging Face. A dataset's page shows its truth and how to correct it, and <a href="${DOCS("contributing")}" rel="noopener">the documentation</a> says what a correction holds.</p>
          <p>A method or a dataset to add: <a href="#/submit">what each needs</a>, then a pull request or an issue.</p></div>
        <div><h2>Fideus Labs</h2>
          <p>fidopt is developed by Valentin Boussot and Matt McCormick at <a href="https://fideus.io" rel="noopener">Fideus Labs</a>.</p>
          ${list([`Email: <a href="mailto:info@fideus.io">info@fideus.io</a>`, `Telephone: <a href="tel:+19192131134">+1 919 213 1134</a>`,
                  "Mail: Fideus Labs, 800 Park Offices Drive, Suite 3402, Durham, NC 27713, USA"])}
          <p>The code is on <a href="${LINKS.code}" rel="noopener">GitHub</a>, the corpus, the methods and the scores on <a href="https://huggingface.co/fideus-labs" rel="noopener">Hugging Face</a>.</p></div></section></div>`;
  },

  privacy() {
    return banner("", "Privacy", "What the site keeps of a visit: nothing but what a reader's own browser keeps, and what goes to Hugging Face.")
      + `<div class="wrap"><section class="two"><div><h2>What fidopt keeps</h2>
          <p>Nothing of a visit. The site sets no cookie and runs no analytics or advertising script. Its scripts, its libraries and its fonts are its own, served by fidopt.io: no other host learns of a visit by them.</p>
          <p>What a reader chooses is kept in their own browser: the light or dark theme, the task last opened, the favorite methods, the answers to KonfAI Scout's remarks, and a correction being drawn. Clearing the site's data in the browser forgets them.</p>
          <p>Of these, only an answer to one of Scout's remarks leaves the browser: it is sent to fidopt.io, which keeps no record of it.</p></div>
        <div><h2>Hugging Face</h2>
          <p>The images a reader looks at are read from Hugging Face, which hosts the corpus and the results. A token of Hugging Face that a reader enters, or a sign-in with Hugging Face, is kept in their browser to read what that account may read and to send a correction; it goes to Hugging Face alone.</p>
          <p>A correction sent is a pull request on Hugging Face, under the reader's account, public as every pull request there.</p>
          <h2>The host</h2>
          <p>fidopt.io is served by Cloudflare, which handles each request under <a href="https://www.cloudflare.com/privacypolicy/" rel="noopener">its own privacy policy</a>. <a href="https://fideus.io/privacy" rel="noopener">Fideus Labs' privacy policy</a> covers the rest. A question: <a href="#/contact">contact us</a>.</p></div></section></div>`;
  },

  missing: () => banner("", "Nothing here", `<a href="#/">Back to the start.</a>`),
};
for (const task of Object.keys(TASKS)) pages[task] = (name, encoded, said) => taskPage(task, name, encoded, said);
