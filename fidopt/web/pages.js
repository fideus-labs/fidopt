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

// The challenges the home page's window shows in turn (app.js): those of the main leaderboards that rank three methods
// or more, a registration of volumes first, the most contested ahead.
const apartOf = d => !!trackOf(d) && isApart(trackOf(d));
// Datasets to rank together: those ranked apart never mix with the others.
const unmixed = list => list.every(apartOf) ? list : list.filter(d => !apartOf(d));
// Do two methods or more have a result on every one of these datasets: a ranking over them says something.
const compared = list => list.length > 1 && list.map(d => new Set(ranked(d).map(l => l.method))).reduce((a, b) => a.intersection(b)).size > 1;
// Whether a task's page, a leaderboard's or a choice's, needs the rows: it ranks one dataset alone, so shows that dataset's
// own table (ranking), and a method has a result there, whose image they name (firstSeen).
const needsRows = (task, name, encoded = "") => {
  const on = name === "together" ? unmixed(entered([...new Set(encoded.split("+"))].filter(d => SETS[d]?.task === task)))
    : TRACKS[name] && taskOf(name) === task ? entered(TRACKS[name].datasets) : [];
  return on.length === 1 && SETS[on[0]].board.some(l => l.method !== "identity"); };
const volume = d => (SETS[d].dimension ?? 3) === 3;
const featured = () => Object.keys(TASKS).flatMap(t => matching(t, {})).filter(d => new Set(ranked(d).map(l => `${l.places}`)).size > 2 && !apartOf(d))  // a board whose lines are told apart
  .sort((a, b) => (SETS[b].task === "registration") - (SETS[a].task === "registration") || volume(b) - volume(a) || ranked(b).length - ranked(a).length);
// What a method says its weights saw: the datasets it is never run on, for itself and for each preset that says its own.
const trainedOn = m => [["", m], ...Object.entries(m.presets ?? {}).filter(([, v]) => v.trained_on && `${v.trained_on}` !== `${m.trained_on}`)]
  .filter(([title, {trained_on}]) => trained_on || (!title && !Object.values(m.presets ?? {}).some(v => v.trained_on)))
  .map(([title, {trained_on}]) => (title ? `${esc(title)}: ` : "") + (!trained_on ? "not declared" : !trained_on.length ? "no test case of the corpus, as its app declares"
    : `saw ${trained_on.map(d => SETS[d] ? setLink(d) : esc(d)).join(", ")}: never run there`)).join("<br>");
// How a pair starts: as delivered, or from the start the benchmark gives it (PROTOCOL.md, "Alignment").
const START = {provider: "delivered aligned", "image-centres": "start: the images' centers together",
               ...Object.fromEntries(["", "-centred", "-oriented"].flatMap(how => [[`elastix-translation${how}`, "start: a translation, by the benchmark"],
                                                                                 [`elastix-rigid${how}`, "start: a rigid alignment, by the benchmark"]]))};
const boardName = d => `fidopt's ${RESEARCH ? "research " : ""}leaderboard · ${SETS[d].title}`;

// A task, for the home page: what it asks, what the corpus holds of it in a sentence, three of its problems by name,
// and the way to its leaderboards.
const taskCard = task => { const sets = Object.keys(SETS).filter(d => SETS[d].task === task), tracks = tracksOf(task);
  const named = tracks.filter(rankedOn).sort((a, b) => rankedOn(b) - rankedOn(a)).slice(0, 3);
  return `<article><h3>${TASKS[task]}</h3><p>${esc(ASKS[task])}</p>`
    + `<p class="holds"><b>${sets.length}</b> datasets, <b>${sets.filter(d => SETS[d].admitted).length}</b> of them on the official board, and <b>${casesOf(sets).toLocaleString("en")}</b> test ${NOUN[task]}s. Each dataset has its own leaderboard, and <b>${tracks.filter(t => TRACKS[t].datasets.length > 1).length}</b> kinds of problem rank several together.</p>`
    + (named.length ? `<p class="small">For example: ${named.map(t => `<a href="${esc(trackLink(t))}">${esc(TRACKS[t].title)}</a>`).join(", ")}.</p>` : "")
    + `<a class="btn" href="#/${task}">${TASKS[task]} leaderboards</a></article>`; };

// A task's page: its challenges, one dataset each, as a gallery: those a method is ranked on first, the most contested
// ahead, each card showing its first three lines; then those waiting for a method, small; then the kinds of problem
// whose datasets are also ranked together. A reader ticks the challenges to rank
// together (a bar at the bottom of the screen opens their ranking), or ranks together every one a filter leaves, while
// they are a few.
const TOGETHER = 40;  // the most datasets ranked together from a gallery: a ranking a column a dataset, wider is unread
// A gallery's address: its facets' values and the words of a name (#/TASK/filter/SETTING+MODALITIES+REGION+ANNOTATIONS/
// WORD+WORD), none of either for the whole gallery.
const galleryLink = (task, values, words = []) => { const v = Object.keys(FACETS).map((_, i) => values[i] || "all");
  return v.every(x => x === "all") && !words.length ? `#/${task}` : `#/${task}/filter/${v.join("+")}${words.length ? `/${words.join("+")}` : ""}`; };
// The words of a search by name, as the address keeps them: letters, digits, "_", "." and "-" only, so that nothing typed
// there reaches a link or the page as markup; the datasets whose name holds every one.
const typed = text => String(text ?? "").toLowerCase().split(/[^\p{L}\p{N}_.-]+/u).filter(Boolean).map(word => word === "mri" ? "mr" : word);  // MR, as the datasets say it
const narrowed = (datasets, words) => { const holding = say => datasets.filter(d => words.every(w => say(d).includes(stem(w))));
  return [d => wordsOf(d, SETS[d].task === "segmentation"), wordsOf, d => wordsOf(d) + toldOf(d)].reduce((found, say) => found.length ? found : holding(say), []); };
// The challenges a gallery shows: those its filter keeps (held by the search's box) that hold every word typed.
const shownBy = input => narrowed(input.dataset.list.split("+").filter(Boolean), typed(input.value));
// The datasets a search would have found on the research board, said beside the official one's.
const besides = (task, words) => { const kept = RESEARCH || !words.length ? [] : narrowed(Object.keys(SETS).filter(d => SETS[d].task === task && SETS[d].cases.length && !SETS[d].admitted), words);
  return !kept.length ? "" : `<p class="small">On the research board only: ${series([...kept.slice(0, 6).map(d => `${setLink(d)} (${isOpen(d) ? "not accepted yet" : "its license"})`), ...kept.length > 6 ? [`${kept.length - 6} more`] : []])}.</p>`; };
// How many challenges a gallery shows, and the link that ranks them together where a filter
// leaves a few.
const shownLine = (task, list, filtered, words, on = list.filter(d => ranked(d).some(l => l.method !== "identity")).length) => `<div class="shown" id="shown"><p><b>${list.length}</b> challenge${list.length === 1 ? "" : "s"} shown${on < list.length ? `, <b>${on}</b> with a method ranked` : ""}</p>`
  + (filtered && compared(unmixed(list)) && list.length <= TOGETHER ? `<a class="btn" href="#/${task}/together/${esc(unmixed(list).join("+"))}">Rank ${list.length > unmixed(list).length ? `${unmixed(list).length} of them` : `these ${list.length} datasets`} together</a>${list.length > unmixed(list).length ? ` <span class="small">Left out: ${series(list.filter(apartOf).map(d => esc(SETS[d].title)))}, ranked apart.</span>` : ""}` : "") + besides(task, words) + `</div>`;
// The bar of the challenges ticked (PICKED), fixed at the bottom of the screen while there is one: how many, the way to
// rank them together from two of them, and Clear. app.js draws it again at each tick.
const tray = task => { const picked = [...PICKED].filter(d => SETS[d]?.task === task), n = picked.length, ok = n >= 2 && n <= TOGETHER;
  return `<aside class="tray" id="tray" aria-label="Challenges ticked" data-script${n ? "" : " hidden"}><div class="wrap">`
    + `<p><b>${n}</b> selected${n > TOGETHER ? `, ${TOGETHER} at most ranked together` : ""}</p>`
    + `<a class="btn primary"${ok ? ` href="#/${task}/together/${esc(picked.join("+"))}"` : ` role="link" aria-disabled="true"`}>Rank them together</a>`
    + `<button class="btn" type="button" id="tray-clear">Clear</button></div></aside>`; };
// A page that browses: a search and what is chosen in a line, the choices folded beside them, and what it found under it;
// `under`, what the page says after.
const browse = (what, seek, choice, facets, link, count, found, under = "") => {
  const on = Object.keys(facets).filter(f => choice[f] !== "all");
  return `<div class="browse"><div id="filters">${seek}${on.map(f => `<a class="chip on" href="${esc(link({...choice, [f]: "all"}))}" title="Leave out this filter">${esc(facets[f].options[choice[f]])}<small aria-hidden="true">×</small></a>`).join("")}`
    + `<details><summary class="btn">Filters</summary><search aria-label="Filter the ${what}">${facetRows(choice, facets, link, count)}</search></details></div>`
    + `<div class="rows"><p class="small" id="nothing" hidden>No ${what.slice(0, -1)} matches these words${on.length ? " with these filters" : ""}. <button type="button" class="chip" data-clear>Clear the search</button></p>${found}${under && `<div class="under">${under}</div>`}</div></div>`; };
const seek = (id, says, more = "") => `<label class="seek" data-script><input id="${id}" type="search" placeholder="${says}" aria-label="${says}" autocomplete="off" autocorrect="off" autocapitalize="none" spellcheck="false"${more}></label>`;
function taskPage(task, name, encoded, said) {
  if (name === "together") return togetherPage(task, encoded);
  if (name && name !== "filter") return TRACKS[name] && taskOf(name) === task ? trackPage(name) : pages.missing();
  enter(task);
  const facets = Object.fromEntries(Object.entries(FACETS).filter(([, f]) => (f.for ?? task) === task)), values = (encoded || "").split("+");
  const choice = Object.fromEntries(Object.keys(FACETS).map((f, i) => [f, facets[f]?.options[values[i]] ? values[i] : "all"]));
  const words = typed(said), link = next => galleryLink(task, Object.values(next), words);
  const all = matching(task, choice), list = narrowed(all, words), filtered = words.length > 0 || Object.values(choice).some(v => v !== "all");
  const named = seek("named", "Search a name, an organ, a modality", ` value="${esc(words.join(" "))}"${attrs({"data-task": task, "data-values": Object.values(choice).join("+"), "data-list": all.join("+")})}`);
  return banner("", `${TASKS[task]} leaderboards${onBoard()}`, `${esc(ASKS[task])} One leaderboard a dataset.`,
      taskTabs(task, t => galleryLink(t, [], words), t => matching(t, {}).length))
    + `<div class="wrap">${browse("challenges", named, choice, facets, link, next => matching(task, next).length,
        shownLine(task, list, filtered, words) + gallery(task, all, words), `<p class="small">${PICTURED[task]}</p><p class="small" data-script>Tick two or more challenges to rank the methods over them together. ${howToRead()}</p>${boardLink(link(choice))}`)}</div>`
    + tray(task);
}

// The datasets of one task a reader chose, ranked together as a problem's page ranks its own: #/TASK/together/D1+D2+…,
// an address to keep or share. A name the corpus does not hold, a dataset of another task (two tasks are never ranked
// together) and one the board in force does not rank are said and left out.
function togetherPage(task, encoded) {
  enter(task);
  const asked = [...new Set((encoded || "").split("+").filter(Boolean))], ours = asked.filter(d => SETS[d]?.task === task), on = unmixed(entered(ours));
  const here = `#/${task}/together/${asked.join("+")}`, word = nounOf(on), one = word.slice(0, -1);
  const left = [...asked.filter(d => !SETS[d]).map(d => `No dataset is called “${esc(d)}”: left out.`),
    ...asked.filter(d => SETS[d] && SETS[d].task !== task).map(d => `${setLink(d)} is a ${esc(SETS[d].task)} dataset: left out, as datasets of two tasks are never ranked together.`),
    ...ours.filter(d => !on.includes(d)).map(d => `${setLink(d)} ${entered([d]).length ? "is ranked apart, never mixed with the others" : SETS[d].cases.length ? "is ranked on the research board only" : "has no test case yet"}: left out here.`)];
  const faces = on.filter(d => D.thumbs.includes(d)).map(d => `<a href="#/dataset/${esc(d)}" title="${esc(SETS[d].title)}">${thumb(d)}</a>`).join("");
  return banner(`<a href="#/${task}">${TASKS[task]} leaderboards</a>`, on.length > 1 ? `${on.length} datasets ranked together` : "Datasets ranked together",
      `Your choice of ${TASKS[task].toLowerCase()} datasets, ranked as a kind of problem is: ${casesOf(on)} test ${word}, and a method is ranked here once it has a result on every ${one} `
      + `of every one of them. A choice of yours, not one of the benchmark's leaderboards; the address keeps it, to come back to or to share.`,
      faces ? `<div class="faces">${faces}</div>` : "")
    + sections((left.length ? `<div class="note small">${left.map(x => `<p>${x}</p>`).join("")}</div>` : "")
      + `<section><h2>Ranking${onBoard()}</h2>${on.length ? ranking(on, leaderboard(on), here) : `<p class="answer">Nothing to rank: none of these is a ${TASKS[task].toLowerCase()} dataset this board ranks.</p>${boardLink(here)}`}</section>`);
}

// The challenges a task's page shows: the reader's favorites first, to find them again; then a card a dataset, those a
// method is ranked on, first those whose test places the most methods below the leader, the ones ranked apart after the others; those waiting for a method, as
// small cards; last the kinds of problem that hold several of the task's datasets, each with who leads its ranking,
// those that rank a method first. A card whose name lacks a word typed is hidden, and a row left without a card with
// it (style.css).
function gallery(task, datasets, words) {
  const kept = new Set(datasets), seen = new Set(narrowed(datasets, words)), has = d => ranked(d).length, told = d => ranked(d).filter(l => l.places?.[0] > 1).length;
  const cards = (list, small = "") => `<div class="gallery challenges${small}">${list.map(d => challengeCard(d, !seen.has(d))).join("")}</div>`;
  const most = list => list.toSorted((a, b) => told(b) - told(a) || has(b) - has(a)), favorites = datasets.filter(d => FAVORITES.has(d));
  const main = most(datasets.filter(d => has(d) && !apartOf(d))), apart = most(datasets.filter(d => has(d) && apartOf(d))), waiting = datasets.filter(d => !has(d));
  const kind = t => { const on = entered(TRACKS[t].datasets);
    return `<li${attrs({"data-sets": TRACKS[t].datasets.join("+"), hidden: !TRACKS[t].datasets.some(d => seen.has(d))})}><a href="${esc(trackLink(t))}">${esc(TRACKS[t].title)}</a>${answer(trackBoard(t).filter(l => l.rank != null), on[0], on.length)
      || `<p>No method has a result on all ${on.length} datasets yet.</p>`}</li>`; };
  const kinds = tracksOf(task).filter(t => entered(TRACKS[t].datasets).length > 1).sort((a, b) => !!rankedOn(b) - !!rankedOn(a));
  return !datasets.length ? `<section><p class="small">No dataset matches this choice.</p></section>`
    : (favorites.length ? `<section><h2>Your favorites</h2>${cards(favorites)}</section>` : "")
    + (main.length ? `<section><h2>Ranked challenges</h2><p class="small">A card shows the main measure, ↓ when lower is better; its order averages the ranks on every measure. ${CLOSE}</p>${cards(main)}</section>` : "")
    + (apart.length ? `<section><h2>Ranked apart</h2><p class="small">Annotations a program made or nobody is said to have checked, a simulated answer, an alignment its provider estimated, or too little of the body annotated: never mixed with the others.</p>${cards(apart)}</section>` : "")
    + (waiting.length ? `<section><h2>Waiting for a first method</h2><p class="small"><a href="#/contribute">Bring a method</a>.</p>${cards(waiting, " waiting")}</section>` : "")
    + (kinds.length ? `<section><h2>Leaderboards over several datasets</h2><p class="small">Datasets that pose the same problem, ranked together. A method enters once it has a result on each.</p><ul class="kinds">${kinds.map(kind).join("")}</ul></section>` : "");
}

function trackPage(name) {
  enter(taskOf(name));
  const track = TRACKS[name], task = taskOf(name), on = entered(track.datasets), kept = track.datasets.filter(d => !on.includes(d)), all = on.length ? on : track.datasets, word = nounOf(all);
  const waiting = on.filter(d => !ranked(d).length);
  const notes = [
    track.truth === "automatic" && "Nobody annotated these datasets by hand: their organ contours come from a segmentation program run on each image. A method that itself relies on that program is checked against its own view of the anatomy. These leaderboards are ranked apart for that reason.",
    track.truth === "unverified" && "Nobody says who made these annotations or how they were checked: the datasets' own records do not tell. These leaderboards are ranked apart until they do.",
    track.truth === "provider" && "These correspondences come from a transform the dataset's authors estimated, partly by hand and partly by an automatic fit, and nobody checked them afterward. These leaderboards are ranked apart until people do.",
    track.apart && `Ranked apart: ${track.apart}.`,
    kept.length && `Not ranked on the official board: ${series(kept.map(d => SETS[d].title))}, ${kept.length > 1 ? "datasets" : "a dataset"} of the same kind: ${kept.every(d => !isOpen(d)) ? `${kept.length > 1 ? "their licenses do" : "its license does"} not allow commercial use` : "the license does not allow commercial use, or the maintainers have not accepted it yet"}. The research board (the link under the ranking) ranks ${kept.length > 1 ? "them" : "it"} too.`,
    RESEARCH && "The research board: every dataset of this kind is ranked, whatever its license, each showing it. The official board ranks only those whose license allows commercial use.",
  ].filter(Boolean);
  return banner(`<a href="#/${task}">${TASKS[task]} leaderboards</a>`, esc(track.title), `${all.length === 1 ? `One dataset, ${esc(SETS[all[0]].title)}` : `${all.length} datasets`}, ${casesOf(all)} test ${word}. A method is ranked here when it has a result on every ${word.slice(0, -1)}${all.length === 1 ? "" : " of every one of them"}.`, thumb(track.datasets.find(d => D.thumbs.includes(d))))
    + sections(`${notesBox(notes)}${track.note ? `<p class="small">${esc(track.note)}</p>` : ""}
      <section><h2>Ranking${onBoard()}</h2>${ranking(on, trackBoard(name), trackLink(name))}</section>
      ${on.length > 1 && waiting.length ? `<p class="small">Without a ranked method yet: ${waiting.map(d => setLink(d)).join(", ")}.</p>` : ""}`);
}

const pages = {
  __proto__: null,  // an address names a page of this list, never what every object has
  home() {
    const sets = Object.values(SETS), names = Object.keys(SETS);
    // the methods as the Methods page lists them, and those of them with a result; a method runs in one or more configurations
    const run = new Set(sets.flatMap(s => linesOf(s).map(l => known(l.method))));
    const results = sets.reduce((n, s) => n + linesOf(s).filter(l => l.method !== "identity").reduce((m, l) => m + l.cases, 0), 0);
    const count = n => n.toLocaleString("en");
    const tiles = SHOWCASE.filter(d => D.thumbs.includes(d) && ranked(d).length).slice(0, 12);
    // the window under the title: a challenge's leaderboard, the first of those featured, beside a dozen of the
    // corpus's images; app.js shows another of them every few seconds
    const shown = featured()[0];
    return `<div class="band"><canvas id="grid" aria-hidden="true"></canvas><div class="wrap">
        <h1>A frictionless research exchange for biomedical imaging</h1>
        <p>A dynamic benchmark: a massive shared data corpus, code that re-runs, and continuous open leaderboards, all in one place. Tune your method, or find the very best one for your dataset.</p>
        <div class="actions"><a class="btn primary" href="#/registration">See the leaderboards</a><a class="btn" href="#/datasets">Explore the datasets</a></div>
        <p class="meta"><a href="${LINKS.code}" rel="noopener">Code</a> · <a href="${LINKS.data}" rel="noopener">Datasets on Hugging Face</a> · <a href="${LINKS.docs}">Documentation</a> · <a href="${LINKS.paper}" rel="noopener">Paper</a></p>
      </div></div>
      <div class="wrap home">
      ${shown || tiles.length ? `<div class="window"><div class="bar"><i></i><i></i><i></i><span id="featured-name">${shown ? esc(boardName(shown)) : "fidopt · the corpus"}</span></div>
        <div class="pane"><div id="featured"${attrs({"data-dataset": shown})}>${shown ? glance(shown) : ""}</div>${tiles.length ? `<div class="mosaic">${tiles.map(d => `<a href="#/dataset/${esc(d)}" title="${esc(SETS[d].title)}">${picture(d)}</a>`).join("")}</div>` : ""}</div></div>` : ""}
      <ul class="figures"><li><b>${count(sets.length)}</b><span>datasets</span><small>${names.filter(isOpen).length} under an open license</small></li>
        <li><b>${count(casesOf(names))}</b><span>test cases</span><small>the same for every method</small></li>
        <li><b>${tally("modality").length}</b><span>kinds of image</span><small>from CT and MR to microscopy</small></li>
        <li><b>${count(KNOWN.length)}</b><span>methods</span><small>${KNOWN.filter(m => run.has(m)).length} with results, each a KonfAI app at a fixed version</small></li>
        <li><b>${count(results)}</b><span>results scored</span><small>each with its case, its machine and its date</small></li></ul>
      <section><h2>How it works <span class="dim">The cases, the method, the score.</span></h2><div class="steps">
        <div><b>1 · The cases</b><h3>The same test cases for everyone</h3><p>Each challenge's official test list where there is one, a published random draw elsewhere. A method never reads what it is scored against.</p></div>
        <div><b>2 · The method</b><h3>Ported, and held to its authors' results</h3><p>A <a href="${DOCS("read", "using-a-method")}" rel="noopener">KonfAI app</a> at a fixed version that gives what the authors' own code gives, with their default settings, from the same starting point as every other method.</p></div>
        <div><b>3 · The score</b><h3>One scoring code, every score by case</h3><p>Scored the organizers' way where a challenge defines a measure. A failure counts against the method. Click a score to look at its case.</p></div></div></section>
      <section><div class="head"><h2>The corpus at a glance <span class="dim">Every part of a bar opens the datasets it counts.</span></h2><a href="#/datasets">Open the datasets</a></div>
        <div class="glance"><div><h3>By who made the annotations</h3>${stack("truth")}</div><div><h3>By license</h3>${stack("license")}</div></div>
        <div class="glance"><div><h3>By kind of image</h3>${bars("modality")}</div><div><h3>By region</h3>${bars("region")}</div></div></section>
      <section><h2>Three tasks <span class="dim">Each has its own datasets, sorted by kind of problem: the same organ, the same kind of image, the same question.</span></h2>
        <div class="tasks">${Object.keys(TASKS).map(taskCard).join("")}</div></section>
      <section class="closing"><h2>Bring a method or a dataset <span class="dim">A pull request on Hugging Face. A method is scored by the same code, on the same cases as every other; a dataset gets its leaderboard.</span></h2>
        <div class="actions"><a class="btn primary" href="#/contribute">Contribute</a><a class="btn" href="${LINKS.docs}">Read the documentation</a></div></section></div>`;
  },

  datasets(encoded) {
    const values = (encoded || "").split("+"), choice = {...EVERY};
    Object.keys(BROWSE).forEach((f, i) => { if (BROWSE[f].options[values[i]]) choice[f] = values[i]; });
    enter(choice.task);
    const {task: _, ...facets} = BROWSE;  // the task is chosen with the tabs, as on every section
    const list = found(choice), named = Object.entries(choice).filter(([, v]) => v !== "all").map(([f, v]) => BROWSE[f].options[v]);
    return banner("", "The datasets", "Every dataset of the corpus, by task, kind of image and region.",
        (ORDER.length ? `<div class="actions"><a class="btn"${viewAttrs(ORDER[0])}>Walk through the images</a></div>` : "")
        + taskTabs(choice.task, t => browseLink({...choice, task: t}), t => found({...choice, task: t}).length, "All tasks"))
      + `<div class="wrap">${browse("datasets", seek("find", "Search a name, an organ, a modality"), choice, facets, browseLink, next => found(next).length,
        `<section><div class="head"><h2>${esc(named.join(" · ") || "Every dataset")} <span class="count" id="found">${list.length}</span></h2>
            ${named.length ? `<a href="#/datasets">Clear the filters</a>` : ""}</div>
          <p class="small">Each picture is a slice of the first test case, its annotations in blue.</p>
          ${list.length ? `<div class="gallery" id="sets">${list.map(setCard).join("")}</div>` : `<p class="small">No dataset matches this choice.</p>`}</section>`)}
      <section>${fold("What results are checked against", `<p class="small"><span class="gt expert">by people</span> drawn or placed by hand. <span class="gt semi-automatic">by a program, verified by people</span> found by a program, then checked. <span class="gt automatic">by a program</span> the output of a program: a weaker check, and unfair to a method that relies on the same program. <span class="gt synthetic">simulated, so known</span> an image deformed by a known smooth transform, a rendered scene, a simulated scan: exact, but neither a body nor a scanner made it. <span class="gt provider">as released</span> by a challenge, origin not documented.</p>`)}</section>
      <p class="small">The public datasets looked at, each with why it is in or out: the lists <code>screening*.json</code>, to download from <a href="${HUB}/datasets/fideus-labs/fidopt/tree/main" rel="noopener">the corpus on Hugging Face</a>.</p></div>`;
  },

  dataset(name, part, pair) {
    const set = SETS[name];
    if (!set) return pages.missing();
    enter(set.task);
    const track = trackOf(name), reg = set.task === "registration";
    const main = mainMetric(name), measures = Object.keys(METRIC).filter(k => set.board.some(l => l[k] != null)).sort((a, b) => (b === main) - (a === main));  // the main one first
    if (ranked(name).length > 1) measures.splice(1, 0, "case_rank");
    const head = banner(track ? `<a href="${esc(trackLink(track))}">${esc(TRACKS[track].title)}</a>` : `<a href="#/${set.task}">${TASKS[set.task]}</a>`, esc(set.title), esc(set.description),
      `<div class="chips"><span><b>${set.cases.length}</b> test ${NOUN[set.task]}s</span><span>${esc(set.anatomy.join(", "))}</span>${set.setting ? `<span>${esc(set.setting)}</span>` : ""}<span>${modalities(set)}</span>`
      + (set.dimension === 2 ? `<span>2D, distances in ${esc(set.unit ?? "mm")}</span>` : "")
      + (reg ? `<span>${set.rigid ? "rigid registration, from the provider's poses" : START[set.alignment]}${set.redone ? `; ${set.redone} of ${set.cases.length} redone from the ground truth` : ""}</span>` : "") + apart(name) + `</div>`
      + (onHub(name) ? `<div class="actions"><a class="btn"${viewAttrs(name)}>Look at the images</a></div>` : "") + thumb(name), star(name));
    // its leaderboard, how it is ordered and who leads above every number of its results; then case by case (a click
    // opens the viewer on that result), then what the data is
    const lines = ranked(name);
    const about = () => `<section id="data"><h2>About the data</h2>${facts([[`Test ${NOUN[set.task]}s`, esc(set.split)], ["Source", links(set.origin)], ["License", [licenseOf(set), esc(set.license_note)].filter(Boolean).join("<br>")], ["Credit", [esc(set.credit), ...set.terms.map(linked)].join("<br>")]])}</section>`;
    return head + sections(`${notesBox(notesOf(name))}<section><h2>Leaderboard</h2>${checkedAgainst(name)}${datasetBoard(name)}</section>${set.prompted ? `<section><h2>From prompts</h2>${promptedTables(name)}</section>` : ""}<div id="challenge" class="rows" data-set="${esc(name)}">${challengeTables(name)}</div>
        ${measures.length ? `<section id="cases"><div class="head"><h2>${reg ? "Pair by pair" : "Case by case"}</h2><div class="controls"><label>Measure <select id="pair-metric">${measures.map(k => `<option value="${k}">${esc(label(k, name))}</option>`).join("")}</select></label></div></div>
          <div id="pairs">${pairTable(name, measures[0])}</div>
          <p class="small">${onHub(name) ? `<b>Click a score to look at its ${NOUN[set.task]}</b>, with the result where its image is kept. ` : ""}The hardest ${NOUN[set.task]}s come first.</p><p>${csvLink([name], true)}</p>${structureTable(name)}</section>` : ""}
        ${later(ownSection(name))}${about()}${later(truthSection(name, part === "truth" ? pair : null))}`);
  },

  methods(encoded) {
    const keys = [...Object.keys(METHOD_FACETS), "sort"], values = (encoded || "").split("+");
    const choice = {...Object.fromEntries(Object.keys(METHOD_FACETS).map(f => [f, "all"])), sort: "ranked"};
    keys.forEach((f, i) => { const v = values[i]; if (v && (f === "sort" ? SORTS[v] : v === "all" || METHOD_FACETS[f].options[v] != null)) choice[f] = v; });
    const link = next => `#/methods/${keys.map(f => next[f]).join("+")}`;
    enter(choice.task);
    const {task: _, ...facets} = METHOD_FACETS;  // the task is chosen with the tabs, as on every section
    const ranked = rankedSets();
    const found = methodsMatching(choice).sort((a, b) => (choice.sort === "ranked" ? (ranked[b] ?? 0) - (ranked[a] ?? 0) : 0) || title(appAt(a)).localeCompare(title(appAt(b))));
    if (choice.task === "all" && choice.sort === "ranked") {  // the tasks in turn: a registration runs on far more datasets than the others
      const seen = {}, place = Object.fromEntries(found.map(k => { const task = about(k).task ?? "registration"; return [k, seen[task] = (seen[task] ?? 0) + 1]; }));
      found.sort((a, b) => place[a] - place[b]);
    }
    const card = k => { const m = about(k), n = ranked[k], [name, how] = named(appAt(k));
      return `<article class="method" data-method="${esc(k)}" data-find="${esc(spelled([name, k, m.summary, ...(m.modalities ?? []), ...(m.anatomy ?? []), ...Object.values(m.labels ?? {})].join(" ").replaceAll("_", " ")))}">${scene(k, ` loading="lazy"`) || `<div class="scene none"><i>${esc(name)}</i></div>`}`
        + `<div><h3><a href="#/method/${esc(k)}">${esc(name)}</a>${how ? ` <small>${esc(how)}</small>` : ""}</h3><p>${esc(m.summary)}</p>`
        + `<footer><span>${n ? `Ranked on ${n} dataset${n > 1 ? "s" : ""}` : `Not ranked ${RESEARCH ? "" : "on the official board "}yet`}</span>${m.restriction ? `<span>${unopen(m.restriction)}</span>` : ""}</footer></div></article>`; };
    return banner("", "Methods", `Each one is a <a href="${DOCS("read", "using-a-method")}" rel="noopener">KonfAI app</a>, the model with what runs it, at a fixed version and held to its authors' own results. Open one to run it yourself.`,
        taskTabs(choice.task, t => link({...choice, task: t}), t => methodsMatching({...choice, task: t}).length, "All tasks"))
      + `<div class="wrap">${browse("methods", seek("find", "Search an organ, a scan, a method"), choice, facets, link, next => methodsMatching(next).length,
        `<section><p class="small sortby"><span id="found">${found.length}</span> method${found.length === 1 ? "" : "s"} · sorted by <span>${Object.entries(SORTS).map(([k, text]) => `<a class="chip${choice.sort === k ? " on" : ""}" href="${link({...choice, sort: k})}">${text}</a>`).join(" ")}${choice.task === "all" && choice.sort === "ranked" ? ", each task in turn" : ""}</span></p>
      <div class="methods">${found.map(card).join("")}</div>
      <p class="small">A method of yours can stand here too: <a href="#/contribute">how to bring it</a>.</p></section>`)}</div>`;
  },

  method(name) {
    if (!KNOWN.includes(name)) return pages.missing();
    const m = about(name), [called, how] = named(appAt(name)), several = D.known[name].runs.length > 1;
    enter(m.task ?? "registration");
    const lines = Object.keys(SETS).flatMap(d => [...new Set(SETS[d].board.filter(l => known(l.method) === name).map(l => l.method))].map(v => [d, lineOf(d, v)]));
    const task = m.task ?? "registration", reg = task === "registration";
    // its standing on each challenge, the best place first: the place it holds there (or could, where it is tied), among how
    // many, and its score on the dataset's main measure
    const standing = lines.map(([d, l]) => [d, l, ranked(d)]).sort((a, b) => (place(a[2], a[1]) ?? Infinity) - (place(b[2], b[1]) ?? Infinity));
    const placed = [...new Set(standing.filter(([, l]) => l.rank != null).map(([d]) => d))];
    // a line's row: its dataset (and preset), then these cells, then the time and the day it ran
    const lineRow = (d, l, cells, says = "") => `<tr class="${l.rank == null ? "off" : ""}"><td class="name">${setLink(d)}${l.cases < l.of ? tag(`${l.cases}/${noun(d, l.of)}`, "warn") : ""}${says}</td>`
      + `${several ? `<td>${esc(l.method.split("#")[1] ?? "Default")}</td>` : ""}${cells}${costCells(l)}<td class="small">${esc(l.date)}</td></tr>`;
    const lineHead = cells => `<thead><tr><th>Dataset</th>${several ? `<th>Preset</th>` : ""}${cells}${costHead}<th>Date</th></tr></thead>`;
    const row = ([d, l, ranks]) => { const key = mainMetric(d); return lineRow(d, l, ""
      + `<td class="c">${heldPlace(ranks, l)}${l.rank == null ? "" : `<small class="ci">of ${ranks.length}</small>`}</td>`
      + `<td class="n">${shown(key, l[key])}</td><td class="small">${esc(label(key, d))} ${arrow(METRIC[key].better)}</td>`
      + (reg ? `<td class="n">${change(d, key, l[key])}</td><td class="n">${num(l.sdlogj, 3)}</td>` : ""), l.rank == null ? `<small class="why">Not ranked: ${esc(why(d, l))}.</small>` : ""); };
    // its lines on the boards of the prompted protocols: its place on each, among the lines ranked there
    const prompted = Object.keys(SETS).flatMap(d => Object.entries(SETS[d].prompted ?? {}).flatMap(([p, board]) =>
      current(board).filter(l => known(l.method) === name).map(l => [d, p, l, board])));
    const promptedRow = ([d, p, l, board]) => lineRow(d, l, `<td>${esc(PROMPTS[p] ?? p)}</td><td class="c">${pos(place(board, l))}</td><td class="n">${l.rank == null ? "not ranked yet" : `of ${board.filter(b => b.rank != null).length}`}</td>`
      + ["dice_auc", "dice_first", "dice"].map(k => `<td class="n">${shown(k, l[k])}</td>`).join(""));
    const fromPrompts = prompted.length ? `<section><h2>From prompts <span class="dim">Its place on each protocol's board.</span></h2>${scroll(lineHead(`<th>Prompt</th><th class="c">Place</th><th class="n">Ranked</th>`
      + ["dice_auc", "dice_first", "dice"].map(k => `<th class="n">${esc(label(k))} ${arrow(METRIC[k].better)}</th>`).join("")) + `<tbody>${prompted.map(promptedRow).join("")}</tbody>`)}</section>` : "";
    return banner(`<a href="#/methods">Methods</a>`, esc(called), esc(m.summary),
        `${credit(m)}<div class="chips"><span>${esc(TASKS[task])}</span><span>${esc([m.modalities?.join(", ").toUpperCase(), [...new Set(m.anatomy?.flatMap(part => part.split(", ")))].join(", ")].filter(Boolean).join(" · ") || "any region, any kind of image")}</span>`
        + `<span>${esc(m.device.toUpperCase())}</span><span>${licenseOf(m)}${m.restriction ? "" : ", commercial use allowed"}</span>${unopen(m.restriction)}${how ? `<span>${esc(how)}</span>` : ""}</div>`)
      + `<div class="wrap">
      ${runBox(name, LINKED[name])}
      ${besideAuthors(m.cost)}
      ${standing.length || !prompted.length ? `<section><h2>On each dataset <span class="dim">Ranked on ${placed.length}${RESEARCH || !placed.length ? "" : `, ${placed.filter(d => SETS[d].admitted).length} of them on the official board`}. ${CLOSE}</span></h2>${standing.length ? scroll(lineHead(`<th class="c">Place</th><th class="n">Score</th>`
        + `<th>Measure</th>${reg ? `<th class="n">Change</th><th class="n">SDlogJ</th>` : ""}`) + `<tbody>${standing.map(row).join("")}</tbody>`) : `<p class="small">No result yet.</p>`}</section>` : ""}
      ${fromPrompts}
      <section><h2>About</h2>${m.about && m.about !== m.summary ? `<p class="about">${rich(told(m, false))}</p>` : ""}${facts([["Version", esc(m.version)], ["Source", `${links([m.source])}<br><a href="${APPS}${esc(appAt(name))}" rel="noopener">This app on KonfAI Apps</a><br><a href="${esc(appOf(appAt(name)).url)}" rel="noopener">Its files on Hugging Face</a>`], ["Reference", m.paper && reference(m)],
        ["Related publications", m.related?.map(r => (web(r.url) ? `<a href="${esc(r.url)}" rel="noopener">${esc(r.title)}</a>` : esc(r.title)) + (r.note ? `: ${esc(r.note)}` : "")).join("<br>")],
        ["Structures", m.labels && `<details><summary>${Object.keys(m.labels).length}, each with its number in the result</summary>${Object.entries(m.labels).map(([k, n]) => `${esc(k)} ${esc(n.replaceAll("_", " "))}`).join(", ")}</details>`], ["Training data", m.learning === "training-free" ? "None: it learned nothing." : [trainedOn(m), ![undefined, "NONE"].includes(m.training_license) && `Its license: ${licenseOf({license: m.training_license})}`].filter(Boolean).join("<br>")],
        ["License", `${licenseOf(m)}${m.restriction ? ` ${tag(m.restriction.startsWith("trained on") ? "restricted data" : "not an open license", "warn", `Not open: ${m.restriction}.`)}` : ": commercial use allowed, on its terms"}${m.license_note ? `<br>${esc(m.license_note)}` : ""}`], ["Use", "Research software: not a medical device, not for care."]])}</section>
      <p class="small">Is it yours, and run otherwise than you would? <a href="${LINKS.code}/issues" rel="noopener">Open an issue</a>: its settings and its results are checked again. To have it changed or taken out, <a href="mailto:info@fideus.io">write to us</a>.</p></div>`;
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
          "<b>A dynamic benchmark.</b> A benchmark that never changes is a fixed target. Here datasets and methods keep joining, ground truths are corrected, and every result names the version it was scored on.",
          "<b>Everything in the open.</b> Every number names its method version, its machine and its date. Results worse than doing nothing and ties the test cannot break are shown as they are."])}
          <p>The rules are public and versioned: <a href="${DOCS("protocol")}" rel="noopener">read them in full</a>, or <a href="#/contribute">bring a method</a>.</p></div></section>
      <section><h2>Who keeps it</h2>
          <p>The benchmark is developed by Valentin Boussot and Matt McCormick at <a href="https://fideus.io" rel="noopener">Fideus Labs</a>. Some of the methods ranked are their own (those with IMPACT or KonfAI-Reg in their name): run and scored as every other.</p>
          <p>The code is released under the Apache 2.0 license; each dataset and each method keeps its own, named on its page. fidopt stands on the work of the teams who released them.</p>
          <p><b>A preview.</b> The datasets and the results are still being consolidated: a number can change. This is fidopt ${esc(D.version)}, generated on ${esc(D.generated)}.</p>
          <p><b>To cite it</b>: <a href="${LINKS.paper}" rel="noopener">the paper</a>, with the version and the date of the boards you read, and the authors of the dataset and of the methods you name; their pages say who.</p>
          <pre id="cite">@misc{boussot2026fidopt,
  title = {{FidOpt}: A frictionless research exchange for biomedical imaging},
  author = {Boussot, Valentin and McCormick, Matthew},
  year = {2026},
  eprint = {2612.48856},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {${LINKS.paper}},
  note = {Boards of version ${esc(D.version)}, ${esc(D.generated)}}
}</pre></section></div>`;
  },

  contact() {
    return banner("", "Contact", "Who keeps fidopt and how to reach them: an issue, a correction, or a message to Fideus Labs.")
      + `<div class="wrap"><section class="two"><div><h2>A number, a dataset or a method</h2>
          <p>A score that looks wrong, a dataset described badly, a method run otherwise than its authors would: <a href="${LINKS.code}/issues" rel="noopener">open an issue</a> on GitHub. Every number names its method version, its machine and its date, so it can be traced back and questioned in the open.</p>
          <p>A reference that is wrong, a label, a landmark or a target: propose a correction, a pull request on the corpus on Hugging Face. A dataset's page shows its truth and how to correct it, and <a href="${DOCS("review")}" rel="noopener">the documentation</a> says what a correction holds.</p>
          <p>Yours, a dataset or a method, and you want it changed or taken out: <a href="mailto:info@fideus.io">write to us</a>.</p>
          <p>A method or a dataset to add: <a href="#/contribute">what each needs</a>, then a pull request on Hugging Face.</p></div>
        <div><h2>Fideus Labs</h2>
          <p>fidopt is a community effort curated by Valentin Boussot and Matt McCormick at <a href="https://fideus.io" rel="noopener">Fideus Labs</a>.</p>
          ${list([`Email: <a href="mailto:info@fideus.io">info@fideus.io</a>`, `Telephone: <a href="tel:+19192131134">+1 919 213 1134</a>`,
                  "Mail: Fideus Labs, 800 Park Offices Drive, Suite 3402, Durham, NC 27713, USA"])}
          <p>The code is on <a href="${LINKS.code}" rel="noopener">GitHub</a>, the corpus, the methods and the scores on <a href="https://huggingface.co/fideus-labs" rel="noopener">Hugging Face</a>.</p></div></section></div>`;
  },

  privacy() {
    return banner("", "Privacy", "What is measured of a visit, what stays in a reader's own browser, and what goes to Hugging Face.")
      + `<div class="wrap"><section class="two"><div><h2>What is measured</h2>
          <p>fidopt.io and docs.fidopt.io measure their visits and their speed with <a href="https://www.cloudflare.com/web-analytics/" rel="noopener">Cloudflare Web Analytics</a>: the page, where the reader came from, the browser, the operating system and the country, with no cookie. Its standard EU exception is enabled: visitor data in the EU is excluded.</p>
          <p>The site runs no advertising script. Its other scripts, its libraries and its fonts are its own, served by fidopt.io.</p>
          <h2>What stays in the browser</h2>
          <p>A method run in the browser runs entirely on the reader's computer: all its data, input and output, stays in the browser. Only a correction drawn with a model leaves it, when the reader sends it. The model is downloaded from Hugging Face.</p>
          <p>The browser also keeps the light or dark theme, the task last opened, the favorite datasets, the practice score, the corrections not sent yet, and the answers to KonfAI Scout. It keeps each method run too, with its model, its images and its results. Clearing the site's data in the browser forgets them all.</p></div>
        <div><h2>Hugging Face</h2>
          <p>The images a reader looks at are read from Hugging Face, which hosts the corpus and the results. A sign-in with Hugging Face, to send a correction or answers to KonfAI Scout, is kept in this tab until it is closed, and goes to Hugging Face alone.</p>
          <p>Corrections and answers to KonfAI Scout go there only when the reader sends them: each sending is a pull request, under the reader's account, public as every pull request there. The file of answers holds the reader's username or, without a sign-in on fidopt.io, a random identifier that the browser keeps.</p>
          <h2>The host</h2>
          <p>fidopt.io and docs.fidopt.io are served by Cloudflare. A request holds what follows a <code>?</code> in its address: the words of a search of the documentation, or the one-time code a sign-in with Hugging Face comes back with.</p>
          <p>See also <a href="https://fideus.io/privacy" rel="noopener">Fideus Labs' privacy policy</a>. A question: <a href="#/contact">contact us</a>.</p></div></section></div>`;
  },

  missing: () => banner("", "Nothing here", `<a href="#/">Back to the start.</a>`),
};
for (const task of Object.keys(TASKS)) pages[task] = (name, encoded, said) => taskPage(task, name, encoded, said);
