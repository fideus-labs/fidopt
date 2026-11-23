// KonfAI Scout's inspections: what it wrote on each result, and a reader's judgement of it.
//   #/scout                      a remark to judge, blind (neither the method nor the dataset is said before the vote)
//   #/reference[/DATASET/CASE]   a correction proposed to a case's reference: what is wrong, and the corrected file
const SCOUT = D.scout ?? [];
const CREDIBLE = 0.5;  // a remark Scout itself stands behind: the ones a reader is asked about
const credible = result => result.remarks.filter(o => o.confidence >= CREDIBLE);
const REMARKS = SCOUT.flatMap(result => credible(result).map(remark => ({result, remark, id: `${result.key}/${remark.id}`})));
// A reader's votes, kept in this browser; `vote` also sends each to the site's host, which keeps the record when it can.
const VOTES = "fidopt-scout-votes";
// A remark blames one side: the method's result, or what it is checked against (Scout sees both, and writes a
// `reference_error` when the result follows the image and the reference does not). A reader says whether Scout is
// right, whether nothing is wrong there, or whether something is wrong but on the other side.
const SAID = {right: "Scout is right", wrong: "Nothing is wrong here", side: "The other side is wrong", unsure: "Cannot tell"};
const blamesReference = remark => remark.defect === "reference_error";
const sideOf = (remark, other) => blamesReference(remark) !== other ? "reference" : "result";  // the side Scout blames, or the other one
// A reader's answer finds the reference at fault: Scout blamed it and is right, or blamed the result and it is the other side.
const faultsReference = (remark, answer) => answer === (blamesReference(remark) ? "right" : "side");
let voted = null;  // read once; a browser that keeps nothing still counts the votes of this visit
const votes = () => { if (!voted) { try { voted = JSON.parse(localStorage.getItem(VOTES)) ?? {}; } catch { voted = {}; } } return voted; };
const keepVotes = () => { try { localStorage.setItem(VOTES, JSON.stringify(voted)); } catch {} };
let judging = null;  // the remark on the page
// What a reader reviews: the task they are in (view.js, the tabs every section has), or the three together.
let reviewing = null;
const ofTask = task => REMARKS.filter(r => r.result.task === task);
const pool = () => reviewing ? ofTask(reviewing) : REMARKS;
const waiting = list => { const said = votes(); return list.filter(r => !said[r.id]).length; };
const others = () => Object.keys(TASKS).filter(task => task !== reviewing && waiting(ofTask(task)))
  .map(task => `<a href="#/scout/${task}">${TASKS[task].toLowerCase()}</a>`).join(" or ");
// The tabs, each with the remarks that wait for a judgement there.
const reviewTabs = () => taskTabs(reviewing ?? "all", t => t === "all" ? "#/scout" : `#/scout/${t}`, t => waiting(t === "all" ? REMARKS : ofTask(t)), "All tasks");

const THUMB = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">`
  + `<path d="M7 10v11H4a1 1 0 0 1-1-1v-9a1 1 0 0 1 1-1h3zm0 0 4.2-7.3a1.9 1.9 0 0 1 3.5 1.3L14 9h5.2a2 2 0 0 1 2 2.4l-1.5 7.9a2 2 0 0 1-2 1.7H7"/></svg>`;
const share = (k, n) => n ? `${Math.round(100 * k / n)}%` : "–";
const slug = name => name.replaceAll("/", "__");  // a case's name in an address
const spaced = name => esc(name.replaceAll("_", " "));

// What the votes say so far: of the remarks a reader settled, the share where Scout is right, a real problem blamed
// on the wrong side counting against it; and the references a reader found at fault, whoever Scout blamed.
function tallyVotes(list = REMARKS) {
  const said = votes(), mine = list.filter(r => said[r.id]), n = answer => mine.filter(r => said[r.id] === answer).length;
  return {judged: mine.length, right: n("right"), wrong: n("wrong"), side: n("side"), reference: mine.filter(r => faultsReference(r.remark, said[r.id])).length,
          share: share(n("right"), n("right") + n("wrong") + n("side"))};
}

// The remark's place, drawn for a reader (scout.py, readers): the image, the result, the result with its reference.
const PLACE = {image: "The image", prediction: "The result", contours: "The result (cyan) and the reference (orange): where they agree, only the orange shows",
  fixed: "The fixed image", warped: "The moving image, deformed onto the fixed one (the result)", checkerboard: "The two in squares: a structure broken at a square's edge is misaligned",
  source: "The source", synthetic: "The synthetic image (the result)", target: "The target (the reference): another acquisition, registered to the source"};
// A view of the remark's place: pressed, it takes the card's width, and gives it back when pressed again.
const shot = (file, text) => `<figure><button type="button" class="view" data-zoom aria-label="${esc(text)}: enlarge">`
  + `<img src="scout/${esc(file)}" alt="${esc(text)}" loading="lazy"></button><figcaption>${esc(text)}</figcaption></figure>`;
const KEYCAP = key => `<kbd>${key}</kbd>`;
const skipped = new Set();  // the remarks passed over for now: they come back once the others are seen

// The remark to judge: what Scout wrote, its place as a reader needs it, the question and its four answers. Read
// from the top down, answered at the bottom; a key answers too.
function judgeCard() {
  const said = votes(), all = pool(), left = all.filter(r => !said[r.id]), kind = reviewing ? TASKS[reviewing].toLowerCase() : "";
  if (!REMARKS.length) return `<div class="callout"><h2>No inspection yet</h2><p>No result of this build has been read by KonfAI Scout. Its remarks appear here once `
    + `<code>fidopt run METHOD DATASET --scout</code> has written them beside the scores.</p></div>`;
  if (!all.length) return `<div class="callout"><h2>No ${kind} result read yet</h2><p>KonfAI Scout has read no ${kind} result in this build. Its remarks appear here once `
    + `<code>fidopt run METHOD DATASET --scout</code> has run on a ${kind} dataset.${others() ? ` Meanwhile, there is ${others()} to review.` : ""}</p></div>`;
  if (!left.length) return `<div class="callout"><h2>Every ${kind} remark is judged</h2><p>Thank you: ${all.length} remarks, all judged in this browser. The count below is yours; `
    + `a reference you found wrong can be <a href="#/reference">corrected</a>.${others() ? ` There is ${others()} left to review.` : ""}</p></div>`;
  if (!judging || said[judging.id]) {
    const fresh = left.filter(r => !skipped.has(r.id));
    if (!fresh.length) skipped.clear();
    judging = (fresh.length ? fresh : left)[Math.floor(Math.random() * (fresh.length || left.length))];
  }
  const {result, remark} = judging, drawn = Object.keys(PLACE).filter(mode => remark.judge?.[mode]), done = all.length - left.length;
  const seen = remark.views.map((v, i) => shot(v, `Scout's view ${i + 1} of ${remark.views.length}`));
  const blamed = sideOf(remark, false), other = sideOf(remark, true);
  const answer = (name, tone, key, icon = "", text = SAID[name]) => `<button class="btn verdict ${tone}" type="button" data-vote="${name}" aria-keyshortcuts="${key}">${icon}<span>${text}</span>${KEYCAP(key)}</button>`;
  return `<article class="judge" id="judge" tabindex="-1" aria-label="Remark ${done + 1} of ${all.length}">
      <div class="progress" role="progressbar" aria-label="Remarks judged" aria-valuemin="0" aria-valuemax="${all.length}" aria-valuenow="${done}"><i style="width:${(100 * done / all.length).toFixed(1)}%"></i></div>
      <header><p class="meta">Remark ${done + 1} of ${all.length}${reviewing ? "" : `<span>${TASKS[result.task] ?? ""}</span>`}${result.structure ? `<span>${spaced(result.structure)}</span>` : ""}</p>
        <p class="tags">${tag(remark.defect.replaceAll("_", " "))}${tag(remark.severity)}${tag(`confidence ${remark.confidence}`, "", "How sure Scout says it is, from 0 to 1")}</p></header>
      <p class="claim">${esc(remark.text)}</p>
      ${drawn.length ? `<div class="shots three">${drawn.map(mode => shot(remark.judge[mode], PLACE[mode])).join("")}</div>` : ""}
      ${seen.length ? `<div class="looked"><h3>What Scout looked at</h3><div class="shots strip">${seen.slice(0, 3).join("")}</div>`
        + (seen.length > 3 ? `<details class="shots-more"><summary>${seen.length - 3} more of its views</summary><div class="shots strip">${seen.slice(3).join("")}</div></details>` : "") + `</div>`
        : drawn.length ? "" : `<p class="small">No view of this remark was kept.</p>`}
      <p class="small frame">${result.task === "synthesis" ? "The source decides the anatomy; the target is another acquisition, and may be off it. " : ""}The method and the dataset are named once you have answered.
        <span title="x to the patient's left, y to the back, z up">Positions are millimetres in the image's frame.</span></p>
      <footer class="answer"><h3>Scout says the <b>${blamed}</b> is wrong in the yellow box${blamed === "reference" ? ", and the result is not" : ""}. Is it?</h3>
        <div class="verdicts">${answer("right", "right", 1, THUMB)}${answer("wrong", "wrong", 2, THUMB)}${answer("side", "", 3, "", `No, the ${other} is wrong`)}${answer("unsure", "", 4)}
          <button class="btn verdict skip" type="button" data-skip aria-keyshortcuts="s"><span>Skip</span>${KEYCAP("S")}</button></div>
        <div class="told" id="told" hidden></div></footer></article>`;
}

const readOf = () => SCOUT.filter(r => !reviewing || r.task === reviewing);
const scoutFigures = () => { const remarks = pool(), t = tallyVotes(remarks);
  return `<ul class="figures">
    <li><b>${t.judged}</b><span>judged by you</span><small>${remarks.length - t.judged} left</small></li>
    <li><b>${t.share}</b><span>judged right</span><small>${t.right} right, ${t.wrong} nothing wrong, ${t.side} wrong side</small></li>
    <li><b>${t.reference}</b><span>references at fault</span><small>by your answers, whoever Scout blamed</small></li></ul>`; };

// A method's results as Scout read them, and what the reader's votes say of its remarks on them.
function scoutTable() {
  const rows = Object.entries(Object.groupBy(readOf(), r => r.method)).map(([method, list]) => {
    const remarks = pool().filter(r => r.result.method === method), t = tallyVotes(remarks);
    return `<tr><td class="name"><a href="#/reports/all/${esc(method)}" title="Read its reports">${esc(title(method, list[0].dataset))}</a></td><td>${list.length}</td>`
      + `<td>${list.filter(r => r.verdict === "defective").length}</td><td>${remarks.length}</td><td>${t.judged}</td><td>${t.share}</td><td>${t.reference}</td></tr>`; });
  return scroll(`<thead><tr><th>Method</th><th>Results inspected</th><th>Called defective</th><th>Errors written</th><th>Judged</th><th>Judged right</th>`
    + `<th title="Remarks where your answer puts the fault in the reference, whoever Scout blamed">References at fault</th></tr></thead><tbody>${rows.join("")}</tbody>`, "sortable");
}

// Scout's reports, one place for all of them (#/reports/SCOPE[/METHOD]): a method's results on a leaderboard, on a
// dataset, or everywhere (SCOPE: a leaderboard's name, a dataset's, datasets joined by +, or all). A line a result,
// its verdict, what Scout concluded and each error it wrote; the result itself and each error's place a click away.
// The tags under a method's name, on every ranking, lead here.
pages.reports = (scope, method) => {
  const list = readOn(scope, method), sets = scopeOf(scope), where = TRACKS[scope] ? TRACKS[scope].title : sets?.length === 1 ? SETS[sets[0]].title : sets ? `${sets.length} datasets` : "every dataset";
  if (!list.length) return banner("", "No report here", `KonfAI Scout has read no result ${method ? `of ${esc(title(method))} ` : ""}on ${esc(where)}. <a href="#/scout">The inspection</a> says what it has read.`);
  enter(list[0].task);
  const back = TRACKS[scope] ? `<a href="${esc(trackLink(scope))}">${esc(where)}</a>` : sets?.length === 1 ? setLink(sets[0]) : `<a href="#/scout">Inspection</a>`;
  const bad = list.filter(r => r.verdict === "defective").length, errors = list.reduce((n, r) => n + credible(r).length, 0);
  const line = r => { const written = credible(r), viewable = SETS[r.dataset]?.cases.includes(r.case);
    return `<details class="more inspected"><summary><span>${method ? "" : `${esc(title(r.method, r.dataset))} · `}case ${esc(r.case)}${r.structure ? ` · ${spaced(r.structure)}` : ""}</span>`
      + `${tag((r.verdict ?? "no verdict").replaceAll("_", " "), r.verdict === "defective" ? "bad" : "")}<span class="dim">${written.length ? `${written.length} error${written.length > 1 ? "s" : ""} written` : "no error written"}</span></summary>`
      + `<div><p>${esc(r.summary)}${viewable ? ` <a${viewAttrs(r.dataset, r.case, r.method)}>Look at the result</a>` : ""}</p>${written.length ? `<ul>${written.map(o => `<li><p class="tags">${tag(o.defect.replaceAll("_", " "))}${tag(o.severity)}${tag(`confidence ${o.confidence}`)}</p>`
        + `<p>${esc(o.text)}${o.region ? ` <a href="#/retouch/${esc(r.key)}/${esc(o.id)}">Look at the place</a>` : ""}</p></li>`).join("")}</ul>` : ""}</div></details>`; };
  const defective = results => results.filter(r => r.verdict === "defective").length;
  const told = r => r.verdict === "defective" || credible(r).length;  // a result Scout had something to say about
  const groups = Object.entries(Object.groupBy(list, r => r.dataset)).sort((a, b) => defective(b[1]) - defective(a[1]));  // where Scout found the most first
  return banner(back, method ? `What Scout wrote on ${esc(title(method, list[0].dataset))}` : "What Scout wrote",
      `KonfAI Scout, a vision model, read ${list.length} result${list.length > 1 ? "s" : ""}${method ? " of this method" : ""} on ${esc(where)}: it calls <b>${bad}</b> defective and wrote ${errors} error${errors === 1 ? "" : "s"}. `
      + `<a href="#/scout">Say whether it is right.</a>`)
    + `<div class="wrap scout">${groups.map(([dataset, results]) => `<section><h2>${SETS[dataset] ? setLink(dataset) : esc(dataset)} `
      + `<span class="dim">${defective(results)} of ${results.length} called defective.</span></h2>`
      + `<div class="inspections">${results.filter(told).toSorted((x, y) => (y.verdict === "defective") - (x.verdict === "defective")).map(line).join("")}`
      + (results.some(r => !told(r)) ? fold(`${results.filter(r => !told(r)).length} result${results.filter(r => !told(r)).length > 1 ? "s" : ""} with nothing to report`,
          `<div class="inspections">${results.filter(r => !told(r)).map(line).join("")}</div>`) : "") + `</div></section>`).join("")}</div>`;
};

pages.scout = name => {
  enter(name);
  reviewing = inTask;
  if (judging && reviewing && judging.result.task !== reviewing) judging = null;
  const of = reviewing ? ` on ${TASKS[reviewing].toLowerCase()}` : "", wrote = [...new Set(readOf().map(r => r.model).filter(Boolean))].join(", ") || "a vision model";
  return banner("", "Is the inspector right?", "KonfAI Scout, a vision model, reads each result and writes where it is wrong. Say whether it is right, one remark at a time.",
      `<span id="review-tabs">${reviewTabs()}</span>`)
    + `<div class="wrap scout"><section aria-label="A remark to judge"><div id="judging">${judgeCard()}</div></section>
      <section><h2>So far <span class="dim">Your judgements${of}, kept in this browser.</span></h2><div id="scout-figures">${scoutFigures()}</div></section>
      <section>${fold(`By method: what Scout wrote${of}, and what you made of it`, `<div id="scout-table">${scoutTable()}</div>`
        + `<p class="small">A method's name opens its reports. A remark counts when Scout gives it a confidence of ${CREDIBLE} or more; a result is called defective when one of its errors is major. The reports were written by ${esc(wrote)}.</p>`)}
        <p class="small">A reference can be wrong too: <a href="#/reference">propose a correction</a>.</p></section></div>`;
};

// A vote: kept here, sent to the host. The result's name is said at last, the answer can still be changed, and
// Enter moves on.
function vote(answer) {
  if (!judging || !SAID[answer]) return;
  const {result, id} = judging, said = votes();
  said[id] = answer;
  keepVotes();
  fetch("vote", {method: "POST", body: JSON.stringify({remark: id, vote: answer, at: new Date().toISOString()})}).catch(() => {});
  document.querySelectorAll("#judge [data-vote]").forEach(b => { b.classList.toggle("on", b.dataset.vote === answer); b.setAttribute("aria-pressed", b.dataset.vote === answer); });
  document.querySelector("#judge [data-skip]").hidden = true;
  const told = pick("told"), stage = `#/retouch/${esc(result.key)}/${esc(judging.remark.id)}`;
  told.hidden = false;
  told.innerHTML = `<p>This was <b>${spaced(result.method)}</b> on ${SETS[result.dataset] ? setLink(result.dataset) : esc(result.dataset)}, case ${esc(result.case)}.</p>`
    + `<div class="actions"><button class="btn primary" type="button" id="next-remark">Next remark ${KEYCAP("Enter")}</button>`
    + (judging.remark.region ? `<a class="btn" href="${stage}">${result.task === "synthesis" ? "Check the target against the source" : faultsReference(judging.remark, answer) ? "Retouch the reference" : "Open on the workbench"}</a>` : "")
    + `<a class="quiet" href="#/reference/${esc(result.dataset)}/${esc(slug(result.case))}">or send a corrected file</a></div>`;
  pick("next-remark").focus({preventScroll: true});
  pick("scout-figures").innerHTML = scoutFigures();
  pick("scout-figures").querySelectorAll("li").forEach(li => li.classList.add("in"));  // drawn again in place: nothing to rise in
  pick("scout-table").innerHTML = scoutTable();
  pick("review-tabs").innerHTML = reviewTabs();
  sortable();
}
function nextRemark(skip) {
  if (skip && judging) skipped.add(judging.id);
  judging = null;
  pick("judging").innerHTML = judgeCard();
  pick("judge")?.scrollIntoView({block: "nearest"});
  pick("judge")?.focus({preventScroll: true});  // the card, not an answer: Enter must not vote
}


// What a correction is, task by task: the reference a result is scored against, and what a reader may send in its place.
const CORRECTS = {
  segmentation: {is: "the label map a method's map is compared with",
    kinds: {labels: "A corrected label map, on the image's grid and in the dataset's label ids (.nii.gz, or a zipped Zarr store)"}},
  registration: {is: "the contours and the landmarks of the two images, which a method's deformation must bring together",
    kinds: {landmarks: "Corrected landmarks: x,y,z in millimetres, one row a point, the fixed and the moving image's files zipped together",
            labels: "A corrected label map of the fixed or of the moving image, on that image's grid (.nii.gz, or a zipped Zarr store)"}},
  synthesis: {is: "a real image of the target modality, another acquisition registered to the source: it is never redrawn",
    kinds: {mask: "A mask of where the target must not be scored: the body changed between the two acquisitions, or the target is off the source there",
            target: "The target registered again to the source, on the source's grid"}},
};

// The corrections already proposed here, read from the host's record when it keeps one.
async function proposed(dataset, name) {
  let reply;
  try { reply = await fetch("proposals/index.jsonl", {cache: "no-store"}); } catch { return null; }
  if (reply.status === 404) return [];  // no record yet: nothing was proposed
  if (!reply.ok) return null;
  const lines = (await reply.text()).split("\n").flatMap(line => { try { return line.trim() ? [JSON.parse(line)] : []; } catch { return []; } });
  return lines.filter(p => (!dataset || p.dataset === dataset) && (!name || slug(p.case ?? "") === slug(name))).reverse();
}
const proposedTable = list => !list ? `<p class="small">The proposals cannot be read here: this copy of the site has no host that records them.</p>` : !list.length ? `<p class="small">Nothing proposed here yet. A few words on what is wrong already flag a reference; a corrected file lets it be fixed.</p>`
  : scroll(`<thead><tr><th>Dataset</th><th>Case</th><th>What</th><th>Why</th><th>File</th><th>Status</th></tr></thead><tbody>${list.map(p =>
      `<tr><td class="name">${SETS[p.dataset] ? setLink(p.dataset) : esc(p.dataset)}</td><td>${esc(p.case)}</td><td>${esc(p.kind ?? "")}</td>`
      + `<td class="small wide">${esc(p.note)}</td><td class="small">${p.file ? `${esc(p.file)} (${(p.bytes / 1e6).toFixed(1)} MB)` : "none"}</td><td>${tag(p.status, {accepted: "", rejected: "bad"}[p.status] ?? "warn")}</td></tr>`).join("")}</tbody>`);

pages.reference = (dataset, part) => {
  const set = SETS[dataset], name = set?.cases.find(c => slug(c) === part), corrects = set && CORRECTS[set.task];
  const sets = Object.keys(SETS).sort((a, b) => SETS[a].title.localeCompare(SETS[b].title));
  const choose = `<div class="pickers"><label>Dataset <select id="ref-dataset"><option value="">Choose a dataset</option>${sets.map(d =>
      `<option value="${esc(d)}"${d === dataset ? " selected" : ""}>${esc(SETS[d].title)} · ${TASKS[SETS[d].task].toLowerCase()}</option>`).join("")}</select></label>`
    + (set ? `<label>${NOUN[set.task] === "pair" ? "Pair" : "Case"} <select id="ref-case"><option value="">Choose one</option>${set.cases.map(c =>
      `<option value="${esc(slug(c))}"${c === name ? " selected" : ""}>${esc(c)}</option>`).join("")}</select></label>` : "") + `</div>`;
  const form = !name ? "" : `<form class="proposal" id="proposal" data-dataset="${esc(dataset)}" data-case="${esc(name)}">
      <p>In ${TASKS[set.task].toLowerCase()}, the reference is ${corrects.is}.</p>
      <fieldset><legend>What you send</legend>${Object.entries(corrects.kinds).map(([kind, text], i) =>
        `<label class="choice"><input type="radio" name="kind" value="${kind}"${i ? "" : " checked"}> <span>${esc(text)}</span></label>`).join("")}</fieldset>
      <label>What is wrong, and where <textarea name="note" required rows="4" placeholder="For example: the label stops halfway through the mass beside the right kidney, between z -290 and -420 mm."></textarea></label>
      <label>The corrected file <input type="file" name="file"> <span class="small">Made in the tool you like (3D Slicer, ITK-SNAP). Optional: a description alone already flags the reference.</span></label>
      <label>Your name or Hugging Face account <input type="text" name="by" autocomplete="name"></label>
      <div class="actions"><button class="btn primary" type="submit">Propose the correction</button>
        <a class="btn" ${viewAttrs(dataset, name)}>Look at the case</a></div>
      <p class="small" id="proposal-state" role="status"></p></form>`;
  return banner("References", "Correct a reference",
      "A method is scored against a reference: contours, landmarks, or a real image. People made them, or a program did, and some are wrong. "
      + "Say where, send the corrected file, and it is reviewed before anything changes: an accepted correction makes a new version of the reference, and every method is scored again on it.")
    + `<div class="wrap scout"><section><h2>Which reference <span class="dim">Any case of the three tasks.</span></h2>${choose}${form || `<div class="teach"><p>${set
          ? `Now choose a ${NOUN[set.task]} of ${esc(set.title)}: the form opens here, with what a correction is in ${TASKS[set.task].toLowerCase()}.`
          : "Choose a dataset, then one of its cases. A segmentation's reference is a label map, a registration's its contours and landmarks, a synthesis's a real image registered to the source: the form says what to send for each."}</p></div>`}</section>
        <section><h2>Proposed ${name ? "for this case" : dataset && set ? "for this dataset" : "so far"} <span class="dim">Each one waits for a review.</span></h2>
          <div id="proposed" data-dataset="${esc(set ? dataset : "")}" data-case="${esc(name ?? "")}"><p class="small">Reading…</p></div></section></div>`;
};

// A proposal sent: its words in the address, its file as the body; the host answers when it has kept both.
async function propose(form) {
  const state = pick("proposal-state"), file = form.elements.file.files[0];
  const said = new URLSearchParams({dataset: form.dataset.dataset, case: form.dataset.case, kind: form.elements.kind.value,
                                    note: form.elements.note.value, by: form.elements.by.value, file: file?.name ?? ""});
  state.textContent = "Sending…";
  try {
    const reply = await fetch(`proposal?${said}`, {method: "POST", body: file ?? ""});
    if (reply.status === 413) { state.textContent = "Not kept: the file is too large. A gigabyte at most; send the region that changed, or a compressed file."; return; }
    if (!reply.ok) throw new Error(reply.status);
    state.textContent = "Kept. It now waits for a review; nothing changes in the scores until it is accepted.";
    form.reset();
    drawProposed();
  } catch { state.textContent = "Not kept: this copy of the site has no host that records proposals."; }
}
async function drawProposed() {
  const host = pick("proposed");
  if (host) host.innerHTML = proposedTable(await proposed(host.dataset.dataset, host.dataset.case));
}
