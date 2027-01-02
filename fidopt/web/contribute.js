// Contributing: the page for it, and a dataset's ground truth with its corrections.
//   #/contribute                     the ways in, how what is brought becomes ranked, where the details are
//   #/dataset/NAME/truth[/CASE]      the ground truth's versions, and a correction of a case as a pull request on the
//                                    corpus on Hugging Face
const DOCS = (page, part = "") => `${LINKS.docs}${page}.html${part && `#${part}`}`;
const WAYS = [["Bring a method", "Its port to a KonfAI app at a fixed version, giving what its authors' code gives: a pull request on the apps repository of its task on Hugging Face, with its license and its paper. It stays yours, under that license. See first how it does on the development cases, on your machine: nothing is sent, and results computed your own way are scored too, with no app.",
    `<div class="actions"><a class="btn primary" href="${DOCS("add-method")}" rel="noopener">How to bring a method</a><a class="btn" href="${DOCS("evaluate")}" rel="noopener">Evaluate it first</a></div>`],
  ["Bring a dataset", "Images anyone can get, with what checks a result and a license that lets others use it: a pull request on the corpus on Hugging Face.",
    `<a class="btn primary" href="${DOCS("add-dataset")}" rel="noopener">How to bring a dataset</a>`]];
pages.contribute = () => banner("", "Contribute", "Bring a method or a dataset, or audit the ground truth that results are checked against: under the same rules for everyone.")
  + `<div class="wrap contribute"><section><div class="tasks">${WAYS.map(([title, what, go]) =>
      `<article><h3>${title}</h3><p>${what}</p>${go}</article>`).join("")}</div></section>
    <section><h2>From a pull request to the leaderboards <span class="dim">Everything is decided in the open, on Hugging Face, by fidopt's maintainers at Fideus Labs.</span></h2><div class="steps">
        <div><b>1 · Brought</b><h3>The pull request is open</h3><p>Nothing runs yet. The maintainers read what was brought: the license of the code and the weights, what it was trained on, the annotations of a dataset.</p></div>
        <div><b>2 · Checked</b><h3>Read, then run</h3><p>A method is checked to run as every method is, without network and without the annotations. A dataset is built and shown tagged unofficial, on the research board only.</p></div>
        <div><b>3 · Accepted</b><h3>Ranked as every other</h3><p>The method is ranked; the dataset joins the official board when its license is open, such as CC BY 4.0; under another, it stays on the research board. A pull request closed unmerged says why. To have yours changed or taken out later, <a href="mailto:info@fideus.io">write to us</a>.</p></div></div></section>
    ${gameSection()}
    <p class="small">Every dataset's page ends with its ground truth, which anyone can correct. An accepted correction makes a new version of it.</p>
    <p class="small">In the documentation: <a href="${DOCS("review")}" rel="noopener">what a correction holds</a>, <a href="${DOCS("protocol")}" rel="noopener">the protocol</a> and <a href="${DOCS("results-format")}" rel="noopener">the results' format</a>.</p></div>`;
const slug = name => name.replaceAll("/", "__");  // a case's name in an address
// A dataset's ground truth, at the bottom of its page (#/dataset/NAME/truth[/CASE]): its versions and the one the
// leaderboard ranks, a correction to send, and the corrections proposed.
function truthSection(name, part) {
  return `<section id="truth">${fold(`<h2>The ground truth <span class="dim">Its versions and their corrections.</span></h2>`, versionsOf(name)
    + `<h3>Correct a case <span class="dim">Say where it is wrong and send the corrected file.</span></h3><div id="correcting">${correcting(name, part)}</div>`
    + `<h3>Corrections proposed <span class="dim">Pull requests on the corpus on Hugging Face: open, accepted, or not accepted.</span></h3><div id="corrections" data-dataset="${esc(name)}"><p class="small">The interactive view reads them from Hugging Face.</p></div>`)}</section>`;
}
// The versions of a dataset's ground truth (PROTOCOL.md, "The ground truth's versions"), the newest first: each a UUIDv7, with what
// changed and the corrections it took; the leaderboard ranks the newest some method has been scored on.
function versionsOf(name) {
  const {versions = [], ranked} = SETS[name].truth, current = versions.at(-1)?.id;
  if (!versions.length) return `<p class="small">One version so far: no correction has been taken yet.</p>`;
  const pr = url => /^https:\/\/huggingface\.co\//.test(url) ? `<a href="${esc(url)}" rel="noopener">#${esc(url.split("/").pop())}</a>` : esc(url);
  return scroll(`<thead><tr><th>Version</th><th>Date</th><th>What changed</th><th>Corrections</th><th></th></tr></thead><tbody>${versions.toReversed().map(v =>
      `<tr><td><code>${esc(v.id)}</code></td><td class="small">${esc(v.date ?? "")}</td><td class="small wide">${esc(v.what ?? "")}</td><td>${(v.corrections ?? []).map(pr).join(" ")}</td>`
      + `<td>${v.id === current ? tag("current") : ""}${v.id === ranked ? tag("ranked", "good", "The version the leaderboard ranks") : ""}</td></tr>`).join("")}</tbody>`)
    + (ranked && ranked !== current ? `<p class="small">The leaderboard ranks an older version: no method has been scored on the current one yet. It moves once they are.</p>` : "");
}

// What a correction is, task by task: the reference a result is scored against, and what a reader may send in its place.
// Each kind is named as the corpus names the file it corrects.
const MAP = "on the same grid and in the dataset's label ids (.nii.gz, or a zipped Zarr store)";
const CORRECTS = {
  segmentation: {is: "the label map a method's map is compared with", kinds: {labels: `The label map, corrected, ${MAP}`}},
  registration: {is: "the contours and the landmarks of the two images, which a method's deformation must bring together",
    kinds: {landmarks: "The landmarks, corrected: fixed_landmarks.csv and moving_landmarks.csv, chosen together. One row a point, the same point on the same row of both files, its world coordinates alone (no header, no name), in LPS as ITK writes them",
            fixed_labels: `The fixed image's label map, corrected, ${MAP}`, moving_labels: `The moving image's label map, corrected, ${MAP}`}},
  synthesis: {is: "a real image of the target modality, another acquisition registered to the source: it is never redrawn",
    kinds: {mask: "A mask of where the target must not be scored: the body changed between the two acquisitions, or the target is off the source there",
            target: "The target registered again to the source, on the source's grid"}},
};
const DRAWN_BY = {labels: "the correction", fixed_labels: "on the fixed image", moving_labels: "on the moving image", mask: "the mask"};
// A case's files by the names the corpus gives them, each with its key in caseFiles (viewer.js).
const CASE_FILES = {segmentation: {image: "base", labels: "labels_fixed"}, synthesis: {image: "moving", target: "base"},
  registration: {fixed: "base", moving: "moving", fixed_labels: "labels_fixed", moving_labels: "labels_moving", fixed_landmarks: "points_fixed", moving_landmarks: "points_moving"}};
// Does a dataset have such a file, or such a kind to correct: a pair may have labels, landmarks or both.
const hasFile = (dataset, name) => { const {task, truth} = SETS[dataset], part = name.match(/labels|landmarks/)?.[0];
  return task !== "registration" || !part || !!truth[part]; };

// A correction is a pull request on the corpus's dataset on Hugging Face, opened by the reader under their own account:
// one commit that adds corrections/<dataset>/<case>/<id>/, the correction and its correction.json (corrections.py reads
// them). The maintainers review it there; merged, it is accepted and the corpus versions the new reference.
const HUB = "https://huggingface.co", CORPORA = ["fideus-labs/fidopt", "fideus-labs/fidopt-restrictive"];
// A dataset's corpus repository, that of its license: a correction of a dataset whose license is not open never goes to the open one
const corpusOf = dataset => CORPORA[isOpen(dataset) ? 0 : 1];
// @huggingface/hub, its browser build at a fixed version: the sign-in (OAuth with PKCE) and the commit. A test hands
// its own in its place.
let loadHub = () => import("/npm/-huggingface/hub-2.17.10/esm.js");
// Hugging Face's OAuth scopes (huggingface.co/docs/hub/oauth): write-discussions opens a pull request, read-repos lets it
// open one on the corpus and read its pull requests where the corpus asks for an account, profile names the reader.
const SCOPES = "openid profile read-repos write-discussions";
// The reader signed in with Hugging Face, for the client the build declares (site/__init__.py): the token, held in
// this tab only and sent to huggingface.co alone.
const HF_SIGNED = "fidopt-hf-signed";
let hfHeld = null, hfSaid = "";  // hfSaid: why the last sign-in did not complete
const hfSigned = () => { if (!hfHeld) try { hfHeld = JSON.parse(sessionStorage.getItem(HF_SIGNED)); } catch {} return hfHeld?.until > Date.now() ? hfHeld : null; };
// Why something was not done, in words: Hugging Face's limit on what one network reads starts afresh every five minutes.
const failed = error => /failed to fetch|networkerror|load failed/i.test(String(error)) ? "Hugging Face could not be reached: look at your connection, or at what blocks it, then try again"
  : /\b429\b|hf auth login/.test(String(error)) ? "Hugging Face limits what one network reads in five minutes, and yours has reached it: wait a little, then try again" : String(error?.message ?? error).slice(0, 200);
async function hfSignIn() {  // to Hugging Face and back to this page; the address after "#" comes back in the state
  try { location.href = await (await loadHub()).oauthLoginUrl({clientId: D.hf_client, scopes: SCOPES, redirectUrl: location.origin + location.pathname, state: location.hash}); }
  catch (error) { hfSaid = `The sign-in with Hugging Face could not start (${failed(error)}).`; drawSend(); }
}
// Back from Hugging Face's sign-in, before the first page is drawn (app.js): the token held, the page the reader left.
async function hfBack() {
  const query = new URLSearchParams(location.search);
  if (!query.has("code") && !query.has("error")) return;
  let back = "";
  try { back = JSON.parse(query.get("state")).state ?? ""; } catch {}
  try {
    const done = await (await loadHub()).oauthHandleRedirect();
    hfHeld = {token: done.accessToken, name: done.userInfo.preferred_username, until: +done.accessTokenExpiresAt};
    try { sessionStorage.setItem(HF_SIGNED, JSON.stringify(hfHeld)); } catch {}  // without it, for this visit only
  } catch (error) { hfSaid = `The sign-in with Hugging Face did not complete (${failed(error)}).`; }
  history.replaceState(null, "", location.pathname + (/^#\/[^\s"<>]*$/.test(back) ? back : ""));
}
function hfSignOut() {
  hfHeld = null;
  try { sessionStorage.removeItem(HF_SIGNED); } catch {}
  made = null;  // what was read signed in is not kept: read again as anyone
  drawSend();
  if (pick("corrections")) drawCorrections();
}
// Where a correction goes, under its form: its button once the reader is signed in with Hugging Face, or the sign-in;
// elsewhere than at the site's own address, the way to open the pull request by hand.
function sendArea(dataset) {
  const who = hfSigned();
  return `<div id="hf-send"><div class="actions">`
    + (!D.hf_client ? `<button class="btn primary" type="submit" id="correction-send">See how to propose it</button>`
      : who ? `<button class="btn primary" type="submit" id="correction-send">Propose the correction as ${esc(who.name)}</button><button class="chip" type="button" id="hf-sign-out">Sign out of Hugging Face</button>`
      : `<button class="btn primary" type="button" id="hf-sign-in">Sign in with Hugging Face</button>`)
    + `</div><p class="small say">${hfSaid ? `${esc(hfSaid)} ` : ""}It goes to <a href="${HUB}/datasets/${corpusOf(dataset)}" rel="noopener">${corpusOf(dataset)}</a> on Hugging Face, as a pull request under your account. `
    + `The maintainers review it there; no score changes before they accept it.</p></div>`;
}
function drawSend() {
  const host = pick("hf-send");
  if (host) host.outerHTML = sendArea(pick("correction").dataset.dataset);
  if (hfSaid) sentTo = esc(hfSaid);
  keepAnswers();
}

// A correction as its pull request: the folder it adds, its correction.json, its title and its description. `said`:
// the dataset, the case, what is corrected (CORRECTS' kinds), the reader's note;
// `files`: {name: bytes} beside correction.json; `by`: the reader's name on Hugging Face; `changes`: what the file
// changes, as the page found it, for its reviewer.
const plainName = text => String(text ?? "").replace(/[^\w.-]+/g, "_").replace(/^[._]+/, "").slice(0, 100);  // no path, no hidden file
function correction(said, files, by, changes) {
  const folder = `corrections/${said.dataset}/${slug(said.case)}/${new Date().toISOString().replace(/\D/g, "").slice(0, 14)}-${plainName(by) || "reader"}`;
  const facts = {...said, ...(by ? {by} : {}), files: Object.keys(files)}, json = JSON.stringify(facts, null, 1) + "\n";
  const quiet = text => String(text ?? "").replaceAll("@", "@​");  // what a reader wrote notifies nobody
  const title = `Correct the reference of ${said.dataset}, case ${said.case}`;
  const description = ["A correction of a reference, proposed on fidopt.io. The corpus's maintainers review it here; no score changes before they merge it.", "",
    `- Dataset: ${said.dataset}`, `- Case: [${said.case}](https://fidopt.io/#/dataset/${said.dataset}/truth/${slug(said.case)})`,
    `- What: corrected ${said.what}${said.helped ? `, drawn in the page with ${quiet(said.helped)}` : ""}`, `- Worth: ${worth(said.severity)} points once merged${said.severity ? ` (a ${quiet(said.severity)} error, says KonfAI Scout)` : ""}`, ...(changes ? [`- Changes: ${quiet(changes)}`] : []),
    `- By: ${quiet(by)}, on Hugging Face`, `- Files: ${["correction.json", ...facts.files].map(name => `\`${folder}/${name}\``).join(", ")}`, "",
    ...quiet(said.note).split("\n").map(line => `> ${line}`)].join("\n");
  return {folder, title, description, json, files: [{path: `${folder}/correction.json`, content: new Blob([json])},
    ...Object.entries(files).map(([name, bytes]) => ({path: `${folder}/${name}`, content: new Blob([bytes])}))]};
}
// The pull request opened under the reader's account: one commit, as a pull request, never on main. Its files go by
// Git LFS rather than Xet, so that the token is sent to huggingface.co alone. Its address on Hugging Face.
async function openCorrection(said, files, changes) {
  const who = hfSigned(), pr = correction(said, files, who.name, changes);
  const done = await (await loadHub()).uploadFiles({repo: {type: "dataset", name: corpusOf(said.dataset)}, accessToken: who.token, files: pr.files,
    commitTitle: pr.title, commitDescription: pr.description, isPullRequest: true, useXet: false});
  made = null;  // read again
  return done?.pullRequestUrl ?? "";
}
const opened = url => `<b>Opened</b>: ${String(url).startsWith(`${HUB}/`) ? `<a href="${esc(url)}" rel="noopener">its pull request on Hugging Face</a>` : "its pull request on Hugging Face"}. `
  + "The maintainers review it there; no score changes before they accept it.";
// Without that sign-in, the reader opens the pull request on Hugging Face: what to upload, where. `files`: the
// reader's under the names they are sent by (packaged), those correction.json lists.
const byHand = (said, files, changes) => { const pr = correction(said, files, "", changes), names = Object.entries(files).map(([name, file]) => `<a download="${esc(name)}" href="${URL.createObjectURL(file)}">${esc(name)}</a>`);
  return `<p>Three steps on Hugging Face, with a free account:</p><ol>`
    + `<li>Save <a download="correction.json" href="data:application/json,${encodeURIComponent(pr.json)}">correction.json</a>, which says what you correct, and ${names.join(" and ")}.</li>`
    + `<li>Drop them all on <a href="${HUB}/datasets/${corpusOf(said.dataset)}/upload/main/${esc(pr.folder)}" target="_blank" rel="noopener">the upload page of the corpus</a>: this link opens it on the right folder.</li>`
    + `<li>There, choose to open a pull request, titled “${esc(pr.title)}”.</li></ol>`; };
// The name a reader's file is sent by: its own, without a path or a hidden file's dot, never correction.json's.
const packaged = name => plainName(name) === "correction.json" ? "corrected.json" : plainName(name) || "corrected";

// The corrections on the corpus, both its repositories: their pull requests that add a correction.json under corrections/, each with what that
// file says and who opened it, read from Hugging Face (with the signed-in reader's token when there is one), the latest
// first. Null when they cannot be read.
const STATES = {open: ["open", "warn", "Its pull request waits for the maintainers' review"],
                merged: ["accepted", "good", "Its pull request is merged: the corpus makes a new version of the ground truth"], closed: ["not accepted", "bad", "Its pull request was closed without merging, and says why"]};
let made = null;  // read once a visit, and again once a correction is opened
function corrections() {
  return made ??= (async () => {
    const who = hfSigned();
    const read = async address => { const reply = await fetch(address, {headers: who ? {Authorization: `Bearer ${who.token}`} : {}}); if (!reply.ok) throw new Error(reply.status); return reply.json(); };
    // each repository read on its own: one unread leaves the other's listed, and says so (`unread`)
    const lists = await Promise.all(CORPORA.map(async corpus => { try {
        const api = `${HUB}/api/datasets/${corpus}/discussions`;
        // every page of pull requests (fifty a page), so that none is left out; a page that brings none
        // new ends the reading. ponytail: each read again for its files; an index of the corrections once they are many
        const pulls = new Map();
        for (let p = 0; ; p++) {
          const {discussions = [], count = 0} = await read(`${api}?type=pull_request&p=${p}`), before = pulls.size;
          for (const pull of discussions) pulls.set(pull.num, pull);
          if (pulls.size === before || pulls.size >= count) break;
        }
        // the corrections at each one's head: its own, and those merged before it was opened, each the first one's to hold
        // it. One pull request that cannot be read is left out; it hides none of the others
        const all = [...pulls.values()], at = pull => `refs%2Fpr%2F${pull.num}`, held = new Map();
        const trees = await Promise.allSettled(all.map(pull => read(`${HUB}/api/datasets/${corpus}/tree/${at(pull)}/corrections?recursive=true`)
          .catch(error => { if (error.message === "404") return []; throw error; })));  // no such folder: it corrects nothing
        trees.forEach(({value = []}, i) => value.filter(({path}) => /^corrections\/[^/]+\/[^/]+\/[^/]+\/correction\.json$/.test(path))
          .forEach(({path}) => { if (!(held.get(path)?.num < all[i].num)) held.set(path, all[i]); }));
        return await Promise.all([...held].sort(([, a], [, b]) => b.num - a.num).map(async ([path, pull]) => {
            const said = await read(`${HUB}/datasets/${corpus}/resolve/${at(pull)}/${encodeURI(path)}`).catch(() => ({}));
            const [, dataset, cased] = path.split("/");  // where it is, whatever it says
            return {...said, dataset, slug: cased, pr: pull.num, status: pull.status, by: pull.author?.name ?? "", at: pull.createdAt, url: `${HUB}/datasets/${corpus}/discussions/${pull.num}`};
          }));
      } catch { return null; } }));
    if (lists.every(list => !list)) { made = null; return null; }  // nothing read: said, and read again at the next call
    return Object.assign(lists.flatMap(list => list ?? []), {unread: CORPORA.filter((_, i) => !lists[i])});
  })();
}
const correctionsTable = list => !list ? `<p class="small">The corrections cannot be read just now: they are pull requests on the corpus on Hugging Face${D.hf_client && !hfSigned() ? ": sign in with Hugging Face to read them" : ""}.</p>`
  : !list.length ? `<p class="small">No correction proposed here yet. <a href="#/contribute">Practice, or repair a place that may be wrong</a>.</p>`
  : scroll(`<thead><tr><th>Case</th><th>Status</th><th>What</th><th>Why</th><th>By</th></tr></thead><tbody>${list.map(c => { const [word, tone, means] = STATES[c.status === "draft" ? "open" : c.status] ?? [c.status, "", ""];
      return `<tr><td>${esc(c.case ?? c.slug)}</td>`
        + `<td>${tag(word, tone, means)} <a class="quiet" href="${esc(c.url)}" rel="noopener" aria-label="Pull request #${esc(c.pr)} on Hugging Face">#${esc(c.pr)}</a></td>`
        + `<td>${esc(c.what ?? "")}</td><td class="small wide">${esc(c.note)}</td><td>${esc(c.by)}</td></tr>`; }).join("")}</tbody>`);
async function drawCorrections() {
  const host = pick("corrections");
  if (!host) return;
  const {dataset} = host.dataset, list = await corrections();
  const shown = !list || [dataset, ...sharing(dataset)].some(d => list.unread.includes(corpusOf(d))) ? null : list.filter(c => concerns(c, dataset));  // a dataset's page needs the corpus repositories of its files read
  if (pick("corrections") === host) host.innerHTML = correctionsTable(shown);
  fit();
}

// The datasets on the same ground truth files as this one, which a correction counts for too.
const sharing = dataset => { const set = SETS[dataset], source = set.from?.dataset ?? dataset;
  return Object.keys(SETS).filter(d => d !== dataset && (SETS[d].task === "synthesis") === (set.task === "synthesis") && (d === source || SETS[d].from?.dataset === source) && SETS[d].from?.labels === set.from?.labels
    && (SETS[d].from?.images ?? ["fixed", "moving"]).some(side => (set.from?.images ?? ["fixed", "moving"]).includes(side))); };
// Whether a correction changes this dataset's ground truth: its own, or on the files it shares, those of the images it takes.
const concerns = (c, dataset) => { if (c.dataset === dataset) return true;
  if (!sharing(dataset).includes(c.dataset)) return false;
  if (SETS[c.dataset].task === SETS[dataset].task && c.what !== "labels") return true;
  const side = /^(fixed|moving)_/.exec(c.what)?.[1] ?? /\/(fixed|moving)$/.exec(c.case ?? "")?.[1];
  return /labels/.test(c.what) && (!side || (SETS[dataset].from?.images ?? ["fixed", "moving"]).includes(side)); };
// A correction of one of a dataset's cases: the case chosen (app.js draws this again in place, with the note already
// written), then the form: the case's files to take, what is wrong, the corrected file.
function correcting(dataset, part) {
  const set = SETS[dataset], name = set.cases.find(c => slug(c) === part), corrects = CORRECTS[set.task], word = NOUN[set.task];
  const chooser = `<div class="pickers"><label data-script>${word === "pair" ? "Pair" : "Case"} <select id="truth-case" data-dataset="${esc(dataset)}"><option value="">Choose one</option>${set.cases.map(c =>
      `<option value="${esc(slug(c))}"${c === name ? " selected" : ""}>${esc(c)}</option>`).join("")}</select></label></div>`;
  if (!name) return chooser + `<p class="small">In ${TASKS[set.task].toLowerCase()}, the ground truth is ${corrects.is}. Choose a ${word}, or <a href="#/dataset/${esc(dataset)}/truth/${esc(slug(set.cases[0]))}">open the first one</a>: its form comes here. `
    + `It becomes a pull request on the corpus on Hugging Face, reviewed there before anything changes. Only the test cases are corrected here.</p>`;
  const files = caseFiles(dataset, name), same = sharing(dataset), ids = typeof set.truth.labels === "object" ? Object.entries(set.truth.labels) : [];
  const take = Object.entries(CASE_FILES[set.task]).filter(([file]) => onHub(dataset) && hasFile(dataset, file)).map(([file, key]) => key.startsWith("points")
    ? `<a class="chip" href="${esc(HF(dataset).corpus + files[key])}?download=true">${file}.csv</a>` : `<button class="chip" type="button" data-save="${file}">${file}.nii.gz</button>`);
  // what the form says is wrong joins it when the link is followed (app.js)
  const wrong = new URLSearchParams({title: `${dataset}, case ${name}: the ground truth is wrong`,
    description: `Case: https://fidopt.io/#/dataset/${dataset}/truth/${slug(name)}\n\nWhat is wrong, and where:\n`});
  const drawn = onHub(dataset) ? drawable(dataset) : [];
  return chooser + `<form class="form-card" id="correction" data-dataset="${esc(dataset)}" data-case="${esc(name)}"><input type="hidden" name="helped"><input type="hidden" name="severity"><input type="hidden" name="at">
      <div class="actions" data-script>${drawn.map((kind, i) => `<button class="btn${i ? "" : " primary"}" type="button" data-retouch="${kind}">Draw ${esc(DRAWN_BY[kind])} here</button>`).join("")}${onHub(dataset) ? `<a ${viewAttrs(dataset, name)}>Look at the ${word}</a>` : ""}</div>
      <details class="more"${drawn.length ? "" : " open"}><summary>Corrected in another tool (3D Slicer, ITK-SNAP)</summary><div class="read">
        <fieldset><legend>1. Take the ${word}'s files</legend><div class="chips">${take.join("") || "Its terms keep them off Hugging Face: fidopt builds them on your computer."}</div>
          ${set.channels?.length > 1 ? `<p class="small">The image is its ${sequence(set.channels).toUpperCase()} alone.</p>` : ""}${ids.length ? `<p class="small">Labels: ${ids.map(([id, text]) => `<b>${esc(id)}</b>&nbsp;${esc(text)}`).join(" · ")}</p>` : ""}</fieldset>
        <fieldset><legend>2. Give the corrected one</legend>${Object.entries(corrects.kinds).filter(([kind]) => hasFile(dataset, kind)).map(([kind, text], i) =>
          `<label class="choice"><input type="radio" name="kind" value="${kind}"${i ? "" : " checked"}> <span>${esc(text)}</span></label>`).join("")}
          <input type="file" name="file" aria-label="The corrected file" accept=".nii,.nii.gz,.gz,.zip,.csv" multiple required></fieldset></div></details>
      <label>What is wrong, and where <textarea name="note" required rows="3" placeholder="For example: the label misses the lower half of the mass beside the right kidney."></textarea></label>
      ${same.length ? `<p class="small">The ground truth is shared with ${series(same.map(d => setLink(d)))}: a correction counts for each.</p>` : ""}
      <div class="small" id="correction-check" role="status"></div>
      ${sendArea(dataset)}
      <div class="small" id="correction-state" role="status"></div>
      <p class="small">No corrected file? <a id="correction-say" href="${HUB}/datasets/${corpusOf(dataset)}/discussions/new?${esc(wrong)}" target="_blank" rel="noopener">Say it in a discussion</a>, with a Hugging Face account: what you wrote goes with you. Or <a href="mailto:info@fideus.io">write to us</a>.</p></form>`;
}

// A file made here handed to the reader's downloads.
function download(blob, name) {
  const url = URL.createObjectURL(blob);
  Object.assign(document.createElement("a"), {href: url, download: name}).click();
  setTimeout(() => URL.revokeObjectURL(url), 6e4);
}
// A file of the case, whole, from its store on Hugging Face to a .nii.gz.
const BROWSER_MOST = 2 ** 29;  // voxels: past it, a tab has not the memory
async function readWhole(dataset, pair, file, channels = SETS[dataset].channels) {
  const {corpus} = HF(dataset), path = caseFiles(dataset, pair)[CASE_FILES[SETS[dataset].task][file]], found = await pyramid(corpus, path);
  if (found?.voxels > BROWSER_MOST) throw new Error("the image is too large for a browser: fidopt.corpus.store.read reads it in Python (docs.fidopt.io/review)");
  return readStore(corpus, path, /labels/.test(file) ? [] : channels, WHOLE);
}
const gzipped = image => new Response(nifti(image).stream().pipeThrough(new CompressionStream("gzip"))).blob();
async function saveCaseFile(button) {
  const {dataset, case: pair} = button.closest("form").dataset, state = pick("correction-check"), file = button.dataset.save;
  button.disabled = true;
  state.textContent = `Reading ${file} from Hugging Face…`;
  try {
    const image = await readWhole(dataset, pair, file);
    if (image) download(await gzipped(image), `${slug(pair)}_${file}.nii.gz`);
    state.textContent = image ? "" : `This case has no ${file} on Hugging Face.`;
  } catch (error) { state.textContent = `Not read: ${failed(error)}.`; }
  button.disabled = false;
}

// A NIfTI file a reader made, as readStore gives an image (`n`: 2 or 3 dimensions).
async function readMade(file, n) {
  await library();
  const {hdr, img} = await niivue.NVImage.loadFromFile({file, name: file.name}), sign = [-1, -1, 1];  // RAS to LPS
  const dims = Array.from(hdr.dims).slice(1, n + 1), column = c => dims.map((_, r) => sign[r] * hdr.affine[r][c]), spacing = dims.map((_, c) => Math.hypot(...column(c)));
  return {data: img, dims, spacing, origin: column(3), direction: Array.from({length: n * n}, (_, i) => column(i % n)[Math.floor(i / n)] / spacing[i % n])};
}
// Are two images on the same voxels, in whatever order their axes are written: the same corners, as many voxels.
function sameVoxels(a, b) {
  const n = a.dims.length, corners = ({dims, spacing, origin, direction}) => Array.from({length: 2 ** n}, (_, k) =>
    origin.map((o, r) => dims.reduce((sum, d, c) => sum + (k >> c & 1) * (d - 1) * spacing[c] * direction[r * n + c], o)));
  const near = 0.05 * Math.min(...b.spacing), theirs = corners(b);
  return a.data.length === b.data.length && corners(a).every(p => theirs.some(q => p.every((v, i) => Math.abs(v - q[i]) < near)));
}
// The values of an image on the same voxels as a grid (sameVoxels), in that grid's order: one step an axis, forward or back.
function inOrder(grid, image) {
  const n = grid.dims.length, [nx, ny, nz = 1] = grid.dims, place = index => toIndex(image, grid.origin.map((o, r) => o + index.reduce((sum, v, c) => sum + grid.direction[r * n + c] * grid.spacing[c] * v, 0)))
    .reduceRight((at, v, c) => at * image.dims[c] + Math.round(v), 0);
  const first = place(grid.dims.map(() => 0)), [sx, sy, sz = 0] = grid.dims.map((d, c) => d > 1 ? place(grid.dims.map((_, a) => +(a === c))) - first : 0);
  const out = new image.data.constructor(image.data.length);
  for (let k = 0, i = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let x = 0, at = first + j * sy + k * sz; x < nx; x++, at += sx) out[i++] = image.data[at];
  return out;
}
// What a corrected file is, read before it is sent: {wrong}, why it cannot be, or {said}, what it changes.
async function checked(dataset, pair, kind, files, drawn) {
  const set = SETS[dataset], n = set.dimension ?? 3;
  if (kind === "landmarks") {
    const sides = ["fixed", "moving"].map(side => files.find(f => f.name.toLowerCase().includes(side)));
    if (files.length !== 2 || sides.includes(undefined)) return {wrong: "choose the two files together, fixed_landmarks.csv and moving_landmarks.csv"};
    const rows = await Promise.all(sides.map(async f => (await f.text()).trim().split(/\r?\n/).map(line => line.split(",").map(v => v.trim()))));
    for (const [i, side] of rows.entries()) {
      const bad = side.findIndex(row => row.length !== n || row.some(v => !v || isNaN(v) && v.toLowerCase() !== "nan"));
      if (bad >= 0) return {wrong: `${sides[i].name}, row ${bad + 1}: a row is ${n === 3 ? "x,y,z" : "x,y"}, numbers alone, with no header`};
    }
    return rows[0].length === rows[1].length ? {said: `${rows[0].length} points in each image.`} : {wrong: `the fixed image has ${rows[0].length} points, the moving one ${rows[1].length}: a row is the same point in both`};
  }
  const [file] = files;
  if (files.length !== 1) return {wrong: "choose one file"};
  if (/\.zip$/i.test(file.name)) return {said: "A zipped store is not read here; its reviewer reads it."};
  if (!/\.nii(\.gz)?$/i.test(file.name)) return {wrong: "save it as a .nii.gz file"};
  let made;
  try { made = await readMade(file, n); } catch { return {wrong: `${file.name} cannot be read as a NIfTI image`}; }
  const now = await readWhole(dataset, pair, kind === "mask" ? "target" : kind);
  if (!now) return {said: ""};
  if (!sameVoxels(made, now)) return {wrong: `its grid is not that of the file it replaces: ${made.dims.join(" × ")} pixels against ${now.dims.join(" × ")}${made.dims.join() === now.dims.join() ? ", placed or spaced otherwise" : ""}. In 3D Slicer, export the segmentation with the image as its reference volume`};
  if (!/labels/.test(kind)) return {said: ""};
  const names = typeof set.truth.labels === "object" ? set.truth.labels : {}, data = inOrder(now, made), known = new Set([0, ...Object.keys(names).map(Number)]);
  const between = data.find(v => !Number.isInteger(v));
  if (between !== undefined) return {wrong: `it holds ${between}, between two labels: it was interpolated. Resample a label map with the nearest neighbor`};
  const changes = new Map();  // by structure, its voxels before and after
  let differ = 0;
  for (const v of now.data) known.add(v);
  for (let i = 0; i < data.length; i++) if (data[i] !== now.data[i]) {
    differ++;
    for (const [v, k] of [[now.data[i], 0], [data[i], 1]]) if (v) { if (!changes.has(v)) changes.set(v, [0, 0]); changes.get(v)[k]++; }
  }
  const odd = [...changes.keys()].filter(v => !known.has(v));
  if (odd.length) return {wrong: `it holds ${series(odd.slice(0, 5).map(String))}, which ${odd.length > 1 ? "are no labels" : "is no label"} of this dataset (its label ids are above)`};
  if (!differ) return {wrong: "it is the current ground truth: no pixel differs"};
  const many = v => v.toLocaleString("en"), told = [...changes].sort((a, b) => b[1][0] + b[1][1] - a[1][0] - a[1][1]).map(([v, [lost, won]]) => `${names[v] ?? v} (${[won && `+${many(won)}`, lost && `−${many(lost)}`].filter(Boolean).join(", ")})`);
  const found = `${many(differ)} pixel${differ > 1 ? "s" : ""}: ${series(told)}`;
  return {changes: found, said: `It changes ${found}.${changes.size > 1 && !drawn ? " If you did not mean to change one of these structures, your tool renumbered the labels: 3D Slicer does when a segment is deleted." : ""}`};
}
// The file checked as soon as it is chosen, and said; `form.checking`: what it found, which the sending waits for.
function checkCorrection(form) {
  const files = [...form.elements.file.files], state = pick("correction-check");
  pick("correction-state").textContent = "";  // what was said of the former file
  if (!files.length) { form.checking = null; state.textContent = ""; return; }
  state.textContent = "Reading your file…";
  const mine = form.checking = checked(form.dataset.dataset, form.dataset.case, form.elements.kind.value, files, !!form.elements.at.value)
    .catch(error => ({said: `Your file was not checked: ${failed(error)}.`}));
  mine.then(({wrong, said}) => { if (form.checking === mine) state.innerHTML = wrong ? `${tag("to fix", "bad")} ${esc(files.length > 1 ? "Your files" : files[0].name)}: ${esc(wrong)}.` : esc(said)
    + (form.elements.at.value ? ` <a download="${esc(files[0].name)}" href="${URL.createObjectURL(files[0])}">Save what you drew, .nii.gz</a>` : ""); });
}

// A corrected file sent: its pull request opened, or, without the sign-in, the way to open it by hand.
async function sendCorrection(form) {
  const state = pick("correction-state"), {dataset, case: pair} = form.dataset, kind = form.elements.kind.value;
  const replaces = caseFiles(dataset, pair)[CASE_FILES[SETS[dataset].task][kind]];  // the corpus's file it corrects
  const said = {dataset, case: pair, what: kind, ...(replaces ? {replaces} : {}), ...Object.fromEntries(["helped", "severity"].map(name => [name, form.elements[name].value]).filter(([, value]) => value)), note: form.elements.note.value};
  const files = Object.fromEntries([...form.elements.file.files].map(file => [packaged(file.name), file]));
  checkCorrection(form);  // again: the file may have been corrected under the same name, which the browser does not say
  const {wrong, changes} = await form.checking ?? {};
  if (wrong) { state.textContent = "Not sent: the file is to fix first."; return; }
  if (!D.hf_client) { state.innerHTML = byHand(said, files, changes); return; }
  if (!hfSigned()) { hfSaid = "Your sign-in with Hugging Face has expired: sign in again."; return drawSend(); }
  if (form.dataset.sending) return;  // one pull request a correction, however often it is pressed
  form.dataset.sending = "1";
  state.textContent = "Opening the pull request…";
  try {
    const done = opened(await openCorrection(said, files, changes)) + ` It earns you ${worth(said.severity)} points then.${places().length ? ` <button class="chip" type="button" data-play="real">Take another place</button>` : ""}`;
    await dropDraft(dataset, pair);
    form.reset();
    checkCorrection(form);
    state.innerHTML = done;  // after the check, which clears what was said of the former file
    drawCorrections();
  } catch (error) { state.textContent = `Not opened: ${failed(error)}.`; }
  delete form.dataset.sending;
}
