// Contributing: the page for it, FidLab's published experiments, and a dataset's ground truth with its corrections.
//   #/contribute                     the ways in, how what is brought becomes ranked, FidLab
//   #/dataset/NAME/truth[/CASE]      the ground truth's versions, and a correction of a case as a pull request on the
//                                    corpus on Hugging Face
// The one page for contributing (#/contribute): the ways in; how what is brought becomes ranked; FidLab; where the
// details are. A method or a dataset comes as a pull request on Hugging Face: a method on its task's apps repository, a
// dataset on the corpus repository of its licence; the documentation says how to open one (BRING).
const DOCS = (page, part = "") => `${LINKS.docs}${page}.html${part && `#${part}`}`;
const BRING = {method: DOCS("add-method"), dataset: DOCS("add-dataset", "on-hugging-face")};
const WAYS = [["Bring a method", "Its port to a KonfAI app at a fixed version, giving what its authors' code gives: a pull request on the apps repository of its task on Hugging Face, with its licence and its paper.",
    `<a class="btn primary" href="${BRING.method}" rel="noopener">Open a pull request</a>`],
  ["Bring a dataset", "Images anyone can get, with what checks a result and a licence that lets others use it: a pull request on the corpus on Hugging Face.",
    `<a class="btn primary" href="${BRING.dataset}" rel="noopener">Open a pull request</a>`],
  ["Audit a ground truth", "Where a dataset's ground truth is wrong, say so and send the corrected file: at the bottom of the dataset's page.",
    `<a class="btn" href="#/contribute/audit">Ground truths to audit</a>`]];
// The ground truths to audit, on #/contribute: the datasets of a challenge (its organisers' results published beside
// it). Every other dataset's page ends with its ground truth too.
function audits() {
  const list = Object.keys(SETS).filter(d => SETS[d].leaderboards).sort((a, b) => SETS[a].title.localeCompare(SETS[b].title));
  return !list.length ? `<p class="small">No dataset to audit yet.</p>` : scroll(`<thead><tr><th>Dataset</th><th>Task</th><th>Ground truth</th><th></th></tr></thead><tbody>${list.map(d => {
    const v = SETS[d].truth.versions?.at(-1);
    return `<tr><td class="name">${setLink(d)}${tag("challenge")}</td><td>${TASKS[SETS[d].task]}</td><td class="small">${v ? `version of ${esc(v.date ?? "")}` : "as released"}</td>`
      + `<td><a class="chip" href="#/dataset/${esc(d)}/truth">Audit it</a></td></tr>`; }).join("")}</tbody>`);
}
const WALLS = ["a protocol frozen before any result", "a noise floor its gains must clear", "independent reviews", "a sandbox without the ground truth",
  "a person at the gates", "the hidden test cases, read once"];
pages.contribute = (name, part) => name === "fidlab" && part ? experimentPage(part) : banner("", "Contribute", "Bring a method or a dataset, or audit the ground truth that results are checked against: under the same rules for everyone.")
  + `<div class="wrap contribute"><section><div class="ways three">${WAYS.map(([title, what, go]) =>
      `<div><h3>${title}</h3><p>${what}</p>${go}</div>`).join("")}</div>
      <p class="small"><a href="#/contribute/details">What to send</a> with a method or a dataset, and how it is scored.</p></section>
    <section id="audit"><h2>Ground truths to audit <span class="dim">The challenges' datasets.</span></h2>${audits()}
      <p class="small">Every dataset's page ends with its ground truth. An accepted correction makes a new version of it.</p></section>
    <section><h2>From a pull request to the leaderboards <span class="dim">Everything is decided on Hugging Face, by who maintains the repository.</span></h2><div class="steps">
        <div><b>1 · Brought</b><h3>The pull request is open</h3><p>Nothing runs yet. The maintainers read what was brought: the licence of the code and the weights, what it was trained on, the annotations of a dataset.</p></div>
        <div><b>2 · Checked</b><h3>Read, then run</h3><p>A method is checked to run as every method is, without network and without the annotations. A dataset is built and shown tagged unofficial, on the research board only.</p></div>
        <div><b>3 · Accepted</b><h3>Ranked as every other</h3><p>The method is ranked; the dataset joins the official board when its licence admits it. A pull request closed unmerged says why.</p></div></div></section>
    <section id="fidlab"><div class="two"><div><h2>FidLab <span class="dim">FidLab closes the loop.</span></h2>
        <p>FidLab is an agentic research lab: an agent develops, tunes and reproduces methods under walls it cannot cross. fidopt judges its methods like any other: a pull request adds one, and fidopt runs it on the same test cases and ranks it by the same rules.</p></div>
      <div><h3>The walls</h3>${list(WALLS.map(w => w[0].toUpperCase() + w.slice(1) + "."))}</div></div>
      <h3>What it published</h3>${experimentsTable()}</section>
    <section id="details"><h2>The details <span class="dim">In the documentation.</span></h2>${list([
      `<a href="${DOCS("add-method")}" rel="noopener">Add a method</a>: the KonfAI app, what its <code>app.json</code> says, the checks before a run.`,
      `<a href="${DOCS("add-dataset")}" rel="noopener">Add a dataset</a>: the descriptor, the licence, the test cases.`,
      `<a href="${DOCS("review")}" rel="noopener">Correct a reference</a>: what a correction holds, and how it is accepted.`,
      `<a href="${DOCS("protocol")}" rel="noopener">The protocol</a> and <a href="${DOCS("results-format")}" rel="noopener">the results' format</a>.`])}</section></div>`;
// FidLab's published experiments (site.py reads them at the latest revision of FidLab's repositories): a table on
// #/contribute, and a page for each, #/contribute/fidlab/NAME. Each answer in a word, with what the word means.
const LEVERS = {tune: "the settings of an existing method, chosen on the development cases", develop: "a method made on the development cases",
  reproduce: "a paper's method, made again from its text and held to its claim", rebuild: "a paper's method, made again from its text and held to its authors' code"};
const DECIDED = {better: ["better", "good", "The decision rule confirmed the pick on the development cases."],
  "not better": ["not better", "warn", "The decision rule refused the pick: a null result, reported as much as the rest."],
  none: ["none", "", "No candidate reached the decision rule."]};
const tested = e => !e.test.read ? ["not read", "", "The hidden test cases were not read: nothing was picked, or a person chose to record the result only."]
  : e.test.verdict === "confirmed" ? ["confirmed", "good", "The hidden test cases, read once, confirm the pick."]
  : ["not confirmed", "warn", "The hidden test cases, read once, do not confirm the pick."];
const OUTCOMES = {holds: ["good", "Reproduced (parity with the code or the paper reached), and the decision rule confirms the claimed gain on the hidden test cases."],
  "does not hold": ["warn", "Reproduced, but the decision rule refuses the claimed gain."],
  "not reproducible": ["warn", "No parity within the budget of versions: what the text leaves out is listed."],
  "matches the code": ["good", "Made again from the paper alone, it gives what the authors' code gives."],
  "differs from the code": ["warn", "Made again from the paper alone, it does not give what the authors' code gives: the largest gaps are listed."]};
const worded = ([word, tone, means]) => tag(word, `${tone} lead`, means);
const decided = e => DECIDED[e.decision.verdict] ?? [e.decision.verdict, "", ""];
const outcome = r => [r.outcome, ...(OUTCOMES[r.outcome] ?? ["", ""])];
const experimentLink = e => `<a href="#/contribute/fidlab/${esc(e.experiment)}">${esc(e.question)}</a>`;
const experimentsTable = () => !FIDLAB.length ? `<p class="small">Nothing is published yet. Each experiment FidLab publishes will be listed here, with its question, its answer and how it was held.</p>`
  : scroll(`<thead><tr><th>Published</th><th>Lever</th><th>Question</th><th>Decision</th><th>Hidden test</th><th>Reproduction</th></tr></thead><tbody>${FIDLAB.map(e =>
    `<tr><td class="small">${esc(e.published?.slice(0, 10))}</td><td>${esc(e.lever)}</td><td class="wide">${experimentLink(e)}</td>`
    + `<td>${worded(decided(e))}</td><td>${worded(tested(e))}</td><td>${e.reproduction ? worded(outcome(e.reproduction)) : ""}</td></tr>`).join("")}</tbody>`)
  + `<p class="small">Decision: <b>better</b>, the decision rule confirmed the pick on the development cases; <b>not better</b>, it refused it; <b>none</b>, no candidate reached it. `
  + `The hidden test cases are read once, at the end, and confirm the pick or not.</p>`;
// A measure as the site shows it, one it does not know as it comes.
const measureName = (k, d) => METRIC[k] ? esc(label(k, d)) : esc(k);
const valued = (k, v) => v == null ? "" : METRIC[k] ? shown(k, v) : esc(v);
const dated = at => esc(String(at ?? "").replace("T", " ").slice(0, 16));
function experimentPage(name) {
  const e = FIDLAB.find(x => x.experiment === name);
  if (!e) return pages.missing();
  const d = e.decision, test = tested(e), r = e.reproduction, w = e.walls, means = e.test.means ?? {};
  const own = METHODS[e.app_repo] && e.app_repo, [repo, folder] = (e.app_repo ?? "").split(":");
  const named = m => METHODS[base(m)] ? methodLink(m) : `<code>${esc(m)}</code>`, sets = e.datasets.map(x => SETS[x] ? setLink(x) : esc(x));
  const rows = [...new Set([...Object.keys(e.dev ?? {}), ...Object.keys(means)])].flatMap(x => {
    const dev = e.dev?.[x] ?? {}, held = means[x] ?? {};
    return [...new Set([dev.pick, dev.reference, held.pick, held.reference].flatMap(v => Object.keys(v ?? {})))].map(k =>
      `<tr><td class="name">${SETS[x] ? setLink(x) : esc(x)}</td><td>${measureName(k, x)}</td><td class="n">${esc(dev.cases ?? "")}</td>`
      + [dev.pick, dev.reference, held.pick, held.reference].map(v => `<td class="n">${valued(k, v?.[k])}</td>`).join("") + `</tr>`); });
  const grid = e.fidelity?.points ?? [], counts = e.fidelity?.counts ?? r?.fidelity ?? {};
  return banner(`<a href="#/contribute">Contribute</a> · <a href="#/contribute/fidlab">FidLab</a>`, esc(e.question),
      `A ${esc(e.lever)}: ${esc(LEVERS[e.lever] ?? e.lever)}. ${esc(decided(e)[2])} ${esc(test[2])}`,
      `<div class="chips"><span>${esc(e.lever)}</span>${e.task ? `<span>${esc(TASKS[e.task] ?? e.task)}</span>` : ""}${e.published ? `<span>published <b>${esc(e.published.slice(0, 10))}</b></span>` : ""}${sets.map(x => `<span>${x}</span>`).join("")}</div>`)
    + `<div class="wrap contribute">
    <section><h2>The answer <span class="dim">Decided on the development cases, then held to the hidden test cases.</span></h2>${facts([
      ["Decision", `${worded(decided(e))} <span class="small">${esc(decided(e)[2])}</span>`], ["Hidden test", `${worded(test)} <span class="small">${esc(test[2])}</span>`],
      [d.verdict === "better" ? "Pick" : "Best candidate", d.pick && `<code>${esc(d.pick)}</code>`], ["Reference", named(e.reference)], ["Measure", typeof d.measure === "string" ? measureName(d.measure, e.datasets[0])
        : d.measure && Object.entries(d.measure).map(([x, k]) => `${esc(SETS[x]?.title ?? x)}: ${measureName(k, x)}`).join("<br>")],
      ["P(better)", d.p_better != null && esc(num(d.p_better, 2))],
      ["Gain", d.gain != null && `${esc(num(d.gain, 2))} <span class="small">in units of the noise floor; above 0 is better</span>`]])}
      ${rows.length ? scroll(`<thead><tr><th>Dataset</th><th>Measure</th><th class="n">Cases</th><th class="n">Development: pick</th><th class="n">Reference</th>`
        + `<th class="n">Test: pick</th><th class="n">Reference</th></tr></thead><tbody>${rows.join("")}</tbody>`) : ""}</section>
    <section><h2>How it was held <span class="dim">The protocol was frozen before any result; the walls are those of its runs.</span></h2>${facts([
      ["Protocol frozen", e.protocol?.frozen ? dated(e.protocol.frozen) : "date unknown"], ["At FidLab's commit", e.protocol?.commit && `<code>${esc(e.protocol.commit.slice(0, 12))}</code>`],
      ["Walls", w.walls_up ? "Every wall was up before each run." : (w.walls_up === false ? "" : "Not checked: these runs predate the check. ")
        + ((w.down ?? []).length ? `Down: ${esc(w.down.join(", "))}.` : w.walls_up === false ? "Some were down." : "")],
      ["Reviews not run as planned", (w.reviews_replaced ?? []).length ? w.reviews_replaced.map(esc).join("<br>") : "None"],
      ["Runner refusals", esc(w.refusals ?? 0)], ["Runs", esc((w.runs ?? []).length)]])}</section>
    <section><h2>The app</h2>${!e.app ? `<p class="small">This experiment made no app.</p>`
      : !e.app_repo ? `<p>${esc(e.app.split(":").pop())}: made, and not published, no version of it having passed the decision rule.</p>`
      : `<p>${own ? `${methodLink(own)}: admitted to fidopt, run on the test cases and ranked here like any other method.`
        : `<a href="https://huggingface.co/${esc(repo)}/tree/${esc(e.revision)}/${esc(folder)}" rel="noopener">${esc(e.app_repo)}</a> on Hugging Face: not on fidopt's boards; a pull request to fidopt admits it.`}</p>`
        + (e.app_digest ? `<p class="small">The bundle the runner scored: sha256 <code class="digest">${esc(e.app_digest)}</code>.</p>` : "")}</section>
    ${r ? `<section><h2>The reproduction <span class="dim">${esc(r.held_to === "code" ? "Held to the authors' code." : "Held to the paper's claim.")}</span></h2>
      <p>${worded(outcome(r))} ${esc(outcome(r)[2])}</p>${facts([["Paper", r.paper && links([r.paper])],
        ["Parity", r.parity && `${r.parity.matches ? "reached" : "not reached"}${r.parity.versions ? `, in ${esc(r.parity.versions)} version${r.parity.versions === 1 ? "" : "s"}` : ""}`],
        ["Fidelity", Object.entries(counts).filter(([k]) => k !== "points").map(([k, n]) => `${esc(n)} ${esc(k)}`).join(", ")]])}
      ${Object.keys(r.parity?.datasets ?? {}).length ? scroll(`<thead><tr><th>Dataset</th><th>Parity</th><th>Measure</th><th>Tolerance</th></tr></thead><tbody>${Object.entries(r.parity.datasets).map(([x, p]) =>
        `<tr><td class="name">${SETS[x] ? setLink(x) : esc(x)}</td><td>${p.matches ? tag("matches", "good lead") : tag("does not match", "warn lead")}</td><td>${esc(p.measure ?? "")}</td><td class="small wide">${esc(p.tolerance ?? "")}</td></tr>`).join("")}</tbody>`) : ""}
      ${(r.missing ?? []).length ? `<h3>${r.held_to === "code" ? "The largest gaps" : "What the text leaves out"}</h3>${list(r.missing.map(esc))}` : ""}
      ${grid.length ? `<h3>The fidelity grid <span class="dim">Each point of the paper, as the method made again holds it.</span></h3>`
        + scroll(`<thead><tr><th>Point</th><th>Stage</th><th>Verdict</th><th>Where the paper says it</th><th>Note</th></tr></thead><tbody>${grid.map(x =>
          `<tr><td class="name">${esc(x.id)}</td><td>${esc(x.stage)}</td><td>${tag(x.verdict, `${{faithful: "good", missing: "warn"}[x.verdict] ?? ""} lead`)}</td><td class="small">${esc(x.where)}</td><td class="small wide">${esc(x.note)}</td></tr>`).join("")}</tbody>`)
        + `<p class="small"><b>Faithful</b>: the code does what the paper says. <b>Declared</b>: the code decides a point the paper leaves open, or departs from it, and says so. <b>Missing</b>: the code departs from the paper without saying so, or does not do it.</p>` : ""}
      ${fold("What a reproduction's outcome means", list([...Object.entries(OUTCOMES)].map(([k, [, means]]) => `<b>${esc(k)}</b>: ${esc(means)}`))
        + `<p class="small">Held to the paper's claim, a reproduction holds, does not hold, or is not reproducible; held to the authors' code with no claim tested, it matches the code or differs from it.</p>`)}</section>` : ""}
    ${e.markdown ? `<section><h2>The report <span class="dim">As the experiment wrote it.</span></h2><div class="prose" id="report"><pre>${esc(e.markdown.replace(/^# .*\n+/, ""))}</pre></div></section>` : ""}</div>`;
}
const slug = name => name.replaceAll("/", "__");  // a case's name in an address
const spaced = name => esc(name.replaceAll("_", " "));
// A dataset's ground truth, at the bottom of its page (#/dataset/NAME/truth[/CASE]): its versions and the one the
// leaderboard ranks, a correction to send, and the corrections proposed.
function truthSection(name, part) {
  const {truth} = SETS[name];
  const what = [truth.labels_about ?? (typeof truth.labels === "string" ? truth.labels : ""), truth.landmarks, truth.target].filter(Boolean).join(" ");
  return `<section id="truth"><h2>The ground truth <span class="dim">What results are checked against, its versions, and where it may be wrong.</span></h2>`
    + `<p>${grades(name)} ${esc(what)}</p>${versionsOf(name)}`
    + `<h3>Correct a case <span class="dim">Say where it is wrong and send the corrected file.</span></h3><div id="correcting">${correcting(name, part)}</div>`
    + `<h3>Corrections proposed <span class="dim">Pull requests on the corpus on Hugging Face: open, accepted, or not accepted.</span></h3><div id="corrections" data-dataset="${esc(name)}" data-case=""><p class="small">The interactive view reads them from Hugging Face.</p></div></section>`;
}
// The versions of a dataset's ground truth (PROTOCOL.md, "The ground truth's versions"), the newest first: each a UUIDv7, with what
// changed and the corrections it took; the leaderboard ranks the newest some method has been scored on.
function versionsOf(name) {
  const {versions = [], ranked} = SETS[name].truth, current = versions.at(-1)?.id;
  if (!versions.length) return `<p class="small">One version so far: the ground truth as its provider released it.</p>`;
  const pr = url => /^https:\/\/huggingface\.co\//.test(url) ? `<a href="${esc(url)}" rel="noopener">#${esc(url.split("/").pop())}</a>` : esc(url);
  return scroll(`<thead><tr><th>Version</th><th>Date</th><th>What changed</th><th>Corrections</th><th></th></tr></thead><tbody>${versions.toReversed().map(v =>
      `<tr><td><code>${esc(v.id)}</code></td><td class="small">${esc(v.date ?? "")}</td><td class="small wide">${esc(v.what ?? "")}</td><td>${(v.corrections ?? []).map(pr).join(" ")}</td>`
      + `<td>${v.id === current ? tag("current") : ""}${v.id === ranked ? tag("ranked", "good", "The version the leaderboard ranks") : ""}</td></tr>`).join("")}</tbody>`)
    + (ranked && ranked !== current ? `<p class="small">The leaderboard ranks an older version: no method has been scored on the current one yet. It moves once they are.</p>` : "");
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

// A correction is a pull request on the corpus's dataset on Hugging Face, opened by the reader under their own account:
// one commit that adds corrections/<dataset>/<case>/<id>/, the correction and its correction.json (corrections.py reads
// them). The maintainers review it there; merged, it is accepted and the corpus versions the new reference.
const HUB = "https://huggingface.co", CORPORA = ["fideus-labs/fidopt", "fideus-labs/fidopt-restrictive"];
// A dataset's corpus repository, that of its licence: a correction of a dataset under non-commercial terms never goes to the open one
const corpusOf = dataset => CORPORA[(SETS[dataset]?.use ?? "open") === "open" ? 0 : 1];  // ask: with the non-commercial
// @huggingface/hub, its browser build at a fixed version: the sign-in (OAuth with PKCE) and the commit. A test hands
// its own in its place.
let loadHub = () => import("/npm/-huggingface/hub-2.17.10/esm.js");
// Hugging Face's OAuth scopes (huggingface.co/docs/hub/oauth): write-discussions opens a pull request, read-repos lets it
// open one on the corpus and read its pull requests where the corpus asks for an account, profile names the reader.
const SCOPES = "openid profile read-repos write-discussions";
// The reader signed in with Hugging Face, for the app whose client id the build names (site.py): the token, held in
// this tab only and sent to huggingface.co alone.
const HF_SIGNED = "fidopt-hf-signed";
let hfHeld = null, hfSaid = "";  // hfSaid: why the last sign-in did not complete
const hfSigned = () => { if (!hfHeld) try { hfHeld = JSON.parse(sessionStorage.getItem(HF_SIGNED)); } catch {} return hfHeld?.until > Date.now() ? hfHeld : null; };
const failed = error => String(error?.message ?? error).slice(0, 200);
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
// Where a correction goes, under its form: its button (`button`, its id; `words`) once the reader is signed in with
// Hugging Face, or the sign-in; without the app's client id, `alone`, or the way to open the pull request by hand.
function sendArea(button, words, alone = "") {
  const who = hfSigned();
  return `<div id="hf-send" data-button="${esc(button)}" data-words="${esc(words)}"><div class="actions">`
    + (!D.hf_client ? alone || `<button class="btn primary" type="submit" id="${esc(button)}">Show how to open it on Hugging Face</button>`
      : who ? `<button class="btn primary" type="submit" id="${esc(button)}">${esc(words)} as ${esc(who.name)}</button><button class="chip" type="button" id="hf-sign-out">Sign out of Hugging Face</button>`
      : `<button class="btn primary" type="button" id="hf-sign-in">Sign in with Hugging Face</button>`)
    + `</div><p class="small">${hfSaid ? `${esc(hfSaid)} ` : ""}${!D.hf_client && alone ? "" : `It goes to the corpus repository of the dataset's licence on Hugging Face, ${CORPORA.map(c => `<a href="${HUB}/datasets/${c}" rel="noopener">${c}</a>`).join(" or ")}, as a pull request under your account. `
    + `The maintainers review it there; no score changes before they accept it.`}</p></div>`;
}
function drawSend() {
  const host = pick("hf-send");
  if (host) host.outerHTML = sendArea(host.dataset.button, host.dataset.words);
}

// A correction as its pull request: the folder it adds, its correction.json, its title and its description. `said`:
// the dataset, the case, the structure, the kind, the reader's note;
// `files`: {name: bytes} beside correction.json; `by`: the reader's name on Hugging Face.
const KINDS = {file: "a corrected file"};
const plainName = text => String(text ?? "").replace(/[^\w.-]+/g, "_").replace(/^[._]+/, "").slice(0, 100);  // no path, no hidden file
function correction(said, files, by, at = new Date()) {
  const folder = `corrections/${said.dataset}/${slug(said.case)}/${at.toISOString().replace(/\D/g, "").slice(0, 14)}-${plainName(by) || "reader"}`;
  const facts = {...said, by, files: Object.keys(files)}, json = JSON.stringify(facts, null, 1) + "\n";
  const quiet = text => String(text ?? "").replaceAll("@", "@​");  // what a reader wrote notifies nobody
  const title = `Correct the reference of ${said.dataset}, case ${said.case}${said.structure ? ` (${String(said.structure).replaceAll("_", " ")})` : ""}`;
  const description = ["A correction of a reference, proposed on fidopt.io. The corpus's maintainers review it here; no score changes before they merge it.", "",
    `- Dataset: ${said.dataset}`, `- Case: [${said.case}](https://fidopt.io/#/dataset/${said.dataset}/truth/${slug(said.case)})`,
    ...(said.structure ? [`- Structure: ${said.structure}`] : []), `- What: ${KINDS[said.kind]}${said.what ? ` (${said.what})` : ""}`,
    `- By: ${quiet(by)}, on Hugging Face`, `- Files: ${["correction.json", ...facts.files].map(name => `\`${folder}/${name}\``).join(", ")}`, "",
    ...quiet(said.note).split("\n").map(line => `> ${line}`)].join("\n");
  return {folder, title, description, json, files: [{path: `${folder}/correction.json`, content: new Blob([json])},
    ...Object.entries(files).map(([name, bytes]) => ({path: `${folder}/${name}`, content: new Blob([bytes])}))]};
}
// The pull request opened under the reader's account: one commit, as a pull request, never on main. Its files go by
// Git LFS rather than Xet, so that the token is sent to huggingface.co alone. Its address on Hugging Face.
async function openCorrection(said, files) {
  const who = hfSigned(), pr = correction(said, files, who.name);
  const done = await (await loadHub()).uploadFiles({repo: {type: "dataset", name: corpusOf(said.dataset)}, accessToken: who.token, files: pr.files,
    commitTitle: pr.title, commitDescription: pr.description, isPullRequest: true, useXet: false});
  made = null;  // read again
  return done?.pullRequestUrl ?? "";
}
const opened = url => `<b>Opened</b>: ${String(url).startsWith(`${HUB}/`) ? `<a href="${esc(url)}" rel="noopener">its pull request on Hugging Face</a>` : "its pull request on Hugging Face"}. `
  + "The maintainers review it there; no score changes before they accept it.";
// Without the app's client id (a local build), the reader opens the pull request on Hugging Face: what to upload, where.
// `files`: the reader's file under the name it is sent by (packaged), the one correction.json lists.
const byHand = (said, files) => { const pr = correction(said, files, "");
  return `<p>This copy of the site cannot open it for you: open it on Hugging Face. On <a href="${HUB}/datasets/${corpusOf(said.dataset)}/upload/main/${esc(pr.folder)}" rel="noopener">the corpus's upload page</a>, `
    + `upload into <code>${esc(pr.folder)}/</code> your file renamed <code>${Object.keys(files).map(esc).join("</code>, <code>")}</code>, and a <code>correction.json</code> holding this, `
    + `your name on Hugging Face in <code>by</code>, as a pull request titled “${esc(pr.title)}”:</p>${copyable(pr.json)}`; };
// The name a reader's file is sent by: its own, without a path or a hidden file's dot, never correction.json's.
const packaged = name => plainName(name) === "correction.json" ? "corrected.json" : plainName(name) || "corrected";

// The corrections on the corpus, both its repositories: their pull requests that add a correction.json under corrections/, each with what that
// file says and who opened it, read from Hugging Face (with the signed-in reader's token when there is one), the latest
// first. Null when they cannot be read.
const STATES = {open: ["open", "warn", "Its pull request waits for the maintainers' review"], draft: ["open", "warn", "Its pull request waits for the maintainers' review"],
                merged: ["accepted", "good", "Its pull request is merged: the corpus makes a new version of the ground truth"], closed: ["not accepted", "bad", "Its pull request was closed without merging, and says why"]};
// The files a diff adds, each with its added lines: {path: text}.
const added = diff => Object.fromEntries(String(diff).split(/^diff --git /m).slice(1).flatMap(part => { const path = part.match(/^\+\+\+ b\/(.+)$/m)?.[1];
  return path ? [[path, part.split("\n").filter(line => line.startsWith("+") && !line.startsWith("+++ ")).map(line => line.slice(1)).join("\n")]] : []; }));
let made = null;  // read once a visit, and again once a correction is opened
function corrections() {
  return made ??= (async () => {
    const who = hfSigned();
    const read = async address => { const reply = await fetch(address, {headers: who ? {Authorization: `Bearer ${who.token}`} : {}}); if (!reply.ok) throw new Error(reply.status); return reply.json(); };
    // each repository read on its own: one unread leaves the other's listed, and says so (`unread`)
    const lists = await Promise.all(CORPORA.map(async corpus => { try {
        const api = `${HUB}/api/datasets/${corpus}/discussions`;
        // every page of pull requests (fifty a page), so that none is left out; a page that brings none
        // new ends the reading. ponytail: each read again for its diff; an index of the corrections once they are many
        const pulls = new Map();
        for (let p = 0; ; p++) {
          const {discussions = [], count = 0} = await read(`${api}?type=pull_request&p=${p}`), before = pulls.size;
          for (const pull of discussions) pulls.set(pull.num, pull);
          if (pulls.size === before || pulls.size >= count) break;
        }
        // one pull request whose diff cannot be read is left out; it hides none of the others
        return (await Promise.allSettled([...pulls.values()].map(async pull => Object.entries(added((await read(`${api}/${pull.num}?diff=1`)).diff ?? ""))
          .filter(([path]) => /^corrections\/[^/]+\/[^/]+\/[^/]+\/correction\.json$/.test(path)).map(([path, text]) => {
            let said = {};
            try { said = JSON.parse(text); } catch {}
            const [, dataset, cased] = path.split("/");  // where it is, whatever it says
            return {...said, dataset, slug: cased, pr: pull.num, status: pull.status, by: pull.author?.name ?? "", at: pull.createdAt, url: `${HUB}/datasets/${corpus}/discussions/${pull.num}`};
          })))).flatMap(read => read.status === "fulfilled" ? read.value : []);
      } catch { return null; } }));
    if (lists.every(list => !list)) { made = null; return null; }  // nothing read: said, and read again at the next call
    return Object.assign(lists.flatMap(list => list ?? []), {unread: CORPORA.filter((_, i) => !lists[i])});
  })();
}
const correctionsTable = (list, all = true) => !list ? `<p class="small">The corrections cannot be read just now: they are pull requests on the corpus on Hugging Face${D.hf_client && !hfSigned() ? ": sign in with Hugging Face to read them" : ""}.</p>`
  : !list.length ? `<p class="small">No correction proposed here yet.</p>`
  : scroll(`<thead><tr>${all ? "<th>Dataset</th>" : ""}<th>Case</th><th>Status</th><th>What</th><th>Why</th><th>By</th></tr></thead><tbody>${list.map(c => { const [word, tone, means] = STATES[c.status] ?? [c.status, "", ""];
      return `<tr>${all ? `<td class="name">${SETS[c.dataset] ? setLink(c.dataset) : esc(c.dataset)}</td>` : ""}<td>${esc(c.case ?? c.slug)}${c.structure ? ` <span class="dim">${spaced(String(c.structure))}</span>` : ""}</td>`
        + `<td>${tag(word, tone, means)} <a class="quiet" href="${esc(c.url)}" rel="noopener" aria-label="Pull request #${esc(c.pr)} on Hugging Face">#${esc(c.pr)}</a></td>`
        + `<td>${esc(c.kind ?? "")}</td><td class="small wide">${esc(c.note)}</td><td>${esc(c.by)}</td></tr>`; }).join("")}</tbody>`);
async function drawCorrections() {
  const host = pick("corrections");
  if (!host) return;
  const {dataset, case: name} = host.dataset, list = await corrections();
  const unread = list?.unread ?? [];  // a dataset's page needs its own corpus repository read; the list of all, either
  const shown = !list || dataset && unread.includes(corpusOf(dataset)) ? null : list.filter(c => (!dataset || c.dataset === dataset) && (!name || c.slug === slug(name)));
  if (pick("corrections") === host) host.innerHTML = correctionsTable(shown, !dataset)
    + (shown && !dataset && unread.length ? `<p class="small">The corrections of ${unread.map(esc).join(" and ")} cannot be read just now.</p>` : "");
}

// A correction of one of a dataset's cases: the case chosen (app.js draws this again in place), then the form.
function correcting(dataset, part) {
  const set = SETS[dataset], name = set.cases.find(c => slug(c) === part), corrects = CORRECTS[set.task];
  return `<div class="pickers"><label>${NOUN[set.task] === "pair" ? "Pair" : "Case"} <select id="truth-case" data-dataset="${esc(dataset)}"><option value="">Choose one</option>${set.cases.map(c =>
      `<option value="${esc(slug(c))}"${c === name ? " selected" : ""}>${esc(c)}</option>`).join("")}</select></label></div>`
    + (!name ? `<p class="small">In ${TASKS[set.task].toLowerCase()}, the ground truth is ${corrects.is}. Choose a ${NOUN[set.task]}: the form opens here. `
        + `It becomes a pull request on the corpus on Hugging Face, reviewed there before anything changes.</p>`
      : `<form class="form-card" id="correction" data-dataset="${esc(dataset)}" data-case="${esc(name)}">
      <fieldset><legend>What you send</legend>${Object.entries(corrects.kinds).map(([kind, text], i) =>
        `<label class="choice"><input type="radio" name="kind" value="${kind}"${i ? "" : " checked"}> <span>${esc(text)}</span></label>`).join("")}</fieldset>
      <label>What is wrong, and where <textarea name="note" required rows="4" placeholder="For example: the label stops halfway through the mass beside the right kidney, between z -290 and -420 mm."></textarea></label>
      <label>The corrected file <input type="file" name="file" required> <span class="small">Made in the tool you like (3D Slicer, ITK-SNAP).</span></label>
      <p class="small"><a ${viewAttrs(dataset, name)}>Look at the case</a></p>
      ${sendArea("correction-send", "Propose the correction")}
      <div class="small" id="correction-state" role="status"></div></form>`);
}

// A corrected file sent: its pull request opened, or, without the app's client id, the way to open it by hand.
async function sendCorrection(form) {
  const state = pick("correction-state"), file = form.elements.file.files[0];
  const said = {dataset: form.dataset.dataset, case: form.dataset.case, structure: null, kind: "file", what: form.elements.kind.value, note: form.elements.note.value};
  const files = {[packaged(file.name)]: file};
  if (!D.hf_client) { state.innerHTML = byHand(said, files); return; }
  if (!hfSigned()) { hfSaid = "Your sign-in with Hugging Face has expired: sign in again."; return drawSend(); }
  if (form.dataset.sending) return;  // one pull request a correction, however often it is pressed
  form.dataset.sending = "1";
  state.textContent = "Opening the pull request…";
  try {
    state.innerHTML = opened(await openCorrection(said, files));
    form.reset();
    drawCorrections();
  } catch (error) { state.textContent = `Not opened: ${failed(error)}.`; }
  delete form.dataset.sending;
}
