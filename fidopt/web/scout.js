// KonfAI Scout's inspections: what it wrote on each result, and a reader's judgement of it. A method's page shows the
// remarks that blame its results, a dataset's those that blame its reference.
//   #/scout[/TASK]               a remark to judge, blind (neither the method nor the dataset is said before the vote)
//   #/scout/method/NAME          the same, among the remarks that blame that method's results
//   #/scout/dataset/NAME         the same, among the remarks that blame that dataset's references
//   #/reference[/DATASET/CASE]   a correction of a case's reference: what is wrong, and the corrected file, as a pull
//                                request on the corpus on Hugging Face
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
// A reader plays under a name, asked once and kept in this browser: the host's record counts their points.
// A point a remark settled (right, nothing wrong, the other side: "cannot tell" is an honest answer and earns none),
// five a correction proposed, twenty more once it is accepted (its pull request merged). A level is a count of points,
// named as readers are in a reading study; the last one is the contributors' threshold.
// The host says who a reader is. fidopt.io keeps accounts (worker.mjs, api/…): a reader signs in with Hugging Face or
// GitHub, and their answers are kept under that account. A local `fidopt site --serve` has none and keeps the name a
// reader types. `account`: not asked yet; null, a host without accounts; {} signed out; or the account signed in.
const READER = "fidopt-reader", SESSION = "fidopt-session";
let account;
const stored = name => { try { return localStorage.getItem(name) ?? ""; } catch { return ""; } };
const signed = (path, body) => fetch(path, {method: body === undefined ? "GET" : "POST", headers: {Authorization: `Bearer ${stored(SESSION)}`},
                                             body: body === undefined ? undefined : JSON.stringify(body), cache: "no-store"});
async function whoami() {
  if (account === undefined) try { const reply = await signed("api/me"); account = reply.status === 401 ? {} : reply.ok ? await reply.json() : null; } catch { account = null; }
  return account;
}
const reader = () => account ? account.name ?? "" : stored(READER);
const POINTS = {judged: 1, proposed: 5, accepted: 20, brought: 10, entered: 50};  // entered: a method or a dataset brought, once the benchmark holds it
const LEVELS = [[0, "New reader"], [10, "Reader"], [100, "Second reader"], [500, "Adjudicator"], [2000, "Reference reader"]];
const levelOf = points => LEVELS.findLast(([from]) => points >= from);
const settles = answer => !!answer && answer !== "unsure";
// A record the host keeps, one JSON line an entry: its lines, none when there is no record yet, null without a host.
async function record(path) {
  let reply;
  try { reply = await fetch(path, {cache: "no-store"}); } catch { return null; }
  if (reply.status === 404) return [];
  if (!reply.ok) return null;
  return (await reply.text()).split("\n").flatMap(line => { try { return line.trim() ? [JSON.parse(line)] : []; } catch { return []; } });
}
// The readers' board, from the host's records: each reader's remarks settled (their last answer to each), their
// corrections proposed and accepted (pull requests on Hugging Face, under their name there: corrections), their
// points; the most points first.
async function readers() {
  const made = await corrections();
  if (await whoami()) {  // an account's answers, and what it brought: one line a contributor
    try {
      const [judged, brought] = await Promise.all(["api/readers", "api/entries"].map(async path => (await fetch(path, {cache: "no-store"})).json()));
      const board = new Map(judged.map(r => [r.account, {...r, methods: 0, datasets: 0}]));
      const of = (account, provider, name) => board.get(account) ?? board.set(account, {account, provider, name, judged: 0, proposed: 0, accepted: 0, points: 0, methods: 0, datasets: 0}).get(account);
      for (const e of brought) { const line = of(e.account, e.provider, e.by);
        line[`${e.kind}s`]++; line.points += POINTS.brought + (e.status === "accepted" ? POINTS.entered : 0); }
      for (const c of made ?? []) { const line = of(`hf:${c.by}`, "hf", c.by), merged = c.status === "merged";
        line.proposed++; line.accepted += merged; line.points += POINTS.proposed + (merged ? POINTS.accepted : 0); }
      return [...board.values()].sort((a, b) => b.points - a.points || a.name.localeCompare(b.name));
    } catch { return null; }
  }
  const cast = await record("votes.jsonl");
  if (!cast) return null;
  const board = new Map(), of = name => board.get(name) ?? board.set(name, {name, answers: new Map(), proposed: 0, accepted: 0}).get(name);
  for (const v of cast) if (v.by && SAID[v.vote] && !String(v.remark).includes("#")) of(v.by).answers.set(v.remark, v.vote);
  for (const c of made ?? []) if (c.by) { of(c.by).proposed++; if (c.status === "merged") of(c.by).accepted++; }
  return [...board.values()].map(({name, answers, proposed, accepted}) => { const judged = [...answers.values()].filter(settles).length;
    return {name, judged, proposed, accepted, methods: 0, datasets: 0, points: POINTS.judged * judged + POINTS.proposed * proposed + POINTS.accepted * accepted}; })
    .filter(r => r.points).sort((a, b) => b.points - a.points || a.name.localeCompare(b.name));
}
// Where the reader stands, under the remark: their level, the way to the next, their place; or the name to play under.
async function drawStanding() {
  const host = pick("standing");
  if (!host) return;
  const who = await whoami(), name = reader(), here = encodeURIComponent(location.hash);
  const board = name ? await readers() : null, at = board?.findIndex(r => r.name === name) ?? -1;
  const points = at >= 0 ? board[at].points : Object.values(votes()).filter(settles).length, [, level] = levelOf(points), next = LEVELS.find(([from]) => points < from);
  const from = levelOf(points)[0], ordinal = n => `${n}${["th", "st", "nd", "rd"][n % 100 > 10 && n % 100 < 14 ? 0 : n % 10 < 4 ? n % 10 : 0]}`;
  if (!pick("standing")) return;
  host.innerHTML = `<div class="level"><b>${level}</b><span>${points} point${points === 1 ? "" : "s"}${at >= 0 ? ` · ${ordinal(at + 1)} of ${board.length} reader${board.length > 1 ? "s" : ""}` : ""}</span>`
      + (next ? `<div class="to-next" role="progressbar" aria-valuemin="${from}" aria-valuemax="${next[0]}" aria-valuenow="${points}" aria-label="Points towards ${next[1]}"><i style="width:${(100 * (points - from) / (next[0] - from)).toFixed(1)}%"></i></div>`
        + `<small>${next[0] - points} more to ${next[1]}</small>` : `<small>The last level: offered co-authorship of the benchmark's next paper.</small>`) + `</div>`
    + (who ? `<div id="reader-form">${who.name ? `<span>You play as <b>${esc(who.name)}</b></span><button class="btn" type="button" id="sign-out">Sign out</button>`
          : `<span>Sign in to keep your points on the readers' board</span><a class="btn" href="api/login/hf?back=${here}">Hugging Face</a><a class="btn" href="api/login/github?back=${here}">GitHub</a>`}`
        + `<a class="quiet" href="#/contribute">The contributors' board</a></div>`
      : `<form id="reader-form"><label>${name ? "You play as" : "Play under a name: your points count on the readers' board"} <input type="text" name="by" value="${esc(name)}" placeholder="Your name or Hugging Face account" autocomplete="name" required></label>`
        + `<button class="btn" type="submit">${name ? "Change" : "Play"}</button><a class="quiet" href="#/contribute">The contributors' board</a></form>`)
    + (name && board === null ? `<p class="small">This copy of the site keeps no record: the points shown are this browser's.</p>` : "");
}
function keepReader(form) {
  try { localStorage.setItem(READER, form.elements.by.value.trim().slice(0, 120)); } catch {}
  drawStanding(); drawReaders(); drawMe();
}
function signOut() {
  try { localStorage.removeItem(SESSION); } catch {}
  account = {};
  drawStanding(); drawReaders(); drawUsers(); drawEntry(); drawMe();
}
// Who runs the benchmark: the accounts whose command line reports its uses (fidopt login), the most calls first.
async function drawUsers() {
  const host = pick("users");
  if (!host) return;
  const who = await whoami();
  if (!who) { host.closest("section").hidden = true; return; }  // a host without accounts counts no use
  let board = null;
  try { const reply = await fetch("api/users", {cache: "no-store"}); board = reply.ok ? await reply.json() : null; } catch {}
  if (!pick("users")) return;
  host.innerHTML = (!board ? `<p class="small">The users' board cannot be read just now.</p>` : !board.length ? `<div class="teach"><p>No use counted yet. The command line reports its runs once it holds your key.</p></div>`
    : scroll(`<thead><tr><th class="c">#</th><th>Account</th><th class="n">Calls</th><th class="n">Datasets</th><th class="n">Cases</th><th>Last use</th></tr></thead><tbody>${board.map((u, i) =>
      `<tr${u.account === who.account ? ` class="me"` : ""}><td class="c">${pos(i + 1)}</td><td class="name">${esc(u.name)}${tag(u.provider === "hf" ? "Hugging Face" : "GitHub")}${u.account === who.account ? tag("you") : ""}</td>`
      + `<td class="n"><b>${u.calls}</b></td><td class="n">${u.datasets}</td><td class="n">${u.cases}</td><td class="small">${esc((u.last ?? "").slice(0, 10))}</td></tr>`).join("")}</tbody>`))
    + (who.name ? `<p class="small">To have your own runs counted: <button class="chip" type="button" id="show-key">Show my key</button> <code id="my-key"></code></p>`
      : `<p class="small">Sign in, above, to get the key that counts your own runs.</p>`);
}
// A reader's picture, or the first letter of their name.
const face = (who, size = 26) => who.avatar ? `<img src="${esc(who.avatar)}" alt="" width="${size}" height="${size}">` : `<i aria-hidden="true">${esc((who.name || "?")[0].toUpperCase())}</i>`;
// What a reader has done, as marks to earn: each says what earns it, and is lit once earned.
const MARKS = [["First remark", "Settle a remark of Scout", m => m.judged >= 1],
  ...LEVELS.slice(1).map(([from, name], i, all) => [name, `${from.toLocaleString("en")} points${i === all.length - 1 ? ": offered co-authorship of the benchmark's next paper" : ""}`, m => m.points >= from]),
  ["A reference questioned", "Propose a correction to a reference", m => m.proposed >= 1], ["A reference corrected", "Have a correction accepted", m => m.accepted >= 1],
  ["First run", "Have a run of the benchmark counted (fidopt login)", m => m.calls >= 1], ["A hundred runs", "100 runs counted", m => m.calls >= 100],
  ["A method brought", "Bring a method to the boards", m => m.methods >= 1], ["A dataset brought", "Bring a dataset to the corpus", m => m.datasets >= 1]];
// A reader's own page (#/me): who they are here, their level and the way to the next, their marks, what they brought.
async function drawMe() {
  const host = pick("me");
  if (!host) return;
  const who = await whoami(), name = reader(), here = encodeURIComponent("#/me");
  if (!name) {
    host.innerHTML = who ? `<div class="teach"><p>Sign in to keep your points, your marks and what you bring under one account.</p>`
        + `<p class="actions"><a class="btn primary" href="api/login/hf?back=${here}">Sign in with Hugging Face</a><a class="btn" href="api/login/github?back=${here}">Sign in with GitHub</a></p></div>`
      : `<div class="teach"><p>This copy of the site has no accounts: it keeps the name you type, in this browser.</p></div>`
        + `<form id="reader-form"><label>Your name <input type="text" name="by" placeholder="Your name or Hugging Face account" autocomplete="name" required></label><button class="btn primary" type="submit">Play</button></form>`;
    return;
  }
  const get = async path => { try { const reply = await fetch(path, {cache: "no-store"}); return reply.ok ? await reply.json() : []; } catch { return []; } };
  const [board, users, brought] = await Promise.all([readers(), who ? get("api/users") : [], who ? get("api/entries") : []]);
  if (!pick("me")) return;
  const mine = (board ?? []).find(r => r.name === name) ?? {judged: 0, proposed: 0, accepted: 0, points: 0}, own = brought.filter(e => e.account === who?.account);
  const m = {...mine, calls: users.find(u => u.account === who?.account)?.calls ?? 0, methods: own.filter(e => e.kind === "method").length, datasets: own.filter(e => e.kind === "dataset").length};
  const [from, level] = levelOf(m.points), next = LEVELS.find(([at]) => m.points < at), place = (board ?? []).findIndex(r => r.name === name);
  host.innerHTML = `<div class="me-head">${face(who ?? {name}, 72)}<div><h2>${esc(name)}</h2><p class="small">${who ? `${who.provider === "hf" ? "Hugging Face" : "GitHub"} account` : "A name kept in this browser"}`
      + `${place >= 0 ? ` · ${place + 1}${["th", "st", "nd", "rd"][(place + 1) % 100 > 10 && (place + 1) % 100 < 14 ? 0 : (place + 1) % 10 < 4 ? (place + 1) % 10 : 0]} of ${board.length} readers` : ""}</p></div>`
      + `<div class="level"><b>${level}</b><span>${m.points} point${m.points === 1 ? "" : "s"}</span>${next ? `<div class="to-next"><i style="width:${(100 * (m.points - from) / (next[0] - from)).toFixed(1)}%"></i></div><small>${next[0] - m.points} more to ${next[1]}</small>` : ""}</div></div>`
    + `<ul class="figures"><li><b>${m.judged}</b><span>remarks settled</span></li><li><b>${m.proposed}</b><span>corrections proposed</span></li><li><b>${m.accepted}</b><span>accepted</span></li>`
      + (who ? `<li><b>${m.calls}</b><span>runs counted</span></li><li><b>${own.length}</b><span>methods and datasets brought</span></li>` : "") + `</ul>`
    + `<h3>Marks</h3><ul class="marks">${MARKS.filter(([, , , ]) => true).filter(([title]) => who || !/run|brought/i.test(title)).map(([title, how, earned]) =>
        `<li class="${earned(m) ? "on" : ""}"><b>${title}</b><span>${how}</span></li>`).join("")}</ul>`
    + `<p class="actions"><a class="btn primary" href="#/scout">Judge a remark</a><a class="btn" href="#/contribute">The contributors' boards</a>`
      + (who ? `<button class="btn" type="button" id="show-key">Show my key</button><button class="btn" type="button" id="sign-out">Sign out</button>` : "") + `</p><p class="small"><code id="my-key"></code></p>`;
  host.querySelectorAll(".figures li").forEach(li => li.classList.add("in"));
}
pages.me = () => banner("", "Your account", "Your points, your marks, and what you brought to the benchmark.") + `<div class="wrap scout"><section><div id="me"><p class="small">Reading…</p></div></section></div>`;

// A method or a dataset is brought under an account (worker.mjs, api/entry): the Submit pages ask for the sign-in,
// then for its name and where it is, first on the page. A host without accounts says so in its place.
async function drawEntry() {
  const host = pick("entry");
  if (!host) return;
  const who = await whoami(), kind = host.dataset.kind, here = encodeURIComponent(location.hash);
  if (!pick("entry")) return;
  if (!who) { host.innerHTML = `<p class="small">This copy of the site has no accounts: a ${kind} is brought on <a href="https://fidopt.io/#/submit/${kind}">fidopt.io</a>, signed in.</p>`; return; }
  host.innerHTML = !who.name ? `<div id="reader-form"><span>Sign in to bring a ${kind}: it stands on the site under the account that brought it</span>`
      + `<a class="btn" href="api/login/hf?back=${here}">Hugging Face</a><a class="btn" href="api/login/github?back=${here}">GitHub</a></div>${NEXT}`
    : `<form class="form-card" id="entry-form" data-kind="${kind}"><label>Its name <input type="text" name="name" required maxlength="80" placeholder="${kind === "method" ? "As it should read on the boards" : "The dataset's title"}"></label>`
      + `<label>${kind === "method" ? "Where its code or its app is, and how it runs" : "Where it is published, its licence, who made the annotations"} <textarea name="about" required rows="4" minlength="10" maxlength="2000"></textarea></label>`
      + `<div class="actions"><button class="btn primary" type="submit">Bring this ${kind} as ${esc(who.name)}</button></div><p class="small" id="entry-state" role="status"></p>${NEXT}</form>`;
}
async function sendEntry(form) {
  const state = pick("entry-state");
  state.textContent = "Sending…";
  try {
    const reply = await signed("api/entry", {kind: form.dataset.kind, name: form.elements.name.value, about: form.elements.about.value});
    state.innerHTML = reply.ok ? `<b>Kept</b>, under your account, as issue ${(await reply.clone().json()).issue} of the benchmark's repository. <a href="#/contribute">What was brought, and where each stands</a>.` : esc((await reply.json()).error ?? "Not kept.");
    if (reply.ok) form.reset();
  } catch { state.textContent = "Not kept: the host did not answer."; }
}
// What becomes of a method or a dataset once brought: it is an issue on the benchmark's repository, where the
// maintainers check that it runs; its results then stand on the site as unofficial, and it is ranked once accepted.
const STEPS = {proposed: "Brought: the maintainers have not decided yet.", unofficial: "Checked to run; its results are shown, tagged unofficial and ranked nowhere official.",
               accepted: "Accepted: ranked as every other.", rejected: "Not taken: its issue says why."};
const NEXT = `<p class="small">What happens next: it opens an issue on the benchmark's repository, where the maintainers check that it runs as every other. Its results then show on the site tagged <b>unofficial</b>, and it is ranked once they accept it.</p>`;
async function drawEntries() {
  const host = pick("entries");
  if (!host) return;
  const who = await whoami();
  if (!who) { host.hidden = true; return; }  // a host without accounts keeps no entry
  let list = null;
  try { const reply = await fetch("api/entries", {cache: "no-store"}); list = reply.ok ? await reply.json() : null; } catch {}
  if (!pick("entries")) return;
  host.innerHTML = !list ? `<p class="small">What was brought cannot be read just now.</p>` : !list.length ? `<div class="teach"><p>Nothing brought yet. <a href="#/submit">Submit</a> a method or a dataset: it is listed here under your account.</p></div>`
    : scroll(`<thead><tr><th>Account</th><th>What</th><th>Name</th><th>About</th><th>Status</th><th>Since</th></tr></thead><tbody>${list.map(e =>
      `<tr><td class="name">${esc(e.by)}${tag(e.provider === "hf" ? "Hugging Face" : "GitHub")}</td><td>${esc(e.kind)}</td><td class="name">${esc(e.name)}</td><td class="small wide">${esc(e.about)}</td>`
      + `<td>${tag(e.status, {accepted: "", rejected: "bad"}[e.status] ?? "warn", STEPS[e.status])} <a class="quiet" href="https://github.com/fideus-labs/fidopt/issues/${e.issue}" rel="noopener">issue ${e.issue}</a></td>`
      + `<td class="small">${esc(e.at.slice(0, 10))}</td></tr>`).join("")}</tbody>`);
}
async function showKey() {
  try { const {key} = await (await signed("api/key", {})).json(); pick("my-key").textContent = `fidopt login ${key}`; } catch { pick("my-key").textContent = "The key could not be made just now."; }
}
// The contributors' board (#/contribute).
async function drawReaders() {
  const host = pick("readers");
  if (!host) return;
  const board = await readers(), me = reader();
  if (!pick("readers")) return;
  host.innerHTML = !board ? `<p class="small">This copy of the site keeps no record of its readers: the board needs a host that does.</p>`
    : !board.length ? `<div class="teach"><p>Nobody has a point yet. <a href="#/scout">Judge a remark</a> under your name and you open the board.</p></div>`
    : scroll(`<thead><tr><th class="c">#</th><th>Contributor</th><th>Level</th><th class="n">Points</th><th class="n">Remarks judged</th><th class="n">Corrections</th><th class="n">Accepted</th>`
        + `<th class="n">Methods</th><th class="n">Datasets</th></tr></thead><tbody>${board.map((r, i) =>
      `<tr${r.name === me ? ` class="me"` : ""}><td class="c">${pos(i + 1)}</td><td class="name">${esc(r.name)}${r.provider ? tag(r.provider === "hf" ? "Hugging Face" : "GitHub") : ""}${r.name === me ? tag("you") : ""}</td><td>${levelOf(r.points)[1]}</td>`
      + `<td class="n"><b>${r.points}</b></td><td class="n">${r.judged}</td><td class="n">${r.proposed}</td><td class="n">${r.accepted}</td><td class="n">${r.methods}</td><td class="n">${r.datasets}</td></tr>`).join("")}</tbody>`);
}
// The one page for contributing (#/contribute): the ways in, each with what it earns; how what is brought becomes
// ranked; FidLab; those who contribute, and the accounts, signed in here; where the details are. A method or a dataset
// comes through an issue on the repository (.github/ISSUE_TEMPLATE), or from the Submit pages, which open one.
const ISSUE = kind => `${LINKS.code}/issues/new?template=${kind}.yml`;
const DOCS = (page, part = "") => `${LINKS.docs}${page}.html${part && `#${part}`}`;
const WAYS = [["Bring a method", "A KonfAI app that runs its authors' code at a fixed version: name it in an issue, with its code, its licence and its paper.",
    `${POINTS.brought} points, ${POINTS.entered} more once on the boards`, `<a class="btn primary" href="${ISSUE("method")}" rel="noopener">Open an issue</a>`],
  ["Bring a dataset", "Images anyone can get, with what checks a result and a licence that lets others use it: name it in an issue.",
    `${POINTS.brought} points, ${POINTS.entered} more once in the corpus`, `<a class="btn primary" href="${ISSUE("dataset")}" rel="noopener">Open an issue</a>`],
  ["Judge KonfAI Scout", "Scout, a vision model, writes where a result looks wrong. Say whether it is right, one remark at a time.",
    `${POINTS.judged} point a remark settled`, `<a class="btn" href="#/scout">Judge a remark</a>`],
  ["Correct a reference", "Start with the references KonfAI Scout or readers found wrong: say where, send the corrected file, or draw it again, as a pull request on the corpus.",
    `${POINTS.proposed} points, ${POINTS.accepted} more once accepted`, `<a class="btn" href="#/reference">Correct a reference</a>`]];
const WALLS = ["a protocol frozen before any result", "a noise floor its gains must clear", "independent reviews", "a sandbox without the truth",
  "a person at the gates", "the hidden test cases, read once"];
pages.contribute = (name, part) => name === "fidlab" && part ? experimentPage(part) : banner("", "Contribute", "Bring a method or a dataset, judge what KonfAI Scout wrote, correct a reference: each counts, under the same rules for everyone.")
  + `<div class="wrap scout"><section><div class="ways">${WAYS.map(([title, what, earns, go]) =>
      `<div><h3>${title}</h3><p>${what}</p><span class="earns">${earns}</span>${go}</div>`).join("")}</div>
      <p class="small">Signed in, a method or a dataset can also be <a href="#/submit">brought from the site</a>, which opens its issue for you.</p></section>
    <section><h2>From an issue to the leaderboards <span class="dim">Everything is decided on GitHub, by who maintains the repository.</span></h2><div class="steps">
        <div><b>1 · Brought</b><h3>The issue is open</h3><p>Nothing runs yet. The maintainers read what was brought: the licence of the code and the weights, what it was trained on, the annotations of a dataset.</p></div>
        <div><b>2 · Unofficial</b><h3>Checked to run</h3><p>A method is run as every method is, without network and without the annotations. Its results show on the site tagged unofficial, ranked nowhere official.</p></div>
        <div><b>3 · Accepted</b><h3>Ranked as every other</h3><p>The method is ranked; the dataset joins the official board when its licence admits it. An issue closed without that says why.</p></div></div>
      <div id="entries"><p class="small">Reading…</p></div></section>
    <section id="fidlab"><div class="two"><div><h2>FidLab <span class="dim">FidLab closes the loop.</span></h2>
        <p>FidLab is an agentic research lab: an agent develops, tunes and reproduces methods under walls it cannot cross. fidopt judges its methods like any other: a pull request adds one, and fidopt runs it on the same test cases and ranks it by the same rules.</p></div>
      <div><h3>The walls</h3>${list(WALLS.map(w => w[0].toUpperCase() + w.slice(1) + "."))}</div></div>
      <h3>What it published</h3>${experimentsTable()}</section>
    <section><h2>Contributors <span class="dim">The most points first. Sign in to keep yours.</span></h2>
      <div class="standing" id="standing"></div><div id="readers"><p class="small">Reading…</p></div>
      <p class="small"><a href="#/me">Your account</a>: your points, your marks and what you brought.</p>
      ${fold("How points are counted", `<p class="small">${POINTS.judged} point for a remark you settle: Scout is right, nothing is wrong, or the other side is wrong. “Cannot tell” is an honest answer and earns none, and changing an answer earns nothing twice. `
        + `${POINTS.proposed} points for a correction you propose to a reference, and ${POINTS.accepted} more once it is accepted, its pull request merged on Hugging Face. ${POINTS.brought} points for a method or a dataset you bring, and ${POINTS.entered} more once the benchmark holds it.</p>`
        + `<p class="small">${LEVELS.slice(1).map(([from, name]) => `<b>${name}</b> from ${from} points`).join(", ")}. A reference reader is offered co-authorship of the benchmark's next paper.</p>`)}</section>
    <section><h2>Users <span class="dim">The accounts whose command line reports its runs: the most calls first.</span></h2><div id="users"><p class="small">Reading…</p></div>
      ${fold("What a counted run sends", `<p class="small">After <code>fidopt login KEY</code>, each <code>fidopt run</code>, <code>score</code>, <code>tune</code> and <code>submit</code> tells fidopt.io that it ran: the command, the dataset and the number of cases named. No method, no path, no result. <code>fidopt logout</code> stops it; without a key nothing is sent.</p>`)}</section>
    <section><h2>The details <span class="dim">In the documentation.</span></h2>${list([
      `<a href="${DOCS("contributing", "add-a-method")}" rel="noopener">Add a method</a>: the KonfAI app, its <code>method.json</code>, the checks before a run.`,
      `<a href="${DOCS("contributing", "add-a-dataset")}" rel="noopener">Add a dataset</a>: the descriptor, the licence, the test cases.`,
      `<a href="${DOCS("contributing", "inspect-results-with-konfai-scout")}" rel="noopener">KonfAI Scout</a>: how results are read, and what a reader's answer does.`,
      `<a href="${DOCS("protocol")}" rel="noopener">The protocol</a> and <a href="${DOCS("results-format")}" rel="noopener">the results' format</a>.`])}</section></div>`;
// FidLab's published experiments (site.py reads them at the revisions results/fidlab.json pins): a table on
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
  const own = e.app_repo && Object.keys(METHODS).find(k => METHODS[k].app === e.app_repo), [repo, folder] = (e.app_repo ?? "").split(":");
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
    + `<div class="wrap scout">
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
      : !e.app_repo ? `<p>${esc(e.app.split("@").pop())}: made, and not published, no version of it having passed the decision rule.</p>`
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
// Who wrote these reports: the model, the version of KonfAI Scout and of its prompt, as each report records them.
const writers = list => [...new Set(list.map(r => [r.model, r.scout && `KonfAI Scout ${r.scout}`, r.prompt && `prompt ${r.prompt}`].filter(Boolean).join(", ")).filter(Boolean))].join("; ") || "a vision model";
// What a reader reviews: the task they are in (view.js, the tabs every section has), or the three together; or, come
// from a method's or a dataset's page, the remarks that would improve it: those that blame the method's results, or
// those that blame the dataset's references.
let reviewing = null, scoped = null;  // scoped: [kind, name]
const SIDES = {method: (r, name) => base(r.result.method) === name && !blamesReference(r.remark),
               dataset: (r, name) => r.result.dataset === name && blamesReference(r.remark)};
const ofTask = task => REMARKS.filter(r => r.result.task === task);
const pool = () => scoped ? REMARKS.filter(r => SIDES[scoped[0]](r, scoped[1])) : reviewing ? ofTask(reviewing) : REMARKS;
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
  const said = votes(), all = pool(), left = all.filter(r => !said[r.id]), kind = reviewing && !scoped ? TASKS[reviewing].toLowerCase() : "";
  if (!REMARKS.length) return `<div class="callout"><h2>No inspection yet</h2><p>No result of this build has been read by KonfAI Scout. Its remarks appear here once `
    + `<code>fidopt run METHOD DATASET --scout</code> has written them beside the scores.</p></div>`;
  if (scoped && !all.length) return `<div class="callout"><h2>No remark here</h2><p>KonfAI Scout wrote no remark of this side here. <a href="#/scout">Every other remark</a> waits for a judgement.</p></div>`;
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
      ${result.volumes?.length || remark.judge?.whole ? `<div class="context">`
        + (result.volumes?.length ? `<button class="btn" type="button" data-whole>Open the whole case in 3D</button>` : "")
        + (remark.judge?.whole ? `<details class="shots-more"><summary>The whole slice</summary><div class="shots whole">${shot(remark.judge.whole, "The whole slice the yellow box lies in")}</div></details>` : "") + `</div>` : ""}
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

const readOf = () => SCOUT.filter(r => scoped ? (scoped[0] === "method" ? base(r.method) : r.dataset) === scoped[1] : !reviewing || r.task === reviewing);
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
// A report as a line that opens: the result (its method when `named`), its verdict, then what Scout concluded and the
// errors it wrote among `written`, each one's place a click away.
const reportLine = (r, written = credible(r), named = true) => { const viewable = SETS[r.dataset]?.cases.includes(r.case);
  return `<details class="more inspected"><summary><span>${named ? `${esc(title(r.method, r.dataset))} · ` : ""}case ${esc(r.case)}${r.structure ? ` · ${spaced(r.structure)}` : ""}</span>`
    + `${tag((r.verdict ?? "no verdict").replaceAll("_", " "), r.verdict === "defective" ? "bad" : "")}<span class="dim">${written.length ? `${written.length} error${written.length > 1 ? "s" : ""} written` : "no error written"}</span></summary>`
    + `<div><p>${esc(r.summary)}${viewable ? ` <a${viewAttrs(r.dataset, r.case, r.method)}>Look at the result</a>` : ""}</p>${written.length ? `<ul>${written.map(o => `<li><p class="tags">${tag(o.defect.replaceAll("_", " "))}${tag(o.severity)}${tag(`confidence ${o.confidence}`)}</p>`
      + `<p>${esc(o.text)}${o.region ? ` <a href="#/retouch/${esc(r.key)}/${esc(o.id)}">Look at the place</a>` : ""}</p></li>`).join("")}</ul>` : ""}</div></details>`; };

pages.reports = (scope, method) => {
  const list = readOn(scope, method), sets = scopeOf(scope), where = TRACKS[scope] ? TRACKS[scope].title : sets?.length === 1 ? SETS[sets[0]].title : sets ? `${sets.length} datasets` : "every dataset";
  if (!list.length) return banner("", "No report here", `KonfAI Scout has read no result ${method ? `of ${esc(title(method))} ` : ""}on ${esc(where)}. <a href="#/scout">Its remarks</a> say what it has read.`);
  enter(list[0].task);
  const back = TRACKS[scope] ? `<a href="${esc(trackLink(scope))}">${esc(where)}</a>` : sets?.length === 1 ? setLink(sets[0]) : method ? `<a href="#/method/${esc(base(method))}">${esc(title(base(method)))}</a>` : `<a href="#/contribute">Contribute</a>`;
  const bad = list.filter(r => r.verdict === "defective").length, errors = list.reduce((n, r) => n + credible(r).length, 0);
  const line = r => reportLine(r, credible(r), !method);
  const defective = results => results.filter(r => r.verdict === "defective").length;
  const told = r => r.verdict === "defective" || credible(r).length;  // a result Scout had something to say about
  const groups = Object.entries(Object.groupBy(list, r => r.dataset)).sort((a, b) => defective(b[1]) - defective(a[1]));  // where Scout found the most first
  return banner(back, method ? `What Scout wrote on ${esc(title(method, list[0].dataset))}` : "What Scout wrote",
      `KonfAI Scout, a vision model, read ${list.length} result${list.length > 1 ? "s" : ""}${method ? " of this method" : ""} on ${esc(where)}: it calls <b>${bad}</b> defective and wrote ${errors} error${errors === 1 ? "" : "s"}. `
      + `<a href="#/scout">Say whether it is right.</a> <span class="dim">Written by ${esc(writers(list))}.</span>`)
    + `<div class="wrap scout">${groups.map(([dataset, results]) => `<section><h2>${SETS[dataset] ? setLink(dataset) : esc(dataset)} `
      + `<span class="dim">${defective(results)} of ${results.length} called defective.</span></h2>`
      + `<div class="inspections">${results.filter(told).toSorted((x, y) => (y.verdict === "defective") - (x.verdict === "defective")).map(line).join("")}`
      + (results.some(r => !told(r)) ? fold(`${results.filter(r => !told(r)).length} result${results.filter(r => !told(r)).length > 1 ? "s" : ""} with nothing to report`,
          `<div class="inspections">${results.filter(r => !told(r)).map(line).join("")}</div>`) : "") + `</div></section>`).join("")}</div>`;
};

// What Scout wrote that would improve a method: the remarks that blame its results, dataset by dataset, those with the
// most results called defective first, and the way to judge them. Nothing when Scout has read none of its results.
function scoutOnMethod(name) {
  const read = SCOUT.filter(r => base(r.method) === name), side = r => credible(r).filter(o => !blamesReference(o));
  if (!read.length) return "";
  const defective = list => list.filter(r => r.verdict === "defective").length, several = new Set(read.map(r => r.method)).size > 1;
  const groups = Object.entries(Object.groupBy(read, r => r.dataset)).sort((a, b) => defective(b[1]) - defective(a[1]));
  const n = REMARKS.filter(r => SIDES.method(r, name)).length;
  return `<section id="scout"><div class="head"><h2>Scout on this method <span class="dim">What KonfAI Scout, a vision model, found wrong in its results.</span></h2>`
    + (n ? `<a class="btn" href="#/scout/method/${esc(name)}">Judge these remarks</a>` : "") + `</div>`
    + `<p class="small">It read ${read.length} result${read.length > 1 ? "s" : ""} on ${groups.length} dataset${groups.length > 1 ? "s" : ""}, calls <b>${defective(read)}</b> defective and wrote ${n} remark${n === 1 ? "" : "s"} on the results. `
    + `A remark that blames a reference is on its dataset's page. Written by ${esc(writers(read))}.</p>`
    + `<div class="inspections">${groups.map(([d, list]) => fold(`${SETS[d] ? esc(SETS[d].title) : esc(d)} <span class="dim">${defective(list)} of ${list.length} called defective</span>`,
        `<div class="inspections">${list.toSorted((x, y) => (y.verdict === "defective") - (x.verdict === "defective")).map(r => reportLine(r, side(r), several)).join("")}</div>`)).join("")}</div></section>`;
}
// What Scout wrote that would improve a dataset: the remarks that blame its references, the answers that moved a
// remark's fault to the reference (drawFaulted), the corrections proposed (drawCorrections), and the ways to add to them.
function scoutOnDataset(name) {
  const read = SCOUT.filter(r => r.dataset === name), blamed = read.filter(r => credible(r).some(blamesReference));
  const n = REMARKS.filter(r => SIDES.dataset(r, name)).length;
  return `<section id="scout"><div class="head"><h2>Scout on this dataset <span class="dim">Where a reference may be wrong, and its corrections.</span></h2>`
    + `<div class="actions">${n ? `<a class="btn" href="#/scout/dataset/${esc(name)}">Judge these remarks</a>` : ""}<a class="btn" href="#/reference/${esc(name)}">References to fix</a></div></div>`
    + `<p class="small">${!read.length ? "KonfAI Scout, a vision model, has read no result of this dataset yet."
      : `KonfAI Scout, a vision model, read ${read.length} result${read.length > 1 ? "s" : ""} here and wrote ${n} remark${n === 1 ? "" : "s"} that blame${n === 1 ? "s" : ""} the reference rather than the method.`
        + ` What it wrote on the methods is on their pages.`}</p>`
    + (blamed.length ? `<div class="inspections">${blamed.map(r => reportLine(r, credible(r).filter(blamesReference))).join("")}</div>` : "")
    + `<h3>Moved to the reference by a reader <span class="dim">Remarks whose answer puts the fault in the reference, whoever Scout blamed.</span></h3><div id="faulted" data-dataset="${esc(name)}"><p class="small">The interactive view reads them from the site's host.</p></div>`
    + `<h3>Corrections proposed <span class="dim">Pull requests on the corpus on Hugging Face.</span></h3><div id="corrections" data-dataset="${esc(name)}" data-case=""><p class="small">The interactive view reads them from Hugging Face.</p></div></section>`;
}
// The remarks a reader's last answer finds the reference at fault for, each with those answers: the host's record
// (every reader), and this browser's answers where the host holds none. An answer is sent when it is given, so the
// host's is the newer.
async function faulted() {
  const answers = new Map();
  for (const v of [...Object.entries(votes()).map(([remark, vote]) => ({remark, vote, by: reader()})), ...(await record("votes.jsonl") ?? [])])
    if (SAID[v.vote] && !String(v.remark).includes("#")) answers.set(`${v.by}|${v.remark}`, v);
  return new Map(Object.entries(Object.groupBy([...answers.values()].filter(v => { const r = REMARKS.find(x => x.id === v.remark);
    return r && faultsReference(r.remark, v.vote); }), v => v.remark)));
}
// Those of a dataset, on its page.
async function drawFaulted() {
  const host = pick("faulted");
  if (!host) return;
  const moved = Object.fromEntries([...await faulted()].filter(([id]) => REMARKS.find(x => x.id === id).result.dataset === host.dataset.dataset));
  if (!pick("faulted")) return;
  host.innerHTML = !Object.keys(moved).length ? `<p class="small">No reader has put a fault in the reference here yet.</p>`
    : `<ul class="plain">${Object.entries(moved).map(([id, said]) => { const {result, remark} = REMARKS.find(x => x.id === id);
      return `<li>${esc(remark.text)} <span class="small">${esc(title(result.method, result.dataset))}, case ${esc(result.case)}: ${said.length} answer${said.length > 1 ? "s" : ""}.`
        + `${remark.region ? ` <a href="#/retouch/${esc(result.key)}/${esc(remark.id)}">Retouch it</a>` : ""}</span></li>`; }).join("")}</ul>`;
}

pages.scout = (name, part) => {
  scoped = SIDES[name] && (name === "method" ? METHODS[part] : SETS[part]) ? [name, part] : null;
  enter(scoped ? name === "method" ? METHODS[part].task ?? "registration" : SETS[part].task : name);
  reviewing = inTask;
  if (judging && !pool().includes(judging)) judging = null;
  const of = scoped ? ` on ${esc(name === "method" ? METHODS[part].title : SETS[part].title)}` : reviewing ? ` on ${TASKS[reviewing].toLowerCase()}` : "", wrote = writers(readOf());
  return (scoped ? banner(name === "method" ? `<a href="#/method/${esc(part)}">${esc(METHODS[part].title)}</a>` : setLink(part), "Is the inspector right?",
        `The remarks KonfAI Scout, a vision model, wrote ${name === "method" ? "on this method's results" : "on this dataset's references"}. Say whether it is right, one remark at a time. <a href="#/scout">Every remark</a>.`)
      : banner("", "Is the inspector right?", "KonfAI Scout, a vision model, reads each result and writes where it is wrong. Say whether it is right, one remark at a time.",
        `<div id="review-tabs">${reviewTabs()}</div>`))
    + `<div class="wrap scout"><section aria-label="A remark to judge"><div id="judging">${judgeCard()}</div></section>
      <section><h2>So far <span class="dim">Your judgements${of}, kept in this browser.</span></h2><div class="standing" id="standing"></div><div id="scout-figures">${scoutFigures()}</div></section>
      <section>${fold(`By method: what Scout wrote${of}, and what you made of it`, `<div id="scout-table">${scoutTable()}</div>`
        + `<p class="small">A method's name opens its reports. A remark counts when Scout gives it a confidence of ${CREDIBLE} or more; a result is called defective when one of its errors is major. The reports were written by ${esc(wrote)}.</p>`)}
</section></div>`;
};

// The whole case of the remark on the card, in the site's viewer (viewer.js: NiiVue), three planes to walk through,
// opened on the remark's place. Blind: the dialog shows the images and nothing of whose they are. The files come from
// a host that holds them (`volume`); elsewhere the dialog says so.
const GREYS = {image: "Image", fixed: "Fixed image", moving: "Moving image", source: "Source", synthetic: "Synthetic image", target: "Target"};
const MAPS = {prediction: ["The result", "red"], truth: ["The reference", "green"]};
async function openWhole() {
  if (!judging) return;
  const {result, remark} = judging, dialog = pick("look"), bar = pick("look-whole"), url = role => `volume?${new URLSearchParams({key: result.key, role})}`;
  const greys = Object.keys(GREYS).filter(role => result.volumes.includes(role)), maps = Object.keys(MAPS).filter(role => result.volumes.includes(role));
  dialog.classList.add("blind"); look.left = true;  // closed, it leaves the address alone and gives the dialog back as it was
  pick("look-set").textContent = TASKS[result.task]; pick("look-title").textContent = "The whole case";
  bar.hidden = false;
  bar.innerHTML = (greys.length > 1 ? `<div class="seg" role="group" aria-label="Image">${greys.map((role, i) => `<button type="button" data-shows="${i}"${i ? "" : ` class="on"`}>${GREYS[role]}</button>`).join("")}</div>` : "")
    + maps.map(role => `<label><input type="checkbox" data-draws="${role}" checked> ${MAPS[role][0]} <i style="background:${MAPS[role][1] === "red" ? "#e5533d" : "#3ec46d"}"></i></label>`).join("")
    + `<button class="chip" type="button" data-place>Back to the yellow box</button><span class="small" id="whole-state">Reading the images…</span>`;
  if (!dialog.open) dialog.showModal();
  try {
    const nv = await engine();
    await nv.loadVolumes([...greys.map((role, i) => ({url: url(role), name: `${role}.nii.gz`, opacity: i ? 0 : 1})),
                          ...maps.map(role => ({url: url(role), name: `${role}.nii.gz`, colormap: MAPS[role][1], cal_min: 0.5, cal_max: 1, opacity: 0.45}))]);
    const place = () => { if (remark.box) {  // the box's centre: Scout speaks in LPS millimetres, NiiVue in RAS
      const c = [0, 1, 2].map(i => (remark.box.min[i] + remark.box.max[i]) / 2); nv.scene.crosshairPos = nv.mm2frac([-c[0], -c[1], c[2]]); nv.drawScene(); } };
    place();
    pick("whole-state").textContent = "Scroll through the slices; right drag changes the window.";
    bar.onclick = event => { const b = event.target;
      if (b.dataset.shows != null) { greys.forEach((_, i) => nv.setOpacity(i, +(i === +b.dataset.shows))); bar.querySelectorAll("[data-shows]").forEach(x => x.classList.toggle("on", x === b)); }
      if (b.dataset.draws) nv.setOpacity(greys.length + maps.indexOf(b.dataset.draws), b.checked ? 0.45 : 0);
      if ("place" in b.dataset) place(); };
  } catch (error) { pick("whole-state").textContent = "The whole case cannot be read here: this copy of the site does not hold its images."; }
}

// A vote: kept here, sent to the host. The result's name is said at last, the answer can still be changed, and
// Enter moves on.
function vote(answer) {
  if (!judging || !SAID[answer]) return;
  const {result, id} = judging, said = votes(), gained = settles(answer) && !settles(said[id]) ? POINTS.judged : 0;
  said[id] = answer;
  keepVotes();
  (account ? signed("api/vote", {remark: id, vote: answer}) : fetch("vote", {method: "POST", body: JSON.stringify({remark: id, vote: answer, by: reader(), at: new Date().toISOString()})}))
    .then(drawStanding, drawStanding);
  document.querySelectorAll("#judge [data-vote]").forEach(b => { b.classList.toggle("on", b.dataset.vote === answer); b.setAttribute("aria-pressed", b.dataset.vote === answer); });
  document.querySelector("#judge [data-skip]").hidden = true;
  const told = pick("told"), stage = `#/retouch/${esc(result.key)}/${esc(judging.remark.id)}`;
  told.hidden = false;
  told.innerHTML = `<p>${gained ? `<span class="gain">+${gained} point</span>` : ""}This was <b>${spaced(result.method)}</b> on ${SETS[result.dataset] ? setLink(result.dataset) : esc(result.dataset)}, case ${esc(result.case)}.</p>`
    + `<div class="actions"><button class="btn primary" type="button" id="next-remark">Next remark ${KEYCAP("Enter")}</button>`
    + (judging.remark.region ? `<a class="btn" href="${stage}">${result.task === "synthesis" ? "Check the target against the source" : faultsReference(judging.remark, answer) ? "Retouch the reference" : "Open on the workbench"}</a>` : "")
    + `<a class="quiet" href="#/reference/${esc(result.dataset)}/${esc(slug(result.case))}">or send a corrected file</a></div>`;
  pick("next-remark").focus({preventScroll: true});
  pick("scout-figures").innerHTML = scoutFigures();
  pick("scout-figures").querySelectorAll("li").forEach(li => li.classList.add("in"));  // drawn again in place: nothing to rise in
  pick("scout-table").innerHTML = scoutTable();
  if (pick("review-tabs")) pick("review-tabs").innerHTML = reviewTabs();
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

// A correction is a pull request on the corpus's dataset on Hugging Face, opened by the reader under their own account:
// one commit that adds corrections/<dataset>/<case>/<id>/, the correction and its correction.json (corrections.py reads
// them). The maintainers review it there; merged, it is accepted and the corpus versions the new reference.
const HUB = "https://huggingface.co", CORPUS = "fideus-labs/fidopt";
// @huggingface/hub, its browser build at a fixed version: the sign-in (OAuth with PKCE) and the commit. A test hands
// its own in its place.
let loadHub = () => import("https://cdn.jsdelivr.net/npm/@huggingface/hub@2.17.10/+esm");
// Hugging Face's OAuth scopes (huggingface.co/docs/hub/oauth): write-discussions opens a pull request, read-repos lets it
// open one on the corpus while the corpus is private and read its pull requests, profile names the reader.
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
  drawSend();
}
// Where a correction goes, under its form: its button (`button`, its id; `words`) once the reader is signed in with
// Hugging Face, or the sign-in; without the app's client id, `alone`, or the way to open the pull request by hand.
function sendArea(button, words, alone = "") {
  const who = hfSigned();
  return `<div id="hf-send" data-button="${esc(button)}" data-words="${esc(words)}"><div class="actions">`
    + (!D.hf_client ? alone || `<button class="btn primary" type="submit" id="${esc(button)}">Show how to open it on Hugging Face</button>`
      : who ? `<button class="btn primary" type="submit" id="${esc(button)}">${esc(words)} as ${esc(who.name)}</button><button class="chip" type="button" id="hf-sign-out">Sign out of Hugging Face</button>`
      : `<button class="btn primary" type="button" id="hf-sign-in">Sign in with Hugging Face</button>`)
    + `</div><p class="small">${hfSaid ? `${esc(hfSaid)} ` : ""}It goes to the corpus on Hugging Face, <a href="${HUB}/datasets/${CORPUS}" rel="noopener">${CORPUS}</a>, as a pull request under your account. `
    + `The maintainers review it there; no score changes before they accept it.</p></div>`;
}
function drawSend() {
  const host = pick("hf-send");
  if (host) host.outerHTML = sendArea(host.dataset.button, host.dataset.words);
  if (bench) benchDraw();
}

// A correction as its pull request: the folder it adds, its correction.json, its title and its description. `said`:
// the dataset, the case, the structure, the kind (retouch, mask or file), the remark it answers, the reader's note;
// `files`: {name: bytes} beside correction.json; `by`: the reader's name on Hugging Face.
const KINDS = {retouch: "a retouch of the reference, drawn on fidopt's workbench", mask: "a mask of where the target is off the source, drawn on fidopt's workbench",
               file: "a corrected file"};
const plainName = text => String(text ?? "").replace(/[^\w.-]+/g, "_").replace(/^[._]+/, "").slice(0, 100);  // no path, no hidden file
function correction(said, files, by, at = new Date()) {
  const folder = `corrections/${said.dataset}/${slug(said.case)}/${at.toISOString().replace(/\D/g, "").slice(0, 14)}-${plainName(by) || "reader"}`;
  const facts = {...said, by, files: Object.keys(files)}, json = JSON.stringify(facts, null, 1) + "\n";
  const quiet = text => String(text ?? "").replaceAll("@", "@​");  // what a reader wrote notifies nobody
  const title = `Correct the reference of ${said.dataset}, case ${said.case}${said.structure ? ` (${String(said.structure).replaceAll("_", " ")})` : ""}`;
  const description = ["A correction of a reference, proposed on fidopt.io. The corpus's maintainers review it here; no score changes before they merge it.", "",
    `- Dataset: ${said.dataset}`, `- Case: [${said.case}](https://fidopt.io/#/reference/${said.dataset}/${slug(said.case)})`,
    ...(said.structure ? [`- Structure: ${said.structure}`] : []), `- What: ${KINDS[said.kind]}${said.what ? ` (${said.what})` : ""}`,
    ...(said.remark ? [`- It answers KonfAI Scout's remark ${said.remark.id}: ${quiet(said.remark.text)}`] : []),
    `- By: ${quiet(by)}, on Hugging Face`, `- Files: ${["correction.json", ...facts.files].map(name => `\`${folder}/${name}\``).join(", ")}`, "",
    ...quiet(said.note).split("\n").map(line => `> ${line}`)].join("\n");
  return {folder, title, description, json, files: [{path: `${folder}/correction.json`, content: new Blob([json])},
    ...Object.entries(files).map(([name, bytes]) => ({path: `${folder}/${name}`, content: new Blob([bytes])}))]};
}
// The pull request opened under the reader's account: one commit, as a pull request, never on main. Its files go by
// Git LFS rather than Xet, so that the token is sent to huggingface.co alone. Its address on Hugging Face.
async function openCorrection(said, files) {
  const who = hfSigned(), pr = correction(said, files, who.name);
  const done = await (await loadHub()).uploadFiles({repo: {type: "dataset", name: CORPUS}, accessToken: who.token, files: pr.files,
    commitTitle: pr.title, commitDescription: pr.description, isPullRequest: true, useXet: false});
  made = null;  // read again
  return done?.pullRequestUrl ?? "";
}
const opened = url => `<b>Opened</b>: ${String(url).startsWith(`${HUB}/`) ? `<a href="${esc(url)}" rel="noopener">its pull request on Hugging Face</a>` : "its pull request on Hugging Face"}. `
  + "The maintainers review it there; no score changes before they accept it.";
// Without the app's client id (a local build), the reader opens the pull request on Hugging Face: what to upload, where.
// `files`: the reader's file under the name it is sent by (packaged), the one correction.json lists.
const byHand = (said, files) => { const pr = correction(said, files, reader());
  return `<p>This copy of the site cannot open it for you: open it on Hugging Face. On <a href="${HUB}/datasets/${CORPUS}/upload/main/${esc(pr.folder)}" rel="noopener">the corpus's upload page</a>, `
    + `upload into <code>${esc(pr.folder)}/</code> your file renamed <code>${Object.keys(files).map(esc).join("</code>, <code>")}</code>, and a <code>correction.json</code> holding this, `
    + `your name on Hugging Face in <code>by</code>, as a pull request titled “${esc(pr.title)}”:</p>${copyable(pr.json)}`; };
// The name a reader's file is sent by: its own, without a path or a hidden file's dot, never correction.json's.
const packaged = name => plainName(name) === "correction.json" ? "corrected.json" : plainName(name) || "corrected";

// The corrections on the corpus: its pull requests that add a correction.json under corrections/, each with what that
// file says and who opened it, read from Hugging Face (anonymously once the corpus is public; while it is private, with
// the signed-in reader's token), the latest first. Null when they cannot be read.
const STATES = {open: ["open", "warn", "Its pull request waits for the maintainers' review"], draft: ["open", "warn", "Its pull request waits for the maintainers' review"],
                merged: ["accepted", "good", "Its pull request is merged: the corpus versions the new reference"], closed: ["not accepted", "bad", "Its pull request was closed without merging, and says why"]};
// The files a diff adds, each with its added lines: {path: text}.
const added = diff => Object.fromEntries(String(diff).split(/^diff --git /m).slice(1).flatMap(part => { const path = part.match(/^\+\+\+ b\/(.+)$/m)?.[1];
  return path ? [[path, part.split("\n").filter(line => line.startsWith("+") && !line.startsWith("+++ ")).map(line => line.slice(1)).join("\n")]] : []; }));
let made = null;  // read once a visit, and again once a correction is opened
function corrections() {
  return made ??= (async () => {
    const api = `${HUB}/api/datasets/${CORPUS}/discussions`, who = hfSigned();
    const read = async address => { const reply = await fetch(address, {headers: who ? {Authorization: `Bearer ${who.token}`} : {}}); if (!reply.ok) throw new Error(reply.status); return reply.json(); };
    try {
      // every page of pull requests (fifty a page), so that a reader's credit counts them all; a page that brings none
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
          return {...said, dataset, slug: cased, pr: pull.num, status: pull.status, by: pull.author?.name ?? "", at: pull.createdAt, url: `${HUB}/datasets/${CORPUS}/discussions/${pull.num}`};
        })))).flatMap(read => read.status === "fulfilled" ? read.value : []);
    } catch { made = null; return null; }  // the list itself unread: said, and read again at the next call
  })();
}
const correctionsTable = (list, all = true) => !list ? `<p class="small">The corrections cannot be read just now: they are pull requests on the corpus on Hugging Face${D.hf_client && !hfSigned() ? ", which a reader signed in with Hugging Face reads while the corpus is private" : ""}.</p>`
  : !list.length ? `<p class="small">No correction proposed here yet.</p>`
  : scroll(`<thead><tr>${all ? "<th>Dataset</th>" : ""}<th>Case</th><th>Status</th><th>What</th><th>Why</th><th>By</th></tr></thead><tbody>${list.map(c => { const [word, tone, means] = STATES[c.status] ?? [c.status, "", ""];
      return `<tr>${all ? `<td class="name">${SETS[c.dataset] ? setLink(c.dataset) : esc(c.dataset)}</td>` : ""}<td>${esc(c.case ?? c.slug)}${c.structure ? ` <span class="dim">${spaced(String(c.structure))}</span>` : ""}</td>`
        + `<td>${tag(word, tone, means)} <a class="quiet" href="${esc(c.url)}" rel="noopener" aria-label="Pull request #${esc(c.pr)} on Hugging Face">#${esc(c.pr)}</a></td>`
        + `<td>${esc(c.kind ?? "")}</td><td class="small wide">${esc(c.note)}</td><td>${esc(c.by)}</td></tr>`; }).join("")}</tbody>`);
async function drawCorrections() {
  const host = pick("corrections");
  if (!host) return;
  const {dataset, case: name} = host.dataset, list = await corrections();
  if (pick("corrections") === host) host.innerHTML = correctionsTable(list?.filter(c => (!dataset || c.dataset === dataset) && (!name || c.slug === slug(name))) ?? null, !dataset);
}

// The references known to be wrong, to correct first (#/reference, #/reference/DATASET): the cases where a remark of
// Scout's blames the reference, and those where a reader's answer put the fault there (drawFixFirst adds them once the
// host has answered). A row a case, by its gravest remark: KonfAI Scout's own order of severity, then its confidence.
const SEVERITIES = ["minor", "moderate", "major", "critical"];  // konfai_scout/report.py
const graver = (a, b) => SEVERITIES.indexOf(b.remark.severity) - SEVERITIES.indexOf(a.remark.severity) || (b.remark.confidence ?? 0) - (a.remark.confidence ?? 0);
const SEVERE = {critical: "bad", major: "bad", moderate: "warn"};
function toFix(dataset, moved = new Map()) {
  const at = REMARKS.filter(r => (!dataset || r.result.dataset === dataset) && (blamesReference(r.remark) || moved.has(r.id)));
  const cases = Object.values(Object.groupBy(at, r => `${r.result.dataset}/${r.result.case}`)).map(list => list.toSorted(graver)).sort((a, b) => graver(a[0], b[0]));
  if (!cases.length) return `<p class="small">No reference is known to be wrong ${dataset ? "here " : ""}yet: KonfAI Scout has blamed none, and no reader has put a fault on one. Pick any case below.</p>`;
  const row = list => { const {result, remark} = list[0], region = list.find(r => r.remark.region), readers = new Set(list.flatMap(r => (moved.get(r.id) ?? []).map(v => v.by))).size;
    return `<li><div class="what"><p>${SETS[result.dataset] ? setLink(result.dataset) : esc(result.dataset)} <span class="dim">· ${NOUN[result.task] ?? "case"} ${esc(result.case)}`
      + `${result.structure ? ` · ${spaced(result.structure)}` : ""}</span></p><p class="said" title="${esc(remark.text)}">${esc(remark.text)}</p>`
      + `<p class="small">${remark.severity ? tag(remark.severity, SEVERE[remark.severity] ?? "") : ""}${remark.confidence != null ? `confidence ${remark.confidence}` : ""}`
      + `${blamesReference(remark) ? "" : " · Scout blamed the result"}${readers ? ` · ${readers} reader${readers > 1 ? "s" : ""} put the fault on the reference` : ""}</p></div>`
      + `<div class="acts">${region ? `<a class="chip" href="#/retouch/${esc(region.result.key)}/${esc(region.remark.id)}">Refine it here</a>` : ""}`
      + `<a class="chip" href="#/reference/${esc(result.dataset)}/${esc(slug(result.case))}">Send a corrected file</a></div></li>`; };
  return `<ol class="fix">${cases.map(row).join("")}</ol>`;
}
async function drawFixFirst() {
  const host = pick("to-fix");
  if (!host || !REMARKS.length) return;
  const moved = await faulted();
  if (moved.size && pick("to-fix") === host) host.innerHTML = toFix(host.dataset.dataset, moved);
}

pages.reference = (dataset, part) => {
  const set = SETS[dataset], name = set?.cases.find(c => slug(c) === part), corrects = set && CORRECTS[set.task];
  const sets = Object.keys(SETS).sort((a, b) => SETS[a].title.localeCompare(SETS[b].title));
  const choose = `<div class="pickers"><label>Dataset <select id="ref-dataset"><option value="">Choose a dataset</option>${sets.map(d =>
      `<option value="${esc(d)}"${d === dataset ? " selected" : ""}>${esc(SETS[d].title)} · ${TASKS[SETS[d].task].toLowerCase()}</option>`).join("")}</select></label>`
    + (set ? `<label>${NOUN[set.task] === "pair" ? "Pair" : "Case"} <select id="ref-case"><option value="">Choose one</option>${set.cases.map(c =>
      `<option value="${esc(slug(c))}"${c === name ? " selected" : ""}>${esc(c)}</option>`).join("")}</select></label>` : "") + `</div>`;
  const form = !name ? "" : `<form class="form-card" id="correction" data-dataset="${esc(dataset)}" data-case="${esc(name)}">
      <p>In ${TASKS[set.task].toLowerCase()}, the reference is ${corrects.is}.</p>
      <fieldset><legend>What you send</legend>${Object.entries(corrects.kinds).map(([kind, text], i) =>
        `<label class="choice"><input type="radio" name="kind" value="${kind}"${i ? "" : " checked"}> <span>${esc(text)}</span></label>`).join("")}</fieldset>
      <label>What is wrong, and where <textarea name="note" required rows="4" placeholder="For example: the label stops halfway through the mass beside the right kidney, between z -290 and -420 mm."></textarea></label>
      <label>The corrected file <input type="file" name="file" required> <span class="small">Made in the tool you like (3D Slicer, ITK-SNAP).</span></label>
      <p class="small"><a ${viewAttrs(dataset, name)}>Look at the case</a></p>
      ${sendArea("correction-send", "Propose the correction")}
      <div class="small" id="correction-state" role="status"></div></form>`;
  return banner("References", "Correct a reference",
      "A method is scored against a reference: contours, landmarks, or a real image. People made them, or a program did, and some are wrong. "
      + "Say where and send the corrected file: it becomes a pull request on the corpus on Hugging Face, reviewed there before anything changes. An accepted correction makes a new version of the reference, and every method is scored again on it.")
    + `<div class="wrap scout">${name ? "" : `<section><h2>References to fix first <span class="dim">Where KonfAI Scout or a reader found the reference wrong${set ? ` on ${esc(set.title)}` : ""}, the gravest first.</span></h2>`
        + `<div id="to-fix" data-dataset="${esc(set ? dataset : "")}">${toFix(set ? dataset : "")}</div></section>`}
      <section><h2>${name ? "Which reference" : "Or pick any case"} <span class="dim">Any case of the three tasks.</span></h2>${choose}${form || `<div class="teach"><p>${set
          ? `Now choose a ${NOUN[set.task]} of ${esc(set.title)}: the form opens here, with what a correction is in ${TASKS[set.task].toLowerCase()}.`
          : "Choose a dataset, then one of its cases. A segmentation's reference is a label map, a registration's its contours and landmarks, a synthesis's a real image registered to the source: the form says what to send for each."}</p></div>`}</section>
        <section><h2>Corrections proposed ${name ? "for this case" : dataset && set ? "for this dataset" : "so far"} <span class="dim">Pull requests on the corpus on Hugging Face: open, accepted, or not accepted.</span></h2>
          <div id="corrections" data-dataset="${esc(set ? dataset : "")}" data-case="${esc(name ?? "")}"><p class="small">Reading…</p></div></section></div>`;
};

// A corrected file sent: its pull request opened, or, without the app's client id, the way to open it by hand.
async function sendCorrection(form) {
  const state = pick("correction-state"), file = form.elements.file.files[0];
  const said = {dataset: form.dataset.dataset, case: form.dataset.case, structure: null, kind: "file", what: form.elements.kind.value, note: form.elements.note.value};
  const files = {[packaged(file.name)]: file};
  if (!D.hf_client) { state.innerHTML = byHand(said, files); return; }
  if (!hfSigned()) { hfSaid = "Your sign-in with Hugging Face has expired: sign in again."; return drawSend(); }
  state.textContent = "Opening the pull request…";
  try {
    state.innerHTML = opened(await openCorrection(said, files));
    form.reset();
    drawCorrections();
  } catch (error) { state.textContent = `Not opened: ${failed(error)}.`; }
}
