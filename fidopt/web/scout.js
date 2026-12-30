// What KonfAI Scout, a vision model, found as it read results: in a result, or in the ground truth it is scored against.
// Each remark is a card with the picture of its place, from the report published beside the scores (published.remarks);
// a remark on a ground truth is corrected there. Under each, a reader says whether it is right.
// The answers: {remark's key: {said, sent, and what the remark was}}, kept in this browser, then sent as a pull request on
// the results (sendAnswers), where Scout is improved from them (published.answers). `other`: something is wrong, but in the
// other one of the result and the ground truth.
const SAID = "fidopt-scout-said", ANSWERS = "fideus-labs/fidopt-results", keyOf = r => `${r.report}/${r.id}@${r.date}`;
let held = null;  // read once
const answers = () => { if (!held) { try { held = JSON.parse(localStorage.getItem(SAID)); } catch {} held ??= {}; } return held; };
const saidOf = r => answers()[keyOf(r)]?.said, setAside = r => ["wrong", "other"].includes(saidOf(r));  // nothing to correct there
function say(r, said) {
  answers()[keyOf(r)] = {report: r.report, id: r.id, date: r.date, defect: r.defect, severity: r.severity, confidence: r.confidence, said};
  keepAnswers();
}
function keepAnswers() {
  try { localStorage.setItem(SAID, JSON.stringify(answers())); } catch {}
  for (const host of document.querySelectorAll(".answers")) host.outerHTML = answersLine();
}
const GRAVE = {critical: "bad", major: "bad", moderate: "warn"}, VERDICTS = {acceptable: ["Holds up", "good"], defective: ["Defective", "bad"], insufficient_evidence: ["Cannot tell", "warn"]};
const DEFECTS = {reference_error: "the ground truth may be wrong", under_segmentation: "a part is missed", over_segmentation: "too much is taken", boundary_error: "its border is off", missing_structure: "missing",
                 hallucinated_structure: "not in the image", spurious_structure: "an extra piece", leak: "leaks into its neighbor", holes: "has holes", fragmentation: "in pieces", blur: "blurred", intensity_bias: "intensities are off", artifact: "an artifact", geometry_error: "its geometry is off"};
// The pictures of a place, the first one shown: the two contours over the image, or a synthesis beside what it was made from.
const SHOTS = {synthesis: [["synthetic", "Result"], ["target", "Target"], ["source", "Source"]]}, shots = dataset => SHOTS[SETS[dataset].task] ?? [["contours", "Contours"], ["image", "Image"]];
const reportAt = r => `${HUB}/datasets/${encodeURI(r.report)}`, shotAt = (r, shot) => `${reportAt(r)}/judge/${r.id}-${shot}.png`;
const structureOf = r => r.structure.replaceAll("_", " ");
// A text without what it cites of its own report (v012, m003, l01, o002).
const CITED = /\b[vlmo]\d{2,3}\b/, uncited = text => text.replace(/\s*\(([^()]*)\)/g, (all, inside) => { if (!CITED.test(inside)) return all; const kept = inside.split(/[;,]\s*/).filter(part => !CITED.test(part)).join(", "); return kept && ` (${kept})`; }).replace(/^Leads? l\d+[:,] /, "").replace(/.+/s, all => all.split(/(?<=[.;]) +/).filter(said => !CITED.test(said)).join(" ") || all).replace(/^[a-z]{2}/, c => c[0].toUpperCase() + c[1]);
// The same place, found on several results: the gravest remark alone, with how many results it was seen on. [index, remark, results]
const gathered = remarks => { const kept = [];
  for (const [i, r] of remarks) { const same = kept.find(([, k]) => k.case === r.case && k.structure === r.structure && r.box[0].every((low, a) => { const mid = (low + r.box[1][a]) / 2; return mid > k.box[0][a] && mid < k.box[1][a]; }));
    same ? same[2]++ : kept.push([i, r, 1]); }
  return kept; };

// The question under a remark, and its answers.
const RIGHT = ["right", "wrong", "other"];
function question(dataset, r) {
  const truth = SETS[dataset].task === "synthesis" ? "target" : "ground truth", [blamed, other] = r.truth ? [truth, "result"] : ["result", truth], said = saidOf(r);
  return `<p class="ask" data-script data-about="${esc(JSON.stringify([dataset, {report: r.report, id: r.id, date: r.date, defect: r.defect, severity: r.severity, confidence: r.confidence, truth: r.truth}]))}"><span>Is the ${blamed} wrong here?</span>`
    + ["Yes", "No", `No, the ${other} is wrong`].map((text, k) => `<button type="button" data-say="${RIGHT[k]}" aria-pressed="${said === RIGHT[k]}">${text}</button>`).join("") + `</p>`;
}
// A remark as a card. `i`: its place in the dataset's, for its buttons; none in a report, which is read whole.
function finding(dataset, i, r, times = 1) {
  const [, first, rest] = /^(.{20,}?[.;])\s+(.+)$/s.exec(uncited(r.text)) ?? [, uncited(r.text)], at = esc(`${dataset}|${i}`), [[shown]] = shots(dataset), name = structureOf(r);  // its first sentence is its title
  return `<li class="find"><figure><img src="${esc(shotAt(r, shown))}" alt="${esc(`${name || "The place"}, case ${r.case}`)}" loading="lazy" decoding="async">
      <figcaption data-script>${shots(dataset).map(([shot, title], k) => `<button type="button" data-shot="${shot}" aria-pressed="${!k}">${title}</button>`).join("")}</figcaption></figure>
    <div><p class="of">${tag(r.severity, GRAVE[r.severity] ?? "")} ${esc([i === null ? "" : r.case, name, r.truth && i !== null ? "" : DEFECTS[r.defect]].filter(Boolean).join(" · "))}</p>
      <h4>${esc(first.replace(/[.;]$/, ""))}</h4>
      ${!rest ? "" : i === null ? `<p>${esc(rest)}</p>` : `<details><summary>Read on</summary><p>${esc(rest)}</p></details>`}
      <p class="sure">${Math.round(100 * r.confidence)}% sure${times > 1 ? ` · seen on ${times} results` : ""}</p>
      ${question(dataset, r)}
      ${i === null ? "" : `<p class="acts">${r.truth ? `<a class="btn" data-plain href="#/dataset/${esc(dataset)}/truth/${esc(slug(r.case))}">Repair</a>` : ""}${r.truth && drawable(dataset).length ? `<button class="btn primary" data-script type="button" data-remark="${at}" data-correct>Repair <small>+${worth(r.severity)}</small></button>` : ""}<button class="btn" data-script type="button" data-remark="${at}">Look</button><button class="btn" data-script type="button" data-remark="${at}" data-report>Report</button></p>`}</div></li>`;
}
const CONTOURS = `<p class="key contours"><span><i class="truth"></i> ground truth</span><span><i class="result"></i> result</span><span><i class="place"></i> the place</span></p>`;
const findings = (dataset, lines) => `${SHOTS[SETS[dataset].task] ? "" : CONTOURS}<ul class="finds">${lines.map(line => finding(dataset, ...line)).join("")}</ul>`;
// A dataset's ground truth, where it may be wrong.
function scouted(name) {
  const all = gathered(Object.entries(SETS[name].scout ?? []).filter(([, r]) => r.truth)), left = all.filter(([, r]) => !setAside(r));
  return !all.length ? "" : `<div id="scouted" data-dataset="${esc(name)}"><h3>${left.length ? `${left.length} place${left.length > 1 ? "s" : ""} where it may be wrong` : "Where it may be wrong"} <span class="dim">Found by KonfAI Scout, a vision model, as it read results: to be judged by a person.</span></h3>`
    + findings(name, left) + (all.length > left.length ? fold(`${all.length - left.length} you found right as they are`, findings(name, all.filter(([, r]) => setAside(r)))) : "") + answersLine() + `</div>`;
}
// A method's results Scout read, on its page: where it found them wrong.
function scoutOn(name) {
  const read = Object.keys(SETS).flatMap(d => Object.entries(SETS[d].scout ?? []).filter(([, r]) => !r.truth && known(r.method) === name).map(([i, r]) => [d, i, r]));
  return !read.length ? "" : `<section id="scout"><h2>Where it goes wrong <span class="dim">Found by KonfAI Scout, a vision model that read some of its results.</span></h2>`
    + Object.entries(Object.groupBy(read, ([d]) => d)).map(([d, list]) => fold(`${esc(SETS[d].title)} <span class="dim">${list.length} remark${list.length > 1 ? "s" : ""}</span>`, findings(d, list.map(([, i, r]) => [i, r])))).join("") + answersLine() + `</section>`;
}
// A remark's buttons: the case opened where it is, to look at with the result Scout read or to correct; its whole report.
function onRemark(button) {
  const [dataset, i] = button.dataset.remark.split("|"), r = SETS[dataset].scout[i], [low, high] = r.box, at = {mm: low.map((v, a) => (a < 2 ? -1 : 1) * (v + high[a]) / 2), size: Math.max(...high.map((v, a) => v - low[a]))};  // LPS to RAS
  if ("report" in button.dataset) return readReport(dataset, r);
  const [kind] = "correct" in button.dataset ? drawable(dataset) : [];
  openViewer(dataset, r.case, r.method, () => { look.at = at; kind ? retouch(kind, at, r) : show(); });
}
function onShot(button) {
  const image = button.closest("figure").querySelector("img");
  image.src = image.src.replace(/-[a-z]+\.png$/, `-${button.dataset.shot}.png`);
  for (const other of button.parentElement.children) other.setAttribute("aria-pressed", other === button);
}

// The report a remark comes from, whole, in a dialog: what Scout concludes, everything it saw, and how it read.
async function readReport(dataset, r) {
  const box = pick("report"), body = document.createElement("div"), folder = reportAt(r);  // its own: a report read late finds another in the dialog
  box.querySelector("div").replaceWith(body);
  body.innerHTML = `<p class="small">Reading the report from Hugging Face...</p>`;
  box.showModal();
  try {
    const reply = await fetch(`${folder}/report.json`);
    if (!reply.ok) throw Error(reply.status);
    const {conclusion, observations, views, measurements, created_at, duration_s, config} = await reply.json(), [verdict, tone] = VERDICTS[conclusion?.verdict] ?? VERDICTS.insufficient_evidence;
    const scores = Object.entries(measurements.find(m => m.reference)?.values ?? {}).map(([key, value]) => [key.split(":").slice(2).join(" "), value]).filter(([key, value]) => key && !/ \d+$/.test(key) && Number.isFinite(value)).slice(0, 4);
    const seen = observations.filter(o => o.kind !== "measured_property").sort((a, b) => Object.keys(WORTH).indexOf(b.severity) - Object.keys(WORTH).indexOf(a.severity) || b.confidence - a.confidence);
    body.innerHTML = `<div class="eyebrow">${esc(SETS[dataset].title)} · ${esc(r.case)}</div><h2 id="report-title">KonfAI Scout's report ${tag(verdict, tone)}</h2>
      <p class="lead">${esc(uncited(conclusion?.summary ?? "It came to no conclusion."))}</p>
      ${facts([["Result of", esc(title(r.method, dataset))], ["Structure", esc(structureOf(r))], ...scores.map(([key, value]) => [esc(key), esc(value.toFixed(3))]), ["Read by", esc(config.model)], ["On", esc(created_at.slice(0, 10))], ["It looked at", `${views.length} pictures, in ${Math.max(1, Math.round(duration_s / 60))} min`]].filter(([, value]) => value))}
      <h3>${seen.length ? `What it saw <span class="dim">${seen.length} remark${seen.length > 1 ? "s" : ""}, the gravest first.</span>` : "It saw nothing wrong."}</h3>
      ${findings(dataset, seen.map(o => [null, {...r, id: o.id, truth: o.defect === "reference_error", severity: o.severity, confidence: o.confidence, defect: o.defect, text: o.description}]))}
      <p class="small">A vision model's reading, to be judged by a person. <a href="${esc(folder.replace("/resolve/", "/tree/"))}" rel="noopener">Every picture and measure, on Hugging Face</a></p>`;
  } catch (error) { body.innerHTML = `<p class="note">The report could not be read: ${esc(failed(error))}.</p>`; }
}

// An answer: said again, it is taken back. One remark at a time, the next one comes.
function onSay(button) {
  const line = button.parentElement, [dataset, r] = JSON.parse(line.dataset.about), again = button.getAttribute("aria-pressed") === "true";
  if (again) { delete answers()[keyOf(r)]; keepAnswers(); } else say(r, button.dataset.say);
  if (line.closest(".judging")) return judge();
  line.outerHTML = question(dataset, r);
}
// Every remark nobody answered here, one at a time and in no order, so that what is learned of Scout does not depend on
// which ones readers like. Neither the method nor how sure Scout is are shown: they would answer for the reader.
const unanswered = () => ORDER.flatMap(d => Object.entries(SETS[d].scout ?? []).filter(([, r]) => !saidOf(r)).map(([i, r]) => [d, i, r]));
function judge() {
  const box = pick("report"), left = unanswered(), [d, i, r] = left[Math.floor(Math.random() * left.length)] ?? [];
  box.querySelector("div").innerHTML = `<div class="judging"><div class="eyebrow">${d ? `${esc(SETS[d].title)} · ${left.length.toLocaleString("en")} to go` : "Done"}</div><h2 id="report-title">Is KonfAI Scout right?</h2>`
    + (d ? findings(d, [[i, r]]) + `<p class="actions"><button class="btn" type="button" data-play="judge">Skip</button></p>` : `<p>You answered every one of its remarks: thank you.</p>`) + answersLine() + `</div>`;
  if (!box.open) box.showModal();
  box.scrollTop = 0;
}

// What is not sent yet, and the way to send it: a pull request with one file, under the reader's name.
let sentTo = "";  // what the last sending said
const waiting = () => Object.values(answers()).filter(a => !a.sent);
function answersLine() {
  const n = waiting().length, who = hfSigned();
  return `<p class="answers small" data-script role="status">${n ? `${n} answer${n > 1 ? "s" : ""}, in this browser only. <button class="chip" type="button" data-answers>${!D.hf_client ? "Save them, to send" : who ? `Send as ${esc(who.name)}` : "Sign in with Hugging Face to send them"}</button> ` : ""}${sentTo}</p>`;
}
const SENDING = "Sending...";
// Whoever does not sign in, known by a number of their browser's: who changes their mind is counted once.
const reader = () => { try { return localStorage["fidopt-reader"] ??= crypto.randomUUID(); } catch { return ""; } };
async function sendAnswers() {
  const mine = waiting(), who = hfSigned();
  if (sentTo === SENDING) return;  // pressed twice
  if (D.hf_client && !who) return hfSignIn();
  const name = `${new Date().toISOString().replace(/\D/g, "").slice(0, 14)}-${plainName(who?.name) || "reader"}.json`;
  const file = new Blob([JSON.stringify({by: who?.name ?? "", ...(who ? {} : {reader: reader()}), answers: mine.map(({sent, ...a}) => a)}, null, 1) + "\n"], {type: "application/json"});
  if (!who) {
    download(file, name);
    sentTo = `Saved as ${name}: drop it on <a href="${HUB}/datasets/${ANSWERS}/upload/main/scout/answers" target="_blank" rel="noopener">this page of Hugging Face</a> and open a pull request.`;
  } else try {
    sentTo = SENDING;
    keepAnswers();
    const done = await (await loadHub()).uploadFiles({repo: {type: "dataset", name: ANSWERS}, accessToken: who.token, files: [{path: `scout/answers/${name}`, content: file}],
      commitTitle: `${mine.length} answers to KonfAI Scout's remarks`, commitDescription: "Whether KonfAI Scout is right, said on fidopt.io.", isPullRequest: true, useXet: false});
    sentTo = `Sent: thank you. ${String(done?.pullRequestUrl).startsWith(`${HUB}/`) ? `<a href="${esc(done.pullRequestUrl)}" rel="noopener">Its pull request</a>` : ""}`;
  } catch (error) { sentTo = `Not sent: ${esc(failed(error))}.`; return keepAnswers(); }
  for (const a of mine) a.sent = true;
  keepAnswers();
}
