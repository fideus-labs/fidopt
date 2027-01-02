// Repairing ground truths, as a game. Practice: a true label map damaged in the page, scored at once against what it was;
// its points stay in this browser. For real: a place KonfAI Scout doubts, whose points count, under the reader's name on
// Hugging Face, once the maintainers accept the correction (corrections, contribute.js): they judge it, no pixel count does.
const WORTH = {minor: 10, moderate: 20, major: 30, critical: 50}, worth = severity => Object.hasOwn(WORTH, severity) ? WORTH[severity] : 10;
const LIGHT = 2 ** 24;  // voxels: a practice case opens fast
const PLAYED = "fidopt-practice";
let played = null;  // {points, rounds, streak}, read once
const practiced = () => { if (!played) { try { played = JSON.parse(localStorage.getItem(PLAYED)); } catch {} played ??= {points: 0, rounds: 0, streak: 0}; } return played; };

// A level asks more points than the last, and more of the reader: from the third, what is wrong is not said (missing or
// too much); from the fifth, nor is where.
const level = points => Math.floor(Math.sqrt(points / 100)) + 1;

// The places left to repair, on every dataset, or those the reader found right: [dataset, index, remark, results], the gravest first.
const places = (aside = false) => ORDER.filter(d => drawable(d).length).flatMap(d => gathered(Object.entries(SETS[d].scout ?? []).filter(([, r]) => r.truth)).filter(([, r]) => setAside(r) === aside).map(line => [d, ...line]))
  .sort(([,, a], [,, b]) => worth(b.severity) - worth(a.severity));
// Who repaired what, from the corrections proposed: {name: {points, accepted, waiting}}, the most points first.
const repairers = list => Object.entries(Object.groupBy(list.filter(c => c.by), c => c.by)).map(([by, mine]) => { const of = state => mine.filter(c => (c.status === "draft" ? "open" : c.status) === state);
    return {by, points: of("merged").reduce((sum, c) => sum + worth(c.severity), 0), accepted: of("merged").length, waiting: of("open").length}; })
  .filter(r => r.accepted || r.waiting).sort((a, b) => b.points - a.points || b.waiting - a.waiting);

// On the Contribute page: to practice, to repair for real, and who did.
function gameSection() {
  const left = places(), aside = places(true);
  return `<section id="game"><h2>Repair a ground truth <span class="dim">In your browser, with a pen or a model that draws where you click.</span></h2><div class="steps">
      <div><b>Practice</b><h3>Something was damaged: put it back</h3><p>A piece is missing, or there is one too many. Your repair is scored out of 100 at once, and nothing is sent.</p>
        <svg class="bitten" viewBox="0 0 240 96" aria-hidden="true"><path d="M58 20c22-14 52-6 60 14 5 13 1 20-9 24-14 5-10 18-26 24-22 8-46-4-50-26-2-14 10-27 25-36z"/><path class="lost" d="M112 26c14 2 26 14 24 28s-20 22-36 20c4-8 2-12 9-16 10-4 14-11 9-24-1-3-3-6-6-8z"/><path class="pen" d="m186 24-34 30-6 14 14-5 34-31zM178 31l8 8"/></svg>
        <span id="practiced">${progress()}</span><p class="actions" data-script><button class="btn" type="button" data-play="practice">Practice</button></p></div>
      ${left.length || aside.length ? `<div><b>For real</b><h3>${left.length} places may be wrong</h3><p>KonfAI Scout, a vision model, doubts them. A repair earns ${WORTH.minor} to ${WORTH.critical} points, by how grave the error is, once the maintainers accept it.</p>
        <ul class="next">${left.slice(0, 3).map(([d, i, r]) => `<li><img src="${esc(shotAt(r, shots(d)[0][0]))}" alt="" loading="lazy"><span><b>${esc(structureOf(r) || "image")}</b> ${esc(SETS[d].title)}</span><button class="chip" type="button" data-remark="${esc(`${d}|${i}`)}" data-correct aria-label="Repair ${esc(r.case)}">+${worth(r.severity)}</button></li>`).join("")}</ul>
        ${left.length ? `<p class="actions" data-script><button class="btn primary" type="button" data-play="real">Take one</button></p>` : ""}${fold("Or choose a dataset among those it doubts", `<p class="chips" data-script>${ORDER.filter(d => [...left, ...aside].some(([of]) => of === d)).map(d => `<button class="chip" type="button" data-play="${esc(d)}">${esc(SETS[d].title)}<small>${left.filter(([of]) => of === d).length}</small></button>`).join("")}</p>`)}</div>` : ""}
      <div><b>Accepted</b><h3>Who repaired the most</h3><ol id="repairers"><li class="small">Read from Hugging Face.</li></ol></div></div>
      ${unanswered().length ? `<div class="judge" data-script><div><h3>Is KonfAI Scout right?</h3><p>A picture, a question, one tap: your answers are what it is improved with.</p></div><button class="btn" type="button" data-play="judge">Judge its remarks</button></div>` : ""}${answersLine()}</section>`;
}
// The way to the next level, as a bar.
const progress = () => { const {points} = practiced(), at = level(points), from = 100 * (at - 1) ** 2;
  return `<progress max="${100 * at * at - from}" value="${points - from}" aria-label="Points to level ${at + 1}"></progress><small>${practicedLine()}</small>`; };
const practicedLine = () => { const {points, rounds, streak} = practiced(); const at = level(points);
  return rounds ? `Level ${at} · ${points.toLocaleString("en")} points, ${(100 * at * at - points).toLocaleString("en")} to the next level${streak > 1 ? ` · ${streak} good ones in a row` : ""}` : "A round takes a minute."; };
async function drawRepairers() {
  const host = pick("repairers"), list = host && await corrections();
  if (!host) return;
  const best = repairers(list ?? []).slice(0, 10);
  host.innerHTML = !list ? `<li class="small">The corrections cannot be read just now.</li>` : !best.length ? `<li class="small">No repair accepted yet: the first place is free.</li>`
    : `${best.map(r => `<li>${esc(r.by)} <b>${r.points}</b> <span class="dim">${r.accepted} accepted${r.waiting ? `, ${r.waiting} waiting` : ""}</span></li>`).join("")}`;
}

// A round: a place nobody has sent a correction of, one of the gravest five so that two readers rarely take the same; or a
// light case, damaged.
async function play(what) {
  if (what === "judge") return judge();
  if (SETS[what]) return doubts(what);
  if (what === "real") {
    const sent = await corrections(), says = pick("look").open ? pick("look-note") : pick("repairers") ?? pick("correction-state");  // beside the button that was pressed
    const left = sent ? places().filter(([d,, r]) => !sent.unread.includes(corpusOf(d)) && !sent.some(c => c.status !== "closed" && c.dataset === d && c.slug === slug(r.case))) : [];
    if (!left.length) {
      const why = !sent || sent.unread.length ? "Hugging Face does not say which places are taken: try again later." : "Every place has its correction: thank you.";
      if (says) { says.hidden = false; says.innerHTML = says.id === "repairers" ? `<li class="small">${why}</li>` : why; }
      return;
    }
    const [d, i] = left[Math.floor(Math.random() * Math.min(5, left.length))];
    return onRemark({dataset: {remark: `${d}|${i}`, correct: ""}});
  }
  const sets = ORDER.filter(d => SETS[d].task === "segmentation" && drawable(d).includes("labels"));
  for (let tries = 0; tries < 12; tries++) {
    const d = sets[Math.floor(Math.random() * sets.length)], pair = SETS[d].cases[Math.floor(Math.random() * SETS[d].cases.length)];
    const store = await pyramid(HF(d).corpus, caseFiles(d, pair)[CASE_FILES.segmentation.labels]).catch(() => null);
    if (store?.voxels <= LIGHT) return openViewer(d, pair, "identity", () => retouch("labels", null, null, damage));
  }
  if (pick("practiced")) pick("practiced").textContent = "No case could be read from Hugging Face just now.";
}
// A label map damaged in place, at the rim of a structure: a ball of about a tenth of it taken away, or painted over the
// background. What was done, and how many voxels it changed.
function damage(drawn, [nx, ny, nz], pixel, random = Math.random) {
  const count = new Map(), side = [1, nx, nx * ny], flat = nz === 1, rim = new Map();
  for (let i = 0; i < drawn.length; i++) { const s = drawn[i]; if (!s) continue;
    count.set(s, (count.get(s) ?? 0) + 1);
    if (side.some((step, a) => { const at = Math.floor(i / step) % [nx, ny, nz][a]; return at && drawn[i - step] === 0 || at < [nx, ny, nz][a] - 1 && drawn[i + step] === 0; })) { const seen = (rim.get(s)?.[0] ?? 0) + 1; if (random() * seen < 1) rim.set(s, [seen, i]); else rim.get(s)[0] = seen; } }
  const large = [...rim.keys()].filter(s => count.get(s) >= 50), s = (large.length ? large : [...rim.keys()])[Math.floor(random() * (large.length || rim.size))];
  if (!s) return null;
  const middle = rim.get(s)[1], at = [middle % nx, Math.floor(middle / nx) % ny, Math.floor(middle / nx / ny)], size = 0.2 * count.get(s) * pixel[0] * pixel[1] * (flat ? 1 : pixel[2]);
  const r = Math.max(flat ? Math.sqrt(size / Math.PI) : Math.cbrt(size * 0.75 / Math.PI), 2.5 * Math.min(...pixel.slice(0, flat ? 2 : 3))), adds = random() < 0.5, from = adds ? 0 : s, to = adds ? s : 0;
  const [a, b, c] = [nx, ny, nz].map((n, k) => { const reach = Math.floor(r / pixel[k]); return [Math.max(0, at[k] - reach), Math.min(n - 1, at[k] + reach)]; });
  let changed = 0;
  for (let z = c[0]; z <= c[1]; z++) for (let y = b[0]; y <= b[1]; y++) for (let x = a[0]; x <= a[1]; x++) {
    const i = x + nx * (y + ny * z);
    if (drawn[i] === from && Math.hypot((x - at[0]) * pixel[0], (y - at[1]) * pixel[1], flat ? 0 : (z - at[2]) * pixel[2]) <= r) { drawn[i] = to; changed++; } }
  return {structure: s, adds, at, r, changed};
}
// Out of 100: how much of the damage is gone, less what was broken elsewhere.
const repaired = (drawn, whole, changed) => { let wrong = 0; for (let i = 0; i < whole.length; i++) wrong += drawn[i] !== whole[i]; return Math.round(100 * Math.max(0, 1 - wrong / changed)); };
// The round scored: what is still wrong is shown in red, and the button leads to the next one.
function scoreRound() {
  const {nv, draw} = look, {whole, changed} = draw.round, points = repaired(nv.drawBitmap, whole, changed), said = practiced(), was = level(said.points);
  Object.assign(said, {points: said.points + points, rounds: said.rounds + 1, streak: points >= 80 ? said.streak + 1 : 0});
  try { localStorage.setItem(PLAYED, JSON.stringify(said)); } catch {}
  draw.round.done = true;
  draw.touched = false;
  nv.setDrawingEnabled(false);
  nv.drawLut.lut.set([255, 60, 60, 255], 4 * 255);
  for (let i = 0; i < whole.length; i++) if (nv.drawBitmap[i] !== whole[i]) nv.drawBitmap[i] = 255;
  nv.refreshDrawing(false);
  nv.updateGLVolume();  // the red, which the pens do not have
  goTo(nv, draw.round.place);
  pick("look-note").hidden = true;
  pick("draw-task").innerHTML = `<div class="eyebrow">${level(said.points) > was ? "New level!" : points === 100 ? "Perfect" : points >= 80 ? "Well repaired" : "Not yet"}</div>
    <p class="score"><b>${points}</b> out of 100</p>${points === 100 ? "" : `<p>In red, what is still wrong.</p>`}${progress()}`;
  pick("draw-keep").textContent = "Next one";
  if (pick("practiced")) pick("practiced").innerHTML = progress();
}
