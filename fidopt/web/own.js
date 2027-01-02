// A method of the reader's own on a dataset's development cases, without a terminal: the cases saved from the corpus, as
// fidopt get brings them, and the results scored in the page, as fidopt score --dev does. Nothing is sent.
const inWords = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
// What is scored here: a label map against the truth's, neither with a region to leave out.
const scoredHere = set => set.task === "segmentation" && !set.ignore;

function ownSection(dataset) {
  const set = SETS[dataset], cases = set.development, word = NOUN[set.task];
  if (!cases?.length) return "";
  const section = body => `<section id="own" data-dataset="${esc(dataset)}" data-script>${fold("<h2>Try your own method</h2>", body)}</section>`, name = `In its commands, this dataset is <code>${esc(dataset)}</code>.`;
  if (!onHub(dataset))
    return section(`<p class="small">Its license keeps its cases off Hugging Face: <a href="${DOCS("evaluate")}">fidopt builds them on your computer</a> from the provider's files, and scores your results. ${name}</p>`);
  const files = Object.keys(CASE_FILES[set.task]).filter(file => hasFile(dataset, file)).map(file => `<code>${file}${/landmarks/.test(file) ? ".csv" : ".nii.gz"}</code>`);
  const give = !scoredHere(set) ? `<p class="small">Then score your results <a href="${DOCS("evaluate")}">in a terminal</a>. ${name}</p>` : `<fieldset><legend>2. Give your results</legend>
      <p class="small">One label map a case, named after it: <code>${esc(slug(cases[0]))}.nii.gz</code>. Labels: ${Object.entries(set.truth.labels).map(([id, text]) => `<b>${esc(id)}</b>&nbsp;${esc(text)}`).join(" · ")}</p>
      <input type="file" multiple data-own aria-label="Your results">
      <p class="small" role="status"></p><div class="scroll" data-scores></div></fieldset>`;
  return section(`<p class="small">On ${inWords(cases.length, `development ${word}`)}, kept for tuning. ${scoredHere(set) ? "Your results are scored in this page: nothing is sent, nothing to install." : ""}</p>
    <div class="form-card"><fieldset><legend>${scoredHere(set) ? "1. " : ""}Take the ${word}s</legend>
      <p class="small">Each in a folder of its name: ${series(files)}.</p>
      <button class="btn primary" type="button" data-take>Save the ${inWords(cases.length, word)}</button>
      <p class="small" role="status"></p></fieldset>${give}</div>`);
}

// Files under their names, [name, Blob] of each, as one .tar: folders, for a browser that lets a page choose none.
function tar(files) {
  return new Blob([...files.flatMap(([name, blob]) => {
    const cut = name.indexOf("/"), head = new Uint8Array(512), put = (at, text) => head.set(new TextEncoder().encode(text), at), octal = (n, digits) => n.toString(8).padStart(digits, "0");
    put(0, name.slice(cut + 1)); put(345, name.slice(0, cut)); put(100, "0000644"); put(108, "0000000"); put(116, "0000000"); put(124, octal(blob.size, 11)); put(136, octal(Math.floor(Date.now() / 1000), 11)); put(156, "0"); put(257, "ustar\0" + "00");
    put(148, " ".repeat(8));  // its checksum, counted as spaces
    put(148, `${octal(head.reduce((sum, byte) => sum + byte), 6)}\0`);
    return [head, blob, new Uint8Array(-blob.size & 511)];
  }), new Uint8Array(1024)]);
}
// The development cases, whole, from Hugging Face to a folder the reader chooses, or to one archive of the same folders.
async function takeCases(button) {
  const {dataset} = button.closest("#own").dataset, set = SETS[dataset], state = button.nextElementSibling, cases = set.development, kept = [];
  const folder = window.showDirectoryPicker && await showDirectoryPicker({mode: "readwrite"}).catch(() => null);
  if (folder === null) return;
  const home = await folder?.getDirectoryHandle(dataset, {create: true}), failures = [];
  button.disabled = true;
  for (const [at, pair] of cases.entries()) {
    state.textContent = `${pair}: ${at + 1} of ${cases.length}…`;
    try {
      const whole = [];  // a case is kept once every file of it is read
      for (const [file, key] of Object.entries(CASE_FILES[set.task]).filter(([file]) => hasFile(dataset, file))) {
        const points = key.startsWith("points"), name = `${file}${points ? ".csv" : ".nii.gz"}`;
        const image = points ? await fetch(HF(dataset).corpus + caseFiles(dataset, pair)[key]) : await readWhole(dataset, pair, file, null);
        if (points ? !image.ok : !image) {
          if (set.task === "registration" && /labels|landmarks/.test(file)) continue;  // a pair has labels, landmarks or both
          throw new Error(`its ${file} is not on Hugging Face`);
        }
        const blob = points ? await image.blob() : await gzipped(image);
        whole.push([name, blob]);
      }
      const into = await home?.getDirectoryHandle(slug(pair), {create: true});
      for (const [name, blob] of whole)
        if (!into) kept.push([`${dataset}/${slug(pair)}/${name}`, blob]);
        else await blob.stream().pipeTo(await (await into.getFileHandle(name, {create: true})).createWritable());
    } catch (error) { failures.push(`${pair}: ${failed(error)}`); }
  }
  if (kept.length) download(tar(kept), `${dataset}.tar`);
  button.disabled = false;
  state.textContent = failures.length ? `Not saved: ${failures.join("; ")}.` : `Saved: ${inWords(cases.length, NOUN[set.task])} in ${folder ? `${folder.name}/${dataset}` : `${dataset}.tar`}.`;
}

// The dataset's evaluation (fidopt/evaluation/segmentation.yml, whose twin this is) as one KonfAI configuration, with the
// structures the result lacks and, read the other way round, those it holds that the truth lacks.
function evaluation(set) {
  const ids = Object.keys(set.truth.labels).map(Number), given = set.truth.tolerance_mm ?? 1, within = id => typeof given === "object" ? given[set.truth.labels[id]] ?? 1 : given;
  const surfaces = [...Map.groupBy(ids, within)].map(([tolerance, labels], at) => [`SurfaceDice${at ? `#${at + 1}` : ""}`, {tolerance, labels}]);
  const lacks = Object.fromEntries(ids.map(id => [`MissingLabels#${id}`, {labels: [id]}]));
  const group = name => ({groups_dest: {[name]: {transforms: "None"}}}), against = (target, criteria) => ({targets_criterions: {[target]: {criterions_loader: criteria}}});
  return {Evaluator: {train_name: "Score", metrics: {
    Result: against("Truth", {Dice: {labels: ids}, HD95: {labels: ids}, ...Object.fromEntries(surfaces), ...lacks}), Truth: against("Result", lacks)},
    Dataset: {groups_src: {Volume_0: group("Result"), Reference_0: group("Truth")}, subset: "None", dataset_filenames: ["./Dataset:mha"], validation: "None"}}};
}
const mean = values => values.length ? values.reduce((sum, v) => sum + v, 0) / values.length : null;
// KonfAI's report as fidopt's rows (evaluation.rows_segmentation, tables.on_own): the means over the structures the case's
// truth holds and those written where it has none (but those it does not annotate), one missed or written for nothing at 0, the distance over those
// produced; a structure no result holds is left out.
function ownRows(set, report, cases) {
  const read = cases.map((_, at) => {
    const per = {}, lacks = {Result: new Set(), Truth: new Set()}, name = `P${String(at).padStart(3, "0")}`;
    for (const [key, values] of Object.entries(report.case)) {
      const [output, , measure, id] = key.split(":"), [kind, which = "1"] = measure.split("#");  // KonfAI writes the first without its number
      if (kind === "MissingLabels") values[name] && lacks[output].add(which);
      else if (id in set.truth.labels && Number.isFinite(values[name])) (per[id] ??= {})[kind] = values[name];
    }
    const held = Object.keys(per).filter(id => "Dice" in per[id]);
    const extra = [...lacks.Truth], unannotated = set.truth.not_annotated?.[cases[at]] ?? [];
    return {per, held, made: held.filter(id => !lacks.Result.has(id)), extra, wrong: extra.filter(id => !unannotated.includes(set.truth.labels[id]))};
  });
  const written = new Set(read.flatMap(({made, extra}) => [...made, ...extra]));
  return Object.fromEntries(read.map(({per, held, made, wrong}, at) => {
    const over = key => mean([...held.filter(id => written.has(id)).map(id => per[id][key]), ...wrong.map(() => 0)]);
    return [cases[at], {dice: over("Dice"), sdice: over("SurfaceDice"), hd95: mean(made.map(id => per[id].HD95)),
      structures: Object.fromEntries(held.filter(id => written.has(id)).map(id => [id, {dice: per[id].Dice, sdice: per[id].SurfaceDice, hd95: made.includes(id) ? per[id].HD95 : null}]))}];
  }));
}

async function scoreOwn(input) {
  const {dataset} = input.closest("#own").dataset, set = SETS[dataset], state = input.nextElementSibling, table = state.nextElementSibling;
  // each file to the case its name holds, the longest: spleen_13 before spleen_1
  const named = new Map(), strange = [];
  for (const file of input.files) {
    const [pair] = set.development.filter(pair => file.name.includes(slug(pair))).sort((a, b) => b.length - a.length);
    pair && !named.has(pair) ? named.set(pair, file) : strange.push(file.name);
  }
  const cases = set.development.filter(pair => named.has(pair)), {corpus} = HF(dataset);
  table.innerHTML = "";
  if (!cases.length) return state.textContent = `No file is named after a case: ${slug(set.development[0])}.nii.gz, say.`;
  input.disabled = true;
  state.textContent = "Reading the ground truth…";
  try {
    const {call, listed} = await import("/npm/-fideus-labs/konfai-edge-0.1.1/js/konfai-elements.js"), app = {name: "Score", files: Object.fromEntries(Object.entries({
      "app.json": {display_name: "Score", short_description: "", description: "", tta: 0, mc_dropout: 0, models: [], inputs: {}, outputs: {}, inputs_evaluations: {Score: {"Evaluation.yml": {
        Result: {display_name: "Result", volume_type: "SEGMENTATION", required: true}, Truth: {display_name: "Truth", volume_type: "SEGMENTATION", required: true}}}}},
      "Evaluation.yml": evaluation(set)}).map(([name, content]) => [name, new File([JSON.stringify(content)], name)]))};
    const inputs = listed({Result: cases.map(pair => named.get(pair)), Truth: cases.map(pair => new URL(corpus + caseFiles(dataset, pair).labels_fixed))});
    const {files} = await call("evaluation", {app, file: "Evaluation.yml", inputs}, ({progress}) => { if (progress?.share) state.textContent = `Scoring: ${Math.floor(100 * progress.share)}%`; });
    const report = JSON.parse(await Object.entries(files).find(([name]) => name.endsWith("Metric_TRAIN.json"))[1].text());
    const rows = ownRows(set, report, cases), measures = ["dice", "sdice", "hd95"];
    if (Object.values(rows).every(row => row.dice === null)) throw new Error("no map holds a structure of this dataset, under the labels above");
    const line = (name, row) => `<tr><th scope="row">${name}</th>${measures.map(k => `<td>${row[k] === null ? "" : shown(k, row[k])}</td>`).join("")}</tr>`;
    const average = of => Object.fromEntries(measures.map(k => [k, mean(of.map(row => row[k]).filter(Number.isFinite))])), each = Object.values(rows);
    const written = Object.entries(set.truth.labels).filter(([id]) => each.some(row => row.structures[id])), head = measures.map(k => label(k, dataset));
    // the means over the cases, then each case; the table shows a case by its mean, the file by each structure too
    const means = [["mean", average(each)], ...written.map(([id, text]) => [text, average(each.map(row => row.structures[id]).filter(Boolean))])];
    const csv = csvText([["case", "structure", ...head], ...[[`all ${cases.length}`, means], ...cases.map(pair => [pair, [["mean", rows[pair]], ...written.map(([id, text]) => [text, rows[pair].structures[id]])]])]
      .flatMap(([name, of]) => of.filter(([, row]) => row).map(([text, row]) => [name, text, ...measures.map(k => row[k] === null ? null : +row[k].toFixed(5))]))]);
    table.innerHTML = `<table><thead><tr><th></th>${head.map(text => `<th scope="col">${esc(text)}</th>`).join("")}</tr></thead><tbody>${means.slice(0, written.length < 2 ? 1 : undefined).map(([text, row], at) =>
      line(at ? esc(text.replaceAll("_", " ")) : "<b>Your method</b>", row)).join("")}${cases.map(pair => line(esc(pair), rows[pair])).join("")}</tbody></table>`;
    const lacking = set.development.length - cases.length;
    state.textContent = [`Scored on ${inWords(cases.length, "development case")}, ${surfaceWithin(dataset)}.${ranked(dataset).length ? " The leaderboard is on the test cases." : ""}`, lacking ? `${inWords(lacking, "case")} without a result.` : "", strange.length ? `Not read: ${strange.join(", ")}.` : ""].filter(Boolean).join(" ");
    state.insertAdjacentHTML("beforeend", ` <a download="${esc(dataset)}.csv" href="${URL.createObjectURL(new Blob([csv], {type: "text/csv"}))}">Save the scores, .csv</a>`);
  } catch (error) { state.textContent = `Not scored: ${failed(error)}.`; }
  input.disabled = false;
}

// A dataset's own case given to a method at work in the page (the run window): the datasets it applies to, and of the one
// chosen the test and the development cases.
const casesFor = dataset => !dataset ? "" : `<option value="">Choose a ${NOUN[SETS[dataset].task]}</option>` + [["Test", SETS[dataset].cases], ["Development", SETS[dataset].development]].map(([text, cases]) => cases?.length
  ? `<optgroup label="${text}">${cases.map(pair => `<option value="${esc(pair)}">${esc(pair)}</option>`).join("")}</optgroup>` : "").join("");
const runsOn = (dataset, method) => RUNS && D.edge.includes(base(method)) && (SETS[dataset].applicable.includes(method) || linesOf(SETS[dataset]).some(line => line.method === method));
function caseChoice(method) {
  const on = ORDER.filter(d => runsOn(d, method));
  return on.length ? `<div class="try"><b>A case of the benchmark</b><select data-try="dataset" aria-label="Dataset">${on.length > 1 ? `<option value="">Choose a dataset</option>` : ""}${on.map(d => `<option value="${esc(d)}">${esc(SETS[d].title)}</option>`).join("")}</select>
    <select data-try="case" aria-label="Case">${casesFor(on.length > 1 ? "" : on[0])}</select><small role="status"></small></div>` : "";
}
// The run window on a case and a method the viewer shows.
function runOn(dataset, pair, method) {
  inWindow(known(method), method);
  const [sets, cases] = pick("over").querySelectorAll(".run:not([hidden]) [data-try]");
  sets.disabled = cases.disabled = true;  // the viewer under it chooses
  sets.value = dataset;
  cases.innerHTML = casesFor(dataset);
  cases.value = pair;
  cases.dispatchEvent(new Event("change", {bubbles: true}));
}
// Landmarks of the corpus (x,y,z a line, LPS) as the fiducial file KonfAI reads; a 2D point has z = 0.
const fiducials = (text, name) => new File([`# Markups fiducial file version = 4.6\n# CoordinateSystem = LPS\n# columns = id,x,y,z\n${text.trim().split("\n").map((line, i) => {
  const [x, y, z = 0] = line.split(","); return `F-${i + 1},${x},${y},${z}`; }).join("\n")}\n`], name);
// A case's truth in the order an app's evaluation takes it: the labels under the app's own values, then the region scored.
async function truthOf(dataset, pair, method) {
  const set = SETS[dataset], {corpus} = HF(dataset), files = caseFiles(dataset, pair), region = path => path && readStore(corpus, path, [], WHOLE);
  if (set.task === "registration") return Promise.all(Object.entries(CASE_FILES.registration).slice(2).map(async ([file, key]) => {
    if (!hasFile(dataset, file)) return null;
    if (key.startsWith("points")) return fetch(corpus + files[key]).then(async reply => reply.ok ? fiducials(await reply.text(), `${file}.fcsv`) : null);
    const image = await readWhole(dataset, pair, file);
    return image && asFile(image, `${file}.nii`);
  }));
  if (set.task === "synthesis") {
    const [target, mask] = await Promise.all([readWhole(dataset, pair, "target", null), region(files.mask)]);
    return [asFile(target, "target.nii"), mask && asFile(mask, "mask.nii")];
  }
  const to = set.matched?.[base(method)] ?? {};
  if (!Object.keys(to).length) return null;  // the app names none of its structures as the dataset does
  const [labels, ignored] = await Promise.all([readWhole(dataset, pair, "labels"), region(files.ignore)]);
  return [asFile({...labels, data: Int32Array.from(labels.data, v => to[v] ?? 0)}, "labels.nii"), ignored && asFile({...ignored, data: ignored.data.map(v => v ? 0 : 1)}, "scored.nii")];
}
// A case's masks, which an app that declares some is given after the images, as fidopt run does: all of them, or none.
async function masksOf(dataset, pair) {
  const {corpus} = HF(dataset), {mask, mask_fixed, mask_moving} = caseFiles(dataset, pair);
  const masks = await Promise.all([mask, mask_fixed, mask_moving].filter(Boolean).map(path => readStore(corpus, path, [], WHOLE)));
  return masks.every(Boolean) ? masks : [];
}
// The case chosen, whole, its images in the order the app takes them, of its channels those the method reads.
async function tryCase(select) {
  const box = select.closest(".run"), asked = () => [...box.querySelectorAll("[data-try]")].map(each => each.value).concat(box.dataset.config), [dataset, pair, config] = asked(), state = box.querySelector(".try small");
  if (!pair) return;
  const set = SETS[dataset], have = set.channels, want = have && factsOf(config).channels, current = () => `${asked()}` === `${[dataset, pair, config]}`;
  state.textContent = `Reading ${pair} from Hugging Face…`;
  // a development case is scored here, and a test case for a method whose score on it is already on the board
  const app = box.querySelector("konfai-app"), line = lineOf(dataset, config), scored = !app.hasAttribute("prompts") && (set.development?.includes(pair) || line);
  const [images, masks, truth] = await Promise.all([Promise.all((set.task === "registration" ? ["fixed", "moving"] : ["image"]).map(file => readWhole(dataset, pair, file, null))), factsOf(config).masks ? masksOf(dataset, pair) : [], scored && truthOf(dataset, pair, config), loaded()]);
  if (!current()) return;  // another was chosen meanwhile
  if (images.some(image => !image)) throw new Error("this case is not on Hugging Face");
  const read = image => { const size = image.data.length / image.components, of = want.map(name => have.indexOf(name) * size), data = new image.data.constructor(size * of.length);
    of.forEach((from, at) => data.set(image.data.subarray(from, from + size), at * size));
    return {...image, data, components: of.length}; };
  // an image given after it is not this case: its truth goes, and its name
  box.given?.abort();
  const {signal} = box.given = new AbortController();
  app.addEventListener("case", () => app.inference.addEventListener("inputs", () => { scoring(app, false); box.querySelector("[data-try=case]").value = ""; }, {once: true, signal}), {once: true, signal});
  scoring(app, truth);
  app.case = {inputs: images.map((image, i) => asFile(want ? read(image) : image, ["image.nii", "moving.nii"][i])).concat(masks.map((mask, i) => asFile(mask, ["mask.nii", "moving_mask.nii"][i]))), references: truth || [], name: `${set.title}, ${pair}`};
  await rowsRead();
  const key = mainMetric(dataset), value = scored && line?.rows?.[pair]?.[key];
  if (current()) state.textContent = value == null || value === false ? "" : `On the leaderboard, this case has a ${label(key, dataset)} of ${shown(key, value)}.`
    + (set.task === "segmentation" ? " A structure drawn where the ground truth has none counts 0 there, and is left out of the score here." : "");
}
