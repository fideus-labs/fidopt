// A method of the reader's own on a dataset's development cases, without a terminal: the cases saved from the corpus, as
// fidopt get brings them, and the results scored in the page, as fidopt score --dev does. Nothing is sent.
const inWords = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
// What is scored here: a label map against the truth's, neither with a region to leave out.
const scoredHere = set => set.task === "segmentation" && !set.ignore;

function ownSection(dataset) {
  const set = SETS[dataset], cases = set.development, word = NOUN[set.task];
  if (!cases?.length) return "";
  const files = Object.keys(CASE_FILES[set.task]).filter(file => hasFile(dataset, file)).map(file => `<code>${file}${/landmarks/.test(file) ? ".csv" : ".nii.gz"}</code>`);
  const give = !scoredHere(set) ? `<p class="small">Then score your results <a href="${DOCS("evaluate")}">in a terminal</a>.</p>` : `<fieldset><legend>2. Give your results</legend>
      <p class="small">One label map a case, named after it: <code>${esc(slug(cases[0]))}.nii.gz</code>. Labels: ${Object.entries(set.truth.labels).map(([id, text]) => `<b>${esc(id)}</b>&nbsp;${esc(text)}`).join(" · ")}</p>
      <input type="file" multiple data-own aria-label="Your results">
      <p class="small" role="status"></p><div class="scroll" data-scores></div></fieldset>`;
  return `<section id="own" data-dataset="${esc(dataset)}" data-script><h2>Try your own method</h2>
    <p class="small">On ${inWords(cases.length, `development ${word}`)}, kept for tuning. ${scoredHere(set) ? "Your results are scored in this page: nothing is sent, nothing to install." : ""}</p>
    <div class="form-card"><fieldset><legend>${scoredHere(set) ? "1. " : ""}Take the ${word}s</legend>
      <p class="small">Each in a folder of its name: ${series(files)}.</p>
      <button class="btn primary" type="button" data-take>Save the ${inWords(cases.length, word)}</button>
      <p class="small" role="status"></p></fieldset>${give}</div></section>`;
}

// The development cases, whole, from Hugging Face to a folder the reader chooses; one by one to the downloads of a browser
// that lets a page choose none.
async function takeCases(button) {
  const {dataset} = button.closest("#own").dataset, set = SETS[dataset], state = button.nextElementSibling, cases = set.development;
  const folder = window.showDirectoryPicker && await showDirectoryPicker({mode: "readwrite"}).catch(() => null);
  if (folder === null) return;
  const home = await folder?.getDirectoryHandle(dataset, {create: true}), failures = [];
  button.disabled = true;
  for (const [at, pair] of cases.entries()) {
    state.textContent = `${pair}: ${at + 1} of ${cases.length}…`;
    try {
      const into = await home?.getDirectoryHandle(slug(pair), {create: true});
      for (const [file, key] of Object.entries(CASE_FILES[set.task]).filter(([file]) => hasFile(dataset, file))) {
        const points = key.startsWith("points"), name = `${file}${points ? ".csv" : ".nii.gz"}`;
        const image = points ? await fetch(HF(dataset).corpus + caseFiles(dataset, pair)[key]) : await readWhole(dataset, pair, file, null);
        if (points ? !image.ok : !image) continue;  // a pair has labels, landmarks or both
        const blob = points ? await image.blob() : await gzipped(image);
        if (!into) download(blob, `${slug(pair)}_${name}`);
        else await blob.stream().pipeTo(await (await into.getFileHandle(name, {create: true})).createWritable());
      }
    } catch (error) { failures.push(`${pair}: ${failed(error)}`); }
  }
  button.disabled = false;
  state.textContent = failures.length ? `Not saved: ${failures.join("; ")}.` : `Saved: ${inWords(cases.length, NOUN[set.task])}${folder ? ` in ${folder.name}/${dataset}` : ""}.`;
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
// truth holds and those written where it has none, one missed or written for nothing at 0, the distance over those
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
    return {per, held, made: held.filter(id => !lacks.Result.has(id)), extra: [...lacks.Truth]};
  });
  const written = new Set(read.flatMap(({made, extra}) => [...made, ...extra]));
  return Object.fromEntries(read.map(({per, held, made, extra}, at) => {
    const over = key => mean([...held.filter(id => written.has(id)).map(id => per[id][key]), ...extra.map(() => 0)]);
    return [cases[at], {dice: over("Dice"), sdice: over("SurfaceDice"), hd95: mean(made.map(id => per[id].HD95))}];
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
    const all = Object.fromEntries(measures.map(k => [k, mean(Object.values(rows).map(row => row[k]).filter(Number.isFinite))]));
    table.innerHTML = `<table><thead><tr><th></th>${measures.map(k => `<th scope="col">${esc(label(k, dataset))}</th>`).join("")}</tr></thead><tbody>${line("<b>Your method</b>", all)}${cases.map(pair => line(esc(pair), rows[pair])).join("")}</tbody></table>`;
    const lacking = set.development.length - cases.length;
    state.textContent = [`Scored on ${inWords(cases.length, "development case")}: the leaderboard is on the test cases.`, lacking ? `${inWords(lacking, "case")} without a result.` : "", strange.length ? `Not read: ${strange.join(", ")}.` : ""].filter(Boolean).join(" ");
  } catch (error) { state.textContent = `Not scored: ${failed(error)}.`; }
  input.disabled = false;
}

// A dataset's own case given to a method at work in the page (the run window): the datasets it applies to, and of the one
// chosen the development and the test cases.
const casesFor = dataset => `<option value="">Choose a ${NOUN[SETS[dataset].task]}</option>` + [["Development", SETS[dataset].development], ["Test", SETS[dataset].cases]].map(([text, cases]) => cases?.length
  ? `<optgroup label="${text}">${cases.map(pair => `<option value="${esc(pair)}">${esc(pair)}</option>`).join("")}</optgroup>` : "").join("");
const runsOn = (dataset, method) => RUNS && D.edge.includes(base(method)) && (SETS[dataset].applicable.includes(method) || linesOf(SETS[dataset]).some(line => line.method === method));
function caseChoice(method) {
  const on = ORDER.filter(d => runsOn(d, method));
  return on.length ? `<div class="try"><b>A case of the benchmark</b><select data-try="dataset" aria-label="Dataset">${on.map(d => `<option value="${esc(d)}">${esc(SETS[d].title)}</option>`).join("")}</select>
    <select data-try="case" aria-label="Case">${casesFor(on[0])}</select><small role="status"></small></div>` : "";
}
// The run window on a case and a method the viewer shows.
function runOn(dataset, pair, method) {
  inWindow(known(method), method);
  const [sets, cases] = pick("over").querySelectorAll(".run:not([hidden]) [data-try]");
  sets.value = dataset;
  cases.innerHTML = casesFor(dataset);
  cases.value = pair;
  cases.dispatchEvent(new Event("change", {bubbles: true}));
}
// The case chosen, whole, its images in the order the app takes them, of its channels those the method reads.
async function tryCase(select) {
  const box = select.closest(".run"), [dataset, pair] = [...box.querySelectorAll("[data-try]")].map(each => each.value), state = box.querySelector(".try small");
  if (!pair) return;
  const set = SETS[dataset], have = set.channels, want = have && factsOf(box.dataset.config).channels, current = () => box.querySelector("[data-try=case]").value === pair;
  state.textContent = `Reading ${pair} from Hugging Face…`;
  const [images] = await Promise.all([Promise.all((set.task === "registration" ? ["fixed", "moving"] : ["image"]).map(file => readWhole(dataset, pair, file, null))), loaded()]);
  if (!current()) return;  // another was chosen meanwhile
  if (images.some(image => !image)) throw new Error("this case is not on Hugging Face");
  const read = image => { const size = image.data.length / image.components, of = want.map(name => have.indexOf(name) * size), data = new image.data.constructor(size * of.length);
    of.forEach((from, at) => data.set(image.data.subarray(from, from + size), at * size));
    return {...image, data, components: of.length}; };
  box.querySelector("konfai-app").case = {inputs: images.map((image, i) => asFile(want ? read(image) : image, ["image.nii", "moving.nii"][i])), name: `${set.title}, ${pair}`};
  state.textContent = "";
}
