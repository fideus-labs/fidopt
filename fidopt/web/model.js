// What the page knows: the data the generator wrote beside it (index.html fetches it), and the few values every part derives from it.
const D = JSON.parse(globalThis.FIDOPT_DATA);  // index.html fetched it; node hands it over
// Hugging Face sends a reader who signs in back to the site's own address: a preview or a copy says how to do it by hand
if (globalThis.location?.origin && !D.hf_client?.startsWith(`${location.origin}/`)) D.hf_client = "";
// the rows of the challenges' own leaderboards, which a dataset's page alone shows, come after the rest, their file named in
// their place (app.js fetches it): a board without its rows waits
const THEIRS = typeof D.leaderboards === "string" ? D.leaderboards : null;
const SETS = D.datasets, TRACKS = D.tracks, METHODS = D.methods;
// Where the rest of the project is: the code, the corpus, the documentation on its own host.
const LINKS = {code: "https://github.com/fideus-labs/fidopt", data: "https://huggingface.co/datasets/fideus-labs/fidopt", docs: "https://docs.fidopt.io/",
               paper: "https://arxiv.org/abs/2612.48856"};

// The tasks, as the descriptors and the tracks name them. In every list, a dataset whose license admits it to a
// public leaderboard comes before one shown apart.
const TASKS = {registration: "Registration", segmentation: "Segmentation", synthesis: "Synthesis"};
const taskOf = track => TRACKS[track].task ?? "registration";
// A leaderboard is a part of its task's page: #/TASK/TRACK.
const trackLink = track => `#/${taskOf(track)}/${track}`;
const openFirst = list => [...list].sort((a, b) => (SETS[b]?.admitted === true) - (SETS[a]?.admitted === true));
for (const track of Object.values(TRACKS)) track.datasets = openFirst(track.datasets);
// What a method's result on a dataset is called: a registered pair, or a case. The viewer shows a pair and its warp.
const NOUN = {registration: "pair", segmentation: "case", synthesis: "case"};
// Its two images, in its task's own words: a pair's fixed and moving, a segmentation's image and its ground truth, a
// synthesis's source and the target it is checked against.
const IMAGES = {registration: ["fixed", "moving"], segmentation: ["image", "truth"], synthesis: ["source", "target"]};
// What each task asks of a method, in a sentence.
const ASKS = {registration: "Align a moving image onto a fixed one: the method returns the deformation, checked on the contours and landmarks of both.",
              segmentation: "Outline the structures of an image: the method returns a label map, checked against the ground truth.",
              synthesis: "Make the image of another modality or contrast from a source image, checked against the real target."};
// What a dataset's picture shows (its thumb.webp): its first test case, the ground truth a result is checked against outlined.
const PICTURED = {registration: "In blue: the contours and landmarks of the fixed image.",
                  segmentation: "In blue: the ground truth.",
                  synthesis: "A picture is the source image of the first test case."};
// the home page's pictures, in the order their descriptors give (``showcase``: 1, 2, ...)
const SHOWCASE = Object.keys(SETS).filter(d => SETS[d].showcase).sort((a, b) => SETS[a].showcase - SETS[b].showcase);
const noun = (dataset, n) => `${n} ${NOUN[SETS[dataset].task]}${n === 1 ? "" : "s"}`;
const nounOf = datasets => datasets.length && datasets.every(d => SETS[d].task === "registration") ? "pairs" : "cases";

// A measure: its name, +1 when higher is better, the digits it is shown with, its unit (a distance is in the dataset's
// unit, mm unless its descriptor names another). rTRE is shown and never ranked: the TRE over the image's diagonal.
const METRIC = {
  dice: {name: "Dice", better: 1, digits: 3, unit: ""},
  dice_organs: {name: "Organs Dice", better: 1, digits: 3, unit: ""},
  sdice: {name: "Surface Dice", better: 1, digits: 3, unit: ""},
  dice_first: {name: "First Dice", better: 1, digits: 3, unit: ""},
  dice_auc: {name: "Dice AUC", better: 1, digits: 3, unit: ""},
  sdice_auc: {name: "SDice AUC", better: 1, digits: 3, unit: ""},
  hd95: {name: "HD95", better: -1, digits: 2, unit: "mm"},
  tre: {name: "TRE", better: -1, digits: 2, unit: "mm"},
  rtre: {name: "rTRE", better: -1, digits: 4, unit: ""},
  sdlogj: {name: "SDlogJ", better: -1, digits: 3, unit: ""},
  mae: {name: "MAE", better: -1, digits: 1, unit: ""},
  psnr: {name: "PSNR", better: 1, digits: 2, unit: "dB"},
  ssim: {name: "SSIM", better: 1, digits: 3, unit: ""},
  seg_dice: {name: "Anatomy Dice", better: 1, digits: 3, unit: ""},
  seg_hd95: {name: "Anatomy HD95", better: -1, digits: 2, unit: "mm"},
  case_rank: {name: "Rank", better: -1, digits: 1, unit: ""},  // of a case alone: the mean of a method's ranks there
};
// Shown, never ranked, and why.
const SHOWN = new Map([["rtre", "it is the TRE again, over a length"],
  ...["seg_dice", "seg_hd95"].map(k => [k, "its reference is a program's reading of the real image"])]);
// What each measure says, for a legend of the measures a page shows.
const MEANS = {
  dice: "<b>Dice</b>: how much the organ contours overlap, 1 is perfect.",
  dice_organs: "<b>Organs Dice</b>: the same on the other organs, outlined by a program on both images.",
  sdice: "<b>Surface Dice</b>: the share of the contours' surfaces within a tolerance of each other (1 mm, or the dataset's own, which its page gives), 1 is perfect.",
  dice_first: "<b>First Dice</b>: the Dice of a lesion's first mask, from its box or its click alone.",
  dice_auc: "<b>Dice AUC</b> and <b>SDice AUC</b>: the area under the Dice or surface Dice curve over the five corrective clicks, 4 is perfect.",
  hd95: "<b>HD95</b>: how far apart the contours are, all but the worst 5% of their points within this distance.",
  tre: "<b>TRE</b>: distance between matching landmarks.",
  rtre: "<b>rTRE</b>: the TRE over the length of the image's diagonal, to compare datasets of other sizes and units.",
  sdlogj: "<b>SDlogJ</b>: how irregular the deformation is, 0 is perfectly smooth.",
  folds: "<b>Folds</b>: share of the image where the deformation folds over itself.",
  mae: "<b>MAE</b>: mean absolute error of a synthetic image against its target, inside the body, in the image's units.",
  psnr: "<b>PSNR</b>: the same by signal-to-noise ratio, higher is better.",
  ssim: "<b>SSIM</b>: the same by structural similarity, 1 is perfect.",
  seg_dice: "<b>Anatomy Dice</b> and <b>HD95</b>: the anatomy a segmentation method finds in the synthetic and in the target image, compared; shown, not ranked.",
};
// The legend of the measures some results hold.
const legend = lines => Object.keys(MEANS).filter(k => lines.some(l => l[k] != null)).map(k => MEANS[k]).join(" ");

const num = (value, digits) => value == null ? "" : Number(value).toFixed(digits);
// A distance is in the dataset's unit (mm unless its descriptor names another, px for a photograph), the error of a
// synthetic CT in Hounsfield units, unless its target is on a scale of its own; other units are the measure's.
const unitOf = (key, dataset) => key === "mae" && SETS[dataset]?.modalities.at(-1) === "ct" && SETS[dataset].truth?.dynamic_range == null ? "HU" : METRIC[key].unit === "mm" ? SETS[dataset]?.unit ?? "mm" : METRIC[key].unit;
const label = (key, dataset) => METRIC[key].name + (unitOf(key, dataset) ? " " + unitOf(key, dataset) : "");
// An error on an image scaled to one is not 0.0.
const digitsOf = (key, value) => key === "mae" && Math.abs(value) < 1 ? 3 : METRIC[key].digits;
const shown = (key, value) => num(value, digitsOf(key, value));

// Leaderboards: those whose datasets people annotated, then those checked against a program's output or a known
// synthetic deformation, ranked apart.
const MADE = new Set(["automatic", "synthetic"]);
// Ranked apart: a ground truth a program made, a known deformation, a transform its provider estimated, one nobody says
// people made or checked, or a track that says why itself ("apart": a ground truth too sparse to rank on, say).
const APART_TRUTHS = new Set([...MADE, "provider", "unverified"]);
const isApart = t => APART_TRUTHS.has(TRACKS[t].truth) || !!TRACKS[t].apart;
const BY_TRUTH = Object.keys(TRACKS).sort((a, b) => isApart(a) - isApart(b));  // those ranked apart last
// Whether its cases are on Hugging Face: terms that forbid it leave its scores alone here (licenses.json, `ask`).
const onHub = d => !(SETS[d].license ?? "").split(" AND ").some(part => D.licenses?.[part]?.use === "ask");
const ORDER = [...new Set(BY_TRUTH.flatMap(t => TRACKS[t].datasets))].filter(d => SETS[d]?.cases.length && onHub(d));
const trackOf = dataset => Object.keys(TRACKS).find(t => TRACKS[t].datasets.includes(dataset));
// A task's leaderboards, those ranked apart last.
const tracksOf = task => BY_TRUTH.filter(t => taskOf(t) === task);
// Two boards. The official one ranks the datasets whose license admits them, as the paid service and any public
// release of the data do; the research one ranks every dataset of the corpus, each showing its license. An address
// ending in "?research" or "?official" chooses; the choice stays while one moves through the site.
let RESEARCH = false;
const entered = datasets => datasets.filter(d => SETS[d]?.cases.length && (RESEARCH || SETS[d].admitted));
const trackBoard = track => leaderboard(entered(TRACKS[track].datasets));
// The methods a board ranks: a synthesis's source as given is ranked, as the floor to beat, and is no method.
const rankedOn = track => trackBoard(track).filter(line => line.rank != null && line.method !== "identity").length;

// What a dataset is, read from its descriptor: its modalities, its region, and who made its annotations (the datasets
// checked against a program's output are ranked apart, never mixed in).
const MODALITY = {us: "US", mr: "MR", pet: "PET", cbct: "CBCT", ct: "CT", microct: "micro-CT", fluorescence: "Fluorescence", spect: "SPECT",
                  fundus: "Fundus", xray: "X-ray", photo: "Photograph", shg: "SHG", brightfield: "Bright field",
                  chlorophyll: "Chlorophyll fluorescence", optical: "Optical", sar: "SAR", em: "EM",
                  histology: "Histology", microscopy: "Microscopy", dermoscopy: "Dermoscopy", endoscopy: "Endoscopy"};
// the words of an anatomy that place it in each region
const REGION = {head: /^head|brain|cortex|tongue|eye|orbit/, thorax: /thorax|lung|heart|breast|whole body/, abdomen: /abdomen|liver|colon|whole body/,
                pelvis: /pelvis|prostate|whole body/, spine: /spine/, limbs: /limbs|knee|hand/, cell: /^cell/};
// The structures a dataset's labels name, in words: "kidney left".
const structuresOf = d => typeof SETS[d].truth?.labels === "object" ? Object.values(SETS[d].truth.labels).map(n => n.replaceAll("_", " ")) : [];
// The words a dataset is found by: its name, its anatomy, its images and its structures. A leaderboard of registrations is found by its
// structures only when no other holds the words (narrowed): they check it, a pelvis's labels can hold a lung.
// A word typed, as it is looked for: lungs finds lung, nuclei finds nucleus, synthetic finds synthesis.
// What is typed and what is read are spelled one way, and the word of a doctor finds the plain one: tumour, tumor; cardiac, heart.
const PLAIN = {tumour: "tumor", cardiac: "heart", hepatic: "liver", renal: "kidney", pulmonary: "lung"};
const spelled = text => text.toLowerCase().replace(/tumour|\b(cardiac|hepatic|renal|pulmonary)\b/g, word => PLAIN[word]);
const stem = word => spelled(word).replace(/^synth.*/, "synth").replace(/(?<=....)(ies|ei|eus|ae)$|(?<=...)s$/, "");
const wordsOf = (d, deep = true) => { const set = SETS[d]; return spelled(`${d} ${set.title} ${set.anatomy.join(" ")} ${set.modalities.join(" ")} ${deep ? structuresOf(d).join(" ") : ""}`); };
// ... and what it is said to be, looked into when nothing is found by these: a challenge's full name.
const toldOf = d => spelled(`${SETS[d].description} ${SETS[d].credit}`);
// The grades of what a board ranks: its labels and landmarks, not the other label sets it only shows.
const rankedGrades = d => ["labels", "landmarks", "target"].map(k => SETS[d].truth.quality?.[k]).filter(Boolean);
// Do its terms let anyone use it, whatever the use (its corpus repository follows).
const isOpen = d => !SETS[d]?.restriction;
// How a dataset is found on the datasets page: every dataset of the corpus, whatever its license, by what it is.
const FAMILY = {pet: "nuclear", spect: "nuclear", fluorescence: "microscopy", chlorophyll: "microscopy", em: "microscopy", shg: "microscopy", brightfield: "microscopy",
                histology: "microscopy", fundus: "photo", optical: "photo", sar: "photo", dermoscopy: "photo", endoscopy: "photo"};
const family = modality => FAMILY[modality] ?? modality;
const BROWSE = {
  task: {title: "Task", options: TASKS, of: d => [SETS[d].task]},
  modality: {title: "Modality", options: {ct: "CT", mr: "MR", cbct: "CBCT", us: "Ultrasound", nuclear: "PET and SPECT", xray: "X-ray",
                                           microct: "micro-CT", microscopy: "Microscopy", photo: "Photographs"},
             of: d => [...new Set(SETS[d].modalities.map(family))]},
  region: {title: "Region", options: {head: "Head and neck", thorax: "Thorax", abdomen: "Abdomen", pelvis: "Pelvis", spine: "Spine", limbs: "Limbs",
                                      cell: "Cells", other: "Other"},
           of: d => (found => found.length ? found : ["other"])(Object.keys(REGION).filter(r => SETS[d].anatomy.some(a => REGION[r].test(a))))},
  // the best grade of what ranks it: a synthesis is checked against a real image, that nobody annotated
  truth: {title: "Ground truth", options: {people: "By people", checked: "Checked by people", image: "A real image", released: "As released", program: "By a program"},
          of: d => { const held = rankedGrades(d); return [held.every(grade => MADE.has(grade)) ? "program" : SETS[d].task === "synthesis" ? "image"
            : held.includes("expert") ? "people" : held.includes("semi-automatic") ? "checked" : "released"]; }},
  license: {title: "License", options: {open: "Open", restricted: "Restricted"}, of: d => [isOpen(d) ? "open" : "restricted"]},
  dimension: {title: "Images", options: {3: "3D", 2: "2D"}, of: d => [String(SETS[d].dimension ?? 3)]},
};
const EVERY = Object.fromEntries(Object.keys(BROWSE).map(f => [f, "all"]));
const found = choice => openFirst(Object.keys(SETS).filter(d => Object.entries(choice).every(([f, v]) => v === "all" || BROWSE[f].of(d).includes(v))));
const browseLink = choice => `#/datasets/${Object.keys(BROWSE).map(f => choice[f] ?? "all").join("+")}`;
// How many datasets each option of a facet holds, the largest first.
const tally = facet => Object.entries(BROWSE[facet].options)
  .map(([value, text]) => ({value, text, n: found({...EVERY, [facet]: value}).length})).filter(o => o.n).sort((a, b) => b.n - a.n);

// The leaderboards' filters, on a task's page (its tab chooses the task): the setting (a registration's), and the
// modalities, the region and who made the annotations as the datasets page reads them (a pair of two modalities
// answers to each, and to the two together). A filter keeps the datasets the board in force ranks, less those whose scans another holds
// (``copy_of`` in the descriptor).
const PAIRED = Object.fromEntries(Object.keys(SETS).map(d => BROWSE.modality.of(d).toSorted()).filter(each => each.length > 1)
  .map(each => [each.join("-"), each.map(m => BROWSE.modality.options[m].replace(" and ", "/")).join(" + ")]));
const FACETS = {
  setting: {title: "The two images", options: {intra: "Of one patient", inter: "Of two patients"}, for: "registration",
            of: d => SETS[d].setting ? [/^inter|atlas/.test(SETS[d].setting) ? "inter" : "intra"] : []},
  modality: {...BROWSE.modality, title: "Modalities", options: {...BROWSE.modality.options, ...PAIRED},
             of: d => { const each = BROWSE.modality.of(d); return each.length > 1 ? [...each, each.toSorted().join("-")] : each; }},
  region: BROWSE.region,
  truth: BROWSE.truth,
};
const matching = (task, choice) => entered(Object.keys(SETS)).filter(d => SETS[d].task === task && !SETS[SETS[d].copy_of]
  && Object.entries(choice).every(([f, v]) => v === "all" || FACETS[f].of(d).includes(v)));

// A leaderboard of any datasets: each method's place on each, and its mean place when it has them all, as tables.track
// makes the official board's.
function leaderboard(datasets) {
  const ranks = {};
  for (const d of datasets) {
    const lines = ranked(d);
    for (const line of lines) (ranks[line.method] ??= {})[d] = place(lines, line);
  }
  return Object.entries(ranks).map(([method, r]) => {
    const values = Object.values(r);
    return {method, ranks: r, ...(values.length === datasets.length ? {rank: values.reduce((a, b) => a + b, 0) / values.length} : {})};
  }).sort((a, b) => (a.rank ?? Infinity) - (b.rank ?? Infinity) || (a.method < b.method ? -1 : 1));  // tied: as tables.track and the API
}

// A method's KonfAI app, which its name is (<repository>:<App>[#<preset>], as konfai-apps takes it): its folder on
// Hugging Face, and what runs it on one case at the benchmark's settings ("set" and "tta" in its app.json): the package to install,
// the command for a terminal and the lines for Python. A registration app runs through konfai-reg, which refuses
// one of 2-D images only.
function appOf(method) {
  const info = factsOf(method), ref = base(method), [repo, folder] = ref.split(":");
  // a setting the benchmark fills for each pair ({fixed_modality}, {registration}) is left to the app's default; the image's
  // modality is written, a CT's, for a reader to change
  const set = (info.set ?? []).map(x => x.replace("{modality}", "CT")).filter(x => !x.includes("{")), gpu = info.device === "gpu";
  const pair = (info.task ?? "registration") === "registration", masks = info.masks === "required";
  const register = pair && String(info.dimensions) !== "2";
  const prompts = info.protocols?.length ? ["points.fcsv"] : [], kind = String(info.dimensions) === "2" ? "png" : "nii.gz", files = !pair ? [`image.${kind}`, ...prompts]
    : [`fixed.${kind}`, `moving.${kind}`, ...(masks ? ["fixed_mask.nii.gz", "moving_mask.nii.gz"] : [])];
  const run = register ? `konfai-reg register ${method} -f fixed.nii.gz -m moving.nii.gz${masks ? " --fixed-mask fixed_mask.nii.gz --moving-mask moving_mask.nii.gz" : ""}`
    : `konfai-apps infer ${method} ${files.map(f => `-i ${f}`).join(" ")}`;
  return {ref, url: `https://huggingface.co/${repo}/tree/main/${folder}`, pip: register ? "konfai-reg" : "konfai-apps",
          command: `${run} -o out${gpu ? " --gpu 0" : ""}${info.tta ? ` --tta ${info.tta}` : ""}${set.map(x => ` --set=${x}`).join("")}`,
          python: `from pathlib import Path\nfrom konfai_apps import KonfAIApp\n\nif __name__ == "__main__":  # its workers import this file\n    app = KonfAIApp("${method}", download=False, force_update=False)\n`
            + `    app.infer(\n        [${files.map(f => `[Path("${f}")]`).join(", ")}],\n        output=Path("out"),${gpu ? " gpu=[0]," : ""}${info.tta ? ` tta=${info.tta},` : ""}`
            + `${set.length ? `\n        config_overrides=${JSON.stringify(set)},` : ""}\n    )`};
}
// Methods: a KonfAI app, "<repository>:<App>", or one of its presets, "<repository>:<App>#<preset>". A line that names
// a revision of the repository ("<repository>@<revision>:<App>") is of the same app.
const base = method => method.split("#")[0].replace(/@[^:]*:/, ":");
const presetOf = method => METHODS[base(method)]?.presets?.[method.split("#")[1]];
const factsOf = method => presetOf(method) ?? METHODS[base(method)];  // a preset says all of its own
// The methods a reader knows (D.known), one a KonfAI app, a folder that holds its app.json: {address: {app, runs: the
// app as it is and each of its presets, as the benchmark runs them}}.
const KNOWN = Object.keys(D.known), CARD = Object.fromEntries(KNOWN.map(card => [D.known[card].app, card]));
const known = method => CARD[base(method)] ?? base(method);  // the card a line is a result of
const methodSlug = method => method.replace(/[/:#]/g, "--");  // a method's name in an address or a folder (corpus.slug)
const appAt = card => D.known[card].app, about = card => METHODS[appAt(card)];
// A card's configurations, as [what sets it apart, method]: the app as it is, and each of its presets.
const configurations = card => D.known[card].runs.map(run => [run.split("#")[1] ?? "Default", run]);

// A dataset's lines, its automatic board's and those of each protocol prompted methods ran under
const linesOf = set => [...set.board, ...Object.values(set.prompted ?? {}).flat()];
// How many datasets each method is ranked on, under the board in force: one reading of the boards for them all.
const rankedSets = () => {
  const count = {};
  for (const d of entered(Object.keys(SETS))) for (const k of new Set(linesOf(SETS[d]).filter(l => l.rank != null).map(l => known(l.method)))) count[k] = (count[k] ?? 0) + 1;
  return count;
};

// The methods page's filters: each facet's options with what a method answers, a method without a restriction
// answering every option. The sort: by name, or by the datasets it is ranked on under the board in force.
const METHOD_FACETS = {
  task: {title: "Task", options: TASKS, of: m => [m.task ?? "registration"]},
  device: {title: "Runs on", options: {gpu: "GPU", cpu: "CPU", browser: "A browser too"}, of: (m, k) => [m.device, ...(D.edge.includes(appOf(appAt(k)).ref) ? ["browser"] : [])]},
  dimension: {title: "Images", options: {"3": "3D", "2": "2D"}, of: m => (m.dimensions ?? [3]).map(String)},
  modality: {...BROWSE.modality, of: m => m.modalities ? [...new Set(m.modalities.map(family))] : Object.keys(BROWSE.modality.options)},
  region: {title: "Region", options: Object.fromEntries([...new Set(KNOWN.flatMap(k => about(k).anatomy ?? []))].sort().map(x => [x, x[0].toUpperCase() + x.slice(1)])),
           of: m => m.anatomy ?? Object.keys(METHOD_FACETS.region.options)},
  license: {title: "License", options: {open: "Open", other: "Other"}, of: m => [m.restriction ? "other" : "open"]},
};
const SORTS = {name: "Name", ranked: "Datasets ranked on"};
const methodsMatching = choice => KNOWN.filter(k => Object.entries(METHOD_FACETS)
  .every(([f, facet]) => choice[f] === "all" || facet.of(about(k), k).includes(choice[f])));

// A method by its name and how it is run, [name, how]. Its app names it (app.json's display_name, whose words after
// the last comma say how it is run: "…, KonfAI port"), or the preset it is run through where that one gives a name,
// with the preset's own after it; a method that is no app the catalog knows keeps the name its rows give it.
function named(method, dataset) {
  // The reference: the zero field, within one modality the source as given; a segmentation has none, only its ground truth.
  if (method === "identity") return [{synthesis: "Source as given", segmentation: "No method"}[SETS[dataset]?.task] ?? "No registration", ""];
  const app = factsOf(method)?.title, preset = method.split("#")[1];
  if (!app) return [method, ""];
  // its task's name before it ("Segmentation: …"), which the page it stands on says, is left out; before a kind of
  // image alone ("Synthesis: MR"), its repository's name stands for it
  const cut = app.lastIndexOf(", "), called = (cut < 0 ? app : app.slice(0, cut)).replace(new RegExp(`^(${Object.values(TASKS).join("|")}): (.*)`),
    (_, task, rest) => Object.values(MODALITY).includes(rest) ? `${base(method).split(/[/:]/)[1]} ${rest}` : rest), how = cut < 0 ? "" : app.slice(cut + 2);
  return preset ? [`${called} · ${preset}`, ""] : [called, how];
}
const title = (method, dataset) => named(method, dataset).filter(Boolean).join(", ");

// A dataset's results.
const zero = dataset => SETS[dataset].board.find(line => line.method === "identity");
const ranked = dataset => SETS[dataset].board.filter(line => line.rank != null);
const place = (lines, line) =>
  line.rank == null ? null : 1 + lines.filter(other => other.rank != null && other.rank < line.rank - 1e-9).length;

// The measure a dataset is read by: the first that its annotations allow and that its table ranks.
function mainMetric(dataset) {
  const set = SETS[dataset], skipped = set.unranked || [], order = ["dice", "tre", "hd95", "mae", "psnr", "ssim"];
  const has = key => set.board.some(line => line[key] != null);
  return order.find(key => !skipped.includes(key) && has(key)) || order.find(has) || "dice";
}

// The result that stands for a method on a dataset (on its board, or on the lines given): its ranked one, else the one
// with the most pairs.
function lineOf(dataset, method, board = SETS[dataset].board) {
  const lines = board.filter(line => line.method === method);
  return lines.find(line => line.rank != null) || lines.sort((a, b) => b.cases - a.cases)[0];
}

// What a method gained against no registration on a measure, positive when it did better; null when it cannot be said.
function gain(dataset, key, value) {
  const reference = zero(dataset)?.[key];
  return value == null || reference == null ? null : METRIC[key].better * (value - reference);
}

