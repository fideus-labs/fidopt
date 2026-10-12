// What the page knows: the data the generator wrote into it, and the few values every part derives from it.
const D = JSON.parse(document.getElementById("data").textContent);
const SETS = D.datasets, TRACKS = D.tracks, METHODS = D.methods;

// A measure: its name, +1 when higher is better, the digits it is shown with, its unit (a distance is in the dataset's
// unit, mm unless its descriptor names another). rTRE is shown and never ranked: the TRE over the image's diagonal.
const METRIC = {
  dice: {name: "Dice", better: 1, digits: 3, unit: ""},
  hd95: {name: "HD95", better: -1, digits: 2, unit: "mm"},
  tre: {name: "TRE", better: -1, digits: 2, unit: "mm"},
  rtre: {name: "rTRE", better: -1, digits: 4, unit: ""},
  sdlogj: {name: "SDlogJ", better: -1, digits: 3, unit: ""},
};
const LEGEND = "<b>Dice</b>: how much the organ contours overlap, 1 is perfect. <b>HD95</b>: distance between the"
  + " contours' surfaces. <b>TRE</b>: distance between matching landmarks; <b>rTRE</b> the same over the length of the"
  + " image's diagonal, to compare datasets of other sizes and units. <b>SDlogJ</b>: how irregular the deformation"
  + " is, 0 is perfectly smooth. <b>Folds</b>: share of the image where the deformation folds over itself.";

const num = (value, digits) => value == null ? "" : Number(value).toFixed(digits);
const label = (key, dataset) => METRIC[key].name + (METRIC[key].unit ? " " + (SETS[dataset]?.unit ?? METRIC[key].unit) : "");
const shown = (key, value) => num(value, METRIC[key].digits);

// Leaderboards: those whose datasets people annotated, then those checked against a program's output or a known
// synthetic deformation, ranked apart.
const MADE = new Set(["automatic", "synthetic"]);
// Ranked apart: a truth a program made, a known deformation, a transform its provider estimated, or one nobody says
// people made or checked.
const APART_TRUTHS = new Set([...MADE, "provider", "unverified"]);
const MAIN = Object.keys(TRACKS).filter(t => !APART_TRUTHS.has(TRACKS[t].truth));
const APART = Object.keys(TRACKS).filter(t => APART_TRUTHS.has(TRACKS[t].truth));
const ORDER = [...new Set([...MAIN, ...APART].flatMap(t => TRACKS[t].datasets))].filter(d => SETS[d]?.cases.length);
const trackOf = dataset => Object.keys(TRACKS).find(t => TRACKS[t].datasets.includes(dataset));
const loose = Object.keys(SETS).filter(d => !trackOf(d));  // the datasets no leaderboard holds
const rankedOn = track => TRACKS[track].board.filter(line => line.rank != null).length;
const best = () => MAIN.slice().sort((a, b) => rankedOn(b) - rankedOn(a))[0];

// How a problem is classified, read from each dataset's descriptor: the setting, the two modalities, the region, and
// who made the annotations (the datasets checked against a program's output are ranked apart, never mixed in).
const MODALITY = {us: "US", mr: "MR", pet: "PET", cbct: "CBCT", ct: "CT", microct: "micro-CT", fluorescence: "Fluorescence", spect: "SPECT",
                  fundus: "Fundus", xray: "X-ray", photo: "Photograph",
                  chlorophyll: "Chlorophyll fluorescence"};
const REGION = {brain: ["head"], "head and neck": ["head"], lung: ["thorax"], heart: ["thorax"], breast: ["thorax"], abdomen: ["abdomen"],
                "thorax, abdomen": ["thorax", "abdomen"], "whole body": ["thorax", "abdomen", "pelvis"], pelvis: ["pelvis"], prostate: ["pelvis"],
                spine: ["spine"], knee: ["limbs"], hand: ["limbs"], tongue: ["head"], eye: ["head"]};
// The grades of what a board ranks: its labels and landmarks, not the other label sets it only shows.
const rankedGrades = d => ["labels", "landmarks"].map(k => SETS[d].truth.quality?.[k]).filter(Boolean);
const FACETS = {
  setting: {title: "Setting", options: {intra: "Intra-patient", inter: "Inter-patient"},
            of: d => [SETS[d].setting === "inter-patient" ? "inter" : "intra"]},
  modality: {title: "Modalities", options: {"CT-CT": "CT – CT", "MR-MR": "MR – MR", "MR-CT": "MR – CT", "CBCT-CT": "CBCT – CT", "US-MR": "US – MR",
                                            "PET-CT": "PET – CT", "CT-micro-CT": "CT – micro-CT",
                                            "Fluorescence-Fluorescence": "Fluorescence microscopy", "micro-CT-micro-CT": "micro-CT – micro-CT",
                                            "SPECT-SPECT": "SPECT – SPECT", "Fundus-Fundus": "Fundus photography",
                                            "X-ray-X-ray": "Radiographs", "Photograph-Photograph": "Photographs",
                                            "Chlorophyll fluorescence-Chlorophyll fluorescence": "Plant fluorescence"},
             of: d => [SETS[d].modalities.map(m => MODALITY[m]).sort((a, b) => Object.values(MODALITY).indexOf(a) - Object.values(MODALITY).indexOf(b)).join("-")]},
  region: {title: "Region", options: {head: "Head and neck", thorax: "Thorax", abdomen: "Abdomen", pelvis: "Pelvis", spine: "Spine", limbs: "Limbs"}, of: d => REGION[SETS[d].anatomy] || []},
  truth: {title: "Annotations", options: {people: "By people", program: "By a program"}, all: false,
          of: d => [rankedGrades(d).every(grade => MADE.has(grade)) ? "program" : "people"]},
};
// What a choice ranks on: every dataset, less the one whose scans another holds (NLST's ten validation pairs are
// Lung250M's, there with landmarks placed by people).
const COPIES = ["L2R_NLST"];
const POOL = Object.keys(SETS).filter(d => SETS[d].cases.length && !COPIES.includes(d));
const DEFAULT = {setting: "all", modality: "all", region: "all", truth: "people"};
const matching = choice => POOL.filter(d => Object.entries(choice).every(([f, v]) => v === "all" || FACETS[f].of(d).includes(v)));

// A leaderboard of any datasets: each method's place on each, and its mean place when it has them all.
function leaderboard(datasets) {
  const ranks = {};
  for (const d of datasets) {
    const lines = ranked(d);
    for (const line of lines) (ranks[line.method] ??= {})[d] = place(lines, line);
  }
  return Object.entries(ranks).map(([method, r]) => {
    const values = Object.values(r);
    return {method, ranks: r, ...(values.length === datasets.length ? {rank: values.reduce((a, b) => a + b, 0) / values.length} : {})};
  }).sort((a, b) => (a.rank ?? Infinity) - (b.rank ?? Infinity) || a.method.localeCompare(b.method));
}

// Methods: "name" or "name@configuration".
const base = method => method.split("@")[0];
const variantOf = method => METHODS[base(method)]?.variants?.[method.split("@")[1]];
function title(method) {
  if (method === "identity") return "No registration";
  const name = METHODS[base(method)]?.title ?? base(method);
  return method.includes("@") ? `${name} · ${variantOf(method)?.title ?? method.split("@")[1]}` : name;
}

// A dataset's results.
const zero = dataset => SETS[dataset].board.find(line => line.method === "identity");
const ranked = dataset => SETS[dataset].board.filter(line => line.rank != null);
const place = (lines, line) =>
  line.rank == null ? null : 1 + lines.filter(other => other.rank != null && other.rank < line.rank - 1e-9).length;

// The measure a dataset is read by: the first that its annotations allow and that its table ranks.
function mainMetric(dataset) {
  const set = SETS[dataset], skipped = set.unranked || [], order = ["dice", "tre", "hd95"];
  const has = key => set.board.some(line => line[key] != null);
  return order.find(key => !skipped.includes(key) && has(key)) || order.find(has) || "dice";
}

// The result that stands for a method on a dataset: its ranked one, else the one with the most pairs.
function lineOf(dataset, method) {
  const lines = SETS[dataset].board.filter(line => line.method === method);
  return lines.find(line => line.rank != null) || lines.sort((a, b) => b.cases - a.cases)[0];
}

// What a method gained against no registration on a measure, positive when it did better; null when it cannot be said.
function gain(dataset, key, value) {
  const reference = zero(dataset)?.[key];
  return value == null || reference == null ? null : METRIC[key].better * (value - reference);
}

// The datasets where no ranked method does better than no registration on the main measure.
const flat = datasets => datasets.filter(d => {
  const key = mainMetric(d), lines = ranked(d).filter(line => line[key] != null);
  return zero(d)?.[key] != null && lines.length && !lines.some(line => gain(d, key, line[key]) > 0);
});

// The preview images kept for a pair: its own, and each method's result on it.
const kept = (dataset, pair) => SETS[dataset].previews[pair];
const seen = (dataset, pair, method) =>
  method === "identity" ? !!kept(dataset, pair) : !!kept(dataset, pair)?.methods.includes(method);
