// One function a page: it returns the page's HTML from the data, nothing else.
const HOW = `<div class="callout how"><h2>How to read a table</h2>${list([
  `Each score is followed by its change against <b>no registration</b>, the two images as they come: <span class="d up" style="min-width:0">+0.120</span> in green when the method did better, <span class="d dn" style="min-width:0">−0.080</span> in red when it did worse than doing nothing.`,
  "A method's place averages its ranks on accuracy and on smoothness. A pair it fails on counts as not registered.",
  "All methods start from the same roughly aligned pair and only have to find the deformation. Where the two images already match well, doing nothing is hard to beat.",
])}<p class="small" style="margin-top:8px">${LEGEND}</p></div>`;

const pairsOf = list => list.reduce((n, d) => n + SETS[d].cases.length, 0);
const modalities = set => `fixed <b>${esc(set.modalities[0].toUpperCase())}</b>, moving <b>${esc(set.modalities[1].toUpperCase())}</b>`;

// The notes of a dataset, and the one the results add: no method beats doing nothing.
function notesOf(name) {
  const set = SETS[name], reference = zero(name), lines = ranked(name), notes = [...set.notes];
  for (const key of ["dice", "tre"].filter(k => !(set.unranked || []).includes(k)))
    if (reference?.[key] != null && lines.some(l => l[key] != null) && !lines.some(l => gain(name, key, l[key]) > 0))
      notes.push(`No method here does better than no registration on ${METRIC[key].name} (${shown(key, reference[key])}): as far as these annotations can tell, the pairs already match.`);
  return notes;
}

const pages = {
  home() {
    const sets = Object.values(SETS);
    const methods = new Set(sets.flatMap(s => s.board.map(l => l.method)).filter(m => m !== "identity"));
    const results = sets.reduce((n, s) => n + s.board.filter(l => l.method !== "identity").reduce((m, l) => m + l.cases, 0), 0);
    const graded = grade => Object.keys(SETS).filter(d => rankedGrades(d).includes(grade)).length;
    return `<div class="band"><canvas id="grid" aria-hidden="true"></canvas><div class="wrap">
        <h1>One benchmark for medical image registration</h1>
        <p>The same image pairs, the same scoring and the same rules for every method, classical or learned. See where a method stands, and look at every result behind the number.</p>
        <div class="actions"><a class="btn primary" href="#/explore/all+all+all+people">See the leaderboards</a><a class="btn" href="#/images">Look at the images</a><a class="btn" href="#/submit">Submit a method</a></div>
        <ul class="stats"><li><b>${sets.length}</b>datasets</li><li><b>${pairsOf(Object.keys(SETS))}</b>test pairs</li><li><b>${methods.size}</b>methods</li><li><b>${results.toLocaleString("en")}</b>registrations scored</li></ul>
      </div></div>
      <div class="wrap">
      <section><div class="head"><h2>Leaderboards</h2><span class="small">One per kind of problem. There is no ranking across them.</span></div>
        <div class="cards">${MAIN.map(trackCard).join("")}</div></section>
      ${APART.length ? `<section><div class="head"><h2>Ranked apart</h2><span class="small">Datasets nobody annotated by hand: results are checked against the output of a program, a weaker check than in the leaderboards above.</span></div>
        <div class="cards">${APART.map(trackCard).join("")}</div></section>` : ""}
      <section><h2>How it works</h2><div class="steps">
        <div><b>1 · The pairs</b><h3>The same image pairs for everyone</h3><p>Each challenge's official test list where there is one, a published random draw elsewhere. What a method is scored against is never shown to it.</p></div>
        <div><b>2 · The method</b><h3>Run as its authors run it</h3><p>At a fixed version, with its own default settings, from the same starting point as every other method. Or bring your own results.</p></div>
        <div><b>3 · The score</b><h3>One scoring code, every result open</h3><p>The Learn2Reg organisers' code where they define a measure. A failure counts as not registered. Click any score to look at the images.</p></div></div></section>
      <section class="two"><div><h2>Why a standing benchmark</h2>
          <p>Registration papers compare a new method with baselines that the same authors configured, on pairs they chose. Jena et al. showed how much the conclusion depends on that set-up: baselines under-run, rankings that reverse from one evaluation set to another.</p>
          <p>A one-off evaluation cannot settle it for the next method. This benchmark is the standing answer: the same datasets and the same rules every time, and every number traceable to a method version, a machine and a date.</p>
          <p class="small"><a href="https://arxiv.org/abs/2408.05839" rel="noopener">Jena, Sethi, Chaudhari, Gee. Deep Learning in Medical Image Registration: Magic or Mirage? NeurIPS 2024.</a></p></div>
        <div><h2>What is in the benchmark</h2>
          <p>${sets.length} datasets, from the lung, abdomen, brain, heart and pelvis to the retina, in CT, CBCT, MR, ultrasound, PET, SPECT and X-ray, in 3D and in 2D, and a few beyond medicine: cells, plants, photographs of scenes. ${graded("expert")} are checked against annotations made by experts, ${graded("semi-automatic")} against points that a program found and people verified. The others have no human annotation and are ranked apart.</p>
          <p>Test pairs follow each challenge's official list where there is one, and a published random draw elsewhere. No image is in two datasets. The seven Learn2Reg validation tasks are scored exactly as their organisers score them.</p>
          <p><a href="#/corpus">The datasets, one by one</a> · <a href="#/images">their images</a></p></div></section>
      ${HOW}</div>`;
  },

  explore(encoded) {
    const values = (encoded || "").split("+"), choice = {...DEFAULT};
    Object.keys(FACETS).forEach((f, i) => { if (values[i] && (values[i] === "all" || FACETS[f].options[values[i]])) choice[f] = values[i]; });
    if (FACETS.truth.options[choice.truth] == null) choice.truth = "people";
    const datasets = matching(choice), named = Object.entries(choice).filter(([f, v]) => v !== "all").map(([f, v]) => FACETS[f].options[v]);
    return banner("Leaderboards", "Find the leaderboard of your problem",
        "Choose the setting, the two modalities and the region: the ranking is computed over every dataset that matches.")
      + split("explore", "", `${facetRows(choice)}
        <section><h2>${esc(named.join(" · ") || "Every problem")}</h2>
          <p class="small">${datasets.length} dataset${datasets.length > 1 ? "s" : ""}, ${pairsOf(datasets)} test pairs.${choice.truth === "program"
            ? " Their annotations come from a segmentation program run on each image: ranked apart from those made by people." : ""}</p>
          ${datasets.length ? placesTable(datasets, leaderboard(datasets)) : `<p class="small">No dataset matches this choice.</p>`}
          ${datasets.length ? `<p class="small">Under each dataset, the method's place in that dataset's table: 1 is best, the darker the better. The mean rank averages its places over the datasets.</p>` : ""}</section>
        ${datasets.length ? `<section><h2>The scores, dataset by dataset</h2><div class="cards">${datasets.map(datasetCard).join("")}</div></section>` : ""}`);
  },

  track(name) {
    const track = TRACKS[name];
    if (!track) return pages.missing();
    const notes = [
      track.truth === "automatic" && "Nobody annotated these datasets by hand: their organ contours come from a segmentation program run on each image. A method that itself relies on that program is checked against its own view of the anatomy. These leaderboards are ranked apart for that reason.",
      track.truth === "unverified" && "Nobody says who made these annotations or how they were checked: the datasets' own records do not tell. These leaderboards are ranked apart until they do.",
      track.truth === "provider" && "These correspondences come from a transform the dataset's authors estimated, partly by hand and partly by an automatic fit, and nobody checked them afterwards. These leaderboards are ranked apart until people do.",
      ...flat(track.datasets).map(d => `On ${SETS[d].title}, no method does better than no registration: as far as the annotations can tell, the pairs already match.`),
    ].filter(Boolean);
    return banner("Leaderboard", esc(track.title), `${track.datasets.length} datasets, ${pairsOf(track.datasets)} test pairs. A method is ranked here when it has a result on every pair of every one of them.`)
      + split("track", name, `${notesBox(notes, false)}${track.note ? `<p class="small">${esc(track.note)}</p>` : ""}
        <section><h2>Ranking</h2>${trackTable(name)}
          <p class="small">Under each dataset, the method's place in that dataset's table: 1 is best, the darker the better. The mean rank averages its places over the datasets.</p></section>
        <section><h2>The scores, dataset by dataset</h2><p class="small">Each score is followed by its change against no registration: green when the method did better, red when it did worse.</p>
          <div class="cards">${track.datasets.map(datasetCard).join("")}</div></section>`);
  },

  dataset(name, tab = "results") {
    const set = SETS[name];
    if (!set) return pages.missing();
    const track = trackOf(name), notes = notesOf(name), here = `#/dataset/${esc(name)}`;
    const head = banner(track ? `<a href="#/track/${esc(track)}">${esc(TRACKS[track].title)}</a>` : `<a href="#/corpus">Datasets</a>`, esc(set.title), esc(set.description),
      `<div class="chips"><span><b>${set.cases.length}</b> test pairs</span><span>${esc(set.anatomy)}</span><span>${esc(set.setting)}</span><span>${modalities(set)}</span>`
      + (set.dimension === 2 ? `<span>2D, distances in ${esc(set.unit ?? "mm")}</span>` : "")
      + `<span>${set.aligned ? "delivered aligned" : "aligned once by the benchmark"}</span></div>`
      + `<div class="actions"><a class="btn"${viewAttrs(name)}>Look at the image pairs</a></div>`);
    const parts = {
      results: () => `${notesBox(notes, true)}<section><div id="results" style="display:flex;flex-direction:column;gap:12px">${resultsTable(name)}</div>
          ${set.board.flatMap(l => l.notes.map(n => `<p class="small"><b>${esc(title(l.method))}.</b> ${esc(n.note)}</p>`)).join("")}
          <p class="small">${LEGEND}</p></section>${challengeTables(name)}`,
      pairs: () => {
        const measures = Object.keys(METRIC).filter(k => set.board.some(l => l[k] != null));
        return `<section><div class="head"><h2>Pair by pair</h2><div class="controls"><label>Measure <select id="pair-metric">${measures.map(k => `<option value="${k}">${esc(label(k, name))}</option>`).join("")}</select></label></div></div>
          <div id="pairs">${measures.length ? pairTable(name, measures[0]) : ""}</div>
          <p class="small"><b>Click a score to look at that result</b>: the fixed image, and over it the moving image after registration, with the annotations. Underlined scores have their image; for the others you see the pair before registration. A green cell gained against no registration on that pair, a red one lost.</p></section>`;
      },
      data: () => `<section><div class="head"><h2>What results are checked against</h2><span>${grades(name)}</span></div>${notesBox(notes, false)}</section>
        ${D.thumbs.includes(name) ? `<a class="shot" style="max-width:640px"${viewAttrs(name)}><img src="thumbs/${esc(name)}.png" alt="The first test pair of ${esc(set.title)}, middle slice"><div><b>The first test pair</b><span>Fixed image on the left, moving image on the right, annotations in colour. Click to look at every pair.</span></div></a>` : ""}
        <section><h2>Where it comes from</h2>${facts([["Test pairs", esc(set.split)], ["Contours", esc(set.truth.labels)], ["Landmarks", esc(set.truth.landmarks)],
          ["Pairs for tuning", set.development?.length ? `${set.development.length}, public and never used for testing: ${esc(set.development.join(", "))}` : ""],
          ["Source", links(set.origin)], ["Licence", esc(set.licence ?? "")], ["Access", esc(set.access)]])}</section>`,
    };
    const current = parts[tab] ? tab : "results";
    return head + split("dataset", name, tabs([[here, "Results", current === "results"], [`${here}/pairs`, "Pair by pair", current === "pairs", set.cases.length],
      [`${here}/data`, "About the data", current === "data", notes.length || null]]) + parts[current]());
  },

  corpus() {
    const status = {"to sort": "warn", "truth to make": "warn", "needs a request": "warn", "needs an account": "warn"};
    const use = {"non-commercial": "warn", ask: "warn", unknown: "warn"};
    const looked = Object.entries(Object.groupBy(D.screening, x => x.domain));
    const lookedRow = x => `<tr><td class="name">${x.url ? `<a href="${esc(x.url)}" rel="noopener">${esc(x.name)}</a>` : esc(x.name)}</td><td class="small wide">${esc(x.problem)}</td>`
      + `<td class="small">${esc(x.pairs ?? "")}</td><td class="small wide">${esc(x.truth ?? "")}${x.both === true ? tag("both images") : x.both === false ? tag("one image", "warn") : ""}</td>`
      + `<td>${esc(x.access ?? "")}</td><td class="small wide">${esc(x.licence ?? "")}${x.use ? tag(x.use, use[x.use]) : ""}</td><td class="small">${tag(x.status, status[x.status] ?? "")}${x.priority ? tag(`priority ${x.priority}`) : ""}${x.reason ? `<div>${esc(x.reason)}</div>` : ""}</td><td class="small wide">${esc(x.note ?? "")}</td><td class="small wide">${esc(x.make ?? "")}</td></tr>`;
    const groups = [...MAIN, ...APART].map(t => [TRACKS[t].title, TRACKS[t].datasets.filter(d => trackOf(d) === t)]).filter(g => g[1].length);
    if (loose.length) groups.push(["Other", loose]);
    const row = d => { const set = SETS[d]; return `<tr><td class="name">${setLink(d)}</td><td>${esc(set.anatomy)}</td><td>${esc(set.setting)}</td>`
      + `<td>${esc(set.modalities.join(" / ").toUpperCase())}</td><td class="n">${set.cases.length}</td><td><a class="see"${viewAttrs(d)}>View</a></td><td>${grades(d)}</td>`
      + `<td class="small wide">${esc(set.split)}${set.development?.length ? `; ${set.development.length} pairs for tuning` : ""}</td><td>${esc(set.licence ?? set.access)}</td></tr>`; };
    return banner("", "The datasets", "Only test pairs, rebuilt from the original data and verified file by file. What a method is scored against is kept apart from what it may read.")
      + `<div class="wrap"><div class="note"><p><b>What results are checked against.</b> <span class="gt expert">by experts</span> drawn or placed by people. <span class="gt semi-automatic">by a program, verified by people</span> found by a program, then checked. <span class="gt automatic">by a program</span> the output of a program: a weaker check, and unfair to a method that relies on the same program. <span class="gt synthetic">a known deformation</span> two images aligned by construction, one of them deformed by a known smooth transform: exact, but on a deformation no body made. <span class="gt provider">as released</span> by a challenge, origin not documented.</p></div>
      ${groups.map(([heading, list]) => `<section><h2>${esc(heading)}</h2>${scroll(`<thead><tr><th>Dataset</th><th>Anatomy</th><th>Patients</th><th>Fixed / moving</th><th class="n">Pairs</th><th>Images</th><th>Checked against</th><th>Test pairs</th><th>Licence</th></tr></thead><tbody>${list.map(row).join("")}</tbody>`)}</section>`).join("")}
      <section><h2>Looked at</h2><p class="small">Every public dataset found that could check a registration, ${D.screening.length} so far. A dataset enters the main leaderboards when people drew, placed or verified its annotations, when it can be downloaded without a private agreement, and when no other dataset here already holds its images. Each is sorted, with its reason: to build (priority 1 for those that fill a gap of the corpus), waits for a tool (2D, 2D to 3D, video, meshes, images too large to read whole), truth to make, needs an account or a request, or left out.</p>
        ${looked.map(([domain, list]) => `<h3>${esc(domain[0].toUpperCase() + domain.slice(1))} · ${list.length}</h3>${scroll(`<thead><tr><th>Dataset</th><th>Problem</th><th>Pairs</th><th>Checked against</th><th>Access</th><th>Licence</th><th>Status</th><th>Notes</th><th>To make the truth</th></tr></thead><tbody>${list.map(lookedRow).join("")}</tbody>`)}`).join("")}</section>
      <section><h2>Programs that can make a truth</h2><p class="small">Where a dataset has no ground truth, or a weak one: segmenters, landmark and keypoint finders, annotation tools, simulators. A truth made by a segmenter is a weaker check, and it favours a method that uses the same program.</p>
        ${scroll(`<thead><tr><th>Program</th><th>What it can make</th><th>Licence</th><th>Notes</th></tr></thead><tbody>${D.tools.map(t => `<tr><td class="name"><a href="${esc(t.url)}" rel="noopener">${esc(t.name)}</a></td><td class="small wide">${esc(t.what)}</td><td class="small wide">${esc(t.licence)}${tag(t.use, use[t.use])}</td><td class="small wide">${esc(t.note ?? "")}</td></tr>`).join("")}</tbody>`)}</section></div>`;
  },

  images() {
    const card = d => { const set = SETS[d]; return `<a class="shot"${viewAttrs(d)}>`
      + (D.thumbs.includes(d) ? `<img src="thumbs/${esc(d)}.png" alt="${esc(set.title)}, first test pair" loading="lazy">` : `<img alt="">`)
      + `<div><b>${esc(set.title)}</b><span>${set.cases.length} pairs · ${modalities(set)}</span><span>${grades(d)}</span></div></a>`; };
    const groups = [...MAIN, ...APART].map(t => [TRACKS[t].title, TRACKS[t].datasets.filter(d => trackOf(d) === t)]).filter(g => g[1].length);
    return banner("", "The images", "Every test pair of every dataset. A card opens its first pair; from there, Next pair walks through all of them, dataset after dataset.",
        `<div class="actions"><a class="btn"${viewAttrs(ORDER[0])}>Start with the first pair</a></div>`)
      + `<div class="wrap"><p class="small">Each thumbnail is the middle slice of the first pair: the fixed image on the left, the moving image on the right, `
      + `the annotations results are checked against in colour (green on the fixed image, red on the moving one).</p>`
      + groups.map(([heading, list]) => `<section><h2>${esc(heading)}</h2><div class="gallery">${list.map(card).join("")}</div></section>`).join("") + `</div>`;
  },

  methods() {
    const count = m => Object.keys(SETS).filter(d => SETS[d].board.some(l => base(l.method) === m && l.rank != null)).length;
    return banner("", "Methods", "Each one runs its authors' code at a fixed version, from the same starting point as the others.")
      + `<div class="wrap">${scroll(`<thead><tr><th>Method</th><th>What runs</th><th>Version</th><th>Device</th><th class="n">Datasets ranked</th><th>Licence</th></tr></thead><tbody>`
      + Object.entries(METHODS).map(([k, m]) => `<tr><td class="name"><a href="#/method/${esc(k)}">${esc(m.title)}</a></td><td class="small wide">${esc(m.summary)}</td>`
        + `<td>${esc(m.version)}</td><td>${esc(m.device.toUpperCase())}</td><td class="n">${count(k) || ""}</td><td>${esc(m.licence)}</td></tr>`).join("") + `</tbody>`)}
      <p class="small">A method of yours can stand here too: <a href="#/submit">how to submit</a>.</p></div>`;
  },

  method(name) {
    const m = METHODS[name];
    if (!m) return pages.missing();
    const lines = Object.keys(SETS).flatMap(d => [...new Set(SETS[d].board.filter(l => base(l.method) === name).map(l => l.method))].map(v => [d, lineOf(d, v)]));
    const variant = m.variant ? `@<${m.variant}>` : "", gpu = m.device === "gpu" ? " --gpu 0" : "";
    const row = ([d, l]) => { const key = mainMetric(d); return `<tr class="${l.rank == null ? "off" : ""}"><td class="name">${setLink(d)}${l.cases < l.of ? tag(`${l.cases}/${l.of} pairs`, "warn") : ""}</td>`
      + (m.variant ? `<td>${esc(variantOf(l.method)?.title ?? l.method.split("@")[1] ?? "")}</td>` : "")
      + `<td class="c">${pos(place(SETS[d].board, l))}</td><td class="small">${esc(label(key, d))}</td><td class="n">${shown(key, l[key])}</td><td class="n">${change(d, key, l[key])}</td>`
      + `<td class="n">${num(l.sdlogj, 3)}</td><td class="n">${l.failed ? tag(l.failed, "bad") : "0"}</td><td class="n">${num(l.seconds, 0)}</td></tr>`; };
    return banner(`<a href="#/methods">Methods</a>`, esc(m.title), esc(m.summary),
        `<div class="chips"><span>${esc(m.device.toUpperCase())}</span><span>version <b>${esc(m.version)}</b></span>`
        + `<span>${esc([m.anatomy?.join(", "), m.modalities?.join(", ").toUpperCase()].filter(Boolean).join(" · ") || "every dataset")}</span><span>${esc(m.licence)}</span></div>`)
      + `<div class="wrap"><section><h2>Results</h2>${lines.length ? scroll(`<thead><tr><th>Dataset</th>${m.variant ? `<th>${esc(m.variant)}</th>` : ""}<th class="c">#</th><th>Read by</th>`
        + `<th class="n">Score</th><th class="n">Change</th><th class="n">SDlogJ</th><th class="n">Failed</th><th class="n">Time s</th></tr></thead><tbody>${lines.map(row).join("")}</tbody>`) : `<p class="small">No result yet.</p>`}</section>
      <section><h2>Run it</h2><pre>methods/${esc(name)}/setup.sh\nimbench check ${esc(name + variant)}${gpu}\nimbench run ${esc(name + variant)} &lt;dataset&gt;${gpu}</pre>
        <p class="small">The first line installs it at its fixed version, the second checks that its output follows the benchmark's convention. The adapter and its notes are in <code>methods/${esc(name)}/</code>.</p></section>
      ${facts([["Source", links([m.source])], ["Reference", esc(m.paper)]])}</div>`;
  },

  coverage() {
    return banner("Leaderboards", "What has been run", "Every method on every dataset, with its place in that table. A cell opens the dataset's page.") + split("coverage", undefined, coverageTable());
  },

  submit() {
    return banner("", "Submit a method", "Three ways to put a method on the leaderboards. All are scored by the same code, on the same pairs.")
      + `<div class="wrap"><div class="steps">
        <div><b>Route 1 · Results</b><h3>Send what you computed</h3><p>Run your method on the test pairs at home and hand over one displacement field per pair. Accuracy only: time and memory cannot be compared from another machine.</p></div>
        <div><b>Route 2 · Adapter</b><h3>Add your method to the repository</h3><p>A folder with a run script, a set-up script at a fixed version and a short description. The benchmark runs it: accuracy, time and memory, and anyone can run it again.</p></div>
        <div><b>Route 3 · Container</b><h3>Send an image we run</h3><p>For a method whose code is not public. Run by the maintainers on a reference machine, without network and without the annotations. Planned, not open yet.</p></div></div>
      <section><h2>The displacement field</h2><p>One file per test pair: a float32 image on the fixed image's grid with one component per dimension (3, or 2 on a 2D dataset), the displacement <code>u</code> of each fixed voxel in mm (or the dataset's own unit, pixels for photographs without a pixel size) along the world (ITK, LPS) axes, so that the fixed point <code>x</code> corresponds to <code>x + u(x)</code> in the moving image. Learn2Reg displacements, in voxels, are read too.</p>
        <pre>imbench score my_method Lung250M --fields /path/to/fields         # &lt;pair&gt;.nii.gz, in mm\nimbench score my_method L2R_OASIS --fields /path/to/disp --voxels # Learn2Reg displacements</pre></section>
      <section><h2>The adapter</h2><pre>methods/my_method/run.sh FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK] [MOVING_MASK]\nimbench check my_method            # its output follows the benchmark's convention\nimbench run my_method &lt;dataset&gt;</pre>
        <p>The method is given the pair, the modalities and the masks the dataset allows, never the annotations. It writes <code>OUTDIR/DVF.nii.gz</code>. Every pair is already roughly aligned: run the deformable part.</p></section>
      <section><h2>What a result must have</h2>${list(["A method is ranked on a dataset when it has a result on every test pair. A missing pair counts as not registered.",
        "Settings tuned for a task are stated, with the pairs they were tuned on. A method tuned on a dataset's test pairs is not ranked there.",
        "The version of the method is fixed and named, so that the result can be reproduced."])}</section></div>`;
  },

  about() {
    return banner("", "About", "What this benchmark is for, who keeps it, and the rules it follows.")
      + `<div class="wrap"><section class="two"><div><h2>Purpose</h2>
          <p>To be the place where a registration method is compared with the others on equal terms: the same datasets, the same rules, baselines run as their authors run them, and every result open to inspection.</p>
          <p>The aim is a reference that authors and reviewers can point to, instead of a new private comparison in every paper.</p></div>
        <div><h2>Commitments</h2>${list(["The rules are public and versioned. A change of rule is a change of version.", "Every number names its method version, its machine and its date.",
          "Each dataset says who or what made the annotations its results are checked against.", "Failures and results worse than no registration are shown, not hidden."])}</div></section>
      <section class="two"><div><h2>Who keeps it</h2>
          <p>The benchmark is developed by Valentin Boussot at Fideus Labs.</p>
          <p><b>A stated interest.</b> The maintainers also develop IMPACT-Reg, one of the methods on the leaderboards. This is why the datasets, the scoring, the adapters and every result are meant to be public and reproducible by anyone, and why outside submissions are scored by the same code.</p></div>
        <div><h2>The details</h2>
          <p><a href="#/protocol">The rules in full</a>: the datasets, the scoring, how each method is run. <a href="#/machines">The machines</a> that produced the results.</p>
          <p class="small">Preview, imbench ${esc(D.version)}, generated on ${esc(D.generated)}. The results can still change; the repository opens with the paper that describes the benchmark.</p></div></section></div>`;
  },

  machines() {
    return banner(`<a href="#/about">About</a>`, "Machines", "Every result names the machine that produced it. Times compare within one machine only, and none of these is a timing reference yet.")
      + `<div class="wrap">${Object.values(D.machines).map(m => `<section><h2>${esc(m.title)}</h2>${facts([["GPU", esc(m.gpu)], ["CPU", esc(m.cpu)], ["System", esc(m.os)], ["Jobs", esc(m.threads)]])}
        <ul class="small">${(m.notes || []).map(n => `<li>${esc(n)}</li>`).join("")}</ul></section>`).join("")}</div>`;
  },

  protocol: () => `<div class="wrap"><div class="prose" id="protocol"><p class="small">Loading the rules.</p></div></div>`,
  missing: () => banner("", "Nothing here", `<a href="#/">Back to the start.</a>`),
};
