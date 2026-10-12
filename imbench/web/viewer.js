// The viewer: the fixed image, over it the moving image before registration or as a method left it, and the
// annotations the pair is checked against. One NiiVue instance for the page, in a dialog.
const look = {dataset: null, index: 0, nv: null, origin: ""};
const pick = id => document.getElementById(id);
const COLOURS = {fixed: ["green", "#3ec46d"], moving: ["red", "#e5533d"]};

function script(url) {
  return new Promise((resolve, reject) => {
    const element = Object.assign(document.createElement("script"), {src: url, onload: resolve});
    element.onerror = () => reject(new Error("could not load " + url));
    document.head.appendChild(element);
  });
}

async function engine() {  // not named niivue: that is the library's global
  if (look.nv) return look.nv;
  if (!window.niivue) await script("https://unpkg.com/@niivue/niivue@0.69.0/dist/niivue.umd.js");
  look.nv = new niivue.Niivue({backColor: [0.03, 0.045, 0.06, 1], show3Dcrosshair: false, isColorbar: false,
                               crosshairWidth: 0.5, multiplanarShowRender: 0, multiplanarLayout: 3});
  await look.nv.attachToCanvas(pick("look-canvas"));
  look.nv.setSliceType(look.nv.sliceTypeMultiplanar);
  return look.nv;
}

// The scores of the chosen method on this pair, each with its change against no registration.
function scores(dataset, pair, method) {
  const result = lineOf(dataset, method)?.rows[pair], reference = zero(dataset)?.rows[pair];
  if (!result) return "";
  if (result.error) return `${tag("failed", "bad")} ${esc(result.error)}`;
  return Object.keys(METRIC).filter(k => result[k] != null).map(k => {
    const diff = k === "sdlogj" || method === "identity" || reference?.[k] == null ? null : result[k] - reference[k];
    const tone = diff == null ? "" : METRIC[k].better * diff > 0 ? "up" : diff ? "dn" : "";
    const unranked = (SETS[dataset].unranked || []).includes(k) ? ` <span class="small">(not ranked)</span>` : "";
    return `${label(k, dataset)} <b>${shown(k, result[k])}</b>${unranked}` + (diff == null ? ""
      : ` <span class="d ${tone}" style="min-width:0">${diff > 0 ? "+" : "−"}${Math.abs(diff).toFixed(METRIC[k].digits)}</span>`);
  }).join("&emsp;");
}

async function show() {
  const {dataset} = look, set = SETS[dataset], pair = set.cases[look.index], images = kept(dataset, pair);
  const wanted = pick("look-method").value, method = seen(dataset, pair, wanted) ? wanted : "identity";
  const before = method === "identity", on = pick("look-truth").checked && !!images;
  const at = ORDER.indexOf(dataset);
  pick("look-set").textContent = set.title;
  pick("look-title").textContent = `Pair ${look.index + 1} of ${set.cases.length} · ${pair}`;
  pick("look-prev").disabled = look.index === 0 && at <= 0;
  pick("look-next").disabled = look.index === set.cases.length - 1 && at === ORDER.length - 1;
  pick("look-shown").textContent = before ? "moving image, before registration" : `moving image, registered by ${title(method)}`;
  pick("look-row").innerHTML = scores(dataset, pair, wanted);
  pick("look-note").hidden = wanted === method && !!images;
  pick("look-note").textContent = !images ? "No image of this pair was kept yet."
    : wanted !== method ? `The registered image of ${title(wanted)} on this pair does not exist yet: this picture is the pair before registration, not the result. The scores below are the method's.` : "";
  history.replaceState(null, "", viewLink(dataset, pair, wanted));
  if (!images) return;
  // the annotations: the fixed image's in green; in red the moving image's, as delivered before registration, and
  // after it the moving labels carried by the method's field when the run kept them (landmarks: the fixed image's only)
  const carried = !before && images.carried?.includes(method);
  const labels = on ? [["fixed", "labels_fixed"], ...(before ? [["moving", "labels_moving"]] : carried ? [["moving", `labels_${method}`]] : [])]
    .filter(([side]) => images.labels.includes(side)) : [];
  const points = on ? images.points.filter(side => before || side === "fixed") : [];
  const root = `previews/${dataset}/${pair}/`, nv = await engine();
  // a 2D image is its own slice, shown as stored: first row on top, first column on the left, no anatomical letters
  const flat = set.dimension === 2;
  nv.setSliceType(flat ? nv.sliceTypeAxial : nv.sliceTypeMultiplanar);
  Object.assign(nv.opts, {isRadiologicalConvention: flat, isOrientationTextVisible: !flat});
  await nv.loadVolumes([
    {url: root + "fixed.nii.gz"},
    {url: root + (before ? "moving" : method) + ".nii.gz", opacity: Number(pick("look-blend").value)},
    ...labels.map(([side, file]) => ({url: root + file + ".nii.gz", colormap: COLOURS[side][0], cal_min: 0.5, cal_max: 1, opacity: 0.45})),
    ...points.map(side => ({url: `${root}points_${side}.nii.gz`, colormap: COLOURS[side][0], cal_min: 0.5, cal_max: 1, opacity: 1})),
  ]);
  look.labels = nv.volumes.slice(2, 2 + labels.length);
  look.labels.forEach(volume => { volume.values = volume.img.slice(); });
  const present = [...new Set(look.labels.flatMap(volume => [...new Set(volume.values)]))].filter(Boolean).sort((a, b) => a - b);
  const choice = pick("look-structure"), keep = choice.value;
  choice.innerHTML = `<option value="all">all</option>` + present.map(k => `<option value="${k}">${k}</option>`).join("");
  choice.value = present.includes(Number(keep)) ? keep : "all";
  pick("look-pick").hidden = present.length < 2;
  pick("look-key").innerHTML = (labels.length || points.length ? labels.concat(points.map(side => [side])).filter((x, i, a) => a.findIndex(y => y[0] === x[0]) === i)
      .map(([side]) => `<span><i style="background:${COLOURS[side][1]}"></i>${side === "fixed" ? "fixed image" : before ? "moving image" : `moving image, carried by ${esc(title(method))}`}</span>`).join("") : "")
    + (images.labels.length + images.points.length === 0 ? `<span>No annotation to draw for this dataset.</span>` : "")
    + (labels.length ? `<span id="look-mode"></span>` : "")
    + (!before && !carried && images.labels.includes("moving") ? `<span>This run predates the carried labels: only the fixed image's are drawn.</span>` : "");
  structure();
}

// The label maps on screen. One structure: the fixed image's in green, the moving image's in red, yellow where they
// overlap. All of them: with two maps, the voxels where they disagree (what Dice counts against a method); with one,
// each structure in its own colour.
function structure() {
  const k = pick("look-structure").value, [a, b] = look.labels || [];
  if (!a) return;
  const set = (volume, value, colormap, top, opacity) => {
    for (let i = 0; i < volume.values.length; i++) volume.img[i] = value(i);
    Object.assign(volume, {colormap, cal_min: 0.5, cal_max: top, opacity});
  };
  if (k !== "all") {
    set(a, i => a.values[i] === Number(k) ? 1 : 0, COLOURS.fixed[0], 1, 0.45);
    if (b) set(b, i => b.values[i] === Number(k) ? 1 : 0, COLOURS.moving[0], 1, 0.45);
  } else if (b) {
    set(a, i => a.values[i] !== b.values[i] ? 1 : 0, COLOURS.moving[0], 1, 0.6);
    set(b, () => 0, COLOURS.moving[0], 1, 0);
  } else {
    set(a, i => a.values[i] ? 1 + (a.values[i] * 7919) % 255 : 0, "nih", 256, 0.4);  // scattered so neighbours differ
  }
  look.nv.updateGLVolume();
  pick("look-mode").textContent = k !== "all" ? `Structure ${k}: green the fixed image's, red the moving image's, yellow where they overlap.`
    : b ? "In red, the voxels where the two label maps disagree." : "Each structure of the fixed image in its own colour.";
}

function openViewer(dataset, pair, method = "identity") {
  const set = SETS[dataset];
  look.dataset = dataset;
  look.index = Math.max(0, set.cases.indexOf(pair));
  if (!pick("look-dataset").options.length)
    pick("look-dataset").innerHTML = ORDER.map(d => `<option value="${esc(d)}">${esc(SETS[d].title)}</option>`).join("");
  pick("look-dataset").value = dataset;
  const methods = [...new Set(set.board.map(l => l.method))].filter(m => m !== "identity");
  pick("look-method").innerHTML = `<option value="identity">No registration</option>`
    + methods.map(m => `<option value="${esc(m)}">${esc(title(m))}</option>`).join("");
  pick("look-method").value = methods.includes(method) ? method : "identity";
  if (!pick("look").open) {
    look.origin = location.hash.replace(/\/view\/.*$/, "");  // the page under the dialog, given back when it closes
    pick("look").showModal();
  }
  show().catch(error => { pick("look-row").textContent = "The viewer could not start: " + error.message; });
}

// One pair on, into the neighbouring dataset at either end.
function step(by) {
  const set = SETS[look.dataset], to = look.index + by;
  if (to >= 0 && to < set.cases.length) { look.index = to; return show(); }
  const next = ORDER[ORDER.indexOf(look.dataset) + by];
  if (next) openViewer(next, SETS[next].cases[by > 0 ? 0 : SETS[next].cases.length - 1], pick("look-method").value);
}

function wireViewer() {
  pick("look-method").onchange = pick("look-truth").onchange = () => show();
  pick("look-structure").onchange = () => structure();
  pick("look-blend").oninput = event => look.nv?.volumes.length > 1 && look.nv.setOpacity(1, Number(event.target.value));
  pick("look-prev").onclick = () => step(-1);
  pick("look-next").onclick = () => step(1);
  pick("look-dataset").onchange = event => openViewer(event.target.value, SETS[event.target.value].cases[0]);
  pick("look-close").onclick = () => pick("look").close();
  pick("look").onclose = () => history.replaceState(null, "", look.origin || "#/");
}
