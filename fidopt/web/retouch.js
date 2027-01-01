// A ground truth corrected by hand, in the viewer: the case at the resolution it is stored in, its label map under
// NiiVue's pen. What is drawn goes to the correction's form as the corrected file (contribute.js), which checks it and
// sends it as any other. The image each kind of correction is drawn on; a synthesis has no label: what is marked on its
// target is where the target must not be scored.
const DRAWN_ON = {segmentation: {labels: "image"}, registration: {fixed_labels: "fixed", moving_labels: "moving"}, synthesis: {mask: "target"}};
// The models a reader points with, run in this browser (KonfAI Edge): every app that takes a click and reads the dataset's
// images, by what its app.json says. First those that go on from the structure as it is drawn (`previous`), and so can
// take a part away, another only finds what is pointed at; then by their mean place on the boards of the clicks.
const placeByClicks = ref => { const held = Object.values(SETS).flatMap(set => (set.prompted?.click ?? []).filter(l => l.method === ref && l.rank != null).map(l => l.rank));
  return held.length ? held.reduce((a, b) => a + b) / held.length : Infinity; };
const pointed = set => D.edge.map(ref => [ref, METHODS[ref]])
  .filter(([, m]) => m?.protocols?.includes("click") && (m.dimensions ?? [3]).includes(3) && set.modalities.every(kind => (m.modalities ?? [kind]).includes(kind)))
  .map(([ref, m]) => ({ref, name: named(ref)[0], previous: Boolean(m.previous), at: placeByClicks(ref)})).sort((a, b) => b.previous - a.previous || a.at - b.at);
const drawable = dataset => Object.keys(DRAWN_ON[SETS[dataset].task]).filter(kind => hasFile(dataset, kind));

// What a reader has begun on a case, its form's fields, kept in this browser until it is sent: a drawing outlives a
// reload, and the way to Hugging Face's sign-in and back. In this tab alone where the browser keeps nothing.
const DRAFTS = {store: () => caches.open("fidopt-corrections"), held: new Map(), at: (dataset, pair) => `/correction/${dataset}/${slug(pair)}`};
async function keepDraft(dataset, pair, fields) {
  const at = DRAFTS.at(dataset, pair);
  DRAFTS.held.set(at, fields);
  try { await (await DRAFTS.store()).put(at, new Response(fields)); } catch {}
}
async function draftOf(dataset, pair) {
  const at = DRAFTS.at(dataset, pair);
  try { return DRAFTS.held.get(at) ?? await (await (await DRAFTS.store()).match(at))?.formData(); } catch { return undefined; }
}
async function dropDraft(dataset, pair) {
  const at = DRAFTS.at(dataset, pair);
  DRAFTS.held.delete(at);
  try { await (await DRAFTS.store()).delete(at); } catch {}
}
// The form as it was left; what is typed in it since stays.
async function restoreDraft() {
  const form = pick("correction"), draft = form && await draftOf(form.dataset.dataset, form.dataset.case);
  if (!draft || !form.isConnected || (DRAFTS.held.get(DRAFTS.at(form.dataset.dataset, form.dataset.case)) ?? draft) !== draft) return;  // what was given while it was read is the later one
  form.elements.note.value ||= draft.get("note") ?? "";
  for (const name of ["helped", "severity", "at"]) form.elements[name].value = draft.get(name) ?? "";
  if (draft.get("kind")) form.elements.kind.value = draft.get("kind");
  const files = new DataTransfer();
  for (const file of draft.getAll("file")) if (file.size) files.items.add(file);
  form.elements.file.files = files.files;
  checkCorrection(form);
}

// The case in the viewer, its truth to draw on. From the draft's file when it is one of this kind: what was begun goes on.
// `at`: the place it opens on, that on screen unless told, null for where it was left; `remark`: what KonfAI Scout says is
// wrong there; `harm`: what damages it first, for a round of practice (game.js).
async function retouch(kind, at = aim(), remark = null, harm = null) {
  const turn = ++look.shown, {dataset} = look, set = SETS[dataset], pair = set.cases[look.index], n = set.dimension ?? 3, synthetic = kind === "mask";
  const overtaken = () => turn !== look.shown, note = pick("look-note"), names = synthetic ? {1: "not to be scored"} : typeof set.truth.labels === "object" ? set.truth.labels : {};
  penned(true);
  clearView();
  pick("look-set").textContent = set.title;
  pick("look-title").textContent = `${harm ? "Practice" : synthetic ? "Mark where the target must not be scored" : "Correct the ground truth"} · ${pair}`;
  note.hidden = false;
  note.textContent = "Reading the case at its full resolution...";
  pick("look-side").inert = pick("draw-keep").disabled = true;
  pick("draw-task").innerHTML = "";
  try {
    const under = DRAWN_ON[set.task][kind], store = await pyramid(HF(dataset).corpus, caseFiles(dataset, pair)[CASE_FILES[set.task][under]]), nv = await engine();
    if (overtaken()) return;
    if (store?.voxels > HELD || store?.side > nv.gl.getParameter(nv.gl.MAX_3D_TEXTURE_SIZE)) return unseen("This case is too large to draw on in a browser: take its files from the page under this window, and correct them in 3D Slicer or ITK-SNAP.");
    const [truth, image, source, draft] = await Promise.all([synthetic ? null : readWhole(dataset, pair, kind), readWhole(dataset, pair, under), synthetic ? readWhole(dataset, pair, "image") : null, harm ? null : draftOf(dataset, pair)]);
    if (!image || !truth && !synthetic) return unseen("This case is not on Hugging Face.");
    const grid = truth ?? {...image, data: new Uint8Array(image.dims.reduce((a, b) => a * b, 1)), rgb: false, components: 1}, begun = draft?.get("kind") === kind && draft.get("file");
    const made = begun?.size ? await readMade(begun, n).catch(() => null) : null, start = made && sameVoxels(made, grid) ? inOrder(grid, made) : grid.data;
    const seen = [...new Set([0, ...Object.keys(names).map(Number), ...distinct(grid.data), ...distinct(start)])].sort((a, b) => a - b), ids = seen.length > 1 ? seen : [0, 1], place = new Map(ids.map((id, i) => [id, i]));
    if (ids.length > 256) return unseen("This case has too many structures to draw on in a browser: take its files from the page under this window.");
    const placed = new Uint8Array(start.length);  // the pen holds 8 bits: a structure's place among them, not its id
    for (let i = 0; i < placed.length; i++) placed[i] = place.get(start[i]);
    const shown = await onGrid(grid, image, false), volumes = [niftiUrl(shown, "image.nii"), ...(source ? [{...niftiUrl(source, "source.nii"), opacity: Number(pick("look-blend").value)}] : [])], drawn = niftiUrl({...grid, data: placed}, "drawn.nii");
    const free = () => [...volumes, drawn].forEach(({url}) => URL.revokeObjectURL(url));
    if (overtaken()) return free();
    await nv.loadVolumes(volumes).catch(error => { free(); throw error; });
    if (overtaken()) { free(); return pick("look").open && show(); }
    const pixel = [...nv.back.pixDimsRAS].slice(1, 4), far = pixel.indexOf(Math.max(...pixel));
    pick("look-plane").lastElementChild.value = pixel[far] > 1.5 * Math.min(...pixel) ? [2, 1, 0][far] : 0;  // the finest plane, large; the axial one when all are alike
    sliced(nv, n === 2);
    nv.setDrawingEnabled(true);
    const painted = await niivue.NVImage.loadFromUrl(drawn).finally(free);
    if (overtaken()) return;
    nv.loadDrawing(painted);
    const lut = nv.colormap("nih"), shade = id => { const from = 4 * Math.round((scattered(id) - 0.5) / 255.5 * 255); return synthetic ? [224, 79, 216] : [...lut.slice(from, from + 3)]; };
    nv.drawLut = {lut: Uint8ClampedArray.from({length: 1024}, (_, i) => { const id = ids[i >> 2]; return id === undefined || !id ? 0 : [...shade(id), 255][i % 4]; }), labels: ids.map(String)};
    nv.setDrawOpacity(0.45);
    look.draw = {dataset, pair, kind, grid, ids, volume: asFile(shown, "image.nii"), remark, touched: false, helped: new Set(begun?.size ? draft.get("helped")?.split(", ").filter(Boolean) : [])};
    look.pointed = pointed(set);
    pick("draw-model").innerHTML = look.pointed.map(({name}, i) => `<option value="${i}">${esc(name)}</option>`).join("");
    for (const tool of document.querySelectorAll("#look-tools [data-model]")) tool.hidden = n === 2 || synthetic || !pick("draw-model").options.length;
    const [brush] = document.querySelectorAll("#look-tools [name=tool]");
    if (document.querySelector("#look-tools [hidden] [name=tool]:checked")) brush.checked = true;
    nv.onDrawingChanged = () => { if (look.draw) look.draw.touched = true; };
    pick("draw-keep").textContent = harm ? "Score it" : "Use this correction";
    if (harm) {
      const {dimsRAS, pixDimsRAS} = nv.back, whole = nv.drawBitmap.slice(), done = harm(nv.drawBitmap, dimsRAS.slice(1, 4), pixDimsRAS.slice(1, 4));
      if (!done) return play("practice");  // nothing is drawn on this case: another
      nv.drawClearAllUndoBitmaps();  // undone, it would show what to draw
      nv.drawAddUndoBitmap();
      nv.refreshDrawing(true);
      const structure = String(names[ids[done.structure]] ?? `label ${ids[done.structure]}`), name = structure.replaceAll("_", " "), hard = level(practiced().points);
      look.draw.round = {...done, whole, place: {mm: [...nv.frac2mm(nv.vox2frac(done.at))].slice(0, 3), size: 4 * done.r}};
      at = hard < 5 ? look.draw.round.place : null;
      remark = {structure, text: hard >= 5 ? `Something is wrong with this structure: ${name}. Find it, and repair it.` : hard >= 3 ? `Something is wrong here with this structure: ${name}. Repair it.`
        : done.adds ? `Too much is drawn here: ${name}. Erase what does not belong.` : `A piece is missing here: ${name}. Draw it back.`};
    }
    const named = ids.filter(Boolean).map(id => [id, String(names[id] ?? `label ${id}`)]), asked = Math.max(0, named.findIndex(([, name]) => name === remark?.structure));
    pick("draw-structure").lastElementChild.innerHTML = named.map(([id, name], i) => `<label><input type="radio" name="structure" value="${place.get(id)}"${i === asked ? " checked" : ""}><i style="background:rgb(${shade(id)})"></i><span>${esc(name.replaceAll("_", " "))}</span></label>`).join("");
    const list = pick("draw-structure").lastElementChild;
    list.scrollTop = list.children[asked].offsetTop - list.offsetTop;  // the list alone, not the window
    pick("draw-task").innerHTML = task(harm, remark);
    pick("look-side").inert = pick("draw-keep").disabled = false;
    pick("look-blending").hidden = !source;
    pick("look-shown").textContent = source ? "source image" : "";
    windows(set, source ? 2 : 1);
    pen();
    nv.setCrosshairColor([0.55, 0.75, 1, 0.45]);  // red says what is wrong; faint, over what is drawn
    const left = at ?? JSON.parse(begun?.size && draft.get("at") || null);
    if (!left) nv.scene.crosshairPos = within(nv, painted) ?? [0.5, 0.5, 0.5];
    goTo(nv, left);
    note.hidden = true;
    pick("look-key").innerHTML = `<span id="draw-slice"></span>` + [["Drag", "draw"], ...(n === 3 ? [["Scroll", "through the slices"]] : []), ["Ctrl scroll", "zoom"], ["Right drag", "move"], ["[ ]", "size"]].map(([key, what]) => `<span><kbd>${key}</kbd> ${what}</span>`).join("");
    slices();
  } catch (error) { if (!overtaken()) unseen(`The case could not be read: ${failed(error)}.`); }
}
// The viewer drawn on, or looked at: its own controls each.
function penned(on) {
  pick("look").classList.toggle("drawing", on);
  look.draw?.model?.remove();
  look.draw = null;
  if (look.nv) {
    look.nv.setCrosshairColor([1, 0, 0, 1]);
    look.nv.setDrawingEnabled(false);
    if (look.nv.drawBitmap) look.nv.closeDrawing();
    look.nv.opts.clickToSegment = false;
    look.nv.opts.dragMode = look.nv.dragModes[on ? "pan" : "contrast"];
  }
}
// What there is to repair, at the top of the tools: a round of practice (game.js), or what KonfAI Scout doubts.
const task = (round, remark) => `<div class="eyebrow">${round ? `Practice · level ${level(practiced().points)}` : remark ? "KonfAI Scout doubts this place" : "Your correction"}</div>
  <p>${esc(remark ? uncited(remark.text) : "Draw what is missing, erase what is too much. The rest stays as it is.")}</p>${!remark ? "" : `<p class="small">${round ? "It runs through several slices. The score is the share of it you mend, less what you change elsewhere." : "The cross marks the place."}</p>`}${round ? progress() : remark ? `<p class="worth">${tag(remark.severity, GRAVE[remark.severity] ?? "")} <b>+${worth(remark.severity)} points</b> once accepted</p><button type="button" id="draw-fine">Nothing is wrong here</button>` : ""}`;
const toolChosen = () => document.querySelector("#look-tools [name=tool]:checked").value;
const structureDrawn = () => Number(document.querySelector("#draw-structure :checked").value);
// The pen as its controls say.
function pen() {
  const {opts} = look.nv, tool = toolChosen();
  opts.drawingEnabled = !/^model/.test(tool) && !look.draw?.round?.done;  // with a model a click points, and draws nothing
  for (const label of document.querySelectorAll("#look-tools [data-tools]")) label.hidden = !label.dataset.tools.split(" ").includes(tool);
  Object.assign(opts, {penSize: Number(pick("draw-size").value), clickToSegment: tool === "grow", clickToSegmentIs2D: true, clickToSegmentAutoIntensity: true,
    clickToSegmentMaxDistanceMM: 3 * Number(pick("draw-size").value) * Math.min(...[...look.nv.back.pixDimsRAS].slice(1, 4))});  // what is grown stays about the pointer
  pick("draw-wide").textContent = pick("draw-size").value;
  look.nv.setPenValue(tool === "erase" ? 0 : structureDrawn(), tool === "outline");
  penAt();
}
// What the pen would paint, in place of the arrow: the very square of voxels under it, in its structure's color.
function penAt(event = look.over) {
  const {nv} = look, mark = pick("draw-pen"), canvas = pick("look-canvas"), tool = toolChosen();
  look.over = event;
  mark.hidden = true;
  canvas.style.cursor = "";
  if (!event || event.pointerType === "touch" || !look.draw || !nv?.opts.drawingEnabled || tool === "grow") return;
  const {left, top} = canvas.getBoundingClientRect(), {dpr} = nv.uiData, at = [event.clientX - left, event.clientY - top], tile = nv.tileIndex(at[0] * dpr, at[1] * dpr);
  if (tile < 0) return;
  const seen = (x, y) => nv.screenXY2TextureFrac((at[0] + x) * dpr, (at[1] + y) * dpr, tile, false), here = seen(0, 0), bounds = nv.screenSlices[tile].leftTopWidthHeight.map(v => v / dpr);
  if ([0, 1, 2].some(axis => !(here[axis] >= 0 && here[axis] <= 1))) return;  // beside the slice
  const steps = at.map((v, k) => bounds[k + 2] / (v - bounds[k] < bounds[k + 2] / 2 ? 4 : -4));  // towards the middle: beside the slice there is no answer
  const [x, y] = [seen(steps[0], 0), seen(0, steps[1])].map((there, k) => { const axis = [0, 1, 2].reduce((a, b) => Math.abs(there[b] - here[b]) > Math.abs(there[a] - here[a]) ? b : a), n = nv.back.dimsRAS[axis + 1];
    const voxel = steps[k] / ((there[axis] - here[axis]) * n), side = Math.abs(voxel) * (2 * Math.floor(nv.opts.penSize / 2) + 1);  // on the screen
    return [at[k] - (here[axis] * n % 1 - 0.5) * voxel - side / 2, side]; });
  Object.assign(mark.style, {left: `${x[0]}px`, top: `${y[0]}px`, width: `${x[1]}px`, height: `${y[1]}px`, color: tool === "erase" ? "#fff" : document.querySelector("#draw-structure label:has(:checked) i").style.backgroundColor});
  mark.className = tool;
  mark.hidden = false;
  canvas.style.cursor = "none";
}
// The point the crosshair marks and the zoom, in the world; the view brought there.
const aim = () => look.nv?.volumes.length ? {mm: [...look.nv.frac2mm(look.nv.scene.crosshairPos)].slice(0, 3), zoom: look.nv.scene.pan2Dxyzmm[3]} : null;
function goTo(nv, at) {
  zoom(nv, 0);  // whole first: what the case before was moved by is not this one's
  if (!at) return;
  nv.scene.crosshairPos = nv.mm2frac(at.mm);
  const {dimsRAS, pixDimsRAS} = nv.back, whole = Math.max(...[1, 2, 3].map(a => dimsRAS[a] * pixDimsRAS[a]));  // a place of a `size` (mm) takes a third of the view
  zoom(nv, at.zoom ?? Math.min(Math.max(whole / at.size / 3, 1), 8));
}
// The slices closer or farther, about the point the crosshair marks.
function zoom(nv, by) {
  const pan = [...nv.scene.pan2Dxyzmm], to = Math.min(Math.max(pan[3] * by, 1), 32), mm = nv.frac2mm(nv.scene.crosshairPos);
  nv.opts.crosshairWidth = 0.5 / to;  // as thin on the screen
  nv.setPan2Dxyzmm([...pan.slice(0, 3).map((p, i) => to === 1 ? 0 : p + (pan[3] - to) * mm[i]), to]);
  penAt();
}

// What is under the pen, in the order the case's file has it: each structure's place in look.draw.ids.
const pens = async () => (await readMade(new File([await look.nv.saveImage({filename: "", isSaveDrawing: true})], "drawn.nii"), look.draw.grid.dims.length)).data;

// A click with a model: it draws the structure pointed at, and only the part under the click is changed (patch).
async function point() {
  const {nv, draw} = look, note = pick("look-note"), {ref, name: called, previous: mask} = look.pointed[pick("draw-model").value], structure = structureDrawn();
  const adds = toolChosen() === "model-add";
  if (!draw || draw.asking) return;
  note.hidden = false;
  if (!adds && !mask) { const able = look.pointed.filter(model => model.previous).map(model => model.name);
    note.textContent = `This model only adds: ${able.length ? `choose ${new Intl.ListFormat("en", {type: "disjunction"}).format(able)} to take a part away, or erase it` : "erase what is too much"}.`; return; }
  draw.asking = true;
  note.textContent = "The model reads the image. The first click downloads the model, once.";
  try {
    const at = [...nv.frac2vox(nv.scene.crosshairPos)], [x, y, z] = nv.frac2mm(nv.scene.crosshairPos), now = mask && await pens();
    await loaded();
    if (draw.model?.getAttribute("ref") !== ref) {
      draw.model?.remove();
      draw.model = Object.assign(document.createElement("konfai-inference"), {hidden: true});
      draw.model.setAttribute("ref", ref);
      draw.model.addEventListener("progress", ({detail}) => { note.textContent = detail.line; });
      pick("look").append(draw.model);
    }
    draw.model.inputs = {Volume: draw.volume, Prompt: {points: [[-x, -y, z]], kinds: [adds ? "positive" : "negative"]},  // RAS to LPS
                         ...(now ? {Previous: asFile({...draw.grid, data: now.map(v => v === structure ? 1 : 0)}, "mask.nii")} : {})};
    const {files} = await draw.model.run(), [name, file] = Object.entries(files).find(([path]) => /\.(mha|nii|nii\.gz)$/.test(path));
    const said = (await niivue.NVImage.loadFromFile({file, name: name.split("/").pop()})).img2RAS();
    if (look.draw !== draw) return;  // read meanwhile: the case may have changed
    const size = [...nv.back.dimsRAS].slice(1, 4), over = nv.drawBitmap[at[0] + size[0] * (at[1] + size[1] * at[2])], n = patch(nv.drawBitmap, size, said, at, structure, adds, [...nv.back.pixDimsRAS].slice(1, 4));
    if (n) { nv.drawAddUndoBitmap(); nv.refreshDrawing(true); draw.touched = true; draw.helped.add(called); }
    const former = adds && over && over !== structure && document.querySelector(`#draw-structure [value="${over}"] ~ span`)?.textContent;
    note.textContent = n ? `${adds ? "Added" : "Taken away"}: ${n.toLocaleString("en")} pixels${former ? `, in place of ${former}` : ""}. Undo takes it back.`
      : adds ? "The model adds nothing here: it finds another structure, or this one has it already." : "The model keeps this part: erase it by hand.";
  } catch (error) { note.textContent = `The model did not run: ${failed(error)}.`; } finally { draw.asking = false; }
}
// The part of a model's answer (`said`) that touches the voxel pointed at, given to a structure or taken from it: what
// else it would change is left, and so is every other structure, but the one pointed at. How many voxels changed.
function patch(drawn, size, said, at, structure, adds, mm) {
  const [nx, ny, nz] = size, from = at[0] + nx * (at[1] + ny * at[2]), over = drawn[from], left = [from], seen = new Uint8Array(drawn.length), turned = adds ? structure : 0;
  const near = adds ? () => true : around(i => drawn[i] === structure && !said[i], size, at, mm);
  let n = 0;
  while (left.length) {
    const i = left.pop(), own = drawn[i] === structure, a = i % nx, b = Math.floor(i / nx) % ny, c = Math.floor(i / nx / ny);
    if (seen[i]++ || (adds ? !said[i] || !own && drawn[i] && drawn[i] !== over : said[i] || !own) || !near([a, b, c])) continue;
    if (drawn[i] !== turned) { drawn[i] = turned; n++; }
    if (a) left.push(i - 1);
    if (a < nx - 1) left.push(i + 1);
    if (b) left.push(i - nx);
    if (b < ny - 1) left.push(i + nx);
    if (c) left.push(i - nx * ny);
    if (c < nz - 1) left.push(i + nx * ny);
  }
  return n;
}
// Whether a voxel belongs to the piece pointed at, of what a model leaves out (`gone`): the model draws the whole
// structure anew, so the piece touches a thin skin of it all around. The piece is what lies within three times its half
// width of its middle, both taken in the sharpest slice: over 42 pieces added to a spleen and a liver, as much of the
// piece goes (93 %) as without a limit, and six times less of what was right.
function around(gone, size, at, mm) {
  const [u, v] = [0, 1, 2].filter(axis => axis !== mm.indexOf(Math.max(...mm))), step = [1, size[0], size[0] * size[1]], w = size[u] + 2, slant = Math.hypot(mm[u], mm[v]);
  const start = at.reduce((sum, x, axis) => sum + (axis === u || axis === v ? 0 : x * step[axis]), 0), deep = new Float64Array(w * (size[v] + 2));  // a border of 0 around
  for (let q = 0; q < size[v]; q++) for (let p = 0; p < size[u]; p++) if (gone(start + p * step[u] + q * step[v])) deep[p + 1 + w * (q + 1)] = Infinity;
  for (const to of [-1, 1]) for (let k = w; k < deep.length - w; k++) {  // the distance to what stays, from one corner then from the other
    const i = to < 0 ? k : deep.length - 1 - k;
    if (deep[i]) deep[i] = Math.min(deep[i], deep[i + to] + mm[u], deep[i + to * w] + mm[v], deep[i + to * (w + 1)] + slant, deep[i + to * (w - 1)] + slant);
  }
  let [p, q] = [at[u] + 1, at[v] + 1], most = -1;
  while (deep[p + w * q] > most) {  // up to the middle
    const [x, y] = [p, q], reach = (most = deep[p + w * q]) + mm[u], [far, high] = [Math.ceil(reach / mm[u]), Math.ceil(reach / mm[v])];
    for (let j = Math.max(1, y - high); j <= Math.min(size[v], y + high); j++) for (let i = Math.max(1, x - far); i <= Math.min(size[u], x + far); i++)
      if (deep[i + w * j] > deep[p + w * q] && Math.hypot((i - x) * mm[u], (j - y) * mm[v]) <= reach) [p, q] = [i, j];
  }
  const middle = at.slice();
  [middle[u], middle[v]] = [p - 1, q - 1];
  return voxel => voxel.every((x, axis) => x === at[axis]) || Math.hypot(...voxel.map((x, axis) => (x - middle[axis]) * mm[axis])) <= 3 * most;
}

// What is drawn, as the corrected file of the case's form, on the page it goes back to.
async function keepDrawing() {
  const {draw} = look, {dataset, pair, kind, grid, ids} = draw, name = `${slug(pair)}_${kind}.nii.gz`, note = pick("look-note"), at = JSON.stringify(aim());  // where it is opened again
  look.nv.opts.drawingEnabled = !(pick("look-side").inert = pick("draw-keep").disabled = true);  // what is kept is what is seen
  note.hidden = false;
  note.textContent = "Keeping what you drew...";
  const drawn = await pens(), data = new grid.data.constructor(drawn.length);
  for (let i = 0; i < data.length; i++) data[i] = ids[drawn[i]];
  const fields = await draftOf(dataset, pair) ?? new FormData();
  fields.set("kind", kind);
  fields.delete("file");
  fields.set("file", new File([await gzipped({...grid, data})], name));
  if (draw.remark) { fields.set("severity", draw.remark.severity); say(draw.remark, "right"); }
  fields.set("helped", [...draw.helped].join(", "));  // for its reviewer
  fields.set("at", at);
  if (!fields.get("note") && draw.remark) fields.set("note", `KonfAI Scout noted: ${uncited(draw.remark.text)}`);
  await keepDraft(dataset, pair, fields);
  if (look.draw !== draw) return;  // left meanwhile: the draft has it
  draw.touched = false;
  leaveTo(`#/dataset/${dataset}/truth/${slug(pair)}`);
  restoreDraft();  // the form already on the page; another is restored when it is drawn (app.js)
}
// Whether the drawing can go: nothing is drawn, or the reader says so.
const lose = () => !look.draw?.touched || confirm("Leave what you drew on this case?");
// The dialog closed on a page: the address, then its page.
function leaveTo(hash) {
  look.origin = hash;
  pick("look").close();
  pick("report").close();  // drawn from one of its cards
  location.hash = hash;
}

function wireRetouch() {
  const canvas = pick("look-canvas"), dialog = pick("look");
  pick("look-tools").onchange = pick("look-tools").oninput = pen;
  canvas.addEventListener("click", () => { if (look.draw && !look.draw.round?.done && !pick("look-side").inert && /^model/.test(toolChosen())) point(); });
  canvas.addEventListener("pointermove", penAt);
  canvas.addEventListener("pointerleave", () => penAt(null));
  pick("draw-undo").onclick = () => look.nv.drawUndo();
  // one key a tool; NiiVue's own keys are others
  document.addEventListener("keydown", event => {
    if (!look.draw || pick("look-side").inert || event.altKey || event.target.matches("select, textarea")) return;
    const key = event.key.toLowerCase(), size = pick("draw-size"), tool = document.querySelector(`#look-tools label:not([hidden]) > [aria-keyshortcuts="${CSS.escape(key.toUpperCase())}"]`);
    if (event.ctrlKey || event.metaKey) { if (key !== "z" || event.shiftKey) return; look.nv.drawUndo(); }
    else if (key === "[" || key === "]") { size.value = Number(size.value) + (key === "]" ? 1 : -1); pen(); }
    else if (tool?.name === "tool" && !tool.closest("[hidden]")) { tool.checked = true; pen(); }
    else return;
    event.preventDefault();
  });
  pick("draw-task").onclick = event => {
    if (event.target.id !== "draw-fine" || look.draw.touched && !confirm("Leave what you drew on this case?")) return;
    say(look.draw.remark, "wrong");
    play("real");
  };
  pick("draw-keep").onclick = () => look.draw?.round ? look.draw.round.done ? play("practice") : scoreRound() : look.draw && keepDrawing().catch(error => {
    pick("look-side").inert = pick("draw-keep").disabled = false;
    pen();
    pick("look-note").textContent = `What you drew could not be kept: ${failed(error)}.`;
  });
  pick("draw-leave").onclick = () => {
    if (!lose()) return;
    if (look.direct) return dialog.close();  // opened to draw, from a page
    penned(false);
    show();
  };
  pick("look-close").onclick = () => { if (lose()) dialog.close(); };
  dialog.addEventListener("cancel", event => { if (!lose()) event.preventDefault(); });
  dialog.addEventListener("close", () => { look.shown++; if (look.nv || dialog.matches(".drawing")) penned(false); });
  window.addEventListener("beforeunload", event => { if (look.draw?.touched) event.preventDefault(); });
  document.querySelectorAll("#look [data-zoom-by]").forEach(button => { button.onclick = () => look.nv?.volumes.length && zoom(look.nv, Number(button.dataset.zoomBy)); });
  // the wheel moves through the slices, drawn on too, where NiiVue's own zooms; with Ctrl, as a trackpad's pinch says it, it zooms
  canvas.addEventListener("wheel", event => {
    const {nv} = look, up = event.deltaY < 0, drawn = dialog.matches(".drawing") && nv?.back?.dimsRAS?.[3] > 1;
    if (!nv?.volumes.length || !(event.ctrlKey || drawn)) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    const {left, top} = canvas.getBoundingClientRect();
    event.ctrlKey ? zoom(nv, up ? 1.15 : 1 / 1.15) : nv.mouseClick(event.clientX - left, event.clientY - top, up ? -0.01 : 0.01);
  }, {capture: true, passive: false});
}
