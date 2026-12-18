// The workbench: a region of a case at the image's own resolution, to look through and to draw on.
//   #/retouch/KEY/REMARK   a segmentation's reference to retouch; a synthesis's target and its synthetic image to set
//                          against the source, and where the target is off the source to mark
// One stage for both: three planes, the wheel through the slices, a zoom and a pan, a window set by dragging, a
// curtain between two images, a brush and a wand. Its bar, its questions and its keys are wired in app.js.
let bench = null;  // the region on the stage and how it is looked at
const AXES = {axial: [0, 1, 2], coronal: [1, 0, 2], sagittal: [2, 0, 1]};  // a plane's slice, row and column axes of (z, y, x)
const WINDOWS = {soft: [-160, 240], lung: [-1350, 150], bone: [-450, 1050]};
const ENDS = {axial: ["R", "L", "A", "P"], coronal: ["R", "L", "S", "I"], sagittal: ["A", "P", "S", "I"]};  // left, right, top, bottom
const QUESTIONS = {aligned: ["Is the target aligned with the source here?", {yes: "Aligned", no: "Off the source", unsure: "Cannot tell"}],
                   follows: ["Does the synthetic image follow the source's anatomy?", {yes: "It follows", no: "It does not", unsure: "Cannot tell"}]};
const KEYS = [["Wheel", "through the slices"], ["Ctrl + wheel", "zoom on the pointer"], ["Space + drag", "move the image"], ["Right drag", "window: width across, level up and down"],
  ["Double click", "the whole region again"], ["1 2 3", "axial, coronal, sagittal"], ["B E H", "brush, eraser, hand"],
  ["W", "wand: a click takes the tissue like the one clicked; with Shift, removes it"], ["A", "assist: a click is in the structure, with Shift it is out of it, and the model draws"], ["[ ]", "brush size"], ["Z", "undo"], ["O", "the reference as it was"], ["M", "the method's result"],
  ["C", "curtain or blend"], ["T", "target or synthetic over the source"], ["F, held", "the source alone"]];

const group = (name, options, on) => `<div class="seg" role="group" aria-label="${name}">${Object.entries(options).map(([value, text]) =>
  `<button type="button" data-set="${name}" data-value="${value}"${value === on ? ` class="on" aria-pressed="true"` : ` aria-pressed="false"`}>${text}</button>`).join("")}</div>`;

pages.retouch = (key, oid) => {
  const hit = REMARKS.find(r => r.result.key === key && r.remark.id === oid);
  if (!hit) return pages.missing();
  const syn = hit.result.task === "synthesis", said = votes();
  const ask = name => `<div class="ask"><h3>${QUESTIONS[name][0]}</h3><div class="answers">${Object.entries(QUESTIONS[name][1]).map(([answer, text]) =>
    `<button class="chip${said[`${key}/${oid}#${name}`] === answer ? " on" : ""}" type="button" data-ask="${name}" data-answer="${answer}">${text}</button>`).join("")}</div></div>`;
  return banner(`${esc(hit.result.dataset)} · case ${esc(hit.result.case)}`, syn ? "Is the reference where the source is?" : "Retouch a reference",
      syn ? "A synthetic image is scored against a target: another acquisition, registered to the source. Where that registration is off, the score blames the method for it. "
            + "Draw the curtain across the two, and mark where the target leaves the source."
          : "Draw the reference as it should be, where it is wrong: paint what belongs to the structure, erase what does not. Only this region is sent, and it is reviewed before anything changes.")
      .replace('<div class="sub">', '<div class="sub tight">')
    + `<div class="wrap"><div class="bench" id="bench" data-key="${esc(key)}" data-remark="${esc(oid)}" data-dataset="${esc(hit.result.dataset)}" data-case="${esc(hit.result.case)}">
        <div class="stage"><div class="bar">
            <div class="cluster">${group("plane", {axial: "Axial", coronal: "Coronal", sagittal: "Sagittal"}, "axial")}<span id="bench-windows"></span></div>
            <div class="cluster">${group("tool", syn ? {look: "Hand", add: "Mark", erase: "Unmark"} : {look: "Hand", add: "Brush", erase: "Eraser", wand: "Wand", ...(D.assist ? {assist: "Assist"} : {})}, syn ? "look" : "add")}
              <span class="option" id="bench-option"></span><span id="bench-label"></span></div>
            <div class="cluster end">${syn ? group("over", {target: "Target", synthetic: "Synthetic"}, "target") + group("mode", {curtain: "Curtain", blend: "Blend"}, "curtain")
                + `<label class="option" id="bench-blend" hidden>Mix <input type="range" min="0" max="100" value="50" data-set="blend" aria-label="How much of the image over the source shows"></label>`
                + `<button class="chip" type="button" data-set="survey" id="bench-survey" hidden title="Marks the cells where Scout's survey measured the target off the source">Mark what the survey measured</button>`
              : `<button class="chip on" type="button" data-set="was" aria-pressed="true" title="The reference before your changes, as an orange outline (O)">Original outline</button>`
                + `<button class="chip on" type="button" data-set="shown" id="bench-result" aria-pressed="true" hidden title="What the method drew, as a cyan outline (M)">Result outline</button>`}
              <button class="chip" type="button" data-set="undo" title="Undo the last stroke (Z)">Undo</button>
              <button class="chip" type="button" data-set="reset" title="The whole region again (double click)">Fit</button></div></div>
          <div class="scope"><canvas id="stage" tabindex="0" aria-label="The region: ${syn ? "the source and the target, a curtain between them" : "the image under the reference"}"></canvas>
            <div class="stage-note" id="bench-note"><p>Reading the region…</p></div></div>
          <div class="status"><span id="bench-where"></span>
            <label class="slices">Slice <input type="range" min="0" max="0" value="0" data-set="slice" id="bench-slice"> <output id="bench-slice-at"></output></label>
            <span id="bench-changed"></span></div></div>
        <aside class="panel">
          <div><h3>What Scout wrote${syn ? "" : ` about the ${spaced(hit.result.structure)}`}</h3><p class="quoted">${esc(hit.remark.text)}</p>
            ${SETS[hit.result.dataset]?.cases.includes(hit.result.case) ? `<a${viewAttrs(hit.result.dataset, hit.result.case, hit.result.method)}>Open the whole image</a>` : ""}</div>
          ${syn ? ask("aligned") + ask("follows") : ""}
          <div id="bench-measured"></div>
          <form class="form-card" id="bench-send">
            <label>${syn ? "Where the target is off, and how" : "What was wrong"} <textarea name="note" required rows="3" placeholder="${syn
              ? "For example: the target's bowel gas is 2 cm from the source's; the bladder is fuller."
              : "For example: the reference stopped halfway through the mass; I took the whole mass out of the label."}"></textarea></label>
            ${sendArea("bench-submit", syn ? "Propose to leave the marked part out of the score" : "Propose this retouch",
              `<p class="small">This copy of the site cannot open a pull request: what you draw stays on this page. A corrected file made in your own tool can be sent from <a href="#/dataset/${esc(hit.result.dataset)}/truth/${esc(slug(hit.result.case))}">the dataset's ground truth</a>.</p>`)}
            <p class="small" id="bench-state" role="status">${!D.hf_client ? "" : !hfSigned() ? "Signing in leaves this page for a moment: what you drew and wrote here comes back with you."
              : syn ? "With nothing marked, your words alone are sent." : "Draw first: the button wakes when something has changed."}</p></form>
          <details class="keys"><summary>Mouse and keys</summary><dl>${KEYS.filter(([k]) => syn ? !["O", "W", "M", "A"].includes(k) : k === "A" ? D.assist : !["C", "T", "F, held"].includes(k))
            .map(([k, text]) => `<div><dt>${k}</dt><dd>${text}</dd></div>`).join("")}</dl></details>
          <p class="small"><a href="#/dataset/${esc(hit.result.dataset)}/truth">Back to the dataset's ground truth</a></p></aside></div></div>`;
};

// What stands over the stage while there is no region on it: that it is being read, or why it cannot be.
const benchNote = words => { const note = pick("bench-note"); if (note) { note.hidden = !words; note.innerHTML = words ?? ""; } };

async function benchLoad(key, oid) {
  const canvas = pick("stage");
  if (!canvas) return;
  const here = () => pick("stage") === canvas && pick("bench")?.dataset.key === key && pick("bench").dataset.remark === oid;  // still this page
  let head, bytes;
  try {
    const reply = await fetch(`scout/${encodeURIComponent(key)}-${encodeURIComponent(oid)}.region`);
    if (!reply.ok) throw new Error(reply.status);
    bytes = await new Response(reply.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
    const size = new DataView(bytes).getUint32(0, true);
    head = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 4, size)));
    head.offset = 4 + size;
  } catch {
    if (!here()) return;
    if (pick("bench-submit")) pick("bench-submit").disabled = true;  // nothing to send from here without the region
    pick("bench-state").textContent = "Without the region nothing can be sent from this page.";
    benchNote(`<p><b>The region cannot be read here.</b></p><p>This copy of the site holds no region for this remark. `
      + `You can still <a href="#/dataset/${esc(pick("bench").dataset.dataset)}/truth/${esc(slug(pick("bench").dataset.case))}">send a corrected file</a>.</p>`
      + `<p><button class="chip" type="button" id="bench-again">Try again</button></p>`);
    pick("bench-again").onclick = () => { benchNote(`<p>Reading the region…</p>`); benchLoad(key, oid); };
    return;
  }
  if (!here()) return;  // the reader has moved on: not this page's region
  const n = head.shape[0] * head.shape[1] * head.shape[2], layers = {}, windows = {};
  head.layers.forEach((layer, i) => { layers[layer.name] = new Int16Array(bytes.slice(head.offset + 2 * n * i, head.offset + 2 * n * (i + 1))); windows[layer.name] = [...layer.window]; });
  const maps = head.offset + 2 * n * head.layers.length, labels = new Uint16Array(bytes.slice(maps, maps + 2 * n));  // a label's id may pass 255
  const result = head.result ? new Uint16Array(bytes.slice(maps + 2 * n, maps + 4 * n)) : null;
  const syn = head.task === "synthesis", held = new Map(Object.keys(head.labels ?? {}).map(id => [+id, 0]));
  // the label in hand on arrival: the one the reference and the result hold most of here
  for (const map of [labels, result ?? []]) for (const v of map) if (v) held.set(v, (held.get(v) ?? 0) + 1);
  const value = syn ? 1 : [...held].sort((a, b) => b[1] - a[1])[0]?.[0] ?? 1;
  bench = {...head, key, remark: oid, address: location.hash, syn, layers, windows, labels, result, shown: !!result, first: labels.slice(), value,
           base: syn ? "source" : "image", over: syn ? "target" : null, mode: "curtain", curtain: 0.5, blend: 0.5, flick: false, was: !syn,
           plane: "axial", at: head.shape.map(side => side >> 1), zoom: 1, pan: [0, 0], tool: syn ? "look" : "add", radius: 2, reach: 40,
           strokes: [], stroke: null, clicks: [], asking: false, drag: null, cursor: null, space: false, changed: 0, tile: document.createElement("canvas"), queued: false};
  bench.ct = head.layers.filter(l => l.ct).map(l => l.name);
  pick("bench-windows").innerHTML = bench.ct.length ? group("window", {soft: "Soft tissue", lung: "Lung", bone: "Bone"}, "soft") : "";
  if (!syn) {  // which structure the brush draws, when the reference holds several here; the method's map, when kept
    pick("bench-label").innerHTML = held.size > 1 ? `<label class="option">Structure <select data-set="value" aria-label="The structure the brush draws">${[...held.keys()].map(id =>
      `<option value="${id}"${id === value ? " selected" : ""}>${spaced(head.labels[id] ?? `label ${id}`)}</option>`).join("")}</select></label>` : "";
    pick("bench-result").hidden = !result;
  }
  if (bench.survey?.length) {  // what the survey measured of the target: said in the panel, marked by one press
    pick("bench-survey").hidden = false;
    pick("bench-measured").innerHTML = `<div class="ask"><h3>What Scout's survey measured here</h3><ul class="small">${bench.survey.map(m => `<li>${esc(m.reason)}</li>`).join("")}</ul>`
      + `<p class="small">The dashed boxes on the stage. A measure of edges, not a verdict: look before you mark.</p></div>`;
  }
  const note = benchRestore();  // back from a sign-in: what was drawn and written before it
  if (note != null) pick("bench-send").elements.note.value = note;
  benchNote(null);
  benchOption();
  const spot = event => { const box = canvas.getBoundingClientRect(); return [event.clientX - box.left, event.clientY - box.top]; };
  const onCurtain = x => bench.over && bench.mode === "curtain" && Math.abs(x - bench.geo.line) < 12;
  canvas.onpointerdown = event => {
    const [x, y] = spot(event);
    canvas.setPointerCapture(event.pointerId);
    canvas.focus({preventScroll: true});
    if (event.button === 2) bench.drag = {kind: "window", x, y, layer: bench.over && bench.mode === "curtain" && x >= bench.geo.line ? bench.over : bench.base};
    else if (onCurtain(x)) bench.drag = {kind: "curtain"};
    else if (event.button === 1 || bench.space || bench.tool === "look") bench.drag = {kind: "pan", x, y, pan: [...bench.pan]};
    else if (bench.tool === "assist") { benchAssist({click: [x, y, !event.shiftKey]}); bench.drag = {kind: "wand"}; }
    else if (bench.tool === "wand") { bench.stroke = new Map(); benchWand(x, y, event.shiftKey); if (bench.stroke.size) bench.strokes.push(bench.stroke); bench.stroke = null; bench.drag = {kind: "wand"}; }
    else { bench.drag = {kind: "paint"}; bench.stroke = new Map(); benchPaint(x, y); }
    if (bench.drag.kind === "window") bench.drag.from = [...bench.windows[bench.drag.layer]];
    benchDraw();
  };
  canvas.onpointermove = event => {
    const [x, y] = spot(event), drag = bench.drag;
    bench.cursor = [x, y];
    if (drag?.kind === "paint") benchPaint(x, y);
    if (drag?.kind === "pan") bench.pan = [drag.pan[0] + x - drag.x, drag.pan[1] + y - drag.y];
    if (drag?.kind === "curtain") bench.curtain = Math.min(1, Math.max(0, (x - bench.geo.ox) / (bench.geo.nu * bench.geo.du)));
    if (drag?.kind === "window") {  // as on a reading station: across for the width, up and down for the level
      const [low, high] = drag.from, width = Math.max(2, (high - low) * Math.exp((x - drag.x) / 200)), level = (low + high) / 2 + (drag.y - y) * (high - low) / 300;
      bench.windows[drag.layer] = [level - width / 2, level + width / 2];
      document.querySelectorAll(`#bench [data-set="window"]`).forEach(b => { b.classList.remove("on"); b.setAttribute("aria-pressed", "false"); });
    }
    canvas.style.cursor = drag?.kind === "pan" ? "grabbing" : onCurtain(x) ? "ew-resize" : bench.space || bench.tool === "look" ? "grab" : "none";
    benchDraw();
  };
  canvas.onpointerup = canvas.onpointercancel = () => { if (bench.stroke?.size) bench.strokes.push(bench.stroke); bench.stroke = null; bench.drag = null; benchDraw(); };
  canvas.onpointerleave = () => { bench.cursor = null; benchDraw(); };
  canvas.oncontextmenu = event => event.preventDefault();
  canvas.ondblclick = () => { bench.zoom = 1; bench.pan = [0, 0]; benchDraw(); };
  canvas.onwheel = event => {
    event.preventDefault();
    if (event.ctrlKey || event.metaKey) {  // towards the pointer: what is under it stays under it
      const [x, y] = spot(event), factor = Math.min(24 / bench.zoom, Math.max(0.5 / bench.zoom, Math.exp(-event.deltaY * 0.0022)));
      bench.pan = [x - bench.geo.w / 2 - (x - bench.geo.w / 2 - bench.pan[0]) * factor, y - bench.geo.h / 2 - (y - bench.geo.h / 2 - bench.pan[1]) * factor];
      bench.zoom *= factor;
    } else benchStep(Math.sign(event.deltaY));
    benchDraw();
  };
  benchDraw();
}

// The plane shown: its size in voxels, their size in millimetres, and which way each side of the screen runs. A
// reading station's convention: the patient's left on the right, the front on top or on the left, the head on top.
function benchPlane() {
  const [s, r, c] = AXES[bench.plane];
  return {s, r, c, nu: bench.shape[c], nv: bench.shape[r], su: bench.spacing[c], sv: bench.spacing[r],
          flipU: bench.plane === "sagittal" ? !bench.along[1] : !bench.along[2], flipV: bench.plane === "axial" ? !bench.along[1] : bench.along[0]};
}
const benchStep = by => { const {s} = benchPlane(); bench.at[s] = Math.min(bench.shape[s] - 1, Math.max(0, bench.at[s] + by)); };

// The tool's setting in words: a brush's width in millimetres, a wand's reach in the image's units.
const benchSetting = () => bench.tool === "wand" ? `± ${bench.reach * (bench.ct.includes(bench.base) ? 1 : 8)}` : `${((2 * bench.radius + 1) * benchPlane().su).toFixed(1)} mm`;

// The one setting the tool in hand has, beside it in the bar: a brush's size in millimetres, a wand's reach, or what
// the hand does.
function benchOption() {
  const b = bench, host = pick("bench-option");
  if (!b || !host) return;
  host.innerHTML = b.tool === "look" ? ""
    : b.tool === "assist" ? `<button class="chip" type="button" data-set="boxed" title="The model draws what lies in the box of Scout's remark">From Scout's box</button><output id="bench-asked">${esc(spaced(String(D.assist)))}</output>`
    : b.tool === "wand" ? `<label>Reach <input type="range" min="5" max="150" value="${b.reach}" data-set="reach" aria-label="How unlike the place clicked the wand's tissue may be"></label><output>${benchSetting()}</output>`
    : `<label>Size <input type="range" min="0" max="14" value="${b.radius}" data-set="radius" aria-label="Brush size"></label><output>${benchSetting()}</output>`;
  const blend = pick("bench-blend");
  if (blend) blend.hidden = b.mode !== "blend";
}

// A brush stroke at a point of the stage: a disc of the slice, set or cleared, what it replaced kept for the undo.
function benchPaint(x, y) {
  const b = bench, g = b.geo, p = [0, 0, 0], r = b.radius, to = b.tool === "erase" ? 0 : b.value, [, ny, nx] = b.shape;
  const cu = Math.floor((x - g.ox) / g.du), cv = Math.floor((y - g.oy) / g.dv);
  p[g.s] = b.at[g.s];
  for (let v = Math.max(0, cv - r); v <= Math.min(g.nv - 1, cv + r); v++) for (let u = Math.max(0, cu - r); u <= Math.min(g.nu - 1, cu + r); u++) {
    if ((u - cu) ** 2 + (v - cv) ** 2 > r * r + 0.5) continue;
    p[g.r] = g.flipV ? g.nv - 1 - v : v; p[g.c] = g.flipU ? g.nu - 1 - u : u;
    const i = (p[0] * ny + p[1]) * nx + p[2];
    if (b.labels[i] !== to && (to || b.labels[i] === b.value)) { if (!b.stroke.has(i)) b.stroke.set(i, b.labels[i]); b.labels[i] = to; }
  }
}

// The wand: from the voxel clicked, the tissue that looks like it and touches it, in the three directions, no further
// than 40 mm: added to the label, or taken from it with Shift. One press, one undo.
function benchWand(x, y, take) {
  const b = bench, g = b.geo, [nz, ny, nx] = b.shape, p = [0, 0, 0], image = b.layers[b.base], to = take ? 0 : b.value;
  const cu = Math.floor((x - g.ox) / g.du), cv = Math.floor((y - g.oy) / g.dv);
  if (cu < 0 || cv < 0 || cu >= g.nu || cv >= g.nv) return;
  p[g.s] = b.at[g.s]; p[g.r] = g.flipV ? g.nv - 1 - cv : cv; p[g.c] = g.flipU ? g.nu - 1 - cu : cu;
  const seed = (p[0] * ny + p[1]) * nx + p[2], like = image[seed], reach = b.reach * (b.ct.includes(b.base) ? 1 : 8), far = 40 * 40;
  const seen = new Uint8Array(image.length), queue = [seed], [sz, sy, sx] = b.spacing;
  seen[seed] = 1;
  while (queue.length) {
    const i = queue.pop(), z = Math.floor(i / (ny * nx)), yy = Math.floor(i / nx) % ny, xx = i % nx;
    if (b.labels[i] !== to && (to || b.labels[i] === b.value)) { b.stroke.set(i, b.labels[i]); b.labels[i] = to; }
    for (const [dz, dy, dx] of [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]) {
      const z2 = z + dz, y2 = yy + dy, x2 = xx + dx, j = (z2 * ny + y2) * nx + x2;
      if (z2 < 0 || y2 < 0 || x2 < 0 || z2 >= nz || y2 >= ny || x2 >= nx || seen[j] || Math.abs(image[j] - like) > reach) continue;
      if (((z2 - p[0]) * sz) ** 2 + ((y2 - p[1]) * sy) ** 2 + ((x2 - p[2]) * sx) ** 2 > far) continue;
      seen[j] = 1; queue.push(j);
    }
  }
}

// The assistant (the host's prompted method, assist.py): the reader's clicks on the structure in hand, each in it or
// out of it, with the structure as it is drawn now; or the box of Scout's remark. What comes back replaces the
// structure where clicks corrected it, and is added to it from a box. One answer, one undo.
async function benchAssist({click, box}) {
  const b = bench, g = b.geo, [, ny, nx] = b.shape, said = text => { const out = pick("bench-asked"); if (out) out.textContent = text; };
  if (b.asking) return;
  if (click) {
    const [x, y, positive] = click, p = [0, 0, 0], cu = Math.floor((x - g.ox) / g.du), cv = Math.floor((y - g.oy) / g.dv);
    if (cu < 0 || cv < 0 || cu >= g.nu || cv >= g.nv) return;
    p[g.s] = b.at[g.s]; p[g.r] = g.flipV ? g.nv - 1 - cv : cv; p[g.c] = g.flipU ? g.nu - 1 - cu : cu;
    b.clicks.push({at: p, positive});
  }
  const head = new TextEncoder().encode(JSON.stringify(box ? {box: b.box} : {clicks: b.clicks}));
  const previous = box ? new Uint8Array(0) : Uint8Array.from(b.labels, v => +(v === b.value)), body = new Uint8Array(4 + head.length + previous.length);
  const asked = {value: b.value, strokes: b.strokes.length};  // the draft as it is asked about: another structure or another stroke since, and the answer is not for it
  new DataView(body.buffer).setUint32(0, head.length, true); body.set(head, 4); body.set(previous, 4 + head.length);
  b.asking = true; said("Drawing…"); benchDraw();
  try {
    const reply = await fetch(`assist?${new URLSearchParams({key: b.key, remark: b.remark})}`, {method: "POST", body});
    if (!reply.ok) throw new Error(await reply.text());
    const mask = new Uint8Array(await reply.arrayBuffer()), stroke = new Map();
    if (bench !== b || mask.length !== b.labels.length) return;
    if (b.value !== asked.value || b.strokes.length !== asked.strokes) { if (click) b.clicks.pop(); return said("The draft changed while the model drew: ask again"); }
    for (let i = 0; i < mask.length; i++) {
      const to = mask[i] ? b.value : !box && b.labels[i] === b.value ? 0 : b.labels[i];
      if (to !== b.labels[i]) { stroke.set(i, b.labels[i]); b.labels[i] = to; }
    }
    if (stroke.size) { stroke.assisted = !!click; b.strokes.push(stroke); }
    said(stroke.size ? `${stroke.size.toLocaleString("en")} voxels drawn` : "Nothing to change");
  } catch (error) {
    if (click) b.clicks.pop();
    said(`No answer: ${String(error.message || error).slice(0, 80)}`);
  } finally { b.asking = false; benchDraw(); }
}

// The cells the survey measured the target off the source in, marked whole: one stroke, undone as one.
function benchSurvey() {
  const b = bench, [, ny, nx] = b.shape, stroke = new Map();
  for (const {lo, hi} of b.survey ?? []) for (let z = lo[0]; z < hi[0]; z++) for (let y = lo[1]; y < hi[1]; y++) for (let x = lo[2]; x < hi[2]; x++) {
    const i = (z * ny + y) * nx + x;
    if (!b.labels[i]) { stroke.set(i, 0); b.labels[i] = b.value; }
  }
  if (stroke.size) b.strokes.push(stroke);
}

// The stage, drawn once a frame however often it is asked: the slice, then what lies over it on the screen.
function benchDraw() {
  if (!bench || bench.queued) return;
  bench.queued = true;
  requestAnimationFrame(() => {
    const b = bench, canvas = pick("stage");
    if (!b || !canvas) return;
    b.queued = false;
    const g = benchPlane(), [, ny, nx] = b.shape, stride = [ny * nx, nx, 1], p = [0, 0, 0], pixels = new ImageData(g.nu, g.nv);
    const base = b.layers[b.base], over = b.over && !b.flick ? b.layers[b.over] : null, [bl, bh] = b.windows[b.base], [ol, oh] = over ? b.windows[b.over] : [0, 1];
    const split = Math.round(b.curtain * g.nu), tint = b.syn ? [255, 107, 87] : [232, 52, 90];
    p[g.s] = b.at[g.s];
    for (let v = 0; v < g.nv; v++) { p[g.r] = g.flipV ? g.nv - 1 - v : v;
      for (let u = 0; u < g.nu; u++) { p[g.c] = g.flipU ? g.nu - 1 - u : u;
        const i = (p[0] * ny + p[1]) * nx + p[2], o = 4 * (v * g.nu + u);
        let grey = 255 * Math.min(1, Math.max(0, (base[i] - bl) / (bh - bl)));
        if (over) { const other = 255 * Math.min(1, Math.max(0, (over[i] - ol) / (oh - ol))); grey = b.mode === "blend" ? grey + (other - grey) * b.blend : u >= split ? other : grey; }
        let c0 = grey, c1 = grey, c2 = grey;
        if (b.labels[i] === b.value) { c0 = 0.58 * grey + 0.42 * tint[0]; c1 = 0.58 * grey + 0.42 * tint[1]; c2 = 0.58 * grey + 0.42 * tint[2]; }
        else if (b.labels[i]) { c0 = 0.8 * grey + 0.2 * 120; c1 = 0.8 * grey + 0.2 * 140; c2 = 0.8 * grey + 0.2 * 190; }  // another structure
        // on the edge of the label in hand: a neighbour in the plane is not of it, or is past the region
        const rim = map => map[i] === b.value && !(p[g.r] > 0 && map[i - stride[g.r]] === b.value && p[g.r] < b.shape[g.r] - 1 && map[i + stride[g.r]] === b.value
          && p[g.c] > 0 && map[i - stride[g.c]] === b.value && p[g.c] < b.shape[g.c] - 1 && map[i + stride[g.c]] === b.value);
        if (b.shown && b.result && rim(b.result)) { c0 = 0; c1 = 214; c2 = 255; }
        if (b.was && rim(b.first)) { c0 = 255; c1 = 151; c2 = 0; }
        pixels.data[o] = c0; pixels.data[o + 1] = c1; pixels.data[o + 2] = c2; pixels.data[o + 3] = 255;
      } }
    b.tile.width = g.nu; b.tile.height = g.nv;
    b.tile.getContext("2d").putImageData(pixels, 0, 0);
    // the stage fills its column; the region fits it at zoom 1, a millimetre the same size across and down
    // as tall as the window leaves under it on arrival, so that the whole stage is in sight without a scroll
    const ratio = Math.min(window.devicePixelRatio || 1, 2), w = canvas.clientWidth;
    const h = Math.round(Math.min(Math.max(380, window.innerHeight - (canvas.getBoundingClientRect().top + window.scrollY) - 64), 860));
    if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) { canvas.width = Math.round(w * ratio); canvas.height = Math.round(h * ratio); canvas.style.height = `${h}px`; }
    const fit = Math.min(w / (g.nu * g.su), h / (g.nv * g.sv)) * b.zoom, du = fit * g.su, dv = fit * g.sv;
    const ox = w / 2 + b.pan[0] - g.nu * du / 2, oy = h / 2 + b.pan[1] - g.nv * dv / 2, line = ox + split * du;
    b.geo = {...g, w, h, du, dv, ox, oy, line};
    const d = canvas.getContext("2d");
    d.setTransform(ratio, 0, 0, ratio, 0, 0);
    d.fillStyle = "#040508"; d.fillRect(0, 0, w, h);
    d.imageSmoothingEnabled = false;
    d.drawImage(b.tile, ox, oy, g.nu * du, g.nv * dv);
    d.font = `500 11px "IBM Plex Mono", ui-monospace, monospace`; d.textBaseline = "middle";
    const text = (words, x, y, align = "center", colour = "#ffeb3c") => { d.textAlign = align; d.fillStyle = "rgb(4 5 8 / 0.75)";
      const wide = d.measureText(words).width + 10; d.fillRect(align === "center" ? x - wide / 2 : align === "left" ? x - 5 : x - wide + 5, y - 9, wide, 18); d.fillStyle = colour; d.fillText(words, x, y); };
    const [left, right, top, bottom] = ENDS[b.plane];
    text(left, 14, h / 2); text(right, w - 14, h / 2); text(top, w / 2, 14); text(bottom, w / 2, h - 14);
    if (over && b.mode === "curtain") {  // the curtain: the source on its left, the other image on its right
      d.strokeStyle = "#ffffff"; d.lineWidth = 1.5; d.beginPath(); d.moveTo(line, 0); d.lineTo(line, h); d.stroke();
      d.fillStyle = "#ffffff"; d.beginPath(); d.roundRect(line - 5, h / 2 - 22, 10, 44, 5); d.fill();
      text(b.base, line - 12, 40, "right", "#eceef4"); text(b.over, line + 12, 40, "left", "#eceef4");
    } else if (b.over) text(b.flick ? `${b.base} alone` : `${b.base} + ${b.over}`, w / 2, 40, "center", "#eceef4");
    const bar = [10, 20, 50, 100].findLast(mm => mm * fit < w / 3) ?? 10;  // a scale: the longest of these under a third of the stage
    d.fillStyle = "#ffffff"; d.fillRect(16, h - 18, bar * fit, 2); text(`${bar} mm`, 16 + bar * fit + 8, h - 17, "left", "#eceef4");
    for (const {lo, hi} of b.survey ?? []) {  // the survey's cells that cross this slice, dashed
      if (b.at[g.s] < lo[g.s] || b.at[g.s] >= hi[g.s]) continue;
      const u0 = g.flipU ? g.nu - hi[g.c] : lo[g.c], v0 = g.flipV ? g.nv - hi[g.r] : lo[g.r];
      d.strokeStyle = "#ffb0a4"; d.lineWidth = 1.5; d.setLineDash([6, 5]);
      d.strokeRect(ox + u0 * du, oy + v0 * dv, (hi[g.c] - lo[g.c]) * du, (hi[g.r] - lo[g.r]) * dv); d.setLineDash([]);
    }
    for (const {at, positive} of b.clicks) {  // the assistant's prompts on this slice: in the structure, or out of it
      if (at[g.s] !== b.at[g.s]) continue;
      const u = g.flipU ? g.nu - 1 - at[g.c] : at[g.c], v = g.flipV ? g.nv - 1 - at[g.r] : at[g.r];
      d.fillStyle = positive ? "#5fe08a" : "#ff6b57"; d.strokeStyle = "#040508"; d.lineWidth = 1.5;
      d.beginPath(); d.arc(ox + (u + 0.5) * du, oy + (v + 0.5) * dv, 5, 0, 2 * Math.PI); d.fill(); d.stroke();
    }
    if (b.cursor && (b.tool === "wand" || b.tool === "assist") && !b.space) {  // the wand, the assistant: a cross where the click lands
      d.strokeStyle = "#ffffff"; d.lineWidth = 1.5; d.beginPath();
      d.moveTo(b.cursor[0] - 9, b.cursor[1]); d.lineTo(b.cursor[0] + 9, b.cursor[1]); d.moveTo(b.cursor[0], b.cursor[1] - 9); d.lineTo(b.cursor[0], b.cursor[1] + 9); d.stroke();
    } else if (b.cursor && b.tool !== "look" && !b.space && b.drag?.kind !== "pan") {  // the brush, at its size on the image
      d.strokeStyle = b.tool === "erase" ? "#ffffff" : `rgb(${tint.join(" ")})`; d.lineWidth = 1.5;
      d.beginPath(); d.ellipse(b.cursor[0], b.cursor[1], (b.radius + 0.5) * du, (b.radius + 0.5) * dv, 0, 0, 2 * Math.PI); d.stroke();
    }
    let changed = 0;
    for (let i = 0; i < b.labels.length; i++) changed += b.labels[i] !== b.first[i];
    b.changed = changed;
    const [wl, wh] = b.windows[b.base], slider = pick("bench-slice");
    slider.max = b.shape[g.s] - 1; slider.value = b.at[g.s];
    pick("bench-slice-at").textContent = `${b.at[g.s] + 1} / ${b.shape[g.s]}`;
    pick("bench-where").textContent = `${Math.round(100 * b.zoom)}% · window ${Math.round(wl)} to ${Math.round(wh)}${b.tool === "look" ? " · drag to move" : ""}`;
    pick("bench-changed").textContent = changed ? `${changed.toLocaleString("en")} voxels ${b.syn ? "marked" : "changed"}` : b.syn ? "Nothing marked" : "Nothing changed yet";
    if (pick("bench-submit")) pick("bench-submit").disabled = b.sending || (!b.syn && !changed);
  });
}

// A control of the bar, or its key.
function benchSet(control) {
  if (!bench) return;
  const {set, value} = control.dataset;
  if (["plane", "tool", "over", "mode"].includes(set)) bench[set] = value;
  if (set === "window") for (const name of bench.ct) bench.windows[name] = [...WINDOWS[value]];
  if (set === "radius") bench.radius = +control.value;
  if (set === "reach") bench.reach = +control.value;
  if (set === "blend") bench.blend = control.value / 100;
  if (set === "slice") bench.at[benchPlane().s] = +control.value;
  if (set === "survey") benchSurvey();
  if (set === "boxed") return benchAssist({box: true});
  if (set === "tool" || set === "value") bench.clicks = [];  // another tool, another structure: another object to prompt
  if (set === "was" || set === "shown") { bench[set] = !bench[set]; control.classList.toggle("on", bench[set]); control.setAttribute("aria-pressed", bench[set]); }
  if (set === "value") bench.value = +control.value;
  if (set === "undo") { const last = bench.strokes.pop(); for (const [i, old] of last ?? []) bench.labels[i] = old; if (last?.assisted) bench.clicks.pop(); else bench.clicks = []; }
  if (set === "reset") { bench.zoom = 1; bench.pan = [0, 0]; }
  if (value) control.parentElement.querySelectorAll("[data-set]").forEach(b => { b.classList.toggle("on", b === control); b.setAttribute("aria-pressed", b === control); });
  if (["tool", "mode", "plane"].includes(set)) benchOption();
  else if (set === "radius" || set === "reach") control.closest(".option").querySelector("output").textContent = benchSetting();
  benchDraw();
}
function benchKey(event) {
  if (!bench || !pick("stage") || event.target.closest("input:not([type=range]), textarea, select")) return;
  const key = event.key.toLowerCase(), press = (set, value) => { const b = document.querySelector(`#bench [data-set="${set}"]${value ? `[data-value="${value}"]` : ""}`); if (b) benchSet(b); };
  if (key === " ") { if (!event.target.closest("button, a")) { bench.space = true; event.preventDefault(); } return; }
  if (event.ctrlKey || event.metaKey) { if (key === "z") { press("undo"); event.preventDefault(); } return; }
  if (key === "arrowup" || key === "pageup") benchStep(1); else if (key === "arrowdown" || key === "pagedown") benchStep(-1);
  else if ("123".includes(key)) press("plane", Object.keys(AXES)[+key - 1]);
  else if (key === "b") press("tool", "add"); else if (key === "e") press("tool", "erase"); else if (key === "h") press("tool", "look");
  else if (key === "w") press("tool", "wand"); else if (key === "a") press("tool", "assist");
  else if ((key === "[" || key === "]") && bench.tool !== "look" && bench.tool !== "wand") { bench.radius = Math.min(14, Math.max(0, bench.radius + (key === "]" ? 1 : -1))); benchOption(); }
  else if (key === "z") press("undo"); else if (key === "o") press("was"); else if (key === "m" && bench.result) press("shown"); else if (key === "r") press("reset");
  else if (key === "c" && bench.syn) press("mode", bench.mode === "curtain" ? "blend" : "curtain");
  else if (key === "t" && bench.syn) press("over", bench.over === "target" ? "synthetic" : "target");
  else if (key === "f" && bench.syn) bench.flick = true;
  else return;
  event.preventDefault();
  benchDraw();
}

// An answer to one of a synthesis's two questions: kept with the votes, sent to the host.
function benchAnswer(control) {
  const host = pick("bench"), id = `${host.dataset.key}/${host.dataset.remark}#${control.dataset.ask}`, said = votes();
  said[id] = control.dataset.answer;
  keepVotes();
  sendVote(id, control.dataset.answer).catch(() => {});
  control.parentElement.querySelectorAll("[data-ask]").forEach(b => b.classList.toggle("on", b === control));
}

// What is drawn and not sent, kept in the tab across a sign-in with Hugging Face, which leaves the page (app.js keeps it
// before): the remark and the region drawn on, each voxel changed against it and its label, the note. benchLoad puts it
// back once that region is on the stage again; a draft of another region waits.
const DRAFT = "fidopt-bench-draft";
// Whether what is drawn is kept (or there is nothing to keep): app.js asks the reader before leaving when it is not.
function benchKeep() {
  const b = bench, note = pick("bench-send")?.elements?.note?.value ?? "", changes = [];
  if (!b) return true;
  for (let i = 0; i < b.labels.length; i++) if (b.labels[i] !== b.first[i]) changes.push(i, b.labels[i]);
  if (!changes.length && !note) return true;
  // ponytail: a draft past the tab's storage (some megabytes of changes) is not kept; a compressed one if readers hit it
  try { sessionStorage.setItem(DRAFT, JSON.stringify({key: b.key, remark: b.remark, start: b.start, shape: b.shape, changes, note})); return true; }
  catch { return false; }
}
function benchRestore() {
  let draft = null;
  try { draft = JSON.parse(sessionStorage.getItem(DRAFT)); } catch {}
  if (!draft || draft.key !== bench.key || draft.remark !== bench.remark || String(draft.start) !== String(bench.start) || String(draft.shape) !== String(bench.shape)) return null;
  try { sessionStorage.removeItem(DRAFT); } catch {}
  for (let i = 0; i + 1 < draft.changes.length; i += 2) if (draft.changes[i] < bench.labels.length) bench.labels[draft.changes[i]] = draft.changes[i + 1];
  return String(draft.note ?? "");
}

// What was drawn, sent as a pull request on the corpus (scout.js, openCorrection): where the region sits as <kind>.json
// and its labels as <kind>.bin, the bytes the workbench holds, beside the words. Once opened, what is on the stage is
// the new starting point: nothing is left to lose. A retouch says the region it was drawn on, by the revision of the
// published results that held it (`base`): corrections.apply writes only what changed against it.
async function benchSend(form) {
  const state = pick("bench-state"), button = pick("bench-submit");
  if (!bench || !button || bench.sending || (!bench.changed && !bench.syn)) return;
  if (!hfSigned()) { hfSaid = "Your sign-in with Hugging Face has expired: sign in again."; return drawSend(); }
  const {result, remark} = REMARKS.find(r => r.result.key === bench.key && r.remark.id === bench.remark), kind = bench.syn ? "mask" : "retouch";
  // a retouch is put in place against the published region it was drawn on: one from this machine's results has none
  if (kind === "retouch" && !result.revision) return void (state.textContent = "This region comes from this machine's results, not the published ones: a retouch of it could not be put in place. Draw it on fidopt.io.");
  const mine = bench, sent = bench.labels.slice();  // what this request carries: a stroke added while it travels is not in it
  const files = !bench.changed ? {} : {[`${kind}.json`]: JSON.stringify({shape: bench.shape, start: bench.start, spacing: bench.spacing, key: bench.key, remark: bench.remark}),
                                       [`${kind}.bin`]: sent};
  state.textContent = "Opening the pull request…"; button.disabled = mine.sending = true;
  try {
    const url = await openCorrection({dataset: result.dataset, case: result.case, structure: result.structure || null, kind,
                                      remark: {id: `${result.key}/${remark.id}`, text: remark.text}, note: form.elements.note.value,
                                      ...(kind === "retouch" ? {base: result.revision ?? null} : {})}, files);  // the region drawn on: corrections.apply
    mine.first = sent; form.elements.note.value = "";
    if (mine.labels.every((v, i) => v === sent[i])) mine.strokes = [];
    state.innerHTML = `${opened(url)} <a href="#/dataset/${esc(result.dataset)}/truth">Back to the dataset's ground truth</a>: its other remarks, and the corrections proposed.`;
  } catch (error) { state.textContent = `Not opened: ${failed(error)}. What you drew is still on the stage; try again in a moment.`; }
  mine.sending = false;
  benchDraw();
}
