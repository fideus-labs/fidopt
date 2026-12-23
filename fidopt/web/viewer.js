// The viewer: a case's image and, over it, what a method made of it: the moving image as its field left it, its
// segmentation, its synthetic image; with the annotations the case is checked against. One NiiVue instance for the
// page, in a dialog.
// shown: which call of show() is the latest
const look = {dataset: null, index: 0, nv: null, origin: "", shown: 0};
const pick = id => document.getElementById(id);
// The ground truth in green, a result in magenta, where they agree in white: told apart by a colour-blind reader too.
const COLOURS = {fixed: ["truth", "#2ecc71"], moving: ["result", "#e04fd8"], both: ["both", "#ffffff"]};
const PHONE = globalThis.matchMedia?.("(max-width: 640px)").matches;

function script(url) {
  return new Promise((resolve, reject) => {
    const element = Object.assign(document.createElement("script"), {src: url, onload: resolve});
    element.onerror = () => reject(new Error("could not load " + url));
    document.head.appendChild(element);
  });
}

// NiiVue itself, once: it draws, and reads the files a reader gives.
const library = async () => window.niivue || script("/npm/-niivue/niivue-0.69.0/dist/niivue.umd.js");
// A NiiVue on a canvas, its three planes in a row: the case viewer's and a run box's.
async function planes(canvas) {
  await library();
  const nv = new niivue.Niivue({backColor: [0.03, 0.045, 0.06, 1], show3Dcrosshair: false, isColorbar: false, isRadiologicalConvention: true,  // the patient's left on the right, as radiologists read
                                crosshairWidth: 0.5, multiplanarShowRender: 0, multiplanarLayout: PHONE ? 2 : 3});  // the planes in a row, two by two on a phone
  await nv.attachToCanvas(canvas);
  const rgb = hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16)), ramp = (name, colours) => { const stops = [[0, "#000000"], ...colours], [R, G, B] = [0, 1, 2].map(c => stops.map(([, hex]) => rgb(hex)[c]));
    nv.addColormap(name, {R, G, B, A: stops.map(([at]) => at && 255), I: stops.map(([at]) => at)}); };  // nothing under the threshold
  for (const [name, hex] of Object.values(COLOURS)) ramp(name, [[1, hex], [255, hex]]);
  ramp("compared", [[1, 0], [100, 0], [101, 1], [200, 1], [201, 2], [255, 2]].map(([at, k]) => [at, Object.values(COLOURS)[k][1]]));  // 1, 2, 3: truth alone, result alone, both
  nv.setSliceType(nv.sliceTypeMultiplanar);
  return nv;
}
async function engine() {  // not named niivue: that is the library's global
  look.made ??= planes(pick("look-canvas")).then(nv => look.nv = nv);  // one, however many ask while it loads
  return look.made.catch(error => { look.made = null; throw error; });
}

// Images read live from Hugging Face, with the visitor's own read-only token where a repository asks for one, kept in
// this browser only (the page holds none): the case's images from the corpus, a method's field from the scores, each in the
// repository of the dataset's licence (corpusOf), never mixed (docs/results-format.md). A case is drawn as its levels arrive (STAGES): every store at its coarsest pyramid level
// first (one chunk), then within a quarter of a million voxels, then at its finest level within VOXELS voxels and SIDE
// a side; each handed to NiiVue as a NIfTI built in memory, so that images on different grids overlay by their headers.
const HF = dataset => { const corpus = `${HUB}/datasets/${corpusOf(dataset)}/resolve/main/`;
  return {corpus, results: corpus.replace("/fidopt", "/fidopt-results")}; };  // fidopt-results[-restrictive]: the scores of the same licence
const ZARRITA = "/npm/zarrita-0.7.5/esm.js";
const VOXELS = 2 ** 24, SIDE = 512, STAGES = [[0, 0], [2 ** 21, 256], [VOXELS, SIDE]];  // voxels and side of each stage
const live = {zarr: null, pyramids: new Map(), stores: new Map(), fields: new Map()};
const hfToken = () => { try { return localStorage.getItem("fidopt-hf-token") || ""; } catch { return ""; } };
const hfRead = address => fetch(address, {headers: hfToken() ? {Authorization: `Bearer ${hfToken()}`} : {}});  // without a token, as anyone
// What is read once a visit, by its key; a read that failed is forgotten, so that the next one tries again.
const once = (cache, key, read) => { if (!cache.has(key)) cache.set(key, read().catch(error => { cache.delete(key); throw error; })); return cache.get(key); };
const absent = error => /NotFound/.test(error.name + error._tag);  // zarrita's word for a file that is not there
function setToken(value) {
  try { value ? localStorage.setItem("fidopt-hf-token", value) : localStorage.removeItem("fidopt-hf-token"); } catch { /* storage refused */ }
  Object.values(live).forEach(cache => cache instanceof Map && cache.clear());
}

// zarrita's store contract (get, getRange) over a Hugging Face repository, each file read whole, once a store: a level is
// read whole, and Hugging Face's storage serves a shard in one request (4.5 MB in about a second) far faster than its 36
// chunks as ranges (about 0.9 s each, a few at a time). A store serves one read (a pyramid's metadata, a level, a
// field), so its files go once that read is decoded; live.stores keeps the decoded levels.
class HFStore {
  constructor(base) { this.base = base; this.files = new Map(); }
  get(key) {
    if (!this.files.has(key)) this.files.set(key, hfRead(this.base + key.slice(1)).then(bytes));
    return this.files.get(key);
  }
  async getRange(key, range) {
    const file = await this.get(key);
    return file && ("suffixLength" in range ? file.subarray(file.length - range.suffixLength) : file.subarray(range.offset, range.offset + range.length));
  }
}
async function bytes(reply) {
  if (reply.status === 404) return undefined;
  if (!reply.ok) throw new Error(`${reply.status} ${reply.statusText}`);
  return new Uint8Array(await reply.arrayBuffer());
}
const hfRoot = async base => (live.zarr ??= await import(ZARRITA)).root(new HFStore(base));


// The case's files on Hugging Face: a derived dataset reads its source's pair, one side of it.
function caseFiles(dataset, pair) {
  const set = SETS[dataset], from = set.from, task = set.task;
  if (from) {
    const [name, side] = from.images ? [pair.slice(0, pair.lastIndexOf("/")), pair.slice(pair.lastIndexOf("/") + 1)] : [pair, from.source];
    const root = `${from.dataset}/test/${name}/`, extra = from.labels ? `_${from.labels}` : "";
    return from.images ? {base: `${root}${side}.ome.zarr`, labels_fixed: `${root}truth/${side}_labels${extra}.ome.zarr`}
                       : {base: `${root}${from.target}.ome.zarr`, moving: `${root}${from.source}.ome.zarr`};
  }
  const root = `${dataset}/test/${pair}/`;
  if (task === "segmentation") return {base: `${root}image.ome.zarr`, labels_fixed: `${root}truth/labels.ome.zarr`, ignore: set.ignore && `${root}truth/ignore.ome.zarr`};
  if (task === "synthesis") return {base: `${root}truth/target.ome.zarr`, moving: `${root}image.ome.zarr`};
  return {base: `${root}fixed.ome.zarr`, moving: `${root}moving.ome.zarr`, labels_fixed: `${root}truth/fixed_labels.ome.zarr`,
          labels_moving: `${root}truth/moving_labels.ome.zarr`, points_fixed: `${root}truth/fixed_landmarks.csv`,
          points_moving: `${root}truth/moving_landmarks.csv`};
}

// The steps of a level's transformation, or of the store's to the world (NGFF 0.6), by their type.
const steps = of => Object.fromEntries(of.coordinateTransformations[0].transformations.map(t => [t.type, t[t.type]]));

// A store's pyramid, its metadata read once: the group and each level's shape, which follows from
// level 0's and the scales (every next level halves each spatial axis, rounded up: large.py); null if absent.
function pyramid(base, path) {
  return once(live.pyramids, base + path, async () => {
    const root = await hfRoot(base), z = live.zarr;
    let group;
    try { group = await z.open.v3(root.resolve(path), {kind: "group"}); } catch (error) { if (absent(error)) return null; throw error; }
    const ms = group.attrs.ome.multiscales[0];
    const axes = ms.coordinateSystems[0].axes.map(a => a.name), spatial = axes.map(a => a !== "c" && a !== "t");
    const first = await z.open.v3(root.resolve(`${path}/${ms.datasets[0].path}`), {kind: "array"});
    const scale = d => steps(d).scale, s0 = scale(ms.datasets[0]);
    const shapes = ms.datasets.map(d => first.shape.map((n, i) => spatial[i] ? Math.ceil(n * s0[i] / scale(d)[i] - 1e-6) : n));
    const fits = (shape, voxels, side) => { const sizes = shape.filter((_, i) => spatial[i]); return sizes.reduce((a, b) => a * b, 1) <= voxels && Math.max(...sizes) <= side; };
    const levels = STAGES.map(([voxels, side]) => { const k = shapes.findIndex(shape => fits(shape, voxels, side)); return k < 0 ? shapes.length - 1 : k; });
    return {group, ms, axes, spatial, levels, voxels: shapes[0].reduce((a, b) => a * b, 1)};
  });
}

// A store at the level of a stage (STAGES; the last by default; its finest whatever its size for WHOLE) as {data (x fastest), dims, spacing, origin, direction
// (row-major, LPS, as fidopt reads it), rgb, level, refinable: a finer level is still to come}; null if absent.
const WHOLE = "whole";
const sequence = channels => ["t1c", "t1", "flair", "t2"].find(name => channels.includes(name)) ?? channels[0];  // the one shown of several
async function readStore(base, path, channels = [], stage = STAGES.length - 1) {
  const p = await pyramid(base, path);
  if (!p) return null;
  const level = stage === WHOLE ? 0 : p.levels[stage];
  return once(live.stores, `${base}${path}@${level}`, async () => {
    const z = live.zarr, {group, ms, axes, spatial} = p;
    let {data, shape} = await z.get(await z.open.v3((await hfRoot(base)).resolve(`${path}/${ms.datasets[level].path}`), {kind: "array"}));
    if (data.constructor.name === "Float16Array") data = Float32Array.from(data);
    const xyz = values => values.filter((_, i) => spatial[i]).reverse();  // the array's z, y, x as x, y, z
    const here = steps(ms.datasets[level]), world = steps(ms), dims = xyz(shape), n = dims.length;
    const direction = xyz(world.rotation ?? world.affine).flatMap(row => xyz(row.slice(0, axes.length)));
    // the turn is about level 0's first voxel, the image's origin
    const origin0 = xyz(steps(ms.datasets[0]).translation), shift = xyz(here.translation).map((t, i) => t - origin0[i]);
    const origin = origin0.map((o, r) => o + shift.reduce((sum, t, c) => sum + direction[r * n + c] * t, 0));
    let rgb = false, count = dims.reduce((a, b) => a * b, 1);
    const c = axes.indexOf("c");
    if (c >= 0) {  // a photograph keeps its colour; MR sequences show one of them
      const parts = shape[c];
      if (n === 2 && parts >= 3) {
        let top = 1;
        for (let i = 0; i < 3 * count; i++) top = Math.max(top, Math.abs(data[i]));  // not a spread: a photograph is millions of values
        const out = new Uint8Array(3 * count);
        for (let i = 0; i < count; i++) for (let k = 0; k < 3; k++) out[3 * i + k] = top > 255 ? data[k * count + i] * 255 / top : data[k * count + i];
        data = out; rgb = true;
      } else {
        const pick = Math.max(0, channels.indexOf(sequence(channels)));
        data = data.slice(pick * count, (pick + 1) * count);
      }
    }
    return {data, dims, spacing: xyz(here.scale), origin, direction, rgb, row: group.attrs.fidopt, level, refinable: level !== p.levels.at(-1)};
  });
}

// world (LPS) point -> continuous index of an image, and back
function toIndex(image, point) {
  const n = image.dims.length, m = Array.from({length: n * n}, (_, i) => image.direction[i] * image.spacing[i % n]);
  const d = point.map((p, r) => p - image.origin[r]);
  if (n === 2) {
    const det = m[0] * m[3] - m[1] * m[2];
    return [(m[3] * d[0] - m[1] * d[1]) / det, (-m[2] * d[0] + m[0] * d[1]) / det];
  }
  const [a, b, c, e, f, g, h, i, j] = m, det = a * (f * j - g * i) - b * (e * j - g * h) + c * (e * i - f * h);
  return [((f * j - g * i) * d[0] - (b * j - c * i) * d[1] + (b * g - c * f) * d[2]) / det,
          (-(e * j - g * h) * d[0] + (a * j - c * h) * d[1] - (a * g - c * e) * d[2]) / det,
          ((e * i - f * h) * d[0] - (a * i - b * h) * d[1] + (a * f - b * e) * d[2]) / det];
}

// The landmarks of a CSV (world coordinates, x,y[,z]) as small balls on an image's grid.
function balls(text, image) {
  const n = image.dims.length, rows = text.trim().split(/\r?\n/).map(line => line.split(",").map(Number)).filter(r => r.every(Number.isFinite) && r.length >= n);
  const out = new Uint8Array(image.dims.reduce((a, b) => a * b, 1)), [nx, ny, nz = 1] = image.dims, radius = 2;
  for (const row of rows) {
    const [x, y, z = 0] = toIndex(image, row.slice(-n)).map(Math.round);
    for (let dz = n === 3 ? -radius : 0; dz <= (n === 3 ? radius : 0); dz++)
      for (let dy = -radius; dy <= radius; dy++)
        for (let dx = -radius; dx <= radius; dx++) {
          const i = x + dx, j = y + dy, k = z + dz;
          if (dx * dx + dy * dy + dz * dz <= radius * radius && i >= 0 && j >= 0 && k >= 0 && i < nx && j < ny && k < nz) out[i + nx * (j + ny * k)] = 1;
        }
  }
  return {...image, data: out, rgb: false};
}

// An image as a NIfTI-1 file in memory, its header in RAS as NIfTI wants it; as a blob URL, NiiVue reads it by its name.
function nifti(image) {
  const {dims, spacing, origin, direction, rgb} = image;
  let data = image.data;
  const n = dims.length, codes = {Uint8Array: [2, 8], Int16Array: [4, 16], Int32Array: [8, 32], Float32Array: [16, 32],
    Float64Array: [64, 64], Int8Array: [256, 8], Uint16Array: [512, 16], Uint32Array: [768, 32]};
  if (!codes[data.constructor.name]) data = Float32Array.from(data);
  const [code, bits] = rgb ? [128, 24] : codes[data.constructor.name];
  const header = new ArrayBuffer(352), view = new DataView(header);
  view.setInt32(0, 348, true);
  [3, dims[0], dims[1], dims[2] ?? 1, 1, 1, 1, 1].forEach((v, i) => view.setInt16(40 + 2 * i, v, true));
  view.setInt16(70, code, true);
  view.setInt16(72, bits, true);
  [1, spacing[0], spacing[1], spacing[2] ?? 1, 0, 0, 0, 0].forEach((v, i) => view.setFloat32(76 + 4 * i, v, true));
  view.setFloat32(108, 352, true);
  view.setFloat32(112, 1, true);
  view.setUint8(123, 2);
  view.setInt16(254, 2, true);
  const d3 = n === 3 ? direction : [direction[0], direction[1], 0, direction[2], direction[3], 0, 0, 0, 1];
  const o3 = n === 3 ? origin : [origin[0], origin[1], 0], s3 = n === 3 ? spacing : [spacing[0], spacing[1], 1];
  for (let r = 0; r < 3; r++) {  // LPS to RAS: the first two rows change sign
    const sign = r < 2 ? -1 : 1;
    [0, 1, 2].forEach(c => view.setFloat32(280 + 16 * r + 4 * c, sign * d3[3 * r + c] * s3[c], true));
    view.setFloat32(280 + 16 * r + 12, sign * o3[r], true);
  }
  [110, 43, 49, 0].forEach((v, i) => view.setUint8(344 + i, v));  // "n+1\0"
  return new Blob([header, data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength)]);
}
const niftiUrl = (image, name) => ({url: URL.createObjectURL(nifti(image)), name});

// An image's value at a continuous index: linear, or the nearest voxel; outside, its lowest value (air, not grey).
function sample(image, index, nearest) {
  const [nx, ny, nz = 1] = image.dims, [x, y, zz = 0] = index;
  if (x < -0.5 || y < -0.5 || zz < -0.5 || x > nx - 0.5 || y > ny - 0.5 || zz > nz - 0.5) return nearest ? 0 : (image.low ??= image.data.reduce((a, b) => b < a ? b : a, Infinity));
  if (nearest) return image.data[Math.round(Math.min(Math.max(x, 0), nx - 1)) + nx * (Math.round(Math.min(Math.max(y, 0), ny - 1)) + ny * Math.round(Math.min(Math.max(zz, 0), nz - 1)))];
  const cx = Math.min(Math.max(x, 0), nx - 1), cy = Math.min(Math.max(y, 0), ny - 1), cz = Math.min(Math.max(zz, 0), nz - 1);
  const x0 = Math.floor(cx), y0 = Math.floor(cy), z0 = Math.floor(cz), x1 = Math.min(x0 + 1, nx - 1), y1 = Math.min(y0 + 1, ny - 1), z1 = Math.min(z0 + 1, nz - 1);
  const fx = cx - x0, fy = cy - y0, fz = cz - z0, v = (i, j, k) => image.data[i + nx * (j + ny * k)];
  return ((v(x0, y0, z0) * (1 - fx) + v(x1, y0, z0) * fx) * (1 - fy) + (v(x0, y1, z0) * (1 - fx) + v(x1, y1, z0) * fx) * fy) * (1 - fz)
       + ((v(x0, y0, z1) * (1 - fx) + v(x1, y0, z1) * fx) * (1 - fy) + (v(x0, y1, z1) * (1 - fx) + v(x1, y1, z1) * fx) * fy) * fz;
}

// A method's field from fidopt-results (one level, at most 128 samples a side) as {u, size, step, low}; null when that
// row has no field, or another run's.
function readField(base, path, row) {
  return once(live.fields, path, async () => {
    const root = await hfRoot(base), z = live.zarr;
    let group;
    try { group = await z.open.v3(root.resolve(path), {kind: "group"}); } catch (error) { if (absent(error)) return null; throw error; }
    if (group.attrs.fidopt?.date !== row.date) return null;
    const level = group.attrs.ome.multiscales[0].datasets[0], {scale, translation: start} = steps(level);
    const field = await z.get(await z.open.v3(root.resolve(`${path}/${level.path}`), {kind: "array"}));
    // [d, z, y, x] or [d, y, x], as KonfAI writes a field: one plane a component (u_z, u_y, u_x), interleaved here
    const n = field.shape.length - 1, count = field.data.length / n, u = new Float32Array(field.data.length);
    for (let c = 0; c < n; c++) for (let i = 0; i < count; i++) u[i * n + c] = field.data[c * count + i];
    return {u, size: field.shape.slice(1).reverse(), step: scale.slice(1).reverse(), low: start.slice(1).reverse()};
  });
}

// A field as the displacement at a world point: trilinear, the nearest sample past the grid; u is stored z, y, x.
function fieldSampler({u, size, step, low}) {
  const n = size.length, strides = [n, n * size[0], n * size[0] * (size[1] ?? 1)];
  return point => {
    const f = point.map((p, a) => Math.min(Math.max((p - low[a]) / step[a], 0), size[a] - 1));
    const i0 = f.map(Math.floor), w = f.map((v, a) => v - i0[a]), out = new Array(n).fill(0);
    for (let corner = 0; corner < 1 << n; corner++) {
      let weight = 1, offset = 0;
      for (let a = 0; a < n; a++) {
        const up = (corner >> a) & 1, at = Math.min(i0[a] + up, size[a] - 1);
        weight *= up ? w[a] : 1 - w[a];
        offset += at * strides[a];
      }
      if (weight) for (let a = 0; a < n; a++) out[a] += weight * u[offset + (n - 1 - a)];
    }
    return out;
  };
}

// An image brought onto another's grid through world coordinates, moved by a displacement (a function of the world
// point) when one is given: what the viewer compares voxel by voxel.
function resample(grid, image, nearest, displacement = null) {
  if (image.rgb) {  // a photograph is resampled in grey, the mean of its colours
    const grey = new Float32Array(image.data.length / 3);
    for (let i = 0; i < grey.length; i++) grey[i] = (image.data[3 * i] + image.data[3 * i + 1] + image.data[3 * i + 2]) / 3;
    image = {...image, data: grey, rgb: false};
  }
  const n = grid.dims.length, [nx, ny, nz = 1] = grid.dims;
  const out = nearest ? new image.data.constructor(nx * ny * nz) : new Float32Array(nx * ny * nz);
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const index = n === 3 ? [i, j, k] : [i, j];
    const point = grid.origin.map((o, r) => o + index.reduce((sum, v, c) => sum + grid.direction[r * n + c] * grid.spacing[c] * v, 0));
    const shift = displacement ? displacement(point) : null;
    out[i + nx * (j + ny * k)] = sample(image, toIndex(image, shift ? point.map((p, a) => p + shift[a]) : point), nearest);
  }
  return {...grid, data: out, rgb: false};
}

// The voxel loops run in a worker, so that the page stays live while a fine level is resampled (millions of voxels):
// its source is these functions' own text. resample(grid, image, nearest), or warp(grid, moving, labels, field).
const ON_GRID = {worker: null, jobs: new Map(), next: 0};
function inWorker(kind, args) {
  ON_GRID.worker ??= (() => {
    const body = `onmessage = ({data: [id, kind, args]}) => {
      try {
        const [grid, image, third, field] = args, moved = kind === "warp" ? fieldSampler(field) : null;
        const out = kind === "warp" ? {image: resample(grid, image, false, moved), labels: third ? resample(grid, third, true, moved) : null}
                                    : resample(grid, image, third);
        postMessage([id, out, null]);
      } catch (error) { postMessage([id, null, String(error)]); }
    };`;
    const worker = new Worker(URL.createObjectURL(new Blob([[toIndex, sample, resample, fieldSampler].join("\n"), body], {type: "text/javascript"})));
    worker.onmessage = ({data: [id, out, error]}) => { const [resolve, reject] = ON_GRID.jobs.get(id); ON_GRID.jobs.delete(id); error ? reject(new Error(error)) : resolve(out); };
    return worker;
  })();
  return new Promise((resolve, reject) => { const id = ++ON_GRID.next; ON_GRID.jobs.set(id, [resolve, reject]); ON_GRID.worker.postMessage([id, kind, args]); });
}

// An image on a grid: as it is when it is already on that grid (a label map stored on its image's), else resampled.
const sameGrid = (a, b) => a.dims.length === b.dims.length && a.dims.every((d, i) => d === b.dims[i])
  && [a.spacing, a.origin, a.direction].every((values, k) => values.every((v, i) => Math.abs(v - [b.spacing, b.origin, b.direction][k][i]) < 1e-4));
const onGrid = (grid, image, nearest) => sameGrid(grid, image) ? image : inWorker("resample", [grid, image, nearest]);

// A choice of the viewer: a method of the dataset's board, or its line on a board of prompts, `<method>~<protocol>`.
const chosen = value => { const [method, protocol] = value.split("~"); return {method, protocol}; };
const lineIn = (dataset, value) => { const {method, protocol} = chosen(value);
  return lineOf(dataset, method, protocol ? SETS[dataset].prompted?.[protocol] ?? [] : undefined); };

// The volumes NiiVue loads for a case, read live, every file at once, each at the level of a stage: [base, over?,
// label maps, landmarks], with what each shows, the levels read and whether a finer reading is to come; {same: true}
// when every level is the one the former stage drew (``drawn``). The first stage also asks for the finest levels at
// once, while the coarser ones are read and drawn: the bandwidth, not the stages one after the other, sets when the
// full resolution is on screen.
const choiceTitle = value => { const {method, protocol} = chosen(value);
  return protocol ? `${title(method)} · ${(PROMPTS[protocol] ?? protocol).toLowerCase()}` : title(method); };

async function liveVolumes(dataset, pair, method, before, on, stage, drawn = "") {
  const set = SETS[dataset], files = caseFiles(dataset, pair), channels = set.channels || [], hf = HF(dataset);
  const read = (base, path, ch) => path ? readStore(base, path, ch, stage) : null;
  const line = lineIn(dataset, method), row = line?.rows[pair], {method: app, protocol} = chosen(method);
  const stem = row?.image && `${line.machine}/${methodSlug(app)}/${protocol ? `${dataset}.${protocol}` : dataset}/${slug(pair)}/`;
  const stored = !before && stem && set.task !== "registration" ? `${stem}${set.task === "segmentation" ? "labels" : "image"}.ome.zarr` : null;
  const fieldPath = !before && stem && set.task === "registration" && files.moving ? `${stem}field.ome.zarr` : null;
  const sides = on ? (before ? ["fixed", "moving"] : ["fixed"]) : [];
  if (!stage) [[hf.corpus, files.base, channels], [hf.corpus, files.moving, channels], [hf.corpus, on && files.labels_fixed],
    [hf.corpus, on && files.labels_moving], [hf.results, stored, channels]].forEach(([from, path, ch]) => path && readStore(from, path, ch).catch(() => {}));  // a failure shows when its stage reads it
  const [base, moving, fixedLabels, movingLabels, result, ignored, field, ...csvs] = await Promise.all([
    read(hf.corpus, files.base, channels), read(hf.corpus, files.moving, channels),
    on ? read(hf.corpus, files.labels_fixed) : null, on ? read(hf.corpus, files.labels_moving) : null,
    stored ? read(hf.results, stored, channels) : null, stored && on ? read(hf.corpus, files.ignore) : null, fieldPath ? readField(hf.results, fieldPath, row) : null,
    ...sides.map(side => files[`points_${side}`] ? hfRead(hf.corpus + files[`points_${side}`]).then(reply => reply.ok ? reply.text() : null) : null)]);
  if (!base) return null;
  const levels = [base, moving, fixedLabels, movingLabels, result].map(image => image?.level ?? "").join();
  if (levels === drawn) return {same: true, levels};
  const out = {base: niftiUrl(base, "base.nii"), over: null, labels: [], points: [], result: !before, levels,
               moved: movingLabels && new Set(movingLabels.data), refine: [base, moving, fixedLabels, movingLabels, result].some(image => image?.refinable)};
  // beside a result, both maps as they are scored: without the region the dataset leaves out (evaluation.stage_segmentation)
  const region = ignored && (await onGrid(base, ignored, true)).data;
  const scored = image => region ? {...image, data: image.data.map((v, i) => region[i] ? 0 : v)} : image;
  if (fixedLabels) out.labels.push(["fixed", niftiUrl(scored(await onGrid(base, fixedLabels, true)), "labels_fixed.nii")]);
  if (before) {
    if (moving) out.over = niftiUrl(moving, "moving.nii");
    if (movingLabels) out.labels.push(["moving", niftiUrl(await onGrid(base, movingLabels, true), "labels_moving.nii")]);  // compared voxel by voxel with the fixed one's
  } else if (set.task !== "registration") {  // a segmentation's map or a synthetic image, stored as the row left it
    out.result = !!result && result.row?.date === row.date;
    if (out.result && set.task === "segmentation" && on) out.labels.push(["moving", niftiUrl(scored(await onGrid(base, result, true)), "labels_result.nii")]);
    if (out.result && set.task === "synthesis") out.over = niftiUrl(result, "result.nii");
  } else if (moving) {  // the moving image and its labels through the method's field, on the fixed image's grid
    out.result = !!field;
    if (field) {
      const warped = await inWorker("warp", [base, moving, movingLabels, field]);
      out.over = niftiUrl(warped.image, "result.nii");
      if (warped.labels) out.labels.push(["moving", niftiUrl(warped.labels, "labels_result.nii")]);
    }
  }
  sides.forEach((side, k) => {
    const grid = side === "fixed" ? base : moving;
    if (csvs[k] && grid) out.points.push([side, niftiUrl(balls(csvs[k], grid), `points_${side}.nii`)]);
  });
  out.region = !!region;
  out.has = {labels: !!(files.labels_fixed && (fixedLabels || !on)), points: !!files.points_fixed};
  return out;
}

// Nothing to show, or not yet: no image of a former case or method left behind, no legend, no slider.
function clearView() {
  if (look.nv) while (look.nv.volumes.length) look.nv.removeVolume(look.nv.volumes[0]);
  look.labels = [];
  pick("look-key").innerHTML = "";
  pick("look-blending").hidden = pick("look-pick").hidden = pick("look-windowing").hidden = true;
}
// Why the images are not on screen, and the way to ask for them again.
function unseen(message, again) {
  clearView();
  const note = pick("look-note");
  note.hidden = false;
  note.textContent = message + " ";
  if (again) note.append(Object.assign(document.createElement("button"), {type: "button", textContent: "Try again", onclick: () => show()}));
}

// Where the visitor gives their token: once, kept in this browser.
function askToken(message) {
  clearView();
  const note = pick("look-note");
  note.hidden = false;
  note.innerHTML = `${esc(message)} Your own read-only token reads them, kept in this browser only: <a href="https://huggingface.co/settings/tokens" rel="noopener">create one</a> with access to fideus-labs/fidopt, then paste it here.
    <span class="token"><input id="look-token" type="password" autocomplete="off" placeholder="hf_..." aria-label="Hugging Face token"> <button id="look-token-save" type="button">Use it</button></span>`;
  pick("look-token-save").onclick = () => { setToken(pick("look-token").value.trim()); show(); };
}

// The scores of the chosen method on this pair, each with its change against no registration.
function scores(dataset, pair, method) {
  const result = lineIn(dataset, method)?.rows[pair], reference = zero(dataset)?.rows[pair];
  if (!result) return "";
  if (result.error) return `${tag("failed", "bad")} ${esc(result.error)}`;
  return Object.keys(METRIC).filter(k => result[k] != null).map(k => {
    const unranked = (SETS[dataset].unranked || []).includes(k) ? ` <span class="small">(not ranked)</span>` : "";
    return `${label(k, dataset)} <b>${shown(k, result[k])}</b>${unranked}`
      + (k === "sdlogj" || method === "identity" || reference?.[k] == null ? "" : ` ${change(dataset, k, result[k], reference[k])}`);
  }).join("&emsp;");
}

// What the viewer calls the images of each task: the image under everything, the one shown over it before any method,
// a method's result, and the two label maps it draws.
const WORDS = {
  registration: {base: "fixed image", before: "moving image, before registration", after: m => `moving image, registered by ${choiceTitle(m)}`,
                 truth: "the fixed image", other: "the moving image", carried: m => `the moving image, carried by ${choiceTitle(m)}`},
  segmentation: {base: "image", before: "", after: () => "", truth: "the ground truth", other: "", carried: m => `${choiceTitle(m)}'s map`},
  synthesis: {base: "target image", before: "source image", after: m => `synthetic image by ${choiceTitle(m)}`, truth: "", other: "", carried: () => ""},
};

async function show() {
  const turn = ++look.shown;  // a slower former call that ends later must not draw over this one
  const {dataset} = look, set = SETS[dataset], pair = set.cases[look.index], words = WORDS[set.task];
  const wanted = pick("look-method").value, at = ORDER.indexOf(dataset);
  pick("look-set").textContent = set.title;
  pick("look-title").textContent = `${set.task === "registration" ? "Pair" : "Case"} ${look.index + 1} of ${set.cases.length} · ${pair}`;
  pick("look-prev").disabled = look.index === 0 && at <= 0;
  pick("look-next").disabled = look.index === set.cases.length - 1 && at === ORDER.length - 1;
  pick("look-base").textContent = words.base;
  pick("look-row").innerHTML = scores(dataset, pair, wanted);
  pick("look-forget").hidden = !hfToken();
  pick("look-correct").href = `#/dataset/${dataset}/truth/${slug(pair)}`;
  history.replaceState(null, "", viewLink(dataset, pair, wanted));
  // the case read live from Hugging Face, and a method's field from fidopt-results when that row has one
  const before = wanted === "identity", on = pick("look-truth").checked;
  pick("look-note").hidden = false;
  pick("look-note").textContent = "Reading the case from Hugging Face...";
  clearView();
  engine().catch(() => {});  // NiiVue loads while the case is read; its failure shows when it draws
  let drawn = "";
  try {
    for (let stage = 0; stage < STAGES.length; stage++) {  // the coarsest levels first, drawn at once; then the finer ones
      const volumes = await liveVolumes(dataset, pair, wanted, before, on, stage, drawn);
      if (turn !== look.shown) return;
      if (volumes?.same) continue;
      if (!volumes) return unseen("This case is not on Hugging Face: its dataset is not sent yet, or stays on the reference machine (unclear or no-derivatives terms, or a test set over 20 GB).");
      const shownBefore = before && !!volumes.over, refining = volumes.refine;
      pick("look-blending").hidden = !volumes.over;
      pick("look-shown").textContent = !volumes.over ? "" : shownBefore ? words.before : words.after(wanted);
      pick("look-note").hidden = !refining && (before || volumes.result);
      pick("look-note").textContent = !before && !volumes.result ? "No image of this result was kept: what you see is the case and its ground truth."
        : refining ? "A coarser view; the full resolution is on its way." : "";
      await draw(set, volumes, words, wanted, before, volumes.has.labels || volumes.has.points, turn, stage > 0);
      if (!refining || turn !== look.shown) return;
      drawn = volumes.levels;
    }
  } catch (error) {
    if (turn !== look.shown) return;
    if (/401|403|Unauthorized|Forbidden/.test(String(error))) return askToken(hfToken() ? "This token cannot read the images." : "Hugging Face asks for a token to read the images of this case.");
    if (/Float16/.test(String(error))) return unseen("This browser cannot read the stored fields (no Float16Array): try a recent Chrome, Firefox or Safari.");
    unseen(`The images could not be shown: ${failed(error)}.`, true);
  }
}

// NiiVue's volumes for one case, and the legend under them.
async function draw(set, volumes, words, method, before, annotated, turn, refined = false) {
  const nv = await engine();
  if (turn !== look.shown) return;
  // a finer reading of the case on screen keeps the visitor's place: the slices and the 2D zoom and pan
  const place = refined && nv.volumes.length ? {crosshairPos: [...nv.scene.crosshairPos], pan2Dxyzmm: [...nv.scene.pan2Dxyzmm]} : null;
  // a 2D image is its own slice, shown as stored: first row on top, first column on the left, no anatomical letters
  const flat = set.dimension === 2;
  nv.setSliceType(flat ? nv.sliceTypeAxial : nv.sliceTypeMultiplanar);
  nv.opts.isOrientationTextVisible = !flat;
  const {labels, points} = volumes;
  await nv.loadVolumes([
    volumes.base,
    ...(volumes.over ? [{...volumes.over, opacity: Number(pick("look-blend").value)}] : []),
    ...labels.map(([side, v]) => ({...v, colormap: COLOURS[side][0], cal_min: 0.5, cal_max: 1, opacity: 0.45})),
    ...points.map(([side, v]) => ({...v, colormap: COLOURS[side][0], cal_min: 0.5, cal_max: 1, opacity: 1})),
  ]);
  [volumes.base, volumes.over, ...labels.map(([, v]) => v), ...points.map(([, v]) => v)]  // NiiVue holds its own copy now
    .forEach(v => v?.url.startsWith("blob:") && URL.revokeObjectURL(v.url));
  if (turn !== look.shown) return show();  // overtaken while loading: draw the case asked for last
  if (place) { for (const [k, v] of Object.entries(place)) nv.scene[k]?.set ? nv.scene[k].set(v) : nv.scene[k] = v; nv.drawScene(); }
  const first = volumes.over ? 2 : 1;
  look.scans = nv.volumes.slice(0, first).filter(v => set.modalities.some(m => /^(cb)?ct$/.test(m)) && v.global_min < -200)  // in Hounsfield units, unlike an MR
    .map(volume => ({volume, own: [volume.cal_min, volume.cal_max]}));
  pick("look-windowing").hidden = !look.scans.length;
  windowed();
  look.labels = nv.volumes.slice(first, first + labels.length);
  look.labels.forEach(volume => { volume.values = volume.img.slice(); });
  look.words = labels.length > 1 ? [words.truth, before ? words.other : words.carried(method)] : [words.truth];
  const [ours, theirs] = look.labels.map(volume => new Set(volume.values));
  look.uncounted = theirs ? uncounted(set, ours, volumes.moved ?? theirs, !before && lineIn(look.dataset, method)?.structures) : new Set();
  look.region = volumes.region;
  const present = [...new Set(look.labels.flatMap(volume => [...new Set(volume.values)]))].filter(Boolean).sort((a, b) => a - b);
  const names = typeof set.truth.labels === "object" ? set.truth.labels : {};
  const choice = pick("look-structure"), keep = choice.value;
  choice.innerHTML = `<option value="all">all</option>` + (labels.length > 1 ? `<option value="differences">differences</option>` : "") + present.map(k => `<option value="${k}">${k}${names[k] ? " " + esc(names[k]) : ""}</option>`).join("");
  choice.value = [...choice.options].some(option => option.value === keep) ? keep : "all";
  pick("look-pick").hidden = choice.options.length < 3;
  pick("look-key").innerHTML = (points.length ? points  // the landmarks' colours; the label maps' are said by the view (structure)
      .map(([side]) => `<span><i style="background:${COLOURS[side][1]}"></i>landmarks of ${esc(side === "fixed" ? words.truth : before ? words.other : words.carried(method))}</span>`).join("") : "")
    + (annotated ? "" : `<span>No annotation to draw for this dataset.</span>`)
    + (labels.length ? `<span id="look-mode"></span>` : "");
  structure();
}

// What Dice does not count, so no difference either: a structure one image of a registration lacks (of the moving one
// before its field: one the field erased counts 0), or one a segmentation method never writes.
const uncounted = (set, truth, other, written) => new Set(set.task === "registration" ? [...truth.symmetricDifference(other)].filter(Boolean)
  : written ? [...truth.difference(other)].filter(k => k && !(set.truth.labels?.[k] in written)) : []);

// The CTs on screen in the window chosen, or in the one NiiVue gives each.
function windowed() {
  const range = pick("look-window").value.split(",").map(Number);
  for (const {volume, own} of look.scans ?? []) [volume.cal_min, volume.cal_max] = range.length === 2 ? range : own;
  look.nv.updateGLVolume();
}

const scattered = v => 1 + (v * 97) % 255;  // a label's place in the colours, far from its neighbours'
// A label map's structures, each in its own colour, and the names of those colours: [value, name] of each.
const paint = (volume, value, colormap, top, opacity) => {
  for (let i = 0; i < volume.values.length; i++) volume.img[i] = value(i);
  Object.assign(volume, {colormap, cal_min: 0.5, cal_max: top, opacity});
};
const painted = (volume, opacity) => paint(volume, i => volume.values[i] ? scattered(volume.values[i]) : 0, "nih", 256, opacity);
const colours = (nv, named) => { const lut = nv.colormap("nih"), at = v => 4 * Math.round((scattered(v) - 0.5) / 255.5 * 255);
  return named.map(([v, name]) => `<span><i style="background:rgb(${lut.slice(at(v), at(v) + 3).join(" ")})"></i>${esc(name)}</span>`).join(" "); };
// The label maps on screen. One structure: the first map's alone in green, the second's alone in magenta, white where they agree.
// All of them: each structure in its own colour, the second map's when there are two (a method's, not the ground truth's).
// The differences: the voxels where the two maps disagree, of the structures Dice counts.
function structure() {
  const choice = pick("look-structure"), k = choice.value, [a, b] = look.labels || [], [first, second] = look.words || [];
  if (!a) return;
  if (k === "differences") {
    const counted = v => look.uncounted.has(v) ? 0 : v;
    paint(a, i => counted(a.values[i]) !== counted(b.values[i]) ? 1 : 0, COLOURS.moving[0], 1, 0.6);
    paint(b, () => 0, COLOURS.moving[0], 1, 0);
  } else if (k !== "all") {
    paint(a, i => (a.values[i] === Number(k)) + 2 * (b?.values[i] === Number(k)), "compared", 3, 0.5);
    if (b) paint(b, () => 0, COLOURS.moving[0], 1, 0);
  } else {
    if (b) paint(a, () => 0, COLOURS.fixed[0], 1, 0);
    painted(b ?? a, 0.4);
  }
  look.nv.updateGLVolume();
  const named = [...choice.options].filter(o => o.value > 0).map(o => [Number(o.value), o.text]);
  const left = [...look.uncounted].map(v => esc((SETS[look.dataset].truth.labels?.[v] ?? `structure ${v}`).replaceAll("_", " ")));
  pick("look-mode").innerHTML = (look.region ? "The region this dataset does not score is left out. " : "")
    + (k === "differences" ? "In magenta, the voxels where the two label maps disagree." + (left.length ? ` Not counted, one side having none: ${series(left)}.` : "")
    : k !== "all" ? `Structure ${esc(choice.selectedOptions[0].text)}: ${b ? `white where both have it, green only ${first}, magenta only ${esc(second)}` : `in green, from ${first}`}.`
    : `Each structure in its own colour, from ${esc(second ?? first)}${named.length > 24 ? "." : `: ${colours(look.nv, named)}`}`);
}

function openViewer(dataset, pair, method = "identity") {
  const set = SETS[dataset], changed = look.dataset !== dataset;
  look.dataset = dataset;
  look.index = Math.max(0, set.cases.findIndex(c => slug(c) === slug(pair ?? "")));  // named as a link or as an address names it
  if (!pick("look-dataset").options.length)
    pick("look-dataset").innerHTML = ORDER.map(d => `<option value="${esc(d)}">${esc(SETS[d].title)}</option>`).join("");
  pick("look-dataset").value = dataset;
  const about = `${set.anatomy} ${set.title}`.toLowerCase();  // the CT window a dataset opens in, that of its picture (thumbs.py)
  if (changed) pick("look-blend").value = set.task === "synthesis" ? 1 : 0.5;  // a synthetic image alone; two images to align, half and half
  if (changed) pick("look-window").value = /\b(ears?|labyrinth|temporal bone|tooth|teeth|dental|implants?)\b/.test(about) ? "-400,1600" : /\b(lungs?|thorax|chest)\b/.test(about) ? "-1000,250" : "-175,275";
  const methods = [...new Set(set.board.map(l => l.method))].filter(m => m !== "identity")
    .concat(Object.entries(set.prompted ?? {}).flatMap(([protocol, lines]) => [...new Set(lines.map(l => `${l.method}~${protocol}`))]));
  pick("look-method").innerHTML = `<option value="identity">${esc(title("identity", dataset))}</option>`
    + methods.map(m => `<option value="${esc(m)}">${esc(choiceTitle(m))}</option>`).join("");
  pick("look-method").value = methods.find(m => methodSlug(m) === methodSlug(method)) ?? "identity";  // named as a link or as an address names it
  if (!pick("look").open) {
    look.origin = location.hash.replace(/\/view\/.*$/, "");  // the page under the dialog, given back when it closes
    pick("look").showModal();
  }
  show();
}

// One pair on, into the neighbouring dataset at either end.
function step(by) {
  const set = SETS[look.dataset], to = look.index + by;
  if (to >= 0 && to < set.cases.length) { look.index = to; return show(); }
  const next = ORDER[ORDER.indexOf(look.dataset) + by];
  if (next) openViewer(next, SETS[next].cases[by > 0 ? 0 : SETS[next].cases.length - 1], pick("look-method").value);
}

// KonfAI Edge, its elements and its engine, served here (VENDOR), loaded once a run box offers to run in the browser. A
// box (view.js, inBrowser) holds what it was given and what its run made, its viewer drawing both.
const EDGE = "/edge/";
let edgeLoaded = null;
async function edge(box) {
  box.given = {};
  // the box speaks from the start: a case can be read while the engine loads
  const said = box.said = (line, fraction) => {
    line = /out of memory/i.test(line) ? "These images are too large for a browser: use 3D Slicer or the terminal." : line.replace(/[0-9a-f]{40,}/, "a file of the app");
    const bar = box.querySelector("[data-edge-bar]");
    bar.hidden = fraction === null; fraction > 0 && fraction < 1 ? bar.value = fraction : bar.removeAttribute("value");
    box.querySelector("[data-edge-line]").textContent = line; };
  box.addEventListener("progress", ({detail: {line, fraction}}) => {
    const note = box.querySelector(":scope > p");
    if (/no WebGPU/.test(line)) return note.textContent.includes(line) || (note.textContent += " " + line);  // said for good
    // a loop's counter (KonfAI's "Name : 80% 52/65 [07:12<01:48, ...]") in words
    const [, what, done, all, left] = line.match(/^\s*([^:]+?)\s*:.*?\d+%\s+(\d+)\/(\d+)\s+\[[^<]*<([^,\]]+)/) ?? [];
    said(what ? `${what}: ${done} of ${all}, ${left} left` : line, fraction);
  });
  // the app's description, which fetches it from Hugging Face: the bar says its download from the start
  said("Fetching the app from Hugging Face...");
  await (edgeLoaded ??= Promise.all([import(EDGE + "js/konfai-elements.js"), import(EDGE + "pkg/impact-reg.js")]));
  box.querySelector("#edge-run").describe().then(() => box.busy || said("Ready to run.", null), error => said(error.message, null));
}
const IMAGE = /\.(mha|mhd|nii|nii\.gz|nrrd)$/i;
// A volume read by the viewer as a NIfTI File, as the engine takes it.
const asFile = (image, name) => new File([nifti(image)], name);
// A case of the dataset as the files the run takes, read as the viewer reads it, and its truth for the evaluation: the
// target image of a synthesis, the labels of a segmentation on the image's grid, each structure the app writes under
// its value in the app (METHODS' labels, its terminology), the others left out.
async function edgeCase(button) {
  const box = button.closest(".edge"), dataset = button.dataset.edgeCase, set = SETS[dataset], pair = set.cases[0];
  const files = caseFiles(dataset, pair), hf = HF(dataset), read = (path, channels = set.channels || []) => path ? readStore(hf.corpus, path, channels) : null;
  box.said(`Reading ${set.title}, case ${pair}, from Hugging Face...`, undefined);
  let [image, moving, labels] = await Promise.all([read(files.base), read(files.moving), read(set.task === "segmentation" && files.labels_fixed, [])]);
  if (labels) {
    const value = Object.fromEntries(Object.entries(METHODS[base(box.closest(".run").dataset.config)].labels ?? {}).map(([k, name]) => [name, +k]));
    const to = Object.fromEntries(Object.entries(set.truth?.labels ?? {}).map(([k, name]) => [k, value[name] ?? 0]));
    labels = {...labels, data: labels.data.map(v => to[v] ?? 0)};  // a copy: the viewer keeps the store it read
  }
  const given = set.task === "registration" ? {fixed: asFile(image, "fixed.nii"), moving: asFile(moving, "moving.nii")}
    : {image: asFile(set.task === "synthesis" ? moving : image, "image.nii")};
  const truth = set.task === "synthesis" ? image : labels && await onGrid(image, labels, true);
  if (truth) given.truth = asFile(truth, "truth.nii");
  await edgeGiven(box, given, `${set.title}, case ${pair}`);
}
// The former result, nothing of which is the next image's: its file, the links that save it, its score.
function edgeForget(box) {
  const saved = box.querySelector("[data-edge-save]"), score = box.querySelector("[data-edge-score]");
  saved.querySelectorAll("a").forEach(link => URL.revokeObjectURL(link.href));
  saved.innerHTML = "";
  if (box.result && score) score.textContent = "";
  box.result = null;
}
// What the box was given, by its step's key (image, fixed, moving, truth, mask), shown in its viewer; Run once an image is there.
async function edgeGiven(box, files, named) {
  const odd = !named && Object.values(files).find(file => !IMAGE.test(file.name));
  if (odd) throw new Error(`${odd.name} is not read here. ${NIFTI}`);
  if (!box.busy) box.said("", null);  // what was said of the image before
  if (!named && (files.image || files.fixed)) delete box.given.truth;  // the case's truth is not that of the reader's image
  if (files.image || files.fixed || files.moving) edgeForget(box);
  Object.assign(box.given, files);
  const pair = box.dataset.task === "registration", image = pair ? box.given.fixed : box.given.image, ready = pair ? box.given.fixed && box.given.moving : image;
  if (named || files.image || files.fixed || files.moving) box.querySelector("[data-edge-given]").textContent = named ?? [box.given.fixed, box.given.moving, box.given.image].filter(Boolean).map(f => f.name).join(", ");
  box.querySelector("[data-edge-run]").disabled = !ready;
  box.querySelector("[data-edge-hint]").textContent = ready ? "Runs the app, then its evaluation when there is a truth" : pair ? "Choose a fixed and a moving image first" : "Choose an image first";
  const score = box.querySelector("[data-edge-score]");
  if (score && (files.truth || files.mask)) score.textContent = `Against ${named ? "the case's truth" : box.given.truth?.name ?? "a truth to give"}${box.given.mask ? ", in the mask given" : ""}`;
  if (files.image || files.fixed) await edgeView(box, [image]);
  if (box.result && (files.truth || files.mask) && !named) await edgeScore(box);  // another truth: the evaluation again
}
// The box's viewer: the image given and, over it, what the run made, the line moving how much of it shows.
async function edgeView(box, volumes, over) {
  const view = box.querySelector(".view"), blend = box.querySelector("[data-edge-blend]");
  view.hidden = false;
  if (!box.nv) {
    box.nv = await planes(box.querySelector("[data-edge-canvas]"));
    blend.oninput = () => box.nv.volumes.length > 1 && box.nv.setOpacity(1, Number(blend.value));
  }
  const segmentation = box.closest(".run") && METHODS[base(box.closest(".run").dataset.config)]?.task === "segmentation";
  const url = file => ({url: URL.createObjectURL(file), name: file.name});
  await box.nv.loadVolumes([...volumes.filter(Boolean).map(url), ...(over ? [{...url(over), opacity: Number(blend.value)}] : [])]);
  blend.parentElement.hidden = !over;
  const key = box.querySelector("[data-edge-key]");
  key.hidden = !(over && segmentation);
  if (key.hidden) return;
  const map = box.nv.volumes[1], names = METHODS[base(box.closest(".run").dataset.config)].labels ?? {};  // each structure in its colour, named
  map.values = map.img.slice();
  painted(map, Number(blend.value));
  box.nv.updateGLVolume();
  const present = [...new Set(map.values)].filter(Boolean).sort((a, b) => a - b);
  key.innerHTML = `<summary>${present.length} structure${present.length === 1 ? "" : "s"} found, by colour</summary><p class="key">${colours(box.nv, present.map(k => [k, `${k} ${(names[k] ?? "").replaceAll("_", " ")}`]))}</p>`;
}
// Run: the app on what was given, its result over the image, then its evaluation when there is a truth.
async function edgeRun(button) {
  const box = button.closest(".edge"), run = box.querySelector("#edge-run"), start = performance.now();
  button.disabled = box.busy = true;
  try {
    await customElements.whenDefined(run.localName);
    const pair = box.dataset.task === "registration", keys = Object.keys(run.entries(await run.describe()) ?? {});
    run.inputs = pair ? {Fixed: box.given.fixed, Moving: box.given.moving} : {[keys[0]]: box.given.image};
    box.said("Running...", undefined);
    const {outputs, files} = await run.run(), made = Object.values(outputs ?? {}).flat().map(path => Object.keys(files).find(file => path.endsWith(`/${file}`))).filter(Boolean);
    const name = made.find(file => IMAGE.test(file));
    edgeForget(box);
    box.querySelector("[data-edge-save]").innerHTML = made.map(file => `<a class="btn" download="${esc(file.split("/").pop())}" href="${URL.createObjectURL(files[file])}">Save ${esc(file.split("/").pop())}</a>`).join("");
    box.result = name && new File([files[name]], name.split("/").pop());
    const seconds = ((performance.now() - start) / 1000).toFixed(1);
    if (box.result) await edgeView(box, [pair ? box.given.fixed : box.given.image], box.result);
    box.said(`Done in ${seconds} s.`, null);
    if (box.given.truth) await edgeScore(box);
  } catch (error) {
    box.said(error.message, null);
  } finally {
    button.disabled = box.busy = false;
  }
}
// The evaluation of the result against the truth given, its means over the structures said in its step.
async function edgeScore(box) {
  const score = box.querySelector("konfai-evaluation"), line = box.querySelector("[data-edge-score]");
  if (!score || !box.given.truth) return;
  try {
    await customElements.whenDefined(score.localName);
    const keys = Object.keys(score.entries(await score.describe()) ?? {});
    if (!keys.length) { line.textContent = "This app has no evaluation."; return; }
    score.references = {[keys[0]]: box.given.truth, ...(box.given.mask && keys[1] ? {[keys[1]]: box.given.mask} : {})};
    box.said("Evaluating...", undefined);
    const {files} = await score.run(), name = Object.keys(files).find(file => file.endsWith("Metric_TRAIN.json"));
    const means = Object.entries(JSON.parse(await files[name].text()).aggregates).filter(([key]) => !/:\d+$/.test(key));
    line.innerHTML = means.map(([key, {mean}]) => `<b>${esc(key.split(":").at(-1))} ${mean.toFixed(3)}</b>`).join(" · ") + ` against ${esc(box.given.truth.name === "truth.nii" ? "the case's truth" : box.given.truth.name)}`;
    box.said("Evaluated.", null);
  } catch (error) {
    box.said(error.message, null);
  }
}

function wireViewer() {
  pick("look-method").onchange = pick("look-truth").onchange = () => show();
  pick("look-structure").onchange = () => structure();
  pick("look-window").onchange = () => windowed();
  pick("look-correct").onclick = () => { look.origin = pick("look-correct").hash; pick("look").close(); };  // the page it opens, under the dialog
  pick("look-blend").oninput = event => look.nv?.volumes.length > 1 && look.nv.setOpacity(1, Number(event.target.value));
  pick("look-prev").onclick = () => step(-1);
  pick("look-next").onclick = () => step(1);
  pick("look-dataset").onchange = event => openViewer(event.target.value, SETS[event.target.value].cases[0]);
  pick("look-canvas").onkeydown = event => { const by = {ArrowUp: 1, ArrowDown: -1}[event.key]; if (by && look.nv) { event.preventDefault(); look.nv.moveCrosshairInVox(0, 0, by); } };
  pick("look-close").onclick = () => pick("look").close();
  pick("look-forget").onclick = () => { setToken(""); show(); };
  pick("look").onclose = () => history.replaceState(null, "", look.origin || "#/");
}
