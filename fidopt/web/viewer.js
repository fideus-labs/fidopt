// The viewer: a case's image and what a method made of it: the moving image as its field left it, its segmentation, its
// synthetic image; one over the other, in squares, behind a curtain or side by side, with the annotations outlined. In a dialog.
// shown: which call of show() is the latest. panes: the images on screen, all on the case's own grid, each with its
// NiiVue: the case's own, then the one it is compared with, before the method and after it; null for one there is not
const look = {dataset: null, index: 0, nv: null, made: [], panes: [], way: "overlay", after: true, origin: "", shown: 0};
const pick = id => document.getElementById(id);
// The ground truth in green, a result in magenta, white where the two outlines meet: told apart by a color-blind reader too.
const COLORS = {fixed: "#2ecc71", moving: "#e04fd8"};
const PHONE = globalThis.matchMedia?.("(max-width: 640px)").matches;

// NiiVue itself, once: it draws, and reads the files a reader gives.
const library = async () => window.niivue || new Promise((resolve, reject) => {
  const src = "/npm/-niivue/niivue-0.69.0/dist/niivue.umd.js", element = Object.assign(document.createElement("script"), {src, onload: resolve});
  element.onerror = () => reject(new Error("could not load " + src));
  document.head.appendChild(element);
});
// The NiiVue of an image on screen: one, however many ask while it loads.
function engine(k = 0) {
  look.made[k] ??= library().then(async () => {
    const nv = new niivue.Niivue({backColor: [0.03, 0.045, 0.06, 1], show3Dcrosshair: false, isColorbar: false, isRadiologicalConvention: true,  // the patient's left on the right, as radiologists read
                                  crosshairWidth: 0.5, multiplanarShowRender: 0, multiplanarLayout: PHONE ? 2 : 3, dragMode: niivue.DRAG_MODE.pan});  // the planes in a row, two by two on a phone
    await nv.attachToCanvas(document.querySelectorAll("#look-images > div > canvas")[k]);
    nv.draws = nv.drawScene.bind(nv);
    nv.drawScene = () => look.panes.some(pane => pane?.nv === nv) ? compose(nv) : nv.draws();
    nv.onLocationChange = slices;
    nv.setCrosshairColor([0.3, 0.45, 0.65, 1]);  // faint, over what is looked at or drawn
    return k ? nv : look.nv = nv;
  });
  return look.made[k].catch(error => { look.made[k] = null; throw error; });
}

// Images read live from Hugging Face: the case's images from the corpus, a method's field from the scores, each in the
// repository of the dataset's license (corpusOf), never mixed (docs/results-format.md). A case is drawn as its levels arrive (STAGES): every store at its coarsest pyramid level
// first (one chunk), then within a quarter of a million voxels, then at its finest level within VOXELS voxels and SIDE
// a side; each handed to NiiVue as a NIfTI built in memory, so that images on different grids overlay by their headers.
const HF = dataset => { const corpus = `${HUB}/datasets/${corpusOf(dataset)}/resolve/main/`;
  return {corpus, results: corpus.replace("/fidopt", "/fidopt-results")}; };  // fidopt-results[-restrictive]: the scores of the same license
const ZARRITA = "/npm/zarrita-0.7.5/esm.js";
const VOXELS = 2 ** 24, SIDE = 512, STAGES = [[0, 0], [2 ** 21, 256], [VOXELS, SIDE]];  // voxels and side of each stage
// A cache with `most` keeps the latest read alone: the levels and the field of the last cases seen (a large case is 100 MB).
const recent = most => Object.assign(new Map(), {most});
const live = {zarr: null, pyramids: new Map(), stores: recent(36), fields: recent(12)};
// What is read once, by its key; a read that failed is forgotten, so that the next one tries again.
const once = (cache, key, read) => {
  const kept = cache.get(key) ?? read().catch(error => { cache.delete(key); throw error; });
  cache.delete(key);  // the latest asked for goes last
  cache.set(key, kept);
  if (cache.size > cache.most) cache.delete(cache.keys().next().value);
  return kept;
};
const absent = error => /NotFound/.test(error.name + error._tag);  // zarrita's word for a file that is not there

// zarrita's store contract (get, getRange) over a Hugging Face repository, each file read whole, once a store: a level is
// read whole, and Hugging Face's storage serves a shard in one request (4.5 MB in about a second) far faster than its 36
// chunks as ranges (about 0.9 s each, a few at a time). A store serves one read (a pyramid's metadata, a level, a
// field), so its files go once that read is decoded; live.stores keeps the decoded levels.
class HFStore {
  constructor(base) { this.base = base; this.files = new Map(); }
  get(key) {
    if (!this.files.has(key)) this.files.set(key, fetch(this.base + key.slice(1)).then(bytes));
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
  const set = SETS[dataset], from = set.from, task = set.task, split = set.development?.includes(pair) ? "development" : "test";
  if (from) {
    const [name, side] = from.images ? [pair.slice(0, pair.lastIndexOf("/")), pair.slice(pair.lastIndexOf("/") + 1)] : [pair, from.source];
    const root = `${from.dataset}/${split}/${name}/`, extra = from.labels ? `_${from.labels}` : "";
    return from.images ? {base: `${root}${side}.ome.zarr`, mask: `${root}${side}_mask.ome.zarr`, labels_fixed: `${root}truth/${side}_labels${extra}.ome.zarr`, ignore: set.ignore && `${root}truth/${side}_ignore.ome.zarr`}
                       : {base: `${root}${from.target}.ome.zarr`, moving: `${root}${from.source}.ome.zarr`, mask: `${root}${from.source}_mask.ome.zarr`};
  }
  const root = `${dataset}/${split}/${pair}/`;
  if (task === "segmentation") return {base: `${root}image.ome.zarr`, mask: `${root}mask.ome.zarr`, labels_fixed: `${root}truth/labels.ome.zarr`, ignore: set.ignore && `${root}truth/ignore.ome.zarr`};
  if (task === "synthesis") return {base: `${root}truth/target.ome.zarr`, moving: `${root}image.ome.zarr`, mask: `${root}mask.ome.zarr`};
  return {base: `${root}fixed.ome.zarr`, moving: `${root}moving.ome.zarr`, labels_fixed: `${root}truth/fixed_labels.ome.zarr`,
          labels_moving: `${root}truth/moving_labels.ome.zarr`, points_fixed: `${root}truth/fixed_landmarks.csv`,
          points_moving: `${root}truth/moving_landmarks.csv`, mask_fixed: `${root}fixed_mask.ome.zarr`, mask_moving: `${root}moving_mask.ome.zarr`};
}

// The steps of a level's transformation, or of the store's to the world (NGFF 0.6), by their type.
const steps = of => Object.fromEntries(of.coordinateTransformations[0].transformations.map(t => [t.type, t[t.type]]));

// A store's group; null when it is absent.
const openGroup = (z, at) => z.open.v3(at, {kind: "group"}).catch(error => { if (absent(error)) return null; throw error; });

// A store's pyramid, its metadata read once: the group and each level's shape, which follows from
// level 0's and the scales (every next level halves each spatial axis, rounded up: large.py); null if absent.
function pyramid(base, path) {
  return once(live.pyramids, base + path, async () => {
    const root = await hfRoot(base), z = live.zarr;
    const group = await openGroup(z, root.resolve(path));
    if (!group) return null;
    const ms = group.attrs.ome.multiscales[0];
    const axes = ms.coordinateSystems[0].axes.map(a => a.name), spatial = axes.map(a => a !== "c" && a !== "t");
    const first = await z.open.v3(root.resolve(`${path}/${ms.datasets[0].path}`), {kind: "array"});
    const scale = d => steps(d).scale, s0 = scale(ms.datasets[0]);
    const shapes = ms.datasets.map(d => first.shape.map((n, i) => spatial[i] ? Math.ceil(n * s0[i] / scale(d)[i] - 1e-6) : n));
    const fits = (shape, voxels, side) => { const sizes = shape.filter((_, i) => spatial[i]); return sizes.reduce((a, b) => a * b, 1) <= voxels && Math.max(...sizes) <= side; };
    const levels = STAGES.map(([voxels, side]) => { const k = shapes.findIndex(shape => fits(shape, voxels, side)); return k < 0 ? shapes.length - 1 : k; });
    return {group, ms, axes, spatial, levels, voxels: shapes[0].reduce((a, b) => a * b, 1), side: Math.max(...shapes[0].filter((_, i) => spatial[i]))};
  });
}

// A store at the level of a stage (STAGES; the last by default; its finest whatever its size for WHOLE) as {data (x fastest), dims, spacing, origin, direction
// (row-major, LPS, as fidopt reads it), rgb, components, level, refinable: a finer level is still to come}; null if absent. With no `channels` named (null), every one is kept, `components` of them: what a run takes.
const WHOLE = "whole";
const sequence = channels => ["t1c", "t1", "flair", "t2"].find(name => channels.includes(name)) ?? channels[0];  // the one shown of several
async function readStore(base, path, channels = [], stage = STAGES.length - 1) {
  const p = await pyramid(base, path);
  if (!p) return null;
  const level = stage === WHOLE ? 0 : p.levels[stage];
  return once(live.stores, `${base}${path}@${level}${channels ? "" : " every channel"}`, async () => {
    const z = live.zarr, {group, ms, axes, spatial} = p;
    let {data, shape} = await z.get(await z.open.v3((await hfRoot(base)).resolve(`${path}/${ms.datasets[level].path}`), {kind: "array"}));
    if (data.constructor.name === "Float16Array") data = Float32Array.from(data);
    const xyz = values => values.filter((_, i) => spatial[i]).reverse();  // the array's z, y, x as x, y, z
    const here = steps(ms.datasets[level]), world = steps(ms), dims = xyz(shape), n = dims.length;
    const direction = xyz(world.rotation ?? world.affine).flatMap(row => xyz(row.slice(0, axes.length)));
    // the turn is about level 0's first voxel, the image's origin
    const origin0 = xyz(steps(ms.datasets[0]).translation), shift = xyz(here.translation).map((t, i) => t - origin0[i]);
    const origin = origin0.map((o, r) => o + shift.reduce((sum, t, c) => sum + direction[r * n + c] * t, 0));
    let rgb = false, components = 1, count = dims.reduce((a, b) => a * b, 1);
    const c = axes.indexOf("c");
    if (c >= 0) {  // a photograph keeps its color; MR sequences show one of them
      const parts = shape[c];
      // a photograph as stored (three bytes a pixel) is one already: a run takes it as RGB, as the viewer shows it
      if (n === 2 && parts >= 3 && (channels || parts === 3 && data instanceof Uint8Array)) {
        let top = 1;
        for (let i = 0; i < 3 * count; i++) top = Math.max(top, Math.abs(data[i]));  // not a spread: a photograph is millions of values
        const out = new Uint8Array(3 * count);
        for (let i = 0; i < count; i++) for (let k = 0; k < 3; k++) out[3 * i + k] = top > 255 ? data[k * count + i] * 255 / top : data[k * count + i];
        data = out; rgb = true;
      } else if (!channels) components = parts;
      else {
        const pick = Math.max(0, channels.indexOf(sequence(channels)));
        data = data.slice(pick * count, (pick + 1) * count);
      }
    }
    return {data, dims, spacing: xyz(here.scale), origin, direction, rgb, components, row: group.attrs.fidopt, level, refinable: level !== p.levels.at(-1)};
  });
}

// world (LPS) point -> continuous index of an image, written over `to`: the matrix is inverted once, for millions of points
function indexer(image) {
  const n = image.dims.length, m = Array.from({length: n * n}, (_, i) => image.direction[i] * image.spacing[i % n]), [x, y, z] = image.origin;
  if (n === 2) {
    const [a, b, c, e] = m, det = a * e - b * c;
    return (point, to) => { const d0 = point[0] - x, d1 = point[1] - y; to[0] = (e * d0 - b * d1) / det; to[1] = (-c * d0 + a * d1) / det; return to; };
  }
  const [a, b, c, e, f, g, h, i, j] = m, det = a * (f * j - g * i) - b * (e * j - g * h) + c * (e * i - f * h);
  const m0 = f * j - g * i, m1 = b * j - c * i, m2 = b * g - c * f, m3 = -(e * j - g * h), m4 = a * j - c * h, m5 = a * g - c * e, m6 = e * i - f * h, m7 = a * i - b * h, m8 = a * f - b * e;
  return (point, to) => {
    const d0 = point[0] - x, d1 = point[1] - y, d2 = point[2] - z;
    to[0] = (m0 * d0 - m1 * d1 + m2 * d2) / det;
    to[1] = (m3 * d0 + m4 * d1 - m5 * d2) / det;
    to[2] = (m6 * d0 - m7 * d1 + m8 * d2) / det;
    return to;
  };
}
const toIndex = (image, point) => indexer(image)(point, []);

// The landmarks of a CSV (world coordinates, x,y[,z]), and landmarks as small balls on an image's grid.
const landmarks = (text, n) => text.trim().split(/\r?\n/).map(line => line.split(",").map(Number)).filter(r => r.every(Number.isFinite) && r.length >= n).map(r => r.slice(-n));
function balls(rows, image) {
  const n = image.dims.length;
  const out = new Uint8Array(image.dims.reduce((a, b) => a * b, 1)), [nx, ny, nz = 1] = image.dims, radius = 2;
  for (const row of rows) {
    const [x, y, z = 0] = toIndex(image, row).map(Math.round);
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
// Its channels, the slowest axis of the data, are a vector's components (dim 5, intent 1007), as SimpleITK writes them.
function nifti(image) {
  const {dims, spacing, origin, direction, rgb, components = 1} = image;
  let data = image.data;
  const n = dims.length, codes = {Uint8Array: [2, 8], Int16Array: [4, 16], Int32Array: [8, 32], Float32Array: [16, 32],
    Float64Array: [64, 64], Int8Array: [256, 8], Uint16Array: [512, 16], Uint32Array: [768, 32]};
  if (!codes[data.constructor.name]) data = Float32Array.from(data);
  const [code, bits] = rgb ? [128, 24] : codes[data.constructor.name];
  const header = new ArrayBuffer(352), view = new DataView(header);
  view.setInt32(0, 348, true);
  [components > 1 ? 5 : n, dims[0], dims[1], dims[2] ?? 1, 1, components, 1, 1].forEach((v, i) => view.setInt16(40 + 2 * i, v, true));
  if (components > 1) view.setInt16(68, 1007, true);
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

// An image's value at a continuous index: linear, or the nearest voxel; outside, its lowest value (air, not gray).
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
    const group = await openGroup(z, root.resolve(path));
    if (!group) return null;
    if (group.attrs.fidopt?.date !== row.date) return null;
    const level = group.attrs.ome.multiscales[0].datasets[0], {scale, translation: start} = steps(level);
    const field = await z.get(await z.open.v3(root.resolve(`${path}/${level.path}`), {kind: "array"}));
    // [d, z, y, x] or [d, y, x], as KonfAI writes a field: one plane a component (u_z, u_y, u_x), interleaved here
    const n = field.shape.length - 1, count = field.data.length / n, u = new Float32Array(field.data.length);
    for (let c = 0; c < n; c++) for (let i = 0; i < count; i++) u[i * n + c] = field.data[c * count + i];
    return {u, size: field.shape.slice(1).reverse(), step: scale.slice(1).reverse(), low: start.slice(1).reverse()};
  });
}

// A field as the displacement at a world point: trilinear, the nearest sample past the grid; u is stored z, y, x. Each
// call writes over the former's answer.
function fieldSampler({u, size, step, low}) {
  const n = size.length, strides = [n, n * size[0], n * size[0] * (size[1] ?? 1)], i0 = new Int32Array(n), w = new Float64Array(n), out = new Float64Array(n);
  return point => {
    for (let a = 0; a < n; a++) {
      const f = Math.min(Math.max((point[a] - low[a]) / step[a], 0), size[a] - 1);
      i0[a] = f;  // its whole part, f being no less than 0
      w[a] = f - i0[a];
      out[a] = 0;
    }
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
  if (image.rgb) {  // a photograph is resampled in gray, the mean of its colors
    const gray = new Float32Array(image.data.length / 3);
    for (let i = 0; i < gray.length; i++) gray[i] = (image.data[3 * i] + image.data[3 * i + 1] + image.data[3 * i + 2]) / 3;
    image = {...image, data: gray, rgb: false};
  }
  const n = grid.dims.length, [nx, ny, nz = 1] = grid.dims, m = grid.direction.map((v, i) => v * grid.spacing[i % n]);
  const out = nearest ? new image.data.constructor(nx * ny * nz) : new Float32Array(nx * ny * nz);
  const at = indexer(image), point = new Float64Array(n), index = new Float64Array(n);  // written over at each voxel
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    for (let r = 0; r < n; r++) point[r] = grid.origin[r] + (n === 3 ? m[r * n] * i + m[r * n + 1] * j + m[r * n + 2] * k : m[r * n] * i + m[r * n + 1] * j);
    if (displacement) { const shift = displacement(point); for (let r = 0; r < n; r++) point[r] += shift[r]; }
    out[i + nx * (j + ny * k)] = sample(image, at(point, index), nearest);
  }
  return {...grid, data: out, rgb: false, components: 1};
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
        postMessage([id, out, null], [out, out.image, out.labels].flatMap(made => made?.data ? [made.data.buffer] : []));
      } catch (error) { postMessage([id, null, String(error)]); }
    };`;
    const worker = new Worker(URL.createObjectURL(new Blob([[indexer, sample, resample, fieldSampler].join("\n"), body], {type: "text/javascript"})));
    worker.onmessage = ({data: [id, out, error]}) => { const [resolve, reject] = ON_GRID.jobs.get(id); ON_GRID.jobs.delete(id); error ? reject(new Error(error)) : resolve(out); };
    return worker;
  })();
  return new Promise((resolve, reject) => { const id = ++ON_GRID.next; ON_GRID.jobs.set(id, [resolve, reject]); ON_GRID.worker.postMessage([id, kind, [{...args[0], data: null}, ...args.slice(1)]]); });  // the grid's voxels are not read
}

// An image on a grid: as it is when it is already on that grid (a label map stored on its image's), else resampled.
const sameGrid = (a, b) => a.dims.length === b.dims.length && a.dims.every((d, i) => d === b.dims[i])
  && [a.spacing, a.origin, a.direction].every((values, k) => values.every((v, i) => Math.abs(v - [b.spacing, b.origin, b.direction][k][i]) < 1e-4));
const onGrid = (grid, image, nearest) => sameGrid(grid, image) ? image : inWorker("resample", [grid, image, nearest]);

// A choice of the viewer: a method of the dataset's board, or its line on a board of prompts, `<method>~<protocol>`.
const chosen = value => { const [method, protocol] = value.split("~"); return {method, protocol}; };
const lineIn = (dataset, value) => { const {method, protocol} = chosen(value);
  return lineOf(dataset, method, protocol ? SETS[dataset].prompted?.[protocol] ?? [] : undefined); };

const choiceTitle = value => { const {method, protocol} = chosen(value);
  return protocol ? `${title(method)} · ${(PROMPTS[protocol] ?? protocol).toLowerCase()}` : title(method); };

// What is on screen for a case (look.panes), read live, every file at once, each at the level of a stage: each image with
// its maps, the label maps and landmarks outlined on it, all on the grid of the case's own; with the levels read and
// whether a finer reading is to come; {same: true} when every level is the one the former stage drew (``drawn``). The
// first stage also asks for the finest levels at once, while the coarser ones are read and drawn: the bandwidth, not the
// stages one after the other, sets when the full resolution is on screen.
async function liveImages(dataset, pair, method, stage, drawn = "") {
  const set = SETS[dataset], files = caseFiles(dataset, pair), channels = set.channels || [], hf = HF(dataset), moves = set.task === "registration", maps = set.task === "segmentation";
  const read = (base, path, ch) => path ? readStore(base, path, ch, stage) : null;
  const line = lineIn(dataset, method), row = line?.rows[pair], {method: app, protocol} = chosen(method);
  const stem = app !== "identity" && row?.image && `${line.machine}/${methodSlug(app)}/${protocol ? `${dataset}.${protocol}` : dataset}/${slug(pair)}/`;
  const stored = stem && !moves ? `${stem}${maps ? "labels" : "image"}.ome.zarr` : null, fieldPath = stem && moves && files.moving ? `${stem}field.ome.zarr` : null;
  if (!stage) [[hf.corpus, files.base, channels], [hf.corpus, files.moving, channels], [hf.corpus, files.labels_fixed],
    [hf.corpus, files.labels_moving], [hf.results, stored, channels]].forEach(([from, path, ch]) => path && readStore(from, path, ch).catch(() => {}));  // a failure shows when its stage reads it
  const [base, moving, fixedLabels, movingLabels, result, ignored, field, ...csvs] = await Promise.all([
    read(hf.corpus, files.base, channels), read(hf.corpus, files.moving, channels), read(hf.corpus, files.labels_fixed), read(hf.corpus, files.labels_moving),
    stored ? read(hf.results, stored, channels) : null, stored ? read(hf.corpus, files.ignore) : null, fieldPath ? readField(hf.results, fieldPath, row) : null,
    ...[files.points_fixed, files.points_moving].map(path => path ? fetch(hf.corpus + path).then(reply => reply.ok ? reply.text() : null) : null)]);
  if (!base) return null;
  const images = [base, moving, fixedLabels, movingLabels, result], levels = images.map(image => image?.level ?? "").join();
  if (levels === drawn) return {same: true, levels};
  const kept = moves ? field : result?.row?.date === row?.date ? result : null;  // another run's is not this score's
  const warped = moves && kept ? inWorker("warp", [base, moving, movingLabels, field]) : null;
  // beside a result, both maps as they are scored: without the region the dataset leaves out (evaluation.stage_segmentation)
  const region = ignored && (await onGrid(base, ignored, true)).data;
  const map = async (side, image) => { const data = image && (await onGrid(base, image, true)).data; return data ? [{side, data: region ? data.map((v, i) => region[i] ? 0 : v) : data}] : []; };
  const [fixedPoints, movingPoints] = csvs.map(csv => csv && landmarks(csv, base.dims.length)), balled = (side, rows) => rows ? [{side, data: balls(rows, base).data, points: true}] : [];
  // after the field, a landmark of the moving image is as far from the fixed one's as the error there: what the field does not explain
  const at = warped && fixedPoints?.length === movingPoints?.length && fixedPoints && fieldSampler(field), carried = at && movingPoints.map((point, i) => { const shift = at(fixedPoints[i]); return point.map((v, axis) => v - shift[axis]); });
  const over = async (image, ...maps) => image ? {image: await onGrid(base, image, false), maps: maps.flat()} : null;
  return {levels, region: !!region, kept: !!kept, moved: moves && movingLabels && distinct(movingLabels.data), refine: images.some(image => image?.refinable), panes: [
    {image: base, maps: [...await map("fixed", fixedLabels), ...balled("fixed", fixedPoints), ...await map("moving", maps && kept)]},
    await over(moving, await map("moving", movingLabels), balled("moving", movingPoints)),
    warped ? await over((await warped).image, await map("moving", (await warped).labels), balled("moving", carried)) : maps ? null : await over(kept)]};
}

// The values a label map holds: a run of one value is looked at once, for the millions of voxels of a map.
function distinct(values) {
  const found = new Set();
  let last;
  for (let i = 0; i < values.length; i++) if (values[i] !== last) found.add(last = values[i]);
  return found;
}

// Nothing to show, or not yet: no image of a former case or method left behind, no legend.
function clearView() {
  look.panes = [];
  pick("look-view").width = 0;
  pick("look-images").classList.remove("side-by-side");
  pick("look-key").innerHTML = pick("look-slice").textContent = "";
  pick("look-through").hidden = true;
  pick("look-blending").hidden = pick("look-rail").hidden = pick("look-pick").hidden = pick("look-windowing").hidden = true;
  for (const made of look.made) made?.then(nv => { if (!look.panes.length) while (nv.volumes.length) nv.removeVolume(nv.volumes[0]); }, () => {});  // one that could not load says so when it draws
}
// Why the images are not on screen, and the way to ask for them again.
function unseen(message, again) {
  clearView();
  const note = pick("look-note");
  note.hidden = false;
  note.textContent = message + " ";
  if (again) note.append(Object.assign(document.createElement("button"), {type: "button", textContent: "Try again", onclick: () => show()}));
}

// The scores of the chosen method on this pair, each after what it is without one.
function scores(dataset, pair, method) {
  const result = lineIn(dataset, method)?.rows[pair], reference = zero(dataset)?.rows[pair];
  if (!result) return "";
  if (result.error) return `${tag("failed", "bad")} ${esc(result.error)}`;
  return Object.keys(METRIC).filter(k => result[k] != null).map(k => {
    const unranked = (SETS[dataset].unranked || []).includes(k) ? ` <span class="small">(this measure is not ranked)</span>` : "", from = k === "sdlogj" || method === "identity" ? null : reference?.[k];
    return `${label(k, dataset)} ${from == null ? "" : `${shown(k, from)} → `}<b>${shown(k, result[k])}</b>${from == null ? "" : ` ${change(dataset, k, result[k], from)}`}${unranked}`;
  }).join("&emsp;");
}

// What the viewer calls the images of each task (look.panes), the choice between the last two, and whose outlines it draws.
const WORDS = {
  registration: {images: ["fixed image", "moving image, before", "moving image, after"], times: ["Before", "After"], outlines: ["the fixed image", "the moving image"]},
  segmentation: {images: ["image"], outlines: ["the ground truth", "the result"]},
  synthesis: {images: ["target image", "source image", "synthetic image"], times: ["Source", "Synthetic"], outlines: ["the target image"]},
};

async function show() {
  const turn = ++look.shown;  // a slower former call that ends later must not draw over this one
  const {dataset} = look, set = SETS[dataset], pair = set.cases[look.index];
  const wanted = pick("look-method").value, at = ORDER.indexOf(dataset);
  pick("look-set").textContent = set.title;
  pick("look-title").textContent = `${set.task === "registration" ? "Pair" : "Case"} ${look.index + 1} of ${set.cases.length} · ${pair}`;
  pick("look-prev").disabled = look.index === 0 && at <= 0;
  pick("look-next").disabled = look.index === set.cases.length - 1 && at === ORDER.length - 1;
  pick("look-correct").href = `#/dataset/${dataset}/truth/${slug(pair)}`;
  pick("look-run").hidden = !runsOn(dataset, chosen(wanted).method);
  history.replaceState(null, "", viewLink(dataset, pair, wanted));
  // the case read live from Hugging Face, and a method's field from fidopt-results when that row has one
  const before = wanted === "identity";
  pick("look-note").hidden = false;
  pick("look-note").textContent = "Reading the case from Hugging Face...";
  clearView();
  engine().catch(() => {});  // NiiVue loads while the case is read; its failure shows when it draws
  // the rows say the scores, and which results have an image: a page other than a dataset's does not wait for them. The
  // case alone is read meanwhile. `lost`: what to say when they could not be read
  let lost;
  const scored = rowsRead().then(said => {
    lost = said;
    if (turn !== look.shown || !pick("look").open) return;
    pick("look-row").innerHTML = lost ? esc(lost) : scores(dataset, pair, wanted);
    for (const option of pick("look-method").options) if (lineIn(dataset, option.value)) option.text = choiceTitle(option.value) + (option.value === "identity" || lost || lineIn(dataset, option.value).rows[pair]?.image ? "" : " (scores only)");
    viewWords();  // it speaks of the scores
  });
  if (!before) await scored;
  if (turn !== look.shown || !pick("look").open) return;  // closed meanwhile: nothing to read
  let drawn = "";
  try {
    for (let stage = 0; stage < STAGES.length; stage++) {  // the coarsest levels first, drawn at once; then the finer ones
      const read = await liveImages(dataset, pair, wanted, stage, drawn);
      if (turn !== look.shown) return;
      if (read?.same) continue;
      if (!read) return unseen("This case is not on Hugging Face: its dataset is not sent yet, or stays on the reference machine (unclear or no-derivatives terms, or a test set over 20 GB).");
      const refining = read.refine;
      pick("look-note").hidden = !refining && (before || read.kept);
      pick("look-note").textContent = !before && !read.kept ? `${lost ? "The image of this result could not be looked up" : "No image of this result was kept"}: what you see is the case and its ground truth.`
        : refining ? "A coarser view; the full resolution is on its way." : "";
      await draw(set, read, turn);
      if (!refining || turn !== look.shown) return;
      drawn = read.levels;
    }
  } catch (error) {
    if (turn !== look.shown) return;
    if (/Float16/.test(String(error))) return unseen("This browser cannot read the stored fields (no Float16Array): try a recent Chrome, Firefox or Safari.");
    unseen(`The images could not be shown: ${failed(error)}.`, true);
  }
}

// The planes on screen: the three of a volume or the one chosen, a 2D image's own.
function sliced(nv, flat) {
  pick("look-plane").hidden = flat;
  const plane = Number(pick("look-plane").lastElementChild.value), large = !flat && plane < 3 && pick("look").matches(".drawing");
  // drawn on, the plane chosen is large and the two others beside it, or under it on a phone
  const beside = i => PHONE ? [i / 2, 0.68, 0.5, 0.32] : [0.68, i / 2, 0.32, 0.5];
  if (large) nv.setCustomLayout([{sliceType: plane, position: PHONE ? [0, 0, 1, 0.67] : [0, 0, 0.675, 1]}, ...[0, 1, 2].filter(p => p !== plane).map((sliceType, i) => ({sliceType, position: beside(i)}))]);
  else nv.clearCustomLayout();
  nv.setSliceType(flat ? nv.sliceTypeAxial : large ? nv.sliceTypeMultiplanar : plane);
  nv.opts.isOrientationTextVisible = !flat;
}

// The plane with the finest pixels, the axial one when all are alike.
const finest = nv => { const pixel = [...nv.back.pixDimsRAS].slice(1, 4), far = pixel.indexOf(Math.max(...pixel)); return pixel[far] > 1.5 * Math.min(...pixel) ? [2, 1, 0][far] : 0; };

// The slice each plane shows, and the structures at the cross, said beside them.
function slices() {
  const {nv} = look, size = nv?.back?.dimsRAS, plane = Number(pick("look-plane").lastElementChild.value);
  if (!size) return;
  const at = [0, 1, 2].map(axis => Math.min(Math.floor(nv.scene.crosshairPos[axis] * size[axis + 1]), size[axis + 1] - 1)), {img2RASstep: step, img2RASstart: start} = nv.back;
  const said = size[3] < 2 ? [] : [["axial", 2], ["coronal", 1], ["sagittal", 0]].filter((_, k) => plane > 2 || k === plane).map(([name, axis]) => `${name} ${at[axis] + 1}/${size[axis + 1]}`);
  const through = pick("look-through");
  if (!(through.hidden = look.draw || said.length !== 1)) [through.firstChild.textContent, through.lastChild.max, through.lastChild.value] = [said.pop(), size[3 - plane], at[2 - plane] + 1];
  const names = outlined().filter(map => !map.points).map(({side, data}) => [data[[0, 1, 2].reduce((sum, axis) => sum + start[axis] + at[axis] * step[axis], 0)], side]);
  const whose = side => WORDS[SETS[look.dataset].task].outlines[side === "fixed" ? 0 : 1];
  if (names.length) said.push(`at the cross: ${names.length > 1 && names[0][0] === names[1][0] ? `${structureName(names[0][0])} in both` : names.map(([v, side]) => `${structureName(v)} in ${whose(side)}`).join(", ")}`);
  pick(look.draw ? "draw-slice" : "look-slice").textContent = said.join(" · ");
}
const structureName = v => v ? String(SETS[look.dataset].truth.labels?.[v] ?? `structure ${v}`).replaceAll("_", " ") : "nothing";

// The images on screen: the case's own, and with it the one before the method, the one after, or both side by side.
function inSight() {
  const [own, before, after] = look.panes;
  return [own, ...look.way === "side-by-side" ? [before, after] : [look.after && after || before || after]].filter(Boolean);
}
// The maps outlined on an image: the case's own with its own, the last one on screen unless told.
const outlined = (pane = inSight().at(-1)) => !pane || !pick("look-truth").checked ? [] : pane === look.panes[0] ? pane.maps : [...look.panes[0].maps, ...pane.maps];

// The picture on screen, drawn again at each move: the images over one another or side by side, all at the place of the
// one the reader moves (`from`), then the outlines over them.
function compose(from = look.nv) {
  const panes = inSight(), view = pick("look-view"), pen = view.getContext("2d"), ink = look.ink ??= document.createElement("canvas"), lines = ink.getContext("2d"), {dpr} = look.nv.uiData, {way} = look, at = Number(pick("look-blend").value);
  if (!view.clientWidth) return;  // closed, or drawn on
  if (!panes.some(({nv}) => nv === from)) from = look.nv;
  [view.width, view.height] = [ink.width, ink.height] = [view.clientWidth, view.clientHeight].map(side => Math.round(side * dpr));
  Object.assign(lines, {globalCompositeOperation: "lighter", lineWidth: 1.5 * dpr});  // green and magenta make white where they meet
  for (const [k, pane] of panes.entries()) {
    const {nv} = pane, {canvas} = nv, [x, y] = [canvas.parentElement.offsetLeft, canvas.parentElement.offsetTop].map(side => Math.round(side * dpr)), {width, height} = canvas, shape = new Path2D(), square = Math.round(48 * dpr);
    if (nv !== from) {
      Object.assign(nv.scene, {crosshairPos: [...from.scene.crosshairPos], pan2Dxyzmm: [...from.scene.pan2Dxyzmm]});
      nv.opts.crosshairWidth = from.opts.crosshairWidth;
    }
    nv.draws();
    pen.save();
    if (k && way === "overlay") pen.globalAlpha = at;
    if (k && way === "curtain") shape.rect(at * width, 0, width, height);
    if (k && way === "checkerboard") for (let i = 0; i * square < width; i++) for (let j = i % 2; j * square < height; j += 2) shape.rect(i * square, j * square, square, square);
    if (k && /^c/.test(way)) pen.clip(shape);
    pen.drawImage(canvas, x, y);  // at once: a WebGL canvas keeps its picture no longer
    pen.restore();
    if (panes.length > 1 && /^(curtain|side)/.test(way)) {  // what each is, on the left, or on its side of the curtain
      const right = k && way === "curtain", text = [WORDS[SETS[look.dataset].task].images[look.panes.indexOf(pane)], right ? x + width - 12 * dpr : x + 12 * dpr, y + 24 * dpr];
      Object.assign(pen, {font: `500 ${13 * dpr}px sans-serif`, fillStyle: "#fff", strokeStyle: "#05060a", lineWidth: 4 * dpr, lineJoin: "round", textAlign: right ? "right" : "left"});
      pen.strokeText(...text);
      pen.fillText(...text);
    }
    if (way === "side-by-side" || k === panes.length - 1) for (const map of outlined(pane)) outline(lines, nv, map, x, y);
  }
  pen.drawImage(ink, 0, 0);
  pick("look-rail").style.left = `${100 * at}%`;
  slices();
}

// The outlines of a map on the slices an image shows: in each square of four pixels, a line between the middles of the
// sides two structures share, or from each of these to the center where three meet. Kept until the slice changes.
function outline(pen, nv, map, x, y) {
  const only = pick("look-structure").value, {dimsRAS, img2RASstep: step, img2RASstart: start} = nv.back, path = new Path2D(), tiles = new Path2D();
  for (const {axCorSag, leftTopWidthHeight: [left, top, wide, high], leftTopMM, fovMM} of nv.screenSlices) {
    if (axCorSag > 2) continue;
    const [across, up, through] = [[0, 1, 2], [0, 2, 1], [1, 2, 0]][axCorSag], n = dimsRAS[across + 1], m = dimsRAS[up + 1], depth = dimsRAS[through + 1];
    const slice = Math.min(Math.floor(nv.scene.crosshairPos[through] * depth), depth - 1), key = `${slice}/${only}`, kept = (map.kept ??= [])[axCorSag];
    if (kept?.key !== key) {
      const lines = new Path2D(), first = start[0] + start[1] + start[2] + slice * step[through];
      const value = (i, j) => { const v = i < 0 || j < 0 || i >= n || j >= m ? 0 : map.data[first + i * step[across] + j * step[up]]; return map.points || only === "all" || v === Number(only) ? v : 0; };
      for (let j = 0; j <= m; j++) for (let i = 0; i <= n; i++) {
        const a = value(i - 1, j - 1), b = value(i, j - 1), c = value(i - 1, j), d = value(i, j);
        if (a === b && a === c && a === d) continue;
        const sides = [a !== b && [i, j - 0.5], c !== d && [i, j + 0.5], a !== c && [i - 0.5, j], b !== d && [i + 0.5, j]].filter(Boolean);
        for (const [from, to] of sides.length === 2 ? [sides] : sides.map(middle => [middle, [i, j]])) { lines.moveTo(...from); lines.lineTo(...to); }
      }
      map.kept[axCorSag] = {key, lines};
    }
    const corner = at => { const mm = nv.frac2mm([at, at, at]); return [x + left + (mm[across] - leftTopMM[0]) / fovMM[0] * wide, y + top + (1 - (mm[up] - leftTopMM[1]) / fovMM[1]) * high]; };
    const [x0, y0] = corner(0), [x1, y1] = corner(1);
    path.addPath(map.kept[axCorSag].lines, new DOMMatrix([(x1 - x0) / n, 0, 0, (y1 - y0) / m, x0, y0]));
    tiles.rect(x + left, y + top, wide, high);
  }
  pen.save();
  pen.clip(tiles);
  pen.strokeStyle = COLORS[map.side];
  pen.stroke(path);
  pen.restore();
}
// What is on screen as a picture, with what it is and its legend under it.
function saveView() {
  const {nv} = look, from = pick("look-view"), to = document.createElement("canvas"), pen = to.getContext("2d"), size = Math.max(14, Math.round(from.width / 90)), font = `${size}px sans-serif`;
  if (!nv?.volumes.length) return;
  pen.font = font;
  const lines = [[pick("look-set"), pick("look-title")].map(x => x.textContent).join(" · ") + ` · ${pick("look-method").selectedOptions[0].text}`, pick("look-key").innerText, pick("look-row").innerText].flatMap(text => {
    const rows = [""];
    for (const word of text.split(/\s+/)) if (pen.measureText(`${rows.at(-1)} ${word}`).width > from.width - 2 * size) rows.push(word); else rows[rows.length - 1] += ` ${word}`;
    return rows.map(row => row.trim()).filter(Boolean);
  });
  [to.width, to.height] = [from.width, from.height + (1.5 * lines.length + 1) * size];
  pen.fillStyle = "#080b0f";
  pen.fillRect(0, 0, to.width, to.height);
  pen.drawImage(from, 0, 0);
  [pen.fillStyle, pen.font] = ["#fff", font];
  lines.forEach((line, i) => pen.fillText(line, size, from.height + 1.5 * (i + 1) * size));
  to.toBlob(blob => download(blob, `${look.dataset}-${slug(SETS[look.dataset].cases[look.index])}.png`));
}

// The images of a case on screen, and the structures to choose from.
async function draw(set, {panes, region, kept, moved}, turn) {
  const here = `${look.dataset}/${look.index}`, place = look.placed === here && look.nv ? {crosshairPos: [...look.nv.scene.crosshairPos], pan2Dxyzmm: [...look.nv.scene.pan2Dxyzmm]} : null;
  // a 2D image is its own slice, shown as stored: first row on top, first column on the left, no anatomical letters
  const flat = set.dimension === 2, holders = document.querySelectorAll("#look-images > div"), {times} = WORDS[set.task];
  holders.forEach((holder, k) => { holder.hidden = k && !panes[k]; });
  look.panes = [];  // the picture stays as it was until every image is there
  for (const [k, pane] of panes.entries()) {
    if (!pane) continue;
    const nv = pane.nv = await engine(k);
    if (turn !== look.shown) return;
    const volume = niftiUrl(pane.image, "image.nii");
    await nv.loadVolumes([volume]).finally(() => URL.revokeObjectURL(volume.url));  // NiiVue holds its own copy now
    if (turn !== look.shown) return show();  // overtaken while loading: draw the case asked for last
  }
  const {nv} = look, [own, before, after] = panes, nvs = panes.filter(Boolean).map(pane => pane.nv);
  if (look.planed !== look.dataset) pick("look-plane").lastElementChild.value = finest(nv);
  look.planed = look.dataset;
  for (const nv of nvs) sliced(nv, flat);
  if (place) Object.assign(nv.scene, place);  // a finer reading, or another method, keeps the reader's place
  if (!place || look.at) {  // another case is seen whole, on what its annotation holds, or at the place a link asks for (a remark of KonfAI Scout), once
    const held = !flat && own.maps.length && within(nv, nv.back, own.maps[0].data);
    nv.scene.crosshairPos = held || [0.5, 0.5, 0.5];
    look.placed = held === null ? null : here;  // a small structure is not in the coarsest reading: the finer one places it
    goTo(nv, look.at);
    look.at = null;
  }
  if (set.task === "registration" && after) for (const end of ["cal_min", "cal_max"]) after.nv.volumes[0][end] = before.nv.volumes[0][end];  // one image, moved: one contrast
  windows(set, nvs);
  const labels = panes.flatMap(pane => pane?.maps.filter(map => !map.points) ?? []).map(({side, data}) => [side, distinct(data)]), held = side => labels.find(([of]) => of === side)?.[1];
  const present = [...new Set(labels.flatMap(([, values]) => [...values]))].filter(Boolean).sort((a, b) => a - b);
  const choice = pick("look-structure"), keep = choice.value;
  choice.innerHTML = `<option value="all">all</option>` + present.map(k => `<option value="${k}">${k}${set.truth.labels?.[k] ? " " + esc(structureName(k)) : ""}</option>`).join("");
  choice.value = present.includes(Number(keep)) ? keep : "all";
  pick("look-pick").hidden = present.length < 2;
  pick("look-how").textContent = flat ? "Scroll to zoom; drag with the right button to move the image." : "Scroll, or press ↑ ↓, to move through the slices; Ctrl and scroll to zoom; drag with the right button to move the image.";
  look.region = region;
  look.empty = set.task === "segmentation" && kept && ![...held("moving")].some(Boolean);
  const other = moved || held("moving");  // a registration's as given: what its field, or the fixed image's box, loses counts 0
  look.uncounted = held("fixed") && other ? [...uncounted(set, held("fixed"), other, lineIn(look.dataset, pick("look-method").value)?.structures)] : [];
  if (times) [["look-before", times[0], before], ["look-after", times[1], after]].forEach(([id, name, pane]) => { pick(id).disabled = !pane; pick(id).nextElementSibling.textContent = name; });
  look.panes = panes;
  arrange();
}

// The images laid out as the reader asks, with the controls that have a use for it.
function arrange() {
  const [own, before, after] = look.panes, {way} = look, two = before || after, beside = two && way === "side-by-side";
  if (!own) return;
  pick(look.after && after || !before ? "look-after" : "look-before").checked = true;
  pick("look-times").hidden = !two || beside;
  pick("look-ways").hidden = !two;
  pick("look-blending").hidden = !two || !/overlay|curtain/.test(way);
  pick("look-rail").hidden = !two || way !== "curtain";
  pick("look-images").classList.toggle("side-by-side", !!beside);
  for (const pane of look.panes) pane?.nv.resizeListener();  // which draws
  viewWords();
}

// A pixel of a map, the one half of its others come before; none in an empty map. `volume`: the image it is on.
function within(nv, volume, values = volume.img) {
  const {hdr} = volume, [, x, y] = hdr.dims;
  let left = Math.ceil(values.reduce((sum, value) => sum + (value > 0), 0) / 2), at = -1;
  if (!left) return null;
  while (left) if (values[++at] > 0) left--;
  return nv.mm2frac([...volume.vox2mm([at % x, Math.floor(at / x) % y, Math.floor(at / x / y)], hdr.affine.flat())].slice(0, 3), 0, true);
}

// What Dice does not count: a structure one image of a registration lacks (of the moving one before its field: one the
// field erased counts 0), or one a segmentation method never writes.
const uncounted = (set, truth, other, written) => new Set(set.task === "registration" ? [...truth.symmetricDifference(other)].filter(Boolean)
  : written ? [...truth.difference(other)].filter(k => k && !(set.truth.labels?.[k] in written)) : []);

// The images on screen, their contrast to choose: a CT's in Hounsfield units, an MR's its own or its whole range.
function windows(set, nvs = [look.nv]) {
  look.scans = nvs.flatMap(nv => nv.volumes.filter(v => ![128, 2304].includes(v.hdr.datatypeCode))
    .map(volume => ({nv, volume, own: [volume.cal_min, volume.cal_max], ct: set.modalities.some(m => /^(cb)?ct$/.test(m)) && volume.global_min < -200})));
  const choice = pick("look-window"), ct = look.scans.some(scan => scan.ct);
  for (const option of choice.options) option.hidden = !ct && option.value.includes(",");
  if (choice.selectedOptions[0].hidden) choice.value = "";
  pick("look-windowing").hidden = !look.scans.length;
  windowed();
}
// The images on screen in the contrast chosen, or in the one NiiVue gives each.
function windowed() {
  const {value} = pick("look-window");
  for (const {volume, own, ct} of look.scans ?? []) [volume.cal_min, volume.cal_max] = value === "whole" ? [volume.global_min, volume.global_max] : ct && value ? value.split(",").map(Number) : own;
  for (const nv of new Set(look.scans?.map(scan => scan.nv))) nv.updateGLVolume();
}

const scattered = v => 1 + (v * 97) % 255;  // a label's place in the colors, far from its neighbors'

// What is on screen, in words: the images the slider goes between, whose outlines are drawn, and what the scores are of.
function viewWords() {
  const panes = inSight(), maps = outlined(), {images, outlines} = WORDS[SETS[look.dataset].task], choice = pick("look-structure"), all = choice.value === "all";
  if (!panes.length) return;
  pick("look-base").textContent = images[0];
  pick("look-shown").textContent = images[look.panes.indexOf(panes.at(-1))];
  const drawn = ["fixed", "moving"].filter(side => maps.some(map => map.side === side)), what = maps.every(map => map.points) ? "landmarks" : all ? "structures" : esc(choice.selectedOptions[0].text);
  pick("look-key").innerHTML = drawn.map(side => `<span><i style="background:${COLORS[side]}"></i>${what} of ${outlines[side === "fixed" ? 0 : 1]}</span>`).join("")
    + (drawn.length > 1 ? `<span><i style="background:#fff"></i>where the two meet</span>` : "")
    + [!look.panes.some(pane => pane?.maps.length) && "No annotation to draw for this dataset.", look.region && "The region this dataset does not score is left out.", look.empty && "The result is empty: nothing was found on this image.",
       look.uncounted?.length && `Not scored, one side having none: ${series(look.uncounted.map(v => esc(structureName(v))))}.`,
       drawn.length && !all && pick("look-row").querySelector("b") && "The scores are the means over every structure."].filter(Boolean).map(line => `<span>${line}</span>`).join("");
}

// `then`: what the viewer does with the case, show it unless told.
function openViewer(dataset, pair, method = "identity", then = show, at = null) {
  const set = SETS[dataset], changed = look.dataset !== dataset, drawing = look.direct, under = location.hash.replace(/\/view\/.*$/, "");  // the page under the dialog, given back when it closes
  look.dataset = dataset;
  look.at = at;
  look.direct = then !== show;
  look.index = Math.max(0, set.cases.findIndex(c => slug(c) === slug(pair ?? "")));  // named as a link or as an address names it
  if (!pick("look-dataset").options.length)
    pick("look-dataset").innerHTML = ORDER.map(d => `<option value="${esc(d)}">${esc(SETS[d].title)}</option>`).join("");
  pick("look-dataset").value = dataset;
  const about = `${set.anatomy.join(" ")} ${set.title}`.toLowerCase();  // the CT window a dataset opens in, that of its picture (thumbs.py)
  if (changed) pick("look-blend").value = 0.5;
  if (look.task !== set.task) pick(`look-${look.way = set.task === "synthesis" ? "curtain" : "overlay"}`).checked = true;  // two images to align, or one to compare with the other
  look.task = set.task;
  if (changed) pick("look-window").value = /\b(ears?|labyrinth|temporal bone|tooth|teeth|dental|implants?)\b/.test(about) ? "-400,1600" : /\b(lungs?|thorax|chest)\b/.test(about) ? "-1000,250" : set.modalities.includes("cbct") ? "" : "-175,275";  // a CBCT's numbers are its scanner's own
  const methods = [...new Set(set.board.map(l => l.method))].filter(m => m !== "identity")
    .concat(Object.entries(set.prompted ?? {}).flatMap(([protocol, lines]) => [...new Set(lines.map(l => `${l.method}~${protocol}`))]));
  const others = set.applicable.filter(m => !methods.includes(m) && runsOn(dataset, m));  // nothing kept of them: run in the page
  pick("look-method").innerHTML = `<option value="identity">${esc(title("identity", dataset))}</option>`
    + methods.map(m => `<option value="${esc(m)}">${esc(choiceTitle(m))}</option>`).join("")
    + (others.length ? `<optgroup label="Not on this leaderboard">${others.map(m => `<option value="${esc(m)}">${esc(title(m))}</option>`).join("")}</optgroup>` : "");
  pick("look-method").value = [...methods, ...others].find(m => methodSlug(m) === methodSlug(method)) ?? "identity";  // named as a link or as an address names it
  if (!pick("look").open) {
    look.origin = under;
    look.pushed = !look.direct && look.origin === location.hash;  // from a page: Back closes the viewer on it. A drawing has no address of its own
    if (look.pushed) history.pushState(null, "", location.hash || "#/");
    pick("look").showModal();
  } else if (drawing && !look.direct) {  // Back to a case's address, over a drawing
    penned(false);
    look.origin = under;
  }
  then();
}

// One pair on, into the neighboring dataset at either end.
function step(by) {
  const set = SETS[look.dataset], to = look.index + by;
  if (to >= 0 && to < set.cases.length) { look.at = null; look.index = to; return show(); }
  const next = ORDER[ORDER.indexOf(look.dataset) + by];
  if (next) openViewer(next, SETS[next].cases[by > 0 ? 0 : SETS[next].cases.length - 1], pick("look-method").value);
}

// KonfAI Edge's block (its npm package, served here: VENDOR), loaded once a run box offers to run in the browser.
let edgeLoaded = null;  // forgotten when it fails: the next box or the next press tries again
const loaded = () => edgeLoaded ??= import("/npm/-fideus-labs/konfai-edge-0.1.1/js/konfai-elements.js").then(watched).catch(error => { edgeLoaded = null; throw error; });
async function edge(box) {
  if (!box.querySelector("konfai-app")) return;  // a browser that cannot run it
  weigh(box).catch(() => {});  // a word less
  await loaded();
  const app = box.querySelector("konfai-app:not([data-formats])"), {drops} = await import("/npm/-fideus-labs/konfai-edge-0.1.1/js/konfai-elements.js");
  if (!app) return;
  saveAs(app);
  drops(box, files => app.take(files));  // anywhere in the box
}
// What follows a run: its result scored, or saved in the format the reader picks. KonfAI writes it again in this tab, what
// the page shows stays as it is. An OME-Zarr store is a folder, which the reader chooses.
function saveAs(app) {
  const row = document.createElement("div"), kind = ext => ext === "ome.zarr" ? "omezarr" : ext;
  const write = async ext => {
    const {outputs, files} = app.ran.inference, {call} = await import("/npm/-fideus-labs/konfai-edge-0.1.1/js/konfai-elements.js"), folder = ext === "ome.zarr" ? await showDirectoryPicker({mode: "readwrite"}) : null;
    row.lastChild.textContent = "Writing...";
    for (const path of Object.values(outputs).flat()) {
      const at = path.split("/").slice(5).join("/"), [name, stem, had] = /([^/]+?)\.(mha|nii|nii\.gz|nrrd|ome\.zarr)$/.exec(at) ?? [];
      if (!name) continue;  // a transform has one format
      const of = Object.values(outputs).some(all => all.length > 1) ? `${at.split("/").at(-2)}_` : "";  // several images: the case in each name
      let made = Object.fromEntries(Object.entries(files).filter(([file]) => file === at || file.startsWith(`${at}/`)).map(([file, blob]) => [`Dataset/P000/${file.slice(at.length - name.length)}`, blob]));
      const groups = {[stem]: {groups_dest: {[stem]: {transforms: {Write: {dataset: `./Saved:${kind(ext)}`}}}}}};
      const config = {Transformer: {Dataset: {dataset_filenames: [`./Dataset:${kind(had)}`], groups_src: groups}}};
      if (had !== ext) made = (await call("workflow", {files: {...made, "Transform.yml": new Blob([JSON.stringify(config)])}, config: "Transform.yml", models: []})).files;
      made = Object.fromEntries(Object.entries(made).filter(([file]) => /^(Dataset|Saved)\/P000\//.test(file)).map(([file, blob]) => [of + file.split("/").slice(2).join("/"), blob]));
      if (folder) await (await import("/npm/-fideus-labs/konfai-edge-0.1.1/js/folder.js")).saved(folder, made);
      else {
        const link = Object.assign(document.createElement("a"), {download: `${of}${stem}.${ext}`, href: URL.createObjectURL(made[`${of}${stem}.${ext}`])});
        link.click();
        setTimeout(URL.revokeObjectURL, 60000, link.href);
      }
    }
    row.lastChild.textContent = "";
  };
  app.dataset.formats = "";
  [row.className, row.hidden, row.style.alignItems] = ["tabs", true, "center"];
  const box = app.closest(".run");
  row.innerHTML = `<button type="button" data-score style="font-weight: 600; border-color: currentColor">Score this result</button><small>Save as</small>${["mha", "nii.gz", ...window.showDirectoryPicker ? ["ome.zarr"] : []].map(ext => `<button type="button" data-ext="${ext}">.${ext}</button>`).join("")}<small role="status"></small>`;
  row.onclick = async ({target}) => {
    const {ext} = target.dataset;
    if ("score" in target.dataset) {
      scoring(app, true);
      target.hidden = true;
      return app.evaluation.scrollIntoView({block: "center", behavior: "smooth"});
    }
    if (!ext) return;
    row.inert = true;
    await write(ext).catch(error => { row.lastChild.textContent = error.name === "AbortError" ? "" : error.message; });
    row.inert = false;
  };
  app.saving.after(row);
  app.saving.textContent = "All files";
  row.lastChild.before(app.saving);
  new MutationObserver(() => { row.hidden = !app.ran; row.firstChild.hidden = app.hasAttribute("prompts") || app.getAttribute("chain") !== "inference"; }).observe(app.saving, {attributes: true});  // set with each result
}
// What the page downloads to run the app, said before an image is given: its graph and its models.
async function weigh(box) {
  const [repository, app] = box.querySelector("konfai-app").getAttribute("ref").split(/[:#]/);
  const files = await (await fetch(`${HUB}/api/models/${repository}/tree/main/${app}`)).json();
  const bytes = files.reduce((sum, {path, size}) => sum + (/\/model\.onnx(\.data)?$|\.safetensors$/.test(path) ? size : 0), 0);
  if (bytes > 1e6) box.querySelector("[data-edge-line]").textContent = `${bytes < 1e9 ? `${Math.round(bytes / 1e6)} MB` : `${(bytes / 1e9).toFixed(1)} GB`} of models, downloaded once.`;
}
// The runs under way, at the bottom right of every page: Open brings a run's box back.
async function watched() {
  await import("/npm/-fideus-labs/konfai-edge-0.1.1/js/konfai-jobs.js");
  const jobs = document.createElement("konfai-jobs");
  jobs.addEventListener("open", event => {
    const box = event.detail.element.closest(".run");
    if (!box) return;  // a model a ground truth is corrected with (retouch.js)
    const {method, config} = box.dataset;
    event.preventDefault();
    inWindow(method, config);
  });
  document.body.append(jobs);
}
// A volume read by the viewer as a NIfTI File, as the engine takes it.
const asFile = (image, name) => new File([nifti(image)], name);
const HELD = 2 ** 27;  // the pixels a page holds of an image: a CT of 512 x 512 x 300 fits

function wireViewer() {
  pick("look-method").onchange = () => { look.after = true; show(); };
  pick("look-truth").onchange = pick("look-structure").onchange = () => { viewWords(); compose(); slices(); };
  pick("look-window").onchange = () => windowed();
  pick("look-plane").onchange = () => { for (const nv of look.panes.length ? look.panes.flatMap(pane => pane?.nv ?? []) : look.nv ? [look.nv] : []) sliced(nv, false); slices(); };
  pick("look-times").onchange = () => { look.after = pick("look-after").checked; arrange(); };
  pick("look-ways").onchange = event => { look.way = event.target.value; arrange(); };
  pick("look-more").onclick = ({currentTarget: more}) => more.setAttribute("aria-expanded", more.ariaExpanded !== "true");
  pick("look-through").oninput = ({target}) => { look.nv.scene.crosshairPos[2 - pick("look-plane").lastElementChild.value] = (target.value - 0.5) / target.max; compose(); };
  const rail = pick("look-rail"), images = pick("look-images");
  rail.onpointerdown = event => rail.setPointerCapture(event.pointerId);
  rail.onpointermove = event => { if (!rail.hasPointerCapture(event.pointerId)) return; const {left, width} = images.getBoundingClientRect(); pick("look-blend").value = (event.clientX - left) / width; compose(); };
  pick("look-save").onclick = saveView;
  pick("look-run").onclick = () => runOn(look.dataset, SETS[look.dataset].cases[look.index], chosen(pick("look-method").value).method);
  pick("look-correct").onclick = event => {  // drawn on here, or its page's form for what is not drawn (landmarks)
    const [kind] = drawable(look.dataset);
    event.preventDefault();
    kind ? retouch(kind) : leaveTo(pick("look-correct").hash);
  };
  pick("look-blend").oninput = event => look.panes.length ? compose() : look.nv?.volumes.length > 1 && look.nv.setOpacity(1, Number(event.target.value));  // drawn on, over the source image
  pick("look-prev").onclick = () => step(-1);
  pick("look-next").onclick = () => step(1);
  pick("look-dataset").onchange = event => openViewer(event.target.value, SETS[event.target.value].cases[0]);
  images.onkeydown = event => { const by = {ArrowUp: 1, ArrowDown: -1}[event.key]; if (by && look.nv) { event.preventDefault(); look.nv.moveCrosshairInVox(...[[0, 0, by], [0, by, 0], [by, 0, 0]][pick("look-plane").lastElementChild.value % 3]); } };
  pick("look").onclose = () => {
    if (look.pushed && location.hash.includes("/view/")) return history.back();
    history.replaceState(null, "", look.origin || "#/");  // the router does not hear of an address given back
    if (due) route();
  };
  wireRetouch();
}
