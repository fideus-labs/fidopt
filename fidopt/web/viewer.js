// The viewer: a case's image and, over it, what a method made of it: the moving image as its field left it, its
// segmentation, its synthetic image; with the annotations the case is checked against. One NiiVue instance for the
// page, in a dialog.
// shown: which call of show() is the latest
const look = {dataset: null, index: 0, nv: null, origin: "", shown: 0};
const pick = id => document.getElementById(id);
// The ground truth in green, a result in magenta, where they agree in white: told apart by a color-blind reader too.
const COLORS = {fixed: ["truth", "#2ecc71"], moving: ["result", "#e04fd8"], both: ["both", "#ffffff"]};
const PHONE = globalThis.matchMedia?.("(max-width: 640px)").matches;

// NiiVue itself, once: it draws, and reads the files a reader gives.
const library = async () => window.niivue || new Promise((resolve, reject) => {
  const src = "/npm/-niivue/niivue-0.69.0/dist/niivue.umd.js", element = Object.assign(document.createElement("script"), {src, onload: resolve});
  element.onerror = () => reject(new Error("could not load " + src));
  document.head.appendChild(element);
});
// A NiiVue on a canvas, its three planes in a row: the case viewer's and a run box's.
async function planes(canvas) {
  await library();
  const nv = new niivue.Niivue({backColor: [0.03, 0.045, 0.06, 1], show3Dcrosshair: false, isColorbar: false, isRadiologicalConvention: true,  // the patient's left on the right, as radiologists read
                                crosshairWidth: 0.5, multiplanarShowRender: 0, multiplanarLayout: PHONE ? 2 : 3});  // the planes in a row, two by two on a phone
  await nv.attachToCanvas(canvas);
  const rgb = hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16)), ramp = (name, colors) => { const stops = [[0, "#000000"], ...colors], [R, G, B] = [0, 1, 2].map(c => stops.map(([, hex]) => rgb(hex)[c]));
    nv.addColormap(name, {R, G, B, A: stops.map(([at]) => at && 255), I: stops.map(([at]) => at)}); };  // nothing under the threshold
  for (const [name, hex] of Object.values(COLORS)) ramp(name, [[1, hex], [255, hex]]);
  ramp("compared", [[1, 0], [100, 0], [101, 1], [200, 1], [201, 2], [255, 2]].map(([at, k]) => [at, Object.values(COLORS)[k][1]]));  // 1, 2, 3: truth alone, result alone, both
  nv.setSliceType(nv.sliceTypeMultiplanar);
  return nv;
}
async function engine() {  // not named niivue: that is the library's global
  look.made ??= planes(pick("look-canvas")).then(nv => look.nv = nv);  // one, however many ask while it loads
  return look.made.catch(error => { look.made = null; throw error; });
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
  const set = SETS[dataset], from = set.from, task = set.task;
  if (from) {
    const [name, side] = from.images ? [pair.slice(0, pair.lastIndexOf("/")), pair.slice(pair.lastIndexOf("/") + 1)] : [pair, from.source];
    const root = `${from.dataset}/test/${name}/`, extra = from.labels ? `_${from.labels}` : "";
    return from.images ? {base: `${root}${side}.ome.zarr`, labels_fixed: `${root}truth/${side}_labels${extra}.ome.zarr`, ignore: set.ignore && `${root}truth/${side}_ignore.ome.zarr`}
                       : {base: `${root}${from.target}.ome.zarr`, moving: `${root}${from.source}.ome.zarr`, mask: `${root}${from.source}_mask.ome.zarr`};
  }
  const root = `${dataset}/test/${pair}/`;
  if (task === "segmentation") return {base: `${root}image.ome.zarr`, labels_fixed: `${root}truth/labels.ome.zarr`, ignore: set.ignore && `${root}truth/ignore.ome.zarr`};
  if (task === "synthesis") return {base: `${root}truth/target.ome.zarr`, moving: `${root}image.ome.zarr`, mask: `${root}mask.ome.zarr`};
  return {base: `${root}fixed.ome.zarr`, moving: `${root}moving.ome.zarr`, labels_fixed: `${root}truth/fixed_labels.ome.zarr`,
          labels_moving: `${root}truth/moving_labels.ome.zarr`, points_fixed: `${root}truth/fixed_landmarks.csv`,
          points_moving: `${root}truth/moving_landmarks.csv`};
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
    return {group, ms, axes, spatial, levels, voxels: shapes[0].reduce((a, b) => a * b, 1)};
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

// The volumes NiiVue loads for a case, read live, every file at once, each at the level of a stage: [base, over?,
// label maps, landmarks], with what each shows, the levels read and whether a finer reading is to come; {same: true}
// when every level is the one the former stage drew (``drawn``). The first stage also asks for the finest levels at
// once, while the coarser ones are read and drawn: the bandwidth, not the stages one after the other, sets when the
// full resolution is on screen.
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
    ...sides.map(side => files[`points_${side}`] ? fetch(hf.corpus + files[`points_${side}`]).then(reply => reply.ok ? reply.text() : null) : null)]);
  if (!base) return null;
  const levels = [base, moving, fixedLabels, movingLabels, result].map(image => image?.level ?? "").join();
  if (levels === drawn) return {same: true, levels};
  const out = {base: niftiUrl(base, "base.nii"), over: null, labels: [], points: [], result: !before, levels,
               moved: movingLabels && distinct(movingLabels.data), refine: [base, moving, fixedLabels, movingLabels, result].some(image => image?.refinable)};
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

// The values a label map holds: a run of one value is looked at once, for the millions of voxels of a map.
function distinct(values) {
  const found = new Set();
  let last;
  for (let i = 0; i < values.length; i++) if (values[i] !== last) found.add(last = values[i]);
  return found;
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
  pick("look-correct").href = `#/dataset/${dataset}/truth/${slug(pair)}`;
  history.replaceState(null, "", viewLink(dataset, pair, wanted));
  // the case read live from Hugging Face, and a method's field from fidopt-results when that row has one
  const before = wanted === "identity", on = pick("look-truth").checked;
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
    viewWords();  // they speak of the scores
  });
  if (!before) await scored;
  if (turn !== look.shown || !pick("look").open) return;  // closed meanwhile: nothing to read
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
      pick("look-note").textContent = !before && !volumes.result ? `${lost ? "The image of this result could not be looked up" : "No image of this result was kept"}: what you see is the case and its ground truth.`
        : refining ? "A coarser view; the full resolution is on its way." : "";
      await draw(set, volumes, words, wanted, before, volumes.has.labels || volumes.has.points, turn, stage > 0);
      if (!refining || turn !== look.shown) return;
      drawn = volumes.levels;
    }
  } catch (error) {
    if (turn !== look.shown) return;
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
    ...labels.map(([side, v]) => ({...v, colormap: COLORS[side][0], cal_min: 0.5, cal_max: 1, opacity: 0.45})),
    ...points.map(([side, v]) => ({...v, colormap: COLORS[side][0], cal_min: 0.5, cal_max: 1, opacity: 1})),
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
  const held = look.labels.map(volume => distinct(volume.values)), [ours, theirs] = held;
  look.uncounted = theirs ? uncounted(set, ours, volumes.moved ?? theirs, !before && lineIn(look.dataset, method)?.structures) : new Set();
  look.region = volumes.region;
  const present = [...new Set(held.flatMap(values => [...values]))].filter(Boolean).sort((a, b) => a - b);
  const names = typeof set.truth.labels === "object" ? set.truth.labels : {};
  const choice = pick("look-structure"), keep = choice.value;
  choice.innerHTML = `<option value="all">all</option>` + (labels.length > 1 ? `<option value="differences">differences</option>` : "") + present.map(k => `<option value="${k}">${k}${names[k] ? " " + esc(names[k]) : ""}</option>`).join("");
  choice.value = [...choice.options].some(option => option.value === keep) ? keep : "all";
  pick("look-pick").hidden = choice.options.length < 3;
  pick("look-key").innerHTML = (points.length ? points  // the landmarks' colors; the label maps' are said by the view (structure)
      .map(([side]) => `<span><i style="background:${COLORS[side][1]}"></i>landmarks of ${esc(side === "fixed" ? words.truth : before ? words.other : words.carried(method))}</span>`).join("") : "")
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

const scattered = v => 1 + (v * 97) % 255;  // a label's place in the colors, far from its neighbors'
// A label map's structures, each in its own color, and the names of those colors: [value, name] of each.
const paint = (volume, value, colormap, top, opacity) => {
  for (let i = 0; i < volume.values.length; i++) volume.img[i] = value(i);
  Object.assign(volume, {colormap, cal_min: 0.5, cal_max: top, opacity});
};
const painted = (volume, opacity) => paint(volume, i => volume.values[i] ? scattered(volume.values[i]) : 0, "nih", 256, opacity);
const colors = (nv, named) => { const lut = nv.colormap("nih"), at = v => 4 * Math.round((scattered(v) - 0.5) / 255.5 * 255);
  return named.map(([v, name]) => `<span><i style="background:rgb(${lut.slice(at(v), at(v) + 3).join(" ")})"></i>${esc(name)}</span>`).join(" "); };
// The label maps on screen. One structure: the first map's alone in green, the second's alone in magenta, white where they agree.
// All of them: each structure in its own color, the second map's when there are two (a method's, not the ground truth's).
// The differences: the voxels where the two maps disagree, of the structures Dice counts.
function structure() {
  const k = pick("look-structure").value, [a, b] = look.labels || [];
  if (!a) return;
  if (k === "differences") {
    const counted = v => look.uncounted.has(v) ? 0 : v;
    paint(a, i => counted(a.values[i]) !== counted(b.values[i]) ? 1 : 0, COLORS.moving[0], 1, 0.6);
    paint(b, () => 0, COLORS.moving[0], 1, 0);
  } else if (k !== "all") {
    paint(a, i => (a.values[i] === Number(k)) + 2 * (b?.values[i] === Number(k)), "compared", 3, 0.5);
    if (b) paint(b, () => 0, COLORS.moving[0], 1, 0);
  } else {
    if (b) paint(a, () => 0, COLORS.fixed[0], 1, 0);
    painted(b ?? a, 0.4);
  }
  look.nv.updateGLVolume();
  viewWords();
}
// What the label maps on screen show, in words, and what the scores beside them are, once these are there.
function viewWords() {
  const choice = pick("look-structure"), k = choice.value, [a, b] = look.labels || [], [first, second] = look.words || [];
  if (!a) return;
  const named = [...choice.options].filter(o => o.value > 0).map(o => [Number(o.value), o.text]);
  const left = [...look.uncounted].map(v => esc((SETS[look.dataset].truth.labels?.[v] ?? `structure ${v}`).replaceAll("_", " ")));
  pick("look-mode").innerHTML = (look.region ? "The region this dataset does not score is left out. " : "")
    + (k === "differences" ? "In magenta, the voxels where the two label maps disagree." + (left.length ? ` Not counted, one side having none: ${series(left)}.` : "")
    : k !== "all" ? `Structure ${esc(choice.selectedOptions[0].text)}: ${b ? `white where both have it, green only ${first}, magenta only ${esc(second)}` : `in green, from ${first}`}.${pick("look-row").querySelector("b") ? " The scores are the means over every structure." : ""}`
    : `Each structure in its own color, from ${esc(second ?? first)}${named.length > 24 ? "." : `: ${colors(look.nv, named)}`}`);
}

function openViewer(dataset, pair, method = "identity") {
  const set = SETS[dataset], changed = look.dataset !== dataset;
  look.dataset = dataset;
  look.index = Math.max(0, set.cases.findIndex(c => slug(c) === slug(pair ?? "")));  // named as a link or as an address names it
  if (!pick("look-dataset").options.length)
    pick("look-dataset").innerHTML = ORDER.map(d => `<option value="${esc(d)}">${esc(SETS[d].title)}</option>`).join("");
  pick("look-dataset").value = dataset;
  const about = `${set.anatomy.join(" ")} ${set.title}`.toLowerCase();  // the CT window a dataset opens in, that of its picture (thumbs.py)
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

// One pair on, into the neighboring dataset at either end.
function step(by) {
  const set = SETS[look.dataset], to = look.index + by;
  if (to >= 0 && to < set.cases.length) { look.index = to; return show(); }
  const next = ORDER[ORDER.indexOf(look.dataset) + by];
  if (next) openViewer(next, SETS[next].cases[by > 0 ? 0 : SETS[next].cases.length - 1], pick("look-method").value);
}

// KonfAI Edge's block (its npm package, served here: VENDOR), loaded once a run box offers to run in the browser.
let edgeLoaded = null;  // forgotten when it fails: the next box or the next press tries again
const loaded = () => edgeLoaded ??= import("/npm/-fideus-labs/konfai-edge-0.1.0/js/konfai-elements.js").then(watched).catch(error => { edgeLoaded = null; throw error; });
async function edge(box) {
  if (!box.querySelector("konfai-app")) return;  // a browser that cannot run it
  weigh(box).catch(() => {});  // a word less
  // a case given is run; the block says itself what stopped a run
  box.querySelector("konfai-app").addEventListener("case", ({target}) => {
    delete target.dataset.asked;
    if (target.scoring) {  // a synthesis: scored as edgeCase says, until the reader gives another reference
      target.evaluation.app = target.scoring;
      target.evaluation.addEventListener("inputs", () => { target.evaluation.app = undefined; }, {once: true});
    }
    target.run().catch(() => {});
  });
  await loaded();
  if (!box.querySelector("konfai-app[data-formats]")) saveAs(box.querySelector("konfai-app"));
}
// The app's images saved in the format the reader picks: KonfAI writes them again in this tab, what the page shows stays
// as it is. An OME-Zarr store is a folder, which the reader chooses.
function saveAs(app) {
  const row = document.createElement("div"), kind = ext => ext === "ome.zarr" ? "omezarr" : ext;
  const write = async ext => {
    const {outputs, files} = app.ran.inference, {call} = await import("/npm/-fideus-labs/konfai-edge-0.1.0/js/konfai-elements.js"), folder = ext === "ome.zarr" ? await showDirectoryPicker({mode: "readwrite"}) : null;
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
      if (folder) await (await import("/npm/-fideus-labs/konfai-edge-0.1.0/js/folder.js")).saved(folder, made);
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
  row.innerHTML = `<small>Save as</small>${["mha", "nii.gz", ...window.showDirectoryPicker ? ["ome.zarr"] : []].map(ext => `<button type="button" data-ext="${ext}">.${ext}</button>`).join("")}<small role="status"></small>`;
  row.onclick = async ({target: {dataset: {ext}}}) => {
    if (!ext) return;
    row.inert = true;
    await write(ext).catch(error => { row.lastChild.textContent = error.name === "AbortError" ? "" : error.message; });
    row.inert = false;
  };
  app.saving.after(row);
  new MutationObserver(() => { row.hidden = !app.ran; }).observe(app.saving, {attributes: true});  // set with each result
}
// What the page downloads to run the app, said before an image is given: its graph and its models.
async function weigh(box) {
  const [repository, app] = box.querySelector("konfai-app").getAttribute("ref").split(/[:#]/);
  const files = await (await fetch(`${HUB}/api/models/${repository}/tree/main/${app}`)).json();
  const bytes = files.reduce((sum, {path, size}) => sum + (/\/model\.onnx(\.data)?$|\.safetensors$/.test(path) ? size : 0), 0);
  if (bytes > 1e6) box.querySelector("[data-edge-weight]").textContent = ` The app's models, ${bytes < 1e9 ? `${Math.round(bytes / 1e6)} MB` : `${(bytes / 1e9).toFixed(1)} GB`}, are downloaded once, then kept by this browser.`;
}
// The runs under way, at the bottom right of every page: Open brings a run's box back.
async function watched() {
  await import("/npm/-fideus-labs/konfai-edge-0.1.0/js/konfai-jobs.js");
  const jobs = document.createElement("konfai-jobs");
  jobs.addEventListener("open", event => {
    const {method, config, way} = event.detail.element.closest(".run").dataset;
    event.preventDefault();
    inWindow(method, config, way);
  });
  document.body.append(jobs);
}
// A volume read by the viewer as a NIfTI File, as the engine takes it.
const asFile = (image, name) => new File([nifti(image)], name);
// A case of the dataset given to the block, every channel at the resolution it is stored in (coarser past what a page
// holds), and its truth for the evaluation: the target image of a synthesis, the labels of a segmentation on the
// image's grid, each structure the app writes under its value in the app, the others left out, and the region scored.
const HELD = 2 ** 27;  // a CT of 512 x 512 x 300 fits
async function edgeCase(button) {
  const box = button.closest(".edge"), dataset = button.dataset.edgeCase, set = SETS[dataset], pair = set.cases[0], line = box.querySelector("[data-edge-line]");
  const files = caseFiles(dataset, pair), {corpus} = HF(dataset);
  line.textContent = `Reading case ${pair} from Hugging Face...`;
  const large = (await Promise.all([files.base, files.moving].filter(Boolean).map(path => pyramid(corpus, path)))).some(p => p?.voxels > HELD);
  const read = path => path ? readStore(corpus, path, null, large ? undefined : WHOLE) : null;
  let [image, moving, labels, ignored, mask] = await Promise.all([read(files.base), read(files.moving), read(set.task === "segmentation" && files.labels_fixed), read(files.ignore), read(files.mask)]);
  if (!image || files.moving && !moving) throw Error("This case is not on Hugging Face.");
  let scored = "";
  if (labels) {
    const to = set.matched?.[base(box.closest(".run").dataset.config)] ?? {};  // structures.match, at the site's build
    const known = Object.keys(to).length, all = structuresOf(dataset).length;
    if (known && known < all) scored = `, scored on the ${known} of its ${all} structures the app knows`;  // the boards count the others as missed
    labels = {...labels, data: Int32Array.from(labels.data, v => to[v] ?? 0)};  // a copy: the viewer keeps the store it read; an app's values pass 255
  }
  const inputs = set.task === "registration" ? [asFile(image, "fixed.nii"), asFile(moving, "moving.nii")] : [asFile(set.task === "synthesis" ? moving : image, "image.nii")];
  const truth = set.task === "synthesis" ? image : labels && await onGrid(image, labels, true), level = Math.max(image.level, moving?.level ?? 0);
  let region = truth && (ignored ?? mask) && await onGrid(image, ignored ?? mask, true);  // where it is scored, as evaluation's stage_segmentation and stage_synthesis do
  if (set.task === "synthesis" && !region) scored = ", scored on the whole image";
  if (ignored && region) region = {...region, data: region.data.map(v => v ? 0 : 1)};
  // a synthesis is scored slice by slice: a whole body's scores take minutes
  if (set.task === "synthesis" && truth.dims[2] > 256) scored += ". The result comes first, its scores take several minutes";
  await loaded();  // the case may be read before the block is
  const block = box.querySelector("konfai-app");
  if (set.task === "synthesis") {  // PSNR and SSIM on the dataset's range (evaluation/synthesis.yml): the app's evaluation, given it
    const [repository, app] = block.getAttribute("ref").split(/[:#]/);
    const [about, evaluation] = await Promise.all(["app.json", "Evaluation.yml"].map(async name => {
      const answer = await fetch(`${HUB}/${repository}/resolve/main/${app}/${name}`);
      if (!answer.ok) throw Error(`Hugging Face does not give ${app}'s ${name}.`);
      return answer.text();
    }));
    const ranged = evaluation.replace(/dynamic_range: .*/g, `dynamic_range: ${set.truth.dynamic_range ?? "None"}`);
    block.scoring = {name: app, files: {"app.json": new File([about], "app.json"), "Evaluation.yml": new File([ranged], "Evaluation.yml")}};
  }
  block.case = {inputs, references: [truth && asFile(truth, "truth.nii"), region && asFile(region, "scored.nii")].filter(Boolean), name: `${set.title}, case ${pair}`};
  line.textContent = `${set.title}, case ${pair}${level ? `, at 1/${2 ** level} of its resolution` : ""}${scored}`;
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
  pick("look").onclose = () => { history.replaceState(null, "", look.origin || "#/"); if (due) route(); };  // the router does not hear of an address given back
}
