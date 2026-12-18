// SPDX-License-Identifier: Apache-2.0
// The engine's worker: the module loaded once, on the tab's WebGPU, every element's runs one after the other. A call
// is `{ id, call, ...arguments }`; a file is a File, a URL or a path of the engine's own (an earlier run's output). The
// Files are served to the engine as they are (`serve`), read by the windows a run asks for; the engine reads the rest.
import init, * as edge from "../pkg/konfai_edge_web.js";
import build from "../pkg/build.js";

/** `work`, its time kept under `name` in the worker's performance timeline. */
async function timed(name, work) {
  const start = performance.now();
  try { return await work(); } finally { performance.measure(name, { start }); }
}

/** The engine's downloads said as they come, a line per percent, on the log of the call they serve: a file of a MiB or
 * more whose size its server tells. */
const fetched = self.fetch.bind(self);
self.fetch = async (...args) => {
  const reply = await fetched(...args), total = Number(reply.headers.get("content-length"));
  if (!reply.body || !(total >= 2 ** 20)) return reply;
  const name = decodeURIComponent(new URL(reply.url).pathname.split("/").pop()), mib = (bytes) => Math.round(bytes / 2 ** 20);
  let loaded = 0, said = -1;
  const counted = reply.body.pipeThrough(new TransformStream({ transform(chunk, stream) {
    loaded += chunk.length;
    const percent = Math.floor((100 * loaded) / total);
    if (percent !== said) postMessage({ log: `Downloading ${name}: ${mib(loaded)} of ${mib(total)} MiB, ${(said = percent)}%`, progress: true });
    stream.enqueue(chunk);
  } }));
  return new Response(counted, { status: reply.status, statusText: reply.statusText, headers: reply.headers });
};

const ready = (async () => {
  const wasm = await fetch(new URL("../pkg/konfai_edge_web_bg.wasm.gz", import.meta.url));
  if (!wasm.ok) throw new Error(`the engine could not be fetched: ${wasm.status}`);
  const inflated = wasm.body.pipeThrough(new DecompressionStream("gzip"));
  const module = new Response(inflated, { headers: { "Content-Type": "application/wasm" } });
  await timed("load the engine", () => init({ module_or_path: module }));
  // without a WebGPU adapter the runs take the processor, slower: said on the log of the first call
  if (!await timed("start WebGPU", () => edge.initWebgpu(build))) postMessage({ log: "This browser gives no WebGPU adapter: the model runs on the processor, slower. A browser with WebGPU (Chrome or Edge on Windows, macOS or ChromeOS) runs it on the graphics card.", progress: false });
  edge.shipExtensions(new URL("../pkg/extensions", import.meta.url).href);
  edge.setLog((line, progress) => postMessage(progress === null ? { panic: line } : { log: line, progress }));
  await runInOwnDirectory();
})();

/** The runs' files below the page's directory of the origin's private file system (this worker's name), which the page
 * holds under a Web Lock: what an engine given up wrote there is this one's. A directory whose page is gone (its lock
 * free) is removed, as another build's kernels (`initWebgpu`) are. */
async function runInOwnDirectory() {
  const root = await navigator.storage.getDirectory();
  for await (const entry of root.keys()) {
    if (entry.startsWith("cubecl-konfai-edge-") && !entry.includes(build)) root.removeEntry(entry).catch(() => {});
    if (!entry.startsWith("konfai-edge-") || entry === name) continue;
    navigator.locks.request(entry, { ifAvailable: true }, (lock) => lock && root.removeEntry(entry, { recursive: true }));
  }
  const own = await root.getDirectoryHandle(name, { create: true });
  edge.runIn(own);
  const held = async (directory, path) => {
    for await (const [entry, handle] of directory.entries()) {
      if (handle.kind === "directory") await held(handle, `${path}/${entry}`);
      else await edge.place(`${path}/${entry}`, await handle.getFile());
    }
  };
  await held(own, "file://");
}

// every Blob given, by its path in `page://`: `serve` replaces a scheme whole, so the scheme holds them all
const blobs = new Map();
let calls = Promise.resolve();

/** The engine's name of `file`: a File served as `page://<at>/<name>`, a URL or a path as it is. */
function located(file, at) {
  if (typeof file === "string") return file;
  if (!(file instanceof File)) throw new TypeError("a file is a File, its format in its name, or a URL");
  blobs.set(`${at}/${file.name}`, file);
  return `page://${at}/${file.name}`;
}

/** The files given by the app's keys, as the engine's JSON. */
const keyed = (given, at) => JSON.stringify(Object.fromEntries(Object.entries(given).map(([key, files], index) =>
  [key, files.map((file, one) => located(file, `${at}/${index}/${one}`))])));

const served = () => edge.serve("page", [...blobs.keys()], [...blobs.values()]);

/** The engine's ref of `app`: a Hub ref as it is, or a folder of Files (`{ name, files: { "app.json": File } }`),
 * `#preset` after its name to run one of the app's presets, as after a Hub ref; `needs` holds the folders of the apps
 * its app.json needs. */
function appRef(app) {
  if (typeof app === "string") return app;
  for (const [name, file] of Object.entries(app.files)) blobs.set(`apps/${app.name.split("#")[0]}/${name}`, file);
  app.needs?.forEach(appRef);
  return `page://apps/${app.name}`;
}

/** The files below `root` but `given`'s, as Blobs keyed by their path under it. */
function written(root, given = {}) {
  const files = {};
  const walk = (path, prefix) => {
    const names = edge.list(path);
    if (!names.length && prefix && !(prefix in given)) files[prefix] = edge.fileAt(path);
    for (const name of names) walk(`${path}/${name}`, prefix ? `${prefix}/${name}` : name);
  };
  walk(root, "");
  return files;
}

/** Posts each block the run of `id` writes of an image, its path the one `result.files` gives it: under `root`, or where
 * an app's run stages its predictions before they are collected there. */
const telling = (id, root) => (path, at, bytes, size) => {
  const name = path.startsWith(`${root}/`) ? path.slice(root.length + 1) : path.split("/Predictions/")[1];
  if (name) postMessage({ id, block: { path: name, at, bytes, size } }, [at.buffer, bytes.buffer]);
};

const CALLS = {
  async describe({ app }) {
    const ref = appRef(app);
    served();
    return JSON.parse(await edge.describe(ref));
  },
  /** `konfai-apps infer`, or the `command` of an app's package; a `repo` of its options given as app folders is served. */
  async infer({ id, command = "infer", app, inputs, options, watched }) {
    const ref = appRef(app), args = keyed(inputs, `run${id}`), output = `file:///Output/${id}`;
    if (Array.isArray(options.repo)) { options.repo.forEach(appRef); options.repo = "page://apps"; }
    served();
    if (watched) edge.setWritten(telling(id, output));
    return { ...JSON.parse(await edge.run(command, ref, args, output, JSON.stringify(options))), files: written(output) };
  },
  evaluation: (run) => measured(edge.evaluateApp, run, "Evaluations"),
  uncertainty: (run) => measured(edge.uncertaintyApp, run, "Uncertainties"),
  /** The images `files` held for `plane`, the ones the view `held` held before let go; the first plane comes back with
   * them, which a run asked for meanwhile would hold up. */
  async view({ id, files, held, ...shown }) {
    for (const path of blobs.keys()) if (path.startsWith(`view${held}/`)) blobs.delete(path);
    const paths = files.map((file, index) => located(file, `view${id}/${index}`));
    served();
    const axes = JSON.parse(await edge.view(paths, `file:///View/${id}`, held === undefined ? undefined : `file:///View/${held}`));
    return { view: id, axes, first: await CALLS.plane({ ...shown, view: id, axis: 0, index: axes[0].slices >> 1 }) };
  },
  plane: ({ view, axis, index, opacity, window, labels }) =>
    edge.plane(`file:///View/${view}`, axis, index, opacity, window, labels),
  /** KonfAI's command line in a folder: `files` by their path in it, `config` one of them. */
  async workflow({ id, files, config, models, watched }) {
    const folder = `file:///Workflow/${id}`;
    if (watched) edge.setWritten(telling(id, folder));
    for (const [path, file] of Object.entries(files)) await edge.place(`${folder}/${path}`, file);
    await edge.workflow(`${folder}/${config}`, models);
    return { files: written(folder, files) };
  },
};

/** An app's measure run on an inference's `result`, against the files `inputs`. */
async function measured(measure, { id, app, inputs, result, file }, root) {
  const ref = appRef(app), args = keyed(inputs, `run${id}`), output = `file:///${root}/${id}`;
  served();
  await measure(ref, args, JSON.stringify(result), file, output);
  return { files: written(output) };
}

onmessage = ({ data }) => {
  calls = calls.then(async () => {
    try {
      await ready;
      postMessage({ id: data.id, result: await timed(data.call, () => CALLS[data.call](data)) });
    } catch (error) {
      // a trap leaves the module unusable, as a panic does
      if (error instanceof WebAssembly.RuntimeError) {
        console.error(error.stack);
        return postMessage({ panic: `${data.call}: ${error.message}` });
      }
      postMessage({ id: data.id, error: String(error?.message ?? error) });
    } finally {
      if (data.watched) edge.setWritten();
      for (const path of blobs.keys()) if (path.startsWith(`run${data.id}/`)) blobs.delete(path);
    }
  });
};
