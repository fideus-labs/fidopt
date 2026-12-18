// SPDX-License-Identifier: Apache-2.0
// KonfAI apps as Web Components. One import defines them, from any origin:
//   <konfai-inference repo="owner/name" app="body">   KonfAIApp.infer
//   <konfai-evaluation for="id">                      KonfAIApp.evaluate, the app's Evaluation.yml
//   <konfai-uncertainty for="id">                     KonfAIApp.uncertainty, the app's Uncertainty.yml
//   <konfai-app repo="owner/name" app="body">         the three, as konfai-apps' pipeline chains them, and the viewer
//   <konfai-viewer for="id">                          an image and what a run made of it, plane by plane
//   <konfai-workflow config="Transform.yml">          konfai TRANSFORM, EVALUATION or PREDICTION in a folder
// `ref` names an app as konfai-apps does (`owner/name:body#preset`); the `app` property takes a folder of Files
// instead (`{ name, files: { "app.json": File, ... } }`, `needs: [folder, ...]` beside when its app.json needs apps). The API: `inputs` (and `references`) by the app's keys, each
// a File or a URL, or a list of them for several cases; `run()`; the events `progress`, `written`, `result` and
// `error`. Every element shares one worker and one engine (engine-worker.js); the page's theme is the host's.

// the page's directory for its runs: what an engine given up wrote there is still read
const directory = `konfai-edge-${crypto.randomUUID()}`;
navigator.locks.request(directory, () => new Promise(() => {}));
let engine = null;
const pending = new Map();
let next = 0;

/** The engine's worker, started on first use. A worker's script is of the page's origin: a module of this package's,
 * possibly another origin, is imported by one. */
function worker() {
  if (engine) return engine;
  const url = new URL("./engine-worker.js", import.meta.url).href;
  const source = URL.createObjectURL(new Blob([`import ${JSON.stringify(url)};`], { type: "text/javascript" }));
  engine = new Worker(source, { type: "module", name: directory });
  engine.onmessage = ({ data }) => {
    // the calls run one after the other: a line logged is the oldest pending call's
    if ("log" in data) return pending.values().next().value?.log(data);
    if ("panic" in data) return failed(data.panic);
    const call = pending.get(data.id);
    if (data.block) return call.written(data.block);
    pending.delete(data.id);
    if (data.error === undefined) call.resolve(data.result);
    else call.reject(new Error(data.error));
  };
  engine.onerror = (event) => failed(event.message ?? "the engine's worker failed");
  return engine;
}

/** The engine is lost (a panic, a trap): every pending call says why, and the next one starts another worker. */
function failed(why) {
  engine?.terminate();
  engine = null;
  for (const call of pending.values()) call.reject(new Error(why));
  pending.clear();
}

/** `call` run by the engine, its log handed to `log({ log, progress })` and, when `written` is given, the blocks it
 * writes of its images to `written({ path, at, bytes, size })`. */
export function call(name, args, log = () => {}, written = undefined) {
  const id = next++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject, log, written });
    worker().postMessage({ id, call: name, watched: Boolean(written), ...args });
  });
}

/** A file as the engine takes it: a File, or a URL by its address. */
const given = (file) => file instanceof URL ? file.href : file;

/** `map` (key → file or files) as a list of files per key. */
export const listed = (map) => Object.fromEntries(Object.entries(map).map(([key, files]) => [key, [files].flat().map(given)]));

const STYLE = `
:host { display: block; color-scheme: inherit; font: inherit; color: inherit;
  --accent: var(--konfai-accent, AccentColor); --ink: color-mix(in srgb, var(--accent) 45%, currentColor);
  --line: var(--konfai-line, color-mix(in srgb, currentColor 14%, transparent)); --quiet: color-mix(in srgb, currentColor 68%, transparent); }
:host([theme=dark]) { color-scheme: dark; } :host([theme=light]) { color-scheme: light; }
:host([hidden]) { display: none; }
[hidden] { display: none !important; }
* { box-sizing: border-box; }
section { display: grid; grid-template-columns: minmax(0, 1fr); gap: .9em; padding: 1.25em; border: 1px solid var(--line); border-radius: 1.1em; }
h2 { font-size: 1.05em; font-weight: 600; margin: 0; }
p { margin: 0; color: var(--quiet); }
small { font-size: .88em; line-height: 1.4; overflow-wrap: anywhere; color: var(--quiet); }
small:empty { display: none; }
.files { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(10em, 100%), 1fr)); gap: .55em; }
.drop { position: relative; display: grid; align-content: center; gap: .15em; min-height: 5.2em; padding: .8em .95em; border-radius: .9em;
  border: 1px dashed color-mix(in srgb, var(--accent) 55%, transparent); background: color-mix(in srgb, var(--accent) 8%, transparent);
  transition: background .15s, border-color .15s, scale .15s; }
.drop.optional { min-height: 3.6em; border-color: var(--line); background: none; }
.drop:hover { background: color-mix(in srgb, var(--accent) 15%, transparent); }
.drop.set { border-style: solid; border-color: var(--accent); }
.drop.over { scale: 1.02; background: color-mix(in srgb, var(--accent) 28%, transparent); }
.drop b { font-weight: 600; font-size: .95em; line-height: 1.3; }
.drop input { position: absolute; inset: 0; width: 100%; height: 100%; margin: 0; opacity: 0; cursor: pointer; }
.drop:has(:focus-visible), button:focus-visible, select:focus-visible { outline: 2px solid var(--ink); outline-offset: 2px; }
.act { display: grid; gap: .5em; }
button { font: inherit; font-weight: 500; width: 100%; min-height: 2.9em; padding: 0 1.1em; border-radius: .8em; border: 1px solid var(--line);
  background: none; color: inherit; cursor: pointer; transition: border-color .15s, opacity .15s; }
button:hover { border-color: var(--accent); }
button:first-child { border-color: transparent; background: CanvasText; color: Canvas; }
select { font: inherit; font-size: .9em; padding: .35em .6em; border-radius: .6em; border: 1px solid var(--line); background: Canvas; color: inherit; }
progress { appearance: none; width: 100%; height: 8px; border: 0; border-radius: 4px; overflow: hidden; background: var(--line); }
progress::-webkit-progress-bar { background: none; } progress::-webkit-progress-value { background: var(--accent); } progress::-moz-progress-bar { background: var(--accent); }
progress:indeterminate { background: linear-gradient(90deg, transparent, var(--accent), transparent) 0 / 40% 100% no-repeat var(--line); animation: sweep 1.4s ease-in-out infinite alternate; }
@keyframes sweep { to { background-position: 100% 0; } }
input[type=range] { accent-color: var(--accent); min-width: 0; }
output { font: .8em/1.45 ui-monospace, monospace; white-space: pre-wrap; overflow-wrap: anywhere; color: var(--quiet); }
output:empty, ul:empty { display: none; }
ul { margin: 0; padding: 0; list-style: none; font-size: .9em; display: grid; gap: .3em; }
details ul { margin-top: .3em; } summary { cursor: pointer; color: var(--quiet); }
a { color: var(--ink); overflow-wrap: anywhere; }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
`;

/** What the three parts share: the app, its description, a run told as the events. */
export class KonfaiPart extends HTMLElement {
  static observedAttributes = ["ref", "repo", "app"];

  constructor() {
    super();
    this.attachShadow({ mode: "open" }).innerHTML = `<style>${STYLE}</style><section part="panel"></section>`;
    this.panel = this.shadowRoot.querySelector("section");
    this.given = {};
  }

  /** The app as the engine names it: `ref`, `repo:app`, a source's, or a folder of Files. */
  get app() {
    if (this.folder) return this.folder;
    const ref = this.getAttribute("ref");
    if (ref) return ref;
    if (this.hasAttribute("repo")) return `${this.getAttribute("repo")}:${this.getAttribute("app")}`;
    return this.source?.app;
  }
  set app(folder) {
    this.folder = folder;
    this.changed();
  }

  /** Another app: this part is drawn again, and the ones that follow it. */
  changed() {
    this.described = null;
    if (this.isConnected) this.render();
    for (const part of this.getRootNode().querySelectorAll("konfai-evaluation, konfai-uncertainty")) {
      if (part.source === this) part.render();
    }
  }

  /** The app's description (`describe`), read once. */
  describe() {
    if (!this.app) return Promise.reject(new Error(`<${this.localName}> names its app: repo="owner/name" app="..."`));
    const log = ({ log, progress }) => this.tell("progress", { line: log, fraction: progressOf(log, progress) });
    return (this.described ??= call("describe", { app: this.app }, log).catch((error) => { this.described = null; throw error; }));
  }

  connectedCallback() { this.render(); }
  attributeChangedCallback() { this.changed(); }

  /** The engine hands over what it writes only to a page that listens for it. */
  addEventListener(type, ...rest) {
    if (type === "written") this.watched = true;
    super.addEventListener(type, ...rest);
  }

  /** Tells a block's runs, each as a `written` event; nothing when no one listens. */
  get written() {
    return this.watched && (({ path, at, bytes, size }) => {
      const length = bytes.length / at.length;
      at.forEach((start, run) => this.tell("written", { path, at: start, bytes: bytes.subarray(run * length, (run + 1) * length), size }));
    });
  }

  tell(type, detail) {
    this.dispatchEvent(new CustomEvent(type, { detail: { part: this.stage, ...detail }, bubbles: true, composed: true }));
  }

  /** The app's description shown with what the part takes, or why it shows nothing. */
  async render() {
    // an app not given yet: nothing to show
    this.panel.hidden = !this.app;
    if (this.panel.hidden) return;
    try {
      const described = await this.describe();
      const entries = this.entries(described), sample = this.sample?.(described);
      this.panel.hidden = !entries;
      if (this.panel.hidden) return;
      this.panel.innerHTML = `<h2 part="title">${escaped(this.title(described))}</h2>
        <div class="files">${Object.entries(entries).map(([key, entry]) => `<label class="drop ${entry.required ? "" : "optional"}">
          <b>${escaped(entry.display_name || key)}</b><small></small>
          <input type="file" multiple data-key="${escaped(key)}" ${entry.required ? "required" : ""}></label>`).join("")}</div>
        <div class="act"><button type="button">Run</button>${sample ? `<button type="button">Use the sample image</button>
          <small>${escaped(sample.label)}</small>` : ""}</div>
        <progress hidden></progress><output part="log"></output><ul></ul>`;
      for (const input of this.panel.querySelectorAll("input[type=file]")) {
        const over = ({ type }) => input.parentNode.classList.toggle("over", type === "dragenter");
        input.ondragenter = input.ondragleave = input.ondrop = over;
        input.onchange = () => {
          this.given[input.dataset.key] = [...input.files];
          this.named();
          this.dispatchEvent(new Event("inputs"));
        };
      }
      this.named();
      const [run, example] = this.panel.querySelectorAll("button");
      run.onclick = () => this.press();
      if (example) example.onclick = () => { this.inputs = sample.inputs; };
    } catch (error) {
      this.panel.innerHTML = `<p>${escaped(error.message)}</p>`;
    }
  }

  /** The files the page gave, named beside their fields, which the browser leaves empty. */
  named() {
    for (const input of this.panel.querySelectorAll("input[data-key]")) {
      const files = [this.given[input.dataset.key] ?? []].flat();
      input.parentNode.classList.toggle("set", files.length > 0);
      input.previousElementSibling.textContent = files.map((file) => file.name ?? String(file).split("/").pop()).join(", ") || "Drop or choose a file";
    }
  }

  set inputs(map) {
    this.given = { ...map };
    this.named();
    this.dispatchEvent(new Event("inputs"));
  }
  get inputs() { return this.given; }

  /** The button: Run, then Stop while it runs. */
  press() { if (this.running) this.stop(); else this.run().catch(() => {}); }

  /** Stops the run, which rejects with "Stopped": the engine is given up with its memory, the next call starts another.
   * The engine runs one call after the other, so a call of another element waiting behind this run ends with it. */
  stop() { if (this.running) failed("Stopped"); }

  /** Runs the part, as its button does: resolves with the `result` event's detail, or rejects with the run's error. */
  async run() {
    const button = this.panel.querySelector("button"), bar = this.panel.querySelector("progress");
    const line = this.panel.querySelector("output");
    this.running = true;
    if (button) button.textContent = "Stop";
    if (bar) { bar.hidden = false; bar.removeAttribute("value"); }
    const log = ({ log, progress }) => {
      if (line) line.textContent = log;
      const fraction = progressOf(log, progress);
      // nothing done yet, or the writing after the last step: the bar moves without a value
      if (bar) fraction % 1 ? bar.value = fraction : bar.removeAttribute("value");
      this.tell("progress", { line: log, fraction });
    };
    try {
      const described = await this.describe();
      this.result = await this.execute(described, log);
      this.show(this.result);
      this.tell("result", this.result);
      return this.result;
    } catch (error) {
      if (line) line.textContent = error.message;
      this.tell("error", { message: error.message });
      throw error;
    } finally {
      this.running = false;
      if (button) button.textContent = "Run";
      if (bar) bar.hidden = true;
    }
  }

  /** The files a run wrote, offered for download: its outputs, then what it kept of the run. */
  show({ files, outputs }) {
    const list = this.panel.querySelector("ul");
    if (!list) return;
    for (const a of list.querySelectorAll("a")) URL.revokeObjectURL(a.href);
    const links = (entries, label = (name) => name) => entries.map(([name, blob]) =>
      `<li><a download="${escaped(name.replaceAll("/", "_"))}" href="${URL.createObjectURL(blob)}">${escaped(label(name))}</a></li>`).join("");
    const paths = Object.values(outputs ?? {}).flat(), all = Object.entries(files);
    const [own, rest] = [true, false].map((is) => all.filter(([name]) => paths.some((path) => path.endsWith(`/${name}`)) === is));
    list.innerHTML = own.length ? `${links(own, (name) => name.split("/").slice(own.length > 1 ? -2 : -1).join("/"))}<details><summary>Run files</summary><ul>${links(rest)}</ul></details>` : links(all);
  }

  disconnectedCallback() {
    for (const a of this.shadowRoot.querySelectorAll('a[href^="blob:"]')) URL.revokeObjectURL(a.href);
  }

  /** The part this one takes its inputs from: `source`, or the element `for` names. */
  get source() {
    return this.linked ?? (this.getAttribute("for") && this.getRootNode().getElementById?.(this.getAttribute("for")));
  }
  set source(element) { this.linked = element; }
}

/** The fraction a progress line says (`…, 45%`), undefined for another line. */
const progressOf = (line, progress) => { const percent = progress && /(\d+)%/.exec(line); return percent ? percent[1] / 100 : undefined; };

const escaped = (text) => String(text).replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`);

/** `<konfai-inference>`: KonfAIApp.infer on the inputs given, with `options` by their Python names (`{ tta: 3 }`). */
class KonfaiInference extends KonfaiPart {
  stage = "inference";
  options = {};
  title(described) { return described.display_name; }
  entries(described) { return described.inputs; }
  /** The app's sample images, when they are enough to run it. */
  sample({ inputs, sample }) {
    return Object.entries(inputs).every(([key, { required }]) => sample?.inputs[key] || !required) && sample;
  }
  execute(described, log) {
    // the stacks an uncertainty measures are kept when one follows this part
    const followed = this.id && this.getRootNode().querySelector(`konfai-uncertainty[for="${CSS.escape(this.id)}"]`);
    const options = this.keepStacks || followed ? { ...this.options, uncertainty: true } : this.options;
    return call("infer", { app: this.app, inputs: listed(this.given), options }, log, this.written);
  }
}

/** A part run on its source's result: the evaluation or the uncertainty, against `references`. */
class KonfaiFollower extends KonfaiPart {
  title(described) { return `${this.stage[0].toUpperCase()}${this.stage.slice(1)}: ${this.tab(described).display_name}`; }
  /** What it takes beside its source's result; nothing is shown for an app that declares none. */
  entries(described) { return this.tab(described)?.inputs; }
  /** The measure of the app this part runs: the one whose config is `file`, the first by default. */
  tab(described) {
    const tabs = described[this.tabs], file = this.getAttribute("file");
    return file ? tabs.find((tab) => tab.evaluation_file === file) : tabs[0];
  }
  set references(map) { this.inputs = map; }
  get references() { return this.given; }
  /** Its source's description, when it names no app of its own. */
  describe() {
    const own = this.folder || this.hasAttribute("ref") || this.hasAttribute("repo");
    return own || !this.source ? super.describe() : this.source.describe();
  }
  execute(described, log) {
    const result = this.source?.result?.[this.takes], file = this.tab(described)?.evaluation_file;
    return call(this.stage, { app: this.app, file, inputs: listed(this.given), result }, log);
  }
}

/** `<konfai-evaluation>`: KonfAIApp.evaluate on its source's outputs. */
class KonfaiEvaluation extends KonfaiFollower {
  stage = "evaluation"; tabs = "evaluations"; takes = "outputs";
  /** The first file an evaluation takes is the prediction, its source's. */
  entries(described) {
    const entries = super.entries(described);
    return entries && this.source ? Object.fromEntries(Object.entries(entries).slice(1)) : entries;
  }
}

/** `<konfai-uncertainty>`: KonfAIApp.uncertainty on its source's stacks. */
class KonfaiUncertainty extends KonfaiFollower { stage = "uncertainty"; tabs = "uncertainties"; takes = "stacks"; }

/** `<konfai-app>`: the inference and what it reads and writes shown, its evaluation and its uncertainty, chained as
 * konfai-apps' pipeline chains them. */
class KonfaiApp extends HTMLElement {
  static observedAttributes = ["ref", "repo", "app"];
  constructor() {
    super();
    this.attachShadow({ mode: "open" }).innerHTML = `<style>:host { display: grid; gap: 1em; color-scheme: inherit; }
        :host([theme=dark]) { color-scheme: dark; } :host([theme=light]) { color-scheme: light; }</style>
      <konfai-inference id="inference" part="inference"></konfai-inference><konfai-viewer for="inference" part="viewer"></konfai-viewer>
      <konfai-evaluation part="evaluation"></konfai-evaluation>
      <konfai-uncertainty part="uncertainty"></konfai-uncertainty>`;
    const [inference, evaluation, uncertainty] = this.shadowRoot.querySelectorAll("konfai-inference, konfai-evaluation, konfai-uncertainty");
    Object.assign(this, { inference, evaluation, uncertainty });
    evaluation.source = uncertainty.source = inference;
    inference.keepStacks = true;
  }
  attributeChangedCallback(name, _, value) { this.inference.setAttribute(name, value); }
  addEventListener(type, ...rest) {
    if (type === "written") this.inference.watched = true;
    super.addEventListener(type, ...rest);
  }
  set app(folder) { this.inference.app = folder; }
  set inputs(map) { this.inference.inputs = map; }
  set references(map) { this.evaluation.references = map; }
  async run() {
    const inference = await this.inference.run();
    const described = await this.inference.describe();
    const evaluation = described.evaluations.length && Object.keys(this.evaluation.references).length
      ? await this.evaluation.run() : undefined;
    const uncertainty = described.uncertainties.length ? await this.uncertainty.run() : undefined;
    return { inference, evaluation, uncertainty };
  }
}

/** `<konfai-workflow>`: the workflow the config file `config` describes, run in `files`, a folder's files by their path
 * in it (the config, its dataset, the checkpoints `models` of a prediction). Its result is every file it wrote. */
class KonfaiWorkflow extends KonfaiPart {
  static observedAttributes = ["config"];
  stage = "workflow";
  files = {};
  models = [];
  describe() { return Promise.resolve({}); }
  get config() { return this.getAttribute("config") ?? Object.keys(this.files).find((path) => /^[^/]+\.ya?ml$/.test(path)); }
  set config(path) { this.setAttribute("config", path); }

  async render() {
    this.panel.innerHTML = `<h2>${escaped(this.getAttribute("config") ?? "Workflow")}</h2>
      <label>Folder <input type="file" webkitdirectory></label><label>Config <select></select></label>
      <label>Models <select multiple></select></label>
      <button type="button">Run</button><progress hidden></progress><output></output><ul></ul>`;
    const [config, models] = this.panel.querySelectorAll("select");
    const options = (pattern) => Object.keys(this.files).filter((path) => pattern.test(path))
      .map((path) => `<option>${escaped(path)}</option>`).join("");
    this.panel.querySelector("input").onchange = ({ target }) => {
      // a picked folder's paths open with its own name
      this.files = Object.fromEntries([...target.files].map((file) => [file.webkitRelativePath.replace(/^[^/]*\//, ""), file]));
      config.innerHTML = options(/^[^/]+\.ya?ml$/);
      models.innerHTML = options(/\.(onnx|pt|safetensors)$/);
    };
    config.onchange = () => { this.chosen = config.value; };
    models.onchange = () => { this.models = [...models.selectedOptions].map((option) => option.value); };
    this.panel.querySelector("button").onclick = () => this.press();
  }

  execute(_, log) {
    const config = this.chosen ?? this.config;
    if (!config) throw new Error("<konfai-workflow> runs a config file: none is in its folder");
    return call("workflow", { files: this.files, config, models: this.models }, log, this.written);
  }
}

/** `<konfai-viewer>`: `image` and, over it, `overlay` (each a File or a URL), one plane at a time, read alone
 * and painted by the engine whatever the format and the size. `for` names the inference whose input it
 * shows once given, and first output once it has run; the overlay is a label map when its app says so, when `labels` does, or when it is uint8;
 * `window="low,high"` sets the greys. */
class KonfaiViewer extends HTMLElement {
  constructor() {
    super();
    this.attachShadow({ mode: "open" }).innerHTML = `<style>${STYLE}
      section { padding: 0; border: 0; border-radius: 0; gap: 1em; }
      canvas { display: block; margin: auto; width: min(100%, var(--konfai-height, 68vh) * (var(--ratio, 1))); }
      nav { display: flex; gap: .9em; align-items: center; } nav input { flex: 3; } nav label { flex: 2; display: flex; gap: .6em; align-items: center; min-width: 0; font-size: .9em; color: var(--quiet); }
      nav label:has([hidden]) { display: none; } nav output { white-space: nowrap; min-width: 5em; } :host([bare]) nav { display: none; }</style>
      <section part="panel"><canvas width="1" height="1" part="canvas"></canvas><nav part="bar">
        <select aria-label="Axis"><option value="0">Axial</option><option value="1">Coronal</option><option value="2">Sagittal</option></select>
        <input type="range" min="0" aria-label="Slice"><output></output>
        <label>Result <input type="range" min="0" max="1" step=".05" value=".5" aria-label="Overlay"></label></nav></section>`;
    this.panel = this.shadowRoot.querySelector("section");
    this.canvas = this.shadowRoot.querySelector("canvas");
    this.line = this.shadowRoot.querySelector("output");
    this.axis = this.shadowRoot.querySelector("select");
    [this.slice, this.opacity] = this.shadowRoot.querySelectorAll("nav input");
    this.axis.onchange = () => { this.center(); this.draw(); };
    this.slice.oninput = () => this.draw();
    this.opacity.oninput = () => this.draw();
  }

  connectedCallback() {
    this.source = this.getRootNode().getElementById?.(this.getAttribute("for"));
    this.follow = async ({ detail }) => {
      const [output] = Object.values((await this.source.describe()).outputs);
      this.declared = output && output.volume_type === "SEGMENTATION";
      const [image] = Object.values(this.source.inputs).flat(), [overlay] = Object.values(detail.outputs ?? {}).flat();
      this.show(image, overlay).catch(() => {});
    };
    this.preview = () => {
      const [image] = Object.values(this.source.inputs).flat();
      if (image) this.show(image).catch(() => {});
    };
    this.source?.addEventListener("result", this.follow);
    this.source?.addEventListener("inputs", this.preview);
    this.panel.hidden = !this.shown;
  }
  disconnectedCallback() {
    this.source?.removeEventListener("result", this.follow);
    this.source?.removeEventListener("inputs", this.preview);
  }

  set image(file) { this.shown = [file]; this.show(file).catch(() => {}); }
  set overlay(file) { this.show(this.shown?.[0], file).catch(() => {}); }

  /** Shows `image` and `overlay`: resolves once the central plane is drawn. */
  async show(image, overlay) {
    this.shown = [image, overlay];
    this.panel.hidden = false;
    try {
      const first = await this.open();
      this.axis.hidden = this.slice.hidden = this.axes.length < 2;
      this.axis.value = 0;
      this.opacity.hidden = !overlay;
      this.center();
      this.paint(0, first);
      this.dispatchEvent(new CustomEvent("shown"));
    } catch (error) {
      this.line.textContent = error.message;
      this.dispatchEvent(new CustomEvent("error", { detail: { part: "viewer", message: error.message } }));
      throw error;
    }
  }

  /** Has the engine read what is shown, and hand back its first plane. */
  async open() {
    const files = this.shown.filter(Boolean).map(given), held = this.engine === engine ? this.view : undefined;
    const { first, ...view } = await call("view", { files, held, ...this.look() });
    Object.assign(this, view, { engine });
    return first;
  }

  center() {
    const { slices } = this.axes[this.axis.value];
    this.slice.max = slices - 1;
    this.slice.value = slices >> 1;
  }

  /** How the engine paints a plane: the attributes' greys and labels, the overlay's opacity. */
  look() {
    return { opacity: +this.opacity.value, window: this.getAttribute("window") ?? undefined,
      labels: this.hasAttribute("labels") || this.declared };
  }

  /** The plane `rgba` of `axis` on the canvas. */
  paint(axis, rgba) {
    const { width, height, aspect } = this.axes[axis];
    Object.assign(this.canvas, { width, height });
    this.canvas.style.aspectRatio = aspect;
    this.canvas.style.setProperty("--ratio", aspect);
    this.canvas.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(rgba.buffer), width, height), 0, 0);
    this.line.textContent = this.slice.hidden ? "" : `${+this.slice.value + 1} / ${+this.slice.max + 1}`;
  }

  /** The plane the controls name, painted by the engine: one read at a time, the last asked for drawn. */
  async draw() {
    this.wanted = { axis: +this.axis.value, index: +this.slice.value, ...this.look() };
    return this.reading ??= (async () => {
      for (let drawn; drawn !== this.wanted;) {
        drawn = this.wanted;
        // a run stopped took the engine with it, and what it had read
        if (this.engine !== engine) await this.open();
        this.paint(drawn.axis, await call("plane", { view: this.view, ...drawn }));
      }
    })().finally(() => { this.reading = null; });
  }
}

for (const [name, element] of [["konfai-inference", KonfaiInference], ["konfai-evaluation", KonfaiEvaluation],
  ["konfai-uncertainty", KonfaiUncertainty], ["konfai-viewer", KonfaiViewer], ["konfai-app", KonfaiApp],
  ["konfai-workflow", KonfaiWorkflow]]) {
  if (!customElements.get(name)) customElements.define(name, element);
}
