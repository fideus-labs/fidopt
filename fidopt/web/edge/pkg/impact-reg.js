// SPDX-License-Identifier: Apache-2.0
// IMPACT-Reg's registration as a Web Component, beside KonfAI's own:
//   <impact-reg preset="APP#PRESET" out-of-core="auto">   impact-reg-konfai register
// Its attributes are the command's options, by their names; presets separated by a blank make an ensemble. `repo` is
// where the presets come from, as KONFAI_IMPACTREG_REPO names it, or, as a property, a list of their folders of Files
// (konfai-elements.js). Its `inputs` are Fixed and Moving, FixedMask and MovingMask when there are.
import { KonfaiPart, call, listed } from "../js/konfai-elements.js";

const words = (text) => text.split(/\s+/).filter(Boolean);
const flag = () => true;

/** `register`'s options by their attribute: each one's name in Python, and how its text is read. */
const OPTIONS = {
  "out-of-core": ["out_of_core", String], "region-size": ["region_size", JSON.parse], samples: ["samples", JSON.parse],
  tta: ["tta", JSON.parse], uncertainty: ["uncertainty", flag], seed: ["seed", JSON.parse], cpu: ["cpu", JSON.parse],
  set: ["config_overrides", words], "fields-only": ["fields_only", flag], "output-format": ["output_format", words],
};

class ImpactReg extends KonfaiPart {
  static observedAttributes = ["preset"];
  stage = "registration";
  get app() { return this.getAttribute("preset"); }
  get repo() { return this.folders ?? this.getAttribute("repo") ?? undefined; }
  set repo(folders) { this.folders = folders; }
  describe() { return Promise.resolve({ outputs: {} }); }
  title() { return this.app; }
  entries() {
    return { Fixed: { display_name: "Fixed image", required: true }, Moving: { display_name: "Moving image", required: true },
      FixedMask: { display_name: "Fixed mask" }, MovingMask: { display_name: "Moving mask" } };
  }
  async execute(_, log) {
    const given = Object.entries(OPTIONS).filter(([attribute]) => this.hasAttribute(attribute))
      .map(([attribute, [name, read]]) => [name, read(this.getAttribute(attribute))]);
    const result = await call("infer", { command: "impact_reg_konfai:register", app: this.app, inputs: listed(this.given),
      options: { ...Object.fromEntries(given), repo: this.repo } }, log, this.written);
    // the moved image first: what a viewer lays over the fixed one
    const moved = ([name]) => name.startsWith("Moved.");
    result.outputs = Object.fromEntries(Object.entries(result.outputs).sort((a, b) => moved(b) - moved(a)));
    return result;
  }
}

if (!customElements.get("impact-reg")) customElements.define("impact-reg", ImpactReg);
