// The documentation at https://docs.fidopt.io: the Sphinx build of this folder, files alone, deployed from here with
// `npx cf deploy ../_build/docs` (.github/workflows/website.yml)
import { defineConfig } from "cf/config";

export default defineConfig({
  worker: {
    name: "fidopt-docs",
    compatibilityDate: "2026-10-01",
    domains: ["docs.fidopt.io"],
    // a pull request's preview (cf previews deploy) is served on workers.dev; without this it gets no address
    previewUrls: true,
  },
});
