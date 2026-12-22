// The boards at https://fidopt.io: what `fidopt site _build/site` writes, served as it is (.github/workflows/website.yml);
// the folder is named in wrangler.config.ts
import { bindings, defineConfig } from "cf/config";

export default defineConfig({
  worker: {
    name: "fidopt",
    compatibilityDate: "2026-10-01",
    // the Worker serves a page in Markdown to a reader that asks for it (Accept: text/markdown), and an address that is
    // no file 404.html, or 404.md, with the status 404; it runs first on the pages ("/", any address ending in "/"), on
    // the API (/api/*), whose errors it answers in JSON (RFC 9457), and on what is no file. /dataset/NAME redirects to
    // /dataset/NAME/, whose index.html is that page in plain HTML (htmlHandling's default); the app's own addresses
    // are fragments of /
    entrypoint: "fidopt/web/worker.mjs",
    assets: { runWorkerFirst: ["/", "/*/", "/api/*", "/.well-known/api-catalog"] },
    env: { ASSETS: bindings.assets() },
    domains: ["fidopt.io"],
    // a pull request's preview (cf previews deploy) is served on workers.dev; without this it gets no address
    previewUrls: true,
  },
});
