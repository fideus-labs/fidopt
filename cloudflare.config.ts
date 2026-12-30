// The two Workers, both deployed from here (.github/workflows/website.yml): the boards at https://fidopt.io, what
// `fidopt site _build/site` writes, with `npx cf deploy`, and the documentation at https://docs.fidopt.io, what
// `pixi run docs` writes, with `npx cf deploy --mode docs`; the folder of each is named in wrangler.config.ts
import { bindings, defineConfig } from "cf/config";

const boards = {
  name: "fidopt",
  // the Worker serves a page in Markdown to a reader that asks for it (Accept: text/markdown), and an address that is
  // no file 404.html, or 404.md, with the status 404; it runs first on the pages ("/", any address ending in "/"), on
  // the API (/api/*), whose errors it answers in JSON (RFC 9457), and on what is no file. /dataset/NAME redirects to
  // /dataset/NAME/, whose index.html is that page in plain HTML (htmlHandling's default); the app's own addresses
  // are fragments of /
  entrypoint: "fidopt/web/worker.mjs",
  assets: { runWorkerFirst: ["/", "/*/", "/api/*", "/.well-known/api-catalog"] },
  domains: ["fidopt.io"],
};

const docs = {
  name: "fidopt-docs",
  // the Worker serves a page in Markdown to a reader that asks for it, the MCP server at /mcp, and what announces it
  // and skill.md under /.well-known/; a page is served without .html (htmlHandling's default). The files it would only
  // pass on are served without it: they do not count as its requests, and stay up when a day's free ones are spent
  entrypoint: "docs/worker.mjs",
  assets: { runWorkerFirst: ["/*", "!/_static/*", "!/*.md", "!/*.txt", "!/*.js", "!/*.xml"] },
  domains: ["docs.fidopt.io"],
};

export default defineConfig(({ mode }) => ({
  worker: {
    ...(mode === "docs" ? docs : boards),
    compatibilityDate: "2026-10-01",
    env: { ASSETS: bindings.assets() },
    // a pull request's preview (cf previews deploy) is served on workers.dev; without this it gets no address
    previewUrls: true,
  },
}));
