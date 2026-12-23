// The boards at https://fidopt.io (cloudflare.config.ts): the files `fidopt site` writes, served as they are, and for a reader
// that asks for Markdown (Accept: text/markdown, an agent) each page's Markdown, index.md beside its index.html. An
// address that is no file gets 404.html, or 404.md for a reader of Markdown, with the status 404. A response that
// depends on Accept says so (Vary: Accept). The Worker runs for the pages and for what is no file; every other file is
// served without it, and the headers of _headers are the assets' own, kept on what it passes on. The documentation's
// Worker (docs/worker.mjs) takes what is exported here.
//
// The API (fidopt/api.py, /api/v1/, described by /openapi.json) is files too. Under /api/ the Worker runs first: a
// request that is no GET or HEAD, or an address that is no file, gets a problem details object (RFC 9457) in JSON,
// never a page.

const MARKDOWN = "text/markdown; charset=utf-8";
const DOCS = "https://docs.fidopt.io/api";
const READ = "GET, HEAD, OPTIONS";
// The API catalogue (RFC 9727): written at /api/catalog.json, since the workflow's artifact holds no hidden folder, and served here
const CATALOG = 'application/linkset+json; profile="https://www.rfc-editor.org/info/rfc9727"';

// A problem details object (RFC 9457), with what to do next: the API's errors are JSON, never a page.
function problem(status, code, title, detail, instance, headers = {}) {
  const body = {type: `${DOCS}#errors`, title, status, detail, instance, code,
                hint: "The API's resources are listed at /api/v1/index.json and described by /openapi.json."};
  return new Response(JSON.stringify(body), {status, headers: {"Content-Type": "application/problem+json", "Access-Control-Allow-Origin": "*",
                                                               "Cache-Control": "no-store", ...headers}});
}

async function serveApi(request, env, pathname, path = null) {
  if (request.method === "OPTIONS")  // a browser's preflight: the API is read from anywhere
    return new Response(null, {status: 204, headers: {Allow: READ, "Access-Control-Allow-Origin": "*", "Access-Control-Allow-Methods": READ,
                                                      "Access-Control-Allow-Headers": "*", "Access-Control-Max-Age": "86400"}});
  if (!["GET", "HEAD"].includes(request.method))
    return problem(405, "method_not_allowed", "Method not allowed", `The fidopt API is read-only: ${request.method} is not allowed on ${pathname}.`, pathname, {Allow: READ});
  // the API's root, the anchor of its catalogue (/.well-known/api-catalog), is its index
  const root = ["/api", "/api/", "/api/v1", "/api/v1/"].includes(pathname);
  path ??= root ? "/api/v1/index.json" : null;
  const reply = await (path ? file(env, request, path) : env.ASSETS.fetch(request));
  if (reply.status !== 404) return reply;
  const response = problem(404, "not_found", "Not found", `No resource of the fidopt API is at ${pathname}.`, pathname);
  return request.method === "HEAD" ? new Response(null, response) : response;
}

// The weight a request's Accept gives a media type by name, 0 when it names it not: */* and text/* name no type, so a
// reader that names none of the two gets HTML.
function weight(accept, type) {
  for (const range of (accept ?? "").toLowerCase().split(",")) {
    const [name, ...parameters] = range.split(";").map(part => part.trim());
    if (name !== type) continue;
    const q = parameters.find(p => p.startsWith("q="));
    const value = q ? Number(q.slice(2)) : 1;
    return Number.isFinite(value) ? value : 0;
  }
  return 0;
}

// Markdown when the reader names it, at least as highly as HTML.
export const wantsMarkdown = accept => {
  const markdown = weight(accept, "text/markdown");
  return markdown > 0 && markdown >= weight(accept, "text/html");
};

export const varied = (reply, type) => {
  const response = new Response(reply.body, reply);
  if (type) response.headers.set("Content-Type", type);
  response.headers.append("Vary", "Accept");
  return response;
};

// The file at path, asked for as the request asks (its method and headers: HEAD, a revalidation). The path is set, not
// resolved: resolved, one that opens with // names another host.
export const file = (env, request, path) =>
  env.ASSETS.fetch(new Request(Object.assign(new URL(request.url), {pathname: path, search: ""}), {method: request.method, headers: request.headers}));

export default {
  async fetch(request, env) {
    const {pathname} = new URL(request.url);
    if (pathname === "/api" || pathname.startsWith("/api/")) return serveApi(request, env, pathname);
    if (pathname === "/.well-known/api-catalog") {
      const reply = await serveApi(request, env, pathname, "/api/catalog.json");
      if (!reply.ok && reply.status !== 304) return reply;  // a revalidation keeps the catalogue's headers too
      const response = new Response(reply.body, reply);
      response.headers.set("Content-Type", CATALOG);
      response.headers.set("Access-Control-Allow-Origin", "*");
      response.headers.set("Link", '</.well-known/api-catalog>; rel="api-catalog"');  // RFC 9727, section 2: on HEAD as on GET
      return response;
    }
    const markdown = ["GET", "HEAD"].includes(request.method) && wantsMarkdown(request.headers.get("Accept"));
    if (markdown && pathname.endsWith("/")) {  // a page: its Markdown, when it has one
      const page = await file(env, request, `${pathname}index.md`);
      if (page.ok || page.status === 304) return varied(page, MARKDOWN);
    }
    const reply = await env.ASSETS.fetch(request);  // a file, or a page's address without its "/", redirected to it
    if (reply.status !== 404) return varied(reply);
    // no file at this address: 404.html, or 404.md for a reader of Markdown ("/404": the assets' address of 404.html)
    const missing = await env.ASSETS.fetch(new URL(markdown ? "/404.md" : "/404", request.url));
    return varied(new Response(request.method === "HEAD" ? null : missing.body, {status: 404, headers: missing.headers}), markdown ? MARKDOWN : null);
  },
};
