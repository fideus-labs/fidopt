// The boards at https://fidopt.io (wrangler.jsonc): the files `fidopt site` writes, served as they are, and for a reader
// that asks for Markdown (Accept: text/markdown, an agent) each page's Markdown, index.md beside its index.html. An
// address that is no file gets 404.html, or 404.md for a reader of Markdown, with the status 404. A response that
// depends on Accept says so (Vary: Accept). The Worker runs for the pages and for what is no file; every other file is
// served without it, and the headers of _headers are the assets' own, kept on what it passes on.

const MARKDOWN = "text/markdown; charset=utf-8";

// The weight a request's Accept gives a media type by name, 0 when it names it not: */* and text/* name no type, so a
// reader that names none of the two gets HTML.
export function weight(accept, type) {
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

const varied = (reply, type) => {
  const response = new Response(reply.body, reply);
  if (type) response.headers.set("Content-Type", type);
  response.headers.append("Vary", "Accept");
  return response;
};

// The file at path, asked for as the request asks (its method and headers: HEAD, a revalidation).
const file = (env, request, path) => env.ASSETS.fetch(new Request(new URL(path, request.url), {method: request.method, headers: request.headers}));

export default {
  async fetch(request, env) {
    const {pathname} = new URL(request.url);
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
