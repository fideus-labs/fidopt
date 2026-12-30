// The documentation at https://docs.fidopt.io (cloudflare.config.ts): the files `pixi run docs` writes, served as they are, and for a
// reader that asks for Markdown (Accept: text/markdown, an agent) each page's Markdown, /read.md for /read, as the
// boards' Worker does. It also serves what an agent looks for under /.well-known/, which the workflow's artifact, that
// holds no hidden folder, cannot bring; and /mcp, the pages to search and read as the tools of an MCP server.
import {file, varied, wantsMarkdown} from "../fidopt/web/worker.mjs";

const SITE = "https://docs.fidopt.io";
// The MCP server (modelcontextprotocol.io): it only reads public pages, keeps no session and answers each request in
// JSON. Since MODERN a request says its version itself, in _meta; a client of the LEGACY ones opens with initialize.
const MODERN = "2026-07-28", LEGACY = ["2025-11-25", "2025-06-18"], META = "io.modelcontextprotocol/";
const SERVER = {name: "fidopt-docs", title: "fidopt documentation", version: "1.0.0"};
const INSTRUCTIONS = "The documentation of fidopt, public leaderboards for biomedical image registration, segmentation and synthesis. "
  + "Search it with search_docs, then read a page whole with read_page. The leaderboards themselves are JSON at https://fidopt.io/api/v2/index.json.";
const READS = {readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false};
const tool = (name, title, description, argument, said) => ({name, title, description, annotations: READS,
  inputSchema: {type: "object", properties: {[argument]: {type: "string", description: said}}, required: [argument]}});
const TOOLS = [
  tool("search_docs", "Search the fidopt documentation", "The sections of the fidopt documentation that match words best, each with its page's address.",
       "query", "Words to look for, such as: landmarks TRE ranking; never a patient's details"),
  tool("read_page", "Read a page of the fidopt documentation", "One page of the fidopt documentation, whole, in Markdown.",
       "page", `A page's name or address, as search_docs and ${SITE}/llms.txt give it, such as: protocol`),
];

const asset = (env, request, path) => env.ASSETS.fetch(new URL(path, request.url));

// The sections of every page, from llms-full.txt (conf.py), where a page opens with a rule and the line of its address.
async function sections(env, request) {
  const [, ...parts] = (await (await asset(env, request, "/llms-full.txt")).text()).split(/^---\n\nSource: (\S+)$/m);
  const found = [];
  for (let i = 0; i < parts.length; i += 2) {
    let fenced = false, page;
    for (const line of parts[i + 1].split("\n")) {
      if (/^\s*```/.test(line)) fenced = !fenced;
      const heading = fenced ? null : line.match(/^#{1,6} (.+)/)?.[1];
      if (heading) found.push({url: parts[i], title: page ? `${page}: ${heading}` : heading, text: ""});
      else if (page) found.at(-1).text += `${line}\n`;
      page ??= heading;
    }
  }
  return found;
}

// The first three places where a word begins in a text. Not by an expression for each word: compiling and first running
// them was most of what a search costs, and a request has 10 ms of CPU on Cloudflare's free plan.
const LETTER = /[\p{L}\p{N}]$/u;  // at the end of the two units before: some letters, as 𝑥, take both
function places(text, word) {
  const found = [];
  for (let at = text.indexOf(word); at >= 0 && found.length < 3; at = text.indexOf(word, at + 1))
    if (!LETTER.test(text.slice(Math.max(at - 2, 0), at))) found.push(at);
  return found;
}

// The five sections that hold the most of the words asked for: a word few sections hold counts more, in a title more still.
// A word is found where one begins, "ct" in "CTs" and not in "correct"; the rarest one is in what is shown of a section.
// It is looked for as written, then by its parts and without its plural: "label-maps" finds "label-map", then "label map".
async function search(env, request, query) {
  const asked = query.slice(0, 300).toLowerCase().match(/[\p{L}\p{N}_-]{2,}/gu) ?? [];
  const words = new Set(asked.flatMap(w => [w, ...w.split(/[-_]/)]).flatMap(w => [w, w.replace(/(?<!s)s$/, "")]).filter(w => w.length > 1));
  const all = (await sections(env, request)).map(s => ({...s, score: 0, rarest: 0, from: 0, name: s.title.toLowerCase(), low: s.text.toLowerCase()}));
  for (const word of words) {
    const found = all.map(s => places(s.low, word)), times = all.map((s, i) => (places(s.name, word).length ? 5 : 0) + found[i].length);
    const rarity = Math.log((all.length + 1) / Math.max(times.filter(Boolean).length, 1));  // + 1: above 0 for a word every section holds
    all.forEach((s, i) => {
      s.score += times[i] * rarity;
      const [at] = found[i];
      if (at != null && rarity > s.rarest) Object.assign(s, {rarest: rarity, from: at < 1000 ? 0 : Math.max(Math.min(at - 200, s.low.length - 1200), 0)});
    });
  }
  const best = all.filter(s => s.score > 0).sort((a, b) => b.score - a.score).slice(0, 5);
  return best.map(s => `# ${s.title}\n${s.url}\n\n${s.from ? "… " : ""}${s.text.slice(s.from, s.from + 1200).trim()}`).join("\n\n---\n\n")
    || `Nothing in the documentation matches. Its pages: ${SITE}/llms.txt`;
}

// What a tool answers; an error it says itself is one the model that called it can mend.
async function call(env, request, name, given) {
  const said = (text, isError = false) => ({content: [{type: "text", text}], isError});
  if (name === "search_docs")
    return typeof given.query === "string" ? said(await search(env, request, given.query)) : said("query is missing: the words to look for.", true);
  const page = typeof given.page === "string" ? given.page.trim().replace(SITE, "").match(/^\/?([\w-]*)(?:\.md|\.html)?(?:#.*)?$/)?.[1] : null;
  const reply = page != null && await asset(env, request, `/${page || "index"}.md`);
  return reply?.ok ? said(await reply.text()) : said(`No page of the documentation has this name. The pages:\n\n${await (await asset(env, request, "/llms.txt")).text()}`, true);
}

const OPEN = {"Access-Control-Allow-Origin": "*"};  // read from any origin: it is public, and knows nobody
const json = (body, status = 200, headers = {}) => Response.json(body, {status, headers: {...OPEN, ...headers}});

async function mcp(request, env) {
  const fail = (status, code, message, id, data, headers) => json({jsonrpc: "2.0", ...(id === undefined ? {} : {id}), error: {code, message, data}}, status, headers);
  if (request.method === "OPTIONS")  // a browser's preflight
    return new Response(null, {status: 204, headers: {...OPEN, "Access-Control-Allow-Methods": "POST, OPTIONS", "Access-Control-Allow-Headers": "*", "Access-Control-Max-Age": "86400"}});
  if (request.method !== "POST") return fail(405, -32600, `An MCP server: a client sends it POST requests. What it is: ${SITE}/.well-known/mcp`, undefined, undefined, {Allow: "POST, OPTIONS"});
  let sent;
  try { sent = await request.json(); } catch { return fail(400, -32700, "Parse error"); }
  const {jsonrpc, id, method, params} = sent ?? {};
  const known = ["string", "number"].includes(typeof id);
  if (jsonrpc !== "2.0" || typeof method !== "string" || !(known || id === undefined)) return fail(400, -32600, "Invalid request: one JSON-RPC 2.0 request, with a method", known ? id : undefined);
  if (id === undefined) return new Response(null, {status: 202, headers: OPEN});  // a notification

  const header = name => request.headers.get(name), meta = Object(params?._meta), asked = header("MCP-Protocol-Version");
  const version = meta[`${META}protocolVersion`] ?? asked, modern = `${META}protocolVersion` in meta || asked === MODERN;
  if (modern) {  // the headers repeat the body, for what stands between; a name out of ASCII comes in base64
    const name = header("Mcp-Name")?.replace(/^=\?base64\?([\w+/]+=*)\?=$/, (_, coded) => { try { return new TextDecoder().decode(Uint8Array.from(atob(coded), c => c.charCodeAt(0))); } catch { return ""; } });
    if (asked !== version || header("Mcp-Method") !== method || (method === "tools/call" && name !== params?.name))
      return fail(400, -32020, "Header mismatch: MCP-Protocol-Version, Mcp-Method and Mcp-Name repeat the request's _meta, method and params.name", id);
  }
  if (version != null && !(modern ? version === MODERN : LEGACY.includes(version)))
    return fail(400, -32022, "Unsupported protocol version", id, {supported: [MODERN, ...LEGACY], requested: version});
  const able = meta[`${META}clientCapabilities`];
  if (modern && !(meta[`${META}protocolVersion`] && Object(able) === able && !Array.isArray(able))) return fail(400, -32602, `Invalid params: _meta holds ${META}protocolVersion and ${META}clientCapabilities`, id);

  const answer = result => json({jsonrpc: "2.0", id, result: {...(modern && {resultType: "complete"}), ...result, _meta: {[`${META}serverInfo`]: SERVER}}});
  const kept = modern && {ttlMs: 3600000, cacheScope: "public"}, capabilities = {tools: {}};
  if (method === "tools/list") return answer({tools: TOOLS, ...kept});
  if (method === "tools/call") {
    if (!TOOLS.some(t => t.name === params?.name)) return fail(modern ? 400 : 200, -32602, `Unknown tool: ${params?.name}`, id);
    return answer(await call(env, request, params.name, params.arguments ?? {}));
  }
  if (method === "server/discover") return answer({supportedVersions: [MODERN, ...LEGACY], capabilities, instructions: INSTRUCTIONS, ...kept});
  if (method === "initialize" && !modern)
    return answer({protocolVersion: LEGACY.includes(params?.protocolVersion) ? params.protocolVersion : LEGACY[0], capabilities, serverInfo: SERVER, instructions: INSTRUCTIONS});
  if (method === "ping" && !modern) return answer({});
  return fail(modern ? 404 : 200, -32601, `Method not found: ${method}`, id);
}

// What says that the MCP server is there, and its tools, before a client connects to it.
function card(request) {
  const at = {url: new URL("/mcp", request.url).href, transport: "http", authentication: "none"};
  return json({name: SERVER.name, version: SERVER.version, description: INSTRUCTIONS, ...at, capabilities: {tools: true}, servers: [{name: "public", ...at}], tools: TOOLS});
}
const CARDS = ["/.well-known/mcp", "/.well-known/mcp.json", "/.well-known/mcp/server-card.json"];

export default {
  async fetch(request, env) {
    const {pathname} = new URL(request.url);
    if (pathname === "/mcp") return mcp(request, env);
    if (CARDS.includes(pathname)) return card(request);
    if (pathname === "/.well-known/agent-skills/index.json") return file(env, request, "/agent-skills.json");
    if (["GET", "HEAD"].includes(request.method) && wantsMarkdown(request.headers.get("Accept"))) {
      const page = await file(env, request, pathname === "/" ? "/index.md" : `${pathname}.md`);
      if (page.ok || page.status === 304) return varied(page, "text/markdown; charset=utf-8");
    }
    return varied(await env.ASSETS.fetch(request));
  },
};
