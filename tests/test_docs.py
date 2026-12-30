"""The documentation as an agent reads it: built as docs.fidopt.io serves it, then asked of its Worker under node."""
import hashlib
import json
import re
import subprocess
import sys
from fnmatch import fnmatchcase
from pathlib import Path

import pytest

from fidopt.site import api

ROOT = Path(__file__).parents[1]
URL = "https://docs.fidopt.io/"


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("docs")
    subprocess.run([sys.executable, "-m", "sphinx", "-W", "-q", "-b", "html", "-d", str(out / "doctrees"), str(ROOT / "docs"), str(out / "html")], check=True)
    return out / "html"


def pages(built: Path) -> list:
    """The pages of the sitemap, by the name of their file."""
    return [address.removeprefix(URL) or "index" for address in re.findall("<loc>(.*?)</loc>", (built / "sitemap.xml").read_text())]


def words(markdown: str) -> str:
    """A page's Markdown without its code, where a link is no link."""
    return re.sub(r"^\s*```.*?^\s*```|`[^`\n]+`", "", markdown, flags=re.M | re.S)


def test_every_page_is_in_markdown_with_links_that_hold_away_from_the_site(built):
    """/<page>.md: it opens with where every page is listed, holds nothing only Sphinx reads, and each of its links is
    whole; one to the documentation leads to a file of it."""
    assert len(pages(built)) > 10
    for name in pages(built):
        text = (built / f"{name}.md").read_text()
        assert text.startswith("> ") and f"[llms.txt]({URL}llms.txt)" in text.splitlines()[0]
        assert (built / "_sources" / f"{name}.md.txt").read_text() == text  # what "Copy page" copies
        assert not re.search(r"^```\{|^\([\w-]+\)=$", text, re.M), name
        for link in re.findall(r"\]\(([^)\s]+)\)", words(text)):
            assert re.match(r"https?://|#", link), (name, link)
            if link.startswith(URL):
                path = link.removeprefix(URL).split("#")[0].removesuffix(".html") or "index"
                assert (built / path).is_file() or (built / f"{path}.html").is_file(), (name, link)
    assert "### fidopt score" in (built / "commands.md").read_text()  # what a page takes from elsewhere is written in it


def test_the_lists_for_agents_name_the_markdown_of_every_page(built):
    """llms.txt links each page's Markdown and nothing else, llms-full.txt holds each page once under its address, and
    skill.md is announced with its digest."""
    listed = (built / "llms.txt").read_text()
    assert re.findall(r"^- \[[^]]+\]\((\S+)\): \S", listed, re.M) == [f"{URL}{name}.md" for name in pages(built)] == re.findall(r"\]\((\S+)\)", listed)
    full = (built / "llms-full.txt").read_text()
    assert re.findall(r"^Source: (\S+)$", full, re.M) == [f"{URL}{name}.md" for name in pages(built)]
    assert all((built / f"{name}.md").read_text().split("\n\n", 1)[1] in full for name in pages(built))
    [skill] = json.loads((built / "agent-skills.json").read_text())["skills"]
    served = (built / "skill.md").read_bytes()
    assert skill["digest"] == f"sha256:{hashlib.sha256(served).hexdigest()}" and skill["url"] == "/skill.md"
    assert (built / "skill.md").read_text().startswith(f"---\nname: {skill['name']}\ndescription: {skill['description']}\n") and len(skill["description"]) <= 1024


def test_a_page_in_html_opens_with_where_its_markdown_is(built):
    """The first words of every page's body, before the theme's menus, lead an agent to its Markdown and to llms.txt."""
    for name in pages(built):
        html = (built / f"{name}.html").read_text()
        first = re.search(r"<body><p [^>]*>(.*?)</p>", html)
        assert first and f'href="/{name}.md"' in first[1] and 'href="/llms.txt"' in first[1], name
        assert f'<link rel="alternate" type="text/markdown" href="{name}.md">' in html
    assert "For AI agents" not in (built / "search.html").read_text()  # no Markdown of it


WORKER = r"""
import {readFileSync, existsSync} from "node:fs";
const {default: worker} = await import(process.argv[1]);
const built = process.argv[2], asks = JSON.parse(process.argv[3]);
const type = path => path.endsWith(".md") ? "text/markdown" : path.endsWith(".html") ? "text/html" : path.endsWith(".json") ? "application/json" : "text/plain";
const ASSETS = {async fetch(request) {  // the assets as Cloudflare serves them: /read is read.html, GET and HEAD only
  const {pathname} = new URL(request.url ?? request);
  if (!["GET", "HEAD", undefined].includes(request.method)) return new Response(null, {status: 405});
  if (pathname.endsWith(".md") && request.headers?.get("If-None-Match") === '"kept"') return new Response(null, {status: 304});
  const path = [pathname === "/" ? "/index.html" : pathname, `${pathname}.html`].find(p => existsSync(built + p) && !p.endsWith("/"));
  return path ? new Response(request.method === "HEAD" ? null : readFileSync(built + path), {headers: {"Content-Type": type(path)}}) : new Response(null, {status: 404});
}};
const said = [];
for (const {path, method = "GET", headers = {}, body} of asks) {
  const reply = await worker.fetch(new Request(`https://docs.fidopt.io${path}`, {method, headers, body}), {ASSETS});
  said.push([reply.status, reply.headers.get("Content-Type"), reply.headers.get("Vary"), await reply.text(), Object.fromEntries(reply.headers)]);
}
console.log(JSON.stringify(said));
"""


def test_every_page_links_the_privacy_page(built):
    """The documentation is measured as fidopt.io is: each of its pages leads to what is said of it."""
    for name in pages(built):
        assert 'href="https://fidopt.io/privacy/"' in (built / f"{name}.html").read_text(), name


def answers(built: Path, *asks) -> list:
    """What the Worker answers to each request: its status, its media type, its Vary, its body, all its headers."""
    run = subprocess.run(["node", "--input-type=module", "-e", WORKER, str(ROOT / "docs/worker.mjs"), str(built), json.dumps(asks)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def ask(built: Path, *asks) -> list:
    """The same, without all the headers."""
    return [answer[:4] for answer in answers(built, *asks)]


def rpc(method, params=None, headers=None, **more) -> dict:
    return {"path": "/mcp", "method": "POST", "headers": headers or {}, "body": json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params, **more})}


def test_the_worker_serves_a_page_in_markdown_to_a_reader_that_asks(built):
    """docs/worker.mjs: a page's Markdown for Accept: text/markdown, its HTML otherwise, both saying they vary with
    Accept; a file is itself whatever is asked, and an address that is no file stays a 404. One that opens with // is a
    path, not another host's."""
    accept = lambda path, kind: {"path": path, "headers": {"Accept": kind}}
    home, page, html, listed, missing, search = ask(built, accept("/", "text/markdown"), accept("/read", "text/markdown, text/html;q=0.9"), accept("/read", "text/html,*/*"),
                                                    accept("/llms.txt", "text/markdown"), accept("/nope", "text/markdown"), accept("/search", "text/markdown"))
    doubled, no_host = ask(built, accept("//read", "text/markdown"), accept("//a:b/c", "text/markdown"))
    markdown = "text/markdown; charset=utf-8"
    assert home == [200, markdown, "Accept", (built / "index.md").read_text()]
    assert page == [200, markdown, "Accept", (built / "read.md").read_text()]
    assert html == [200, "text/html", "Accept", (built / "read.html").read_text()]
    assert listed[:2] == [200, "text/plain"] and missing[0] == 404 and search[:2] == [200, "text/html"]
    assert doubled == page and no_host[0] == 404


def test_an_agent_finds_the_skill_and_the_mcp_server(built):
    """Under /.well-known/, which the build cannot write since the workflow's artifact holds no hidden folder."""
    skills, *cards = ask(built, *({"path": f"/.well-known/{path}"} for path in ("agent-skills/index.json", "mcp", "mcp.json", "mcp/server-card.json")))
    assert skills[:2] == [200, "application/json"] and json.loads(skills[3]) == json.loads((built / "agent-skills.json").read_text())
    assert cards[0] == cards[1] == cards[2] and cards[0][:2] == [200, "application/json"]
    card = json.loads(cards[0][3])
    assert card["url"] == card["servers"][0]["url"] == f"{URL}mcp" and [t["name"] for t in card["tools"]] == ["search_docs", "read_page"]


def test_the_mcp_server_searches_and_reads_the_pages(built):
    """The two tools, for a client that opens with initialize (revision 2025-11-25 and before)."""
    call = lambda name, **arguments: rpc("tools/call", {"name": name, "arguments": arguments})
    opened, noted, tools, found, hyphened, plural, nothing, *read, missing, untold, unknown, broken, got = ask(
        built, rpc("initialize", {"protocolVersion": "2025-06-18"}), {"path": "/mcp", "method": "POST", "body": '{"jsonrpc":"2.0","method":"notifications/initialized"}'},
        rpc("tools/list", headers={"MCP-Protocol-Version": "2025-06-18"}), call("search_docs", query="displacement field convention"),
        call("search_docs", query="displacement-field"), call("search_docs", query="benchmarks"), call("search_docs", query="zzzz"),
        call("read_page", page="protocol"), call("read_page", page=f"{URL}protocol.md#rank"), call("read_page", page="/protocol"),
        call("read_page", page="../secret"), call("search_docs"), call("nope"), {"path": "/mcp", "method": "POST", "body": "{"}, {"path": "/mcp"})
    result = lambda reply: json.loads(reply[3])["result"]
    assert result(opened)["protocolVersion"] == "2025-06-18" and result(opened)["capabilities"] == {"tools": {}}
    assert noted[0] == 202 and noted[3] == ""
    assert [t["name"] for t in result(tools)["tools"]] == ["search_docs", "read_page"] and set(result(tools)) == {"tools", "_meta"}
    assert all(result(r)["content"][0]["text"].startswith(f"# Protocol: 2. The field and its convention\n{URL}protocol.md\n\n") for r in (found, hyphened))
    assert "benchmark" in result(plural)["content"][0]["text"]
    assert "Nothing" in result(nothing)["content"][0]["text"]
    assert [result(r)["content"][0]["text"] for r in read] == [(built / "protocol.md").read_text()] * 3
    # an error the model that called can mend: the tool's own; the others are the protocol's
    assert result(missing)["isError"] and f"{URL}protocol.md" in result(missing)["content"][0]["text"] and result(untold)["isError"]
    assert json.loads(unknown[3])["error"]["code"] == -32602
    assert (broken[0], json.loads(broken[3])["error"]["code"], got[0]) == (400, -32700, 405)


def test_the_mcp_server_answers_a_request_that_says_its_version_itself(built):
    """Revision 2026-07-28: no handshake, the version and the capabilities in _meta, repeated in the headers."""
    prefix, version = "io.modelcontextprotocol/", "2026-07-28"
    meta = lambda v=version: {"_meta": {f"{prefix}protocolVersion": v, f"{prefix}clientCapabilities": {}}}
    head = lambda method, v=version, **more: {"MCP-Protocol-Version": v, "Mcp-Method": method, **more}
    replies = ask(built, rpc("server/discover", meta(), head("server/discover")), rpc("tools/list", meta(), head("tools/list")),
                  rpc("tools/call", {"name": "read_page", "arguments": {"page": "api"}, **meta()}, head("tools/call", **{"Mcp-Name": "=?base64?cmVhZF9wYWdl?="})),
                  rpc("tools/call", {"name": "read_page", **meta()}, head("tools/call", **{"Mcp-Name": "search_docs"})), rpc("tools/list", meta(), head("tools/call")),
                  rpc("tools/list", meta("1900-01-01"), head("tools/list", "1900-01-01")), rpc("tools/list", {"_meta": "x"}, head("tools/list")), rpc("initialize", meta(), head("initialize")))
    bodies = [json.loads(reply[3]) for reply in replies]
    discovered, listed, read = (body["result"] for body in bodies[:3])
    assert discovered["supportedVersions"][0] == version and discovered["_meta"][f"{prefix}serverInfo"]["name"] == "fidopt-docs"
    assert all(r["resultType"] == "complete" and r["ttlMs"] >= 0 and r["cacheScope"] == "public" for r in (discovered, listed))
    assert read["content"][0]["text"] == (built / "api.md").read_text()
    # headers that say another thing, twice; a version unknown; no version nor capabilities; a method of before
    assert [(reply[0], body["error"]["code"]) for reply, body in zip(replies[3:], bodies[3:])] == [(400, -32020), (400, -32020), (400, -32022), (400, -32602), (404, -32601)]
    assert version in bodies[5]["error"]["data"]["supported"]


def test_the_worker_keeps_the_method_and_the_revalidation_of_a_request_for_markdown(built):
    """HEAD has the page's headers and no body, a page the reader has kept is a 304, and what is no read is not answered
    with a page."""
    accept = {"Accept": "text/markdown"}
    head, kept, post = ask(built, {"path": "/read", "method": "HEAD", "headers": accept}, {"path": "/read", "headers": {**accept, "If-None-Match": '"kept"'}},
                           {"path": "/read", "method": "POST", "headers": accept, "body": "x"})
    assert head == [200, "text/markdown; charset=utf-8", "Accept", ""]
    assert kept[0] == 304 and kept[2:] == ["Accept", ""] and post[0] == 405


def test_the_mcp_server_is_open_to_a_browser_of_any_origin(built):
    """A preflight is answered, and every answer, an error or a notification's too, can be read from another origin."""
    replies = answers(built, {"path": "/mcp", "method": "OPTIONS"}, {"path": "/mcp"}, rpc("ping"), {"path": "/mcp", "method": "POST", "body": '{"jsonrpc":"2.0","method":"notifications/initialized"}'},
                      {"path": "/.well-known/mcp"})
    assert [reply[0] for reply in replies] == [204, 405, 200, 202, 200]
    assert all(reply[4]["access-control-allow-origin"] == "*" for reply in replies)
    assert "POST" in replies[0][4]["access-control-allow-methods"] and replies[0][4]["access-control-allow-headers"] == "*"
    assert replies[1][4]["allow"] == "POST, OPTIONS"


def test_the_mcp_server_refuses_what_is_no_request_of_the_protocol(built):
    """A body that is no single request of JSON-RPC 2.0, a notification too, and, for a client of before, a version or a
    method the server does not know."""
    post = lambda body: {"path": "/mcp", "method": "POST", "body": json.dumps(body)}
    replies = ask(built, post(None), post([{"jsonrpc": "2.0", "id": 1, "method": "ping"}]), post({"jsonrpc": "2.0", "id": 1}), post({"jsonrpc": "2.0", "id": None, "method": "ping"}),
                  post({"jsonrpc": "1.0", "id": 1, "method": "tools/list"}), post({"method": "notifications/initialized"}),
                  rpc("ping", headers={"MCP-Protocol-Version": "1900-01-01"}), rpc("resources/list"), rpc("tools/call"))
    assert [(reply[0], json.loads(reply[3])["error"]["code"]) for reply in replies] == [(400, -32600)] * 6 + [(400, -32022), (200, -32601), (200, -32602)]
    assert [json.loads(reply[3]).get("id", "none") for reply in replies[:6]] == ["none", "none", 1, "none", 1, "none"]  # the request's, where it can be read
    assert json.loads(replies[7][3])["id"] == 1


def test_the_mcp_server_s_defaults(built):
    """initialize at a version it does not have gets its latest of before, ping an empty result; a tool called without
    arguments, or with one of another type, says what it needs; no page's name is the home page."""
    call = lambda **params: rpc("tools/call", params)
    opened, ping, bare, number, home = (json.loads(reply[3])["result"] for reply in ask(
        built, rpc("initialize", {"protocolVersion": "1900-01-01"}), rpc("ping"), call(name="search_docs"), call(name="read_page", arguments={"page": 3}),
        call(name="read_page", arguments={"page": URL})))
    assert opened["protocolVersion"] == "2025-11-25" and opened["serverInfo"]["name"] == "fidopt-docs"
    assert set(ping) == {"_meta"}  # the official client refuses any other field, resultType too, which is of the version after
    assert bare["isError"] and "query" in bare["content"][0]["text"]
    assert number["isError"] and f"{URL}index.md" in number["content"][0]["text"]
    assert not home["isError"] and home["content"][0]["text"] == (built / "index.md").read_text()


def test_the_mcp_server_refuses_a_modern_request_it_cannot_match(built):
    """Revision 2026-07-28: a name in base64 that is none, a tool it does not have, a method of before; a version that is
    null, whether a header says one or not, and capabilities that are no object."""
    prefix, version = "io.modelcontextprotocol/", "2026-07-28"
    says = lambda v=version, capabilities={}: {"_meta": {f"{prefix}protocolVersion": v, f"{prefix}clientCapabilities": capabilities}}
    meta, head = says(), lambda method, **more: {"MCP-Protocol-Version": version, "Mcp-Method": method, **more}
    replies = ask(built, rpc("tools/call", {"name": "read_page", **meta}, head("tools/call", **{"Mcp-Name": "=?base64?_?="})),
                  rpc("tools/call", {"name": "nope", **meta}, head("tools/call", **{"Mcp-Name": "nope"})), rpc("ping", meta, head("ping")),
                  rpc("tools/list", says(None), head("tools/list")), rpc("tools/list", says(None), {"Mcp-Method": "tools/list"}),
                  *(rpc("tools/list", says(capabilities=c), head("tools/list")) for c in (None, True, "x", [])))
    assert [(reply[0], json.loads(reply[3]).get("error", {}).get("code")) for reply in replies] == [(400, -32020), (400, -32602), (404, -32601)] + [(400, -32602)] * 6


def test_search_ranks_the_sections_and_cuts_what_it_gives(tmp_path):
    """At most five sections, each cut to 1200 characters; a word in a title counts more than in a text, a rare word more
    than a common one, and a line of code that opens with # is no title."""
    page = lambda name, text: f"---\n\nSource: {URL}{name}.md\n\n{text}\n"
    (tmp_path / "llms-full.txt").write_text("# docs\n\n" + page("one", "# One\n\ncommon landmark\n\n## Landmark\n\ncommon\n\n```bash\n# comment\nfenced\n```\n\n## Rare\n\nunique")
                                            + page("two", "# Two\n\n" + "\n\n".join(f"## Part {i}\n\ncommon {'x' * 2000}" for i in range(7))))
    search = lambda query: rpc("tools/call", {"name": "search_docs", "arguments": {"query": query}})
    title, code, rare, common, empty = (json.loads(reply[3])["result"]["content"][0]["text"] for reply in ask(
        tmp_path, search("LANDMARK"), search("fenced"), search("common unique"), search("common"), search(" ? ")))
    titles = lambda text: re.findall(r"^# (.+)\nhttps", text, re.M)
    assert titles(title) == ["One: Landmark", "One"] and f"\n{URL}one.md\n" in title
    assert titles(code) == ["One: Landmark"] and "# comment\nfenced" in code
    assert titles(rare)[0] == "One: Rare" and "unique\n\n---\n\n#" in rare  # without the rule that ends its page
    assert len(titles(common)) == 5 and all(len(part.split("\n\n", 1)[1]) <= 1200 for part in common.split("\n\n---\n\n"))
    assert empty.startswith("Nothing")


def test_search_finds_a_word_where_it_begins_and_shows_it(tmp_path):
    """"ct" is in "CTs" and "mean_ct", not in "correct" nor "𝑥ct", in a title or a text; a section that holds the word far from its
    start is shown from a little before the rarest one asked for, or its last 1200 characters, and one that holds it near
    its start from there. A word that every section holds finds them too."""
    far = f"opening common {'x ' * 900}then a CTs scan {'y ' * 900}"
    (tmp_path / "llms-full.txt").write_text(f"# docs\n\n---\n\nSource: {URL}one.md\n\n# One\n\n## Correct\n\ncorrect, exact, 𝑥ct\n\n## Far\n\n{far}\n\n## Near\n\nexact mean_ct\n\n## End\n\n{'z ' * 900}ct\n\n## Common\n\ncommon\n")
    search = lambda query: rpc("tools/call", {"name": "search_docs", "arguments": {"query": query}})
    alone, both, every = (dict(re.findall(r"^# One: (\w+)\nhttps\S+\n\n(.*)", json.loads(reply[3])["result"]["content"][0]["text"], re.M)) for reply in ask(
        tmp_path, search("CT"), search("common scan"), search("one")))
    assert set(alone) == {"Far", "Near", "End"} and alone["Near"] == "exact mean_ct"
    assert alone["Far"].startswith("… x ") and "then a CTs scan y" in alone["Far"] and len(alone["Far"]) <= 1202
    assert alone["End"].endswith("z ct") and len(alone["End"]) > 1190
    assert "scan" in both["Far"] and both["Common"] == "common"
    assert set(every) == {"Correct", "Far", "Near", "End"}  # with the page's opening, the first five


def test_search_finds_a_word_written_another_way(tmp_path):
    """A compound finds its parts and a plural its singular, after what is written as asked; "loss" is no plural."""
    (tmp_path / "llms-full.txt").write_text(f"# docs\n\n---\n\nSource: {URL}one.md\n\n# One\n\n## Apart\n\na label map, lost\n\n## Joined\n\na label-map\n\n## Coded\n\na label_map\n\n## Other\n\nnone\n")
    search = lambda query: rpc("tools/call", {"name": "search_docs", "arguments": {"query": query}})
    hyphened, coded, plural, loss = (re.findall(r"^# One: (\w+)\nhttps", json.loads(reply[3])["result"]["content"][0]["text"], re.M) for reply in ask(
        tmp_path, search("label-map"), search("label_map"), search("Label-Maps"), search("loss")))
    assert hyphened == plural == ["Joined", "Apart", "Coded"] and coded == ["Coded", "Apart", "Joined"]
    assert loss == []


def test_each_mode_deploys_its_worker_with_its_files(built, tmp_path):
    """cloudflare.config.ts and wrangler.config.ts, evaluated with cf's and wrangler's helpers replaced by the identity:
    without a mode the boards, with the workflow's --mode docs the documentation, its Worker first on every page
    and address it answers itself, and not on the files it would only pass on."""
    for package, module, source in (("cf", "config", "export const defineConfig = c => c, bindings = {assets: () => 'assets'};"),
                                    ("wrangler", "experimental-config", "export const defineWranglerConfig = c => c;")):
        folder = tmp_path / "node_modules" / package
        folder.mkdir(parents=True)
        (folder / "index.mjs").write_text(source)
        (folder / "package.json").write_text(json.dumps({"name": package, "exports": {f"./{module}": "./index.mjs"}}))
    for name in ("cloudflare", "wrangler"):  # no types in them: they are JavaScript as they are
        (tmp_path / f"{name}.mjs").write_text((ROOT / f"{name}.config.ts").read_text())
    (tmp_path / "main.mjs").write_text("""import cf from "./cloudflare.mjs"; import wrangler from "./wrangler.mjs";
console.log(JSON.stringify([undefined, "docs"].map(mode => ({...cf({mode}).worker, folder: wrangler({mode}).assetsDirectory}))));""")
    run = subprocess.run(["node", str(tmp_path / "main.mjs")], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    workers = json.loads(run.stdout)
    assert [(w["name"], w["domains"], w["entrypoint"], w["folder"]) for w in workers] == [
        ("fidopt", ["fidopt.io"], "fidopt/web/worker.mjs", "_build/site"), ("fidopt-docs", ["docs.fidopt.io"], "docs/worker.mjs", "_build/docs")]
    assert all((ROOT / w["entrypoint"]).is_file() and w["env"] == {"ASSETS": "assets"} and w["previewUrls"] for w in workers)
    assert "/api/*" in workers[0]["assets"]["runWorkerFirst"]
    rules = workers[1]["assets"]["runWorkerFirst"]  # one that opens with ! wins over the others, in any order
    first = lambda path: any(fnmatchcase(path, r) for r in rules) and not any(fnmatchcase(path, r[1:]) for r in rules if r[0] == "!")
    assert all(first(f"/{name}{suffix}") for name in pages(built) for suffix in ("", ".html"))
    assert all(map(first, ("/", "/mcp", "/.well-known/mcp", "/.well-known/mcp.json", "/.well-known/mcp/server-card.json", "/.well-known/agent-skills/index.json")))
    assert not any(map(first, ("/read.md", "/skill.md", "/llms.txt", "/llms-full.txt", "/robots.txt", "/_sources/read.md.txt", "/searchindex.js", "/sitemap.xml", "/_static/a.css")))
    workflow = (ROOT / ".github/workflows/website.yml").read_text()
    assert re.findall(r"npx cf (?:previews )?deploy(?: --mode (\w+))?", workflow) == ["", "docs", "", "docs"]


def test_the_api_is_named_at_the_version_the_site_writes():
    """The documentation and the two Workers give the API's addresses by hand: each is under api.ROOT, the one version there is."""
    files = [*(ROOT / "docs").glob("*.md"), ROOT / "docs/worker.mjs", ROOT / "fidopt/web/worker.mjs", ROOT / "fidopt/web/index.html"]
    named = {f.relative_to(ROOT).as_posix(): set(re.findall(r"/(api/v\d+)", f.read_text())) for f in files}
    assert {name: roots for name, roots in named.items() if roots} == dict.fromkeys(
        ("docs/api.md", "docs/skill.md", "docs/worker.mjs", "fidopt/web/worker.mjs", "fidopt/web/index.html"), {api.ROOT})
