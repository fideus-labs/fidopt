// fidopt.io's accounts (fidopt/web/worker.mjs), checked without Cloudflare and without a provider: D1 stands on
// Node's SQLite, the providers on a fetch that answers as they do. Run by tests/test_site.py; exits non-zero on a failure.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {DatabaseSync} from "node:sqlite";
import worker from "../fidopt/web/worker.mjs";

const db = new DatabaseSync(":memory:");
db.exec(readFileSync(new URL("../fidopt/web/accounts.sql", import.meta.url), "utf8"));
const statement = (sql, bound = []) => ({bind: (...values) => statement(sql, values),
  all: async () => ({results: db.prepare(sql).all(...bound)}), run: async () => { db.prepare(sql).run(...bound); return {success: true}; }});
const env = {DB: {prepare: statement}, ASSETS: {fetch: async () => new Response("the site")}, SESSION_SECRET: "a secret of the test",
             ISSUES_TOKEN: "issues-token", HF_CLIENT_ID: "hf-id", HF_CLIENT_SECRET: "hf-secret", GITHUB_CLIENT_ID: "gh-id", GITHUB_CLIENT_SECRET: "gh-secret"};
const asked = [];  // what the Worker asked the providers
const issues = [];  // the repository's issues, as GitHub answers of them to who holds the token
globalThis.fetch = async (address, options = {}) => { asked.push([String(address), options]);
  if (String(address).startsWith("https://api.github.com/repos/fideus-labs/fidopt/issues")) {
    if (options.headers.Authorization !== "Bearer issues-token") return new Response("", {status: 401});
    const sent = options.body && JSON.parse(options.body), at = Number(String(address).match(/issues\/(\d+)/)?.[1]) - 1;
    if (options.method === "POST") issues.push({number: issues.length + 1, state: "open", ...sent, labels: sent.labels.map(name => ({name}))});
    if (options.method === "PATCH") Object.assign(issues[at], sent);
    return Response.json(options.method === "POST" ? issues.at(-1) : options.method === "PATCH" ? issues[at] : issues);
  }
  if (String(address).endsWith("/token") || String(address).endsWith("/access_token")) return Response.json({access_token: "provider-token"});
  if (String(address).includes("huggingface.co")) return Response.json({name: "ada", avatarUrl: "/avatars/ada.png"});
  return Response.json({login: "grace"}); };
const call = (path, {session, body, method = body ? "POST" : "GET"} = {}) => worker.fetch(new Request(`https://fidopt.io${path}`,
  {method, headers: session ? {Authorization: `Bearer ${session}`} : {}, body: body && JSON.stringify(body)}), env);
const signIn = async provider => {  // the two steps of a sign-in, the provider's page skipped
  const away = await call(`/api/login/${provider}?back=${encodeURIComponent("#/contribute/audit")}`), there = new URL(away.headers.get("Location"));
  assert.equal(away.status, 302);
  assert.equal(there.searchParams.get("redirect_uri"), `https://fidopt.io/api/callback/${provider}`);
  const back = await call(`/api/callback/${provider}?code=c&state=${there.searchParams.get("state")}`), home = new URL(back.headers.get("Location"));
  assert.equal(home.hash, "#/contribute/audit");
  return home.searchParams.get("session");
};

assert.equal(await (await call("/anything")).text(), "the site");  // the site is not this Worker's
assert.equal((await call("/api/me")).status, 401);
assert.equal((await call("/api/callback/hf?code=c&state=forged.mark")).status, 400);
const ada = await signIn("hf"), grace = await signIn("github");
assert.deepEqual(await (await call("/api/me", {session: ada})).json(), {account: "hf:ada", provider: "hf", name: "ada", avatar: "https://huggingface.co/avatars/ada.png"});
assert.equal((await call("/api/me", {session: `${ada.split(".")[0]}.forged`})).status, 401);
assert.ok(asked.some(([address, options]) => address === "https://huggingface.co/oauth/token" && String(options.body).includes("client_secret=hf-secret")));

// a reader's answers: the last one to a remark is kept, "unsure" settles nothing, and nobody votes unsigned
assert.equal((await call("/api/vote", {body: {remark: "0123456789/o001", vote: "right"}})).status, 401);
for (const [session, remark, vote] of [[ada, "0123456789/o001", "wrong"], [ada, "0123456789/o001", "right"], [ada, "0123456789/o002", "side"],
                                       [ada, "0123456789/o003", "unsure"], [ada, "0123456789/o004#aligned", "no"], [grace, "0123456789/o001", "right"]])
  assert.equal((await call("/api/vote", {session, body: {remark, vote}})).status, 200);
assert.equal((await call("/api/vote", {session: ada, body: {remark: "../etc", vote: "right"}})).status, 400);
assert.equal((await call("/api/vote", {session: ada, body: {remark: "0123456789/o004#aligned", vote: "right"}})).status, 400);
assert.deepEqual((await (await call("/api/readers")).json()).map(r => [r.name, r.provider, r.judged, r.points]), [["ada", "hf", 3, 3], ["grace", "github", 1, 1]]);

// the command line's key, and the uses it reports
const {key} = await (await call("/api/key", {session: grace, method: "POST"})).json();
for (const use of [{command: "run", dataset: "Lung250M", cases: 10}, {command: "score", dataset: "Lung250M", cases: 10}, {command: "tune", dataset: "AMOS_CTCT"}])
  assert.equal((await call("/api/use", {session: key, body: use})).status, 200);
assert.equal((await call("/api/use", {session: key, body: {command: "rm", dataset: "x"}})).status, 400);
assert.deepEqual((await (await call("/api/users")).json()).map(u => [u.name, u.calls, u.datasets, u.cases]), [["grace", 3, 2, 20]]);

// what an account brings: nobody unsigned, a name stays with the account that brought it first, and each is an
// issue on the benchmark's repository, which notifies nobody a stranger names
const liver = {kind: "dataset", name: "Liver MR 2026", about: "On Zenodo under CC BY 4.0, contours by two radiologists; ask @octocat."};
assert.equal((await call("/api/entry", {body: liver})).status, 401);
assert.deepEqual(await (await call("/api/entry", {session: ada, body: liver})).json(), {kept: true, issue: 1});
assert.equal((await call("/api/entry", {session: ada, body: {...liver, about: `${liver.about} 40 cases.`}})).status, 200);
assert.equal((await call("/api/entry", {session: grace, body: liver})).status, 409);
assert.equal((await call("/api/entry", {session: grace, body: {kind: "method", name: "x", about: "short"}})).status, 400);
assert.equal(issues.length, 1);  // brought again by its account, the issue is rewritten: no second one
assert.deepEqual([issues[0].title, issues[0].labels.map(l => l.name)], ["A dataset brought: Liver MR 2026", ["brought", "dataset"]]);
assert.ok(issues[0].body.includes("40 cases.") && issues[0].body.includes("by ada (Hugging Face)") && !issues[0].body.includes("@octocat"));
const brought = async () => (await (await call("/api/entries")).json()).map(e => [e.kind, e.name, e.account, e.by, e.issue, e.status]);
assert.deepEqual(await brought(), [["dataset", "Liver MR 2026", "hf:ada", "ada", 1, "proposed"]]);

// the maintainers decide on GitHub, and nowhere here: a label on the issue, or the issue closed
issues[0].labels.push({name: "unofficial"});
assert.equal((await brought())[0][5], "unofficial");
issues[0].labels.push({name: "accepted"});
assert.equal((await brought())[0][5], "accepted");
issues[0].labels = [{name: "brought"}]; issues[0].state = "closed";
assert.equal((await brought())[0][5], "rejected");
assert.equal((await call("/api/settle", {session: grace, body: {kind: "dataset", name: "Liver MR 2026", status: "accepted"}})).status, 404);

// five a day an account, since each opens an issue; and when GitHub does not answer nothing is kept, no status made up
for (const i of [1, 2, 3, 4, 5]) assert.equal((await call("/api/entry", {session: grace, body: {kind: "method", name: `Method ${i}`, about: "An app at someone/app."}})).status, 200);
assert.equal((await call("/api/entry", {session: grace, body: {kind: "method", name: "Method 6", about: "An app at someone/app."}})).status, 429);
env.ISSUES_TOKEN = "revoked";
assert.equal((await call("/api/entry", {session: ada, body: {kind: "method", name: "Lost", about: "An app at someone/lost."}})).status, 502);
assert.equal((await call("/api/entries")).status, 502);
env.ISSUES_TOKEN = "issues-token";
assert.ok(!(await brought()).some(e => e[1] === "Lost") && issues.length === 6);
console.log("accounts: ok");
