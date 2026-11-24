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
             ADMINS: "github:grace", HF_CLIENT_ID: "hf-id", HF_CLIENT_SECRET: "hf-secret", GITHUB_CLIENT_ID: "gh-id", GITHUB_CLIENT_SECRET: "gh-secret"};
const asked = [];  // what the Worker asked the providers
globalThis.fetch = async (address, options = {}) => { asked.push([String(address), options]);
  if (String(address).endsWith("/token") || String(address).endsWith("/access_token")) return Response.json({access_token: "provider-token"});
  if (String(address).includes("huggingface.co")) return Response.json({name: "ada", avatarUrl: "/avatars/ada.png"});
  return Response.json({login: "grace"}); };
const call = (path, {session, body, method = body ? "POST" : "GET"} = {}) => worker.fetch(new Request(`https://fidopt.io${path}`,
  {method, headers: session ? {Authorization: `Bearer ${session}`} : {}, body: body && JSON.stringify(body)}), env);
const signIn = async provider => {  // the two steps of a sign-in, the provider's page skipped
  const away = await call(`/api/login/${provider}?back=${encodeURIComponent("#/scout/segmentation")}`), there = new URL(away.headers.get("Location"));
  assert.equal(away.status, 302);
  assert.equal(there.searchParams.get("redirect_uri"), `https://fidopt.io/api/callback/${provider}`);
  const back = await call(`/api/callback/${provider}?code=c&state=${there.searchParams.get("state")}`), home = new URL(back.headers.get("Location"));
  assert.equal(home.hash, "#/scout/segmentation");
  return home.searchParams.get("session");
};

assert.equal(await (await call("/anything")).text(), "the site");  // the site is not this Worker's
assert.equal((await call("/api/me")).status, 401);
assert.equal((await call("/api/callback/hf?code=c&state=forged.mark")).status, 400);
const ada = await signIn("hf"), grace = await signIn("github");
assert.deepEqual(await (await call("/api/me", {session: ada})).json(), {account: "hf:ada", provider: "hf", name: "ada", avatar: "https://huggingface.co/avatars/ada.png", admin: false});
assert.equal((await call("/api/me", {session: `${ada.split(".")[0]}.forged`})).status, 401);
assert.ok(asked.some(([address, options]) => address === "https://huggingface.co/oauth/token" && String(options.body).includes("client_secret=hf-secret")));

// a reader's answers: the last one to a remark is kept, "unsure" settles nothing, and nobody votes unsigned
assert.equal((await call("/api/vote", {body: {remark: "0123456789/o001", vote: "right"}})).status, 401);
for (const [session, remark, vote] of [[ada, "0123456789/o001", "wrong"], [ada, "0123456789/o001", "right"], [ada, "0123456789/o002", "side"],
                                       [ada, "0123456789/o003", "unsure"], [grace, "0123456789/o001", "right"]])
  assert.equal((await call("/api/vote", {session, body: {remark, vote}})).status, 200);
assert.equal((await call("/api/vote", {session: ada, body: {remark: "../etc", vote: "right"}})).status, 400);
assert.deepEqual((await (await call("/api/readers")).json()).map(r => [r.name, r.provider, r.judged, r.points]), [["ada", "hf", 2, 2], ["grace", "github", 1, 1]]);

// the command line's key, and the uses it reports
const {key} = await (await call("/api/key", {session: grace, method: "POST"})).json();
for (const use of [{command: "run", dataset: "Lung250M", cases: 10}, {command: "score", dataset: "Lung250M", cases: 10}, {command: "tune", dataset: "AMOS_CTCT"}])
  assert.equal((await call("/api/use", {session: key, body: use})).status, 200);
assert.equal((await call("/api/use", {session: key, body: {command: "rm", dataset: "x"}})).status, 400);
assert.deepEqual((await (await call("/api/users")).json()).map(u => [u.name, u.calls, u.datasets, u.cases]), [["grace", 3, 2, 20]]);

// what an account brings: nobody unsigned, and a name stays with the account that brought it first
const liver = {kind: "dataset", name: "Liver MR 2026", about: "On Zenodo under CC BY 4.0, contours by two radiologists."};
assert.equal((await call("/api/entry", {body: liver})).status, 401);
assert.equal((await call("/api/entry", {session: ada, body: liver})).status, 200);
assert.equal((await call("/api/entry", {session: ada, body: {...liver, about: `${liver.about} 40 cases.`}})).status, 200);
assert.equal((await call("/api/entry", {session: grace, body: liver})).status, 409);
assert.equal((await call("/api/entry", {session: grace, body: {kind: "method", name: "x", about: "short"}})).status, 400);
assert.deepEqual((await (await call("/api/entries")).json()).map(e => [e.kind, e.name, e.account, e.by, e.status, e.about.endsWith("40 cases.")]),
                 [["dataset", "Liver MR 2026", "hf:ada", "ada", "proposed", true]]);

// a maintainer's decision: theirs alone; checked to run, what was brought is unofficial until accepted
assert.equal((await call("/api/settle", {session: ada, body: {kind: "dataset", name: "Liver MR 2026", status: "accepted"}})).status, 403);
assert.equal((await call("/api/settle", {session: grace, body: {kind: "dataset", name: "Liver MR 2026", status: "unofficial"}})).status, 200);
assert.equal((await (await call("/api/entries")).json())[0].status, "unofficial");
assert.equal((await call("/api/settle", {session: grace, body: {kind: "dataset", name: "Liver MR 2026", status: "official"}})).status, 400);
assert.equal((await call("/api/settle", {session: grace, body: {kind: "dataset", name: "Liver MR 2026", status: "accepted"}})).status, 200);
assert.equal((await (await call("/api/entries")).json())[0].status, "accepted");
assert.equal((await (await call("/api/me", {session: grace})).json()).admin, true);

// the maintainers are told of what is brought, once, by an issue that notifies nobody a stranger names
const issues = () => asked.filter(([address]) => address === "https://api.github.com/repos/fideus-labs/fidopt/issues");
assert.equal(issues().length, 0);  // no token: no issue
env.ISSUES_TOKEN = "issues-token";
const mine = {kind: "method", name: "My method", about: "An app at someone/my-app:v1, ask @octocat how it runs."};
assert.equal((await call("/api/entry", {session: ada, body: mine})).status, 200);
assert.equal((await call("/api/entry", {session: ada, body: {...mine, about: `${mine.about} Updated.`}})).status, 200);
const [[, sent], ...more] = issues();
assert.equal(more.length, 0);
assert.equal(sent.headers.Authorization, "Bearer issues-token");
assert.ok(JSON.parse(sent.body).title === "A method brought: My method" && !JSON.parse(sent.body).body.includes("@octocat") && JSON.parse(sent.body).body.includes("by ada (Hugging Face)"));
console.log("accounts: ok");
