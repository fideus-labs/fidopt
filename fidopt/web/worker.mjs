// fidopt.io's accounts: who reviews and who runs the benchmark. The site stays what `fidopt site` writes, served as
// it is (env.ASSETS); this Worker answers only /api/…:
//   GET  /api/login/hf | github     to the provider's sign-in, then /api/callback/… and back to the page, signed in
//   GET  /api/me                    the account of the session sent as "Authorization: Bearer …"
//   POST /api/vote                  {remark, vote}: a reader's answer to a remark of KonfAI Scout, their last one kept
//   GET  /api/readers               the readers' board: remarks settled and points, the most first
//   POST /api/key                   a key for the command line (fidopt login KEY), a session that lasts a year
//   POST /api/use                   {command, dataset, cases}: one use of the benchmark, sent by a signed-in command line
//   GET  /api/users                 the users' board: calls, datasets and cases, the most calls first
//   POST /api/entry                 {kind, name, about}: a method or a dataset brought to the benchmark, under the
//                                   account that brings it; nobody brings one unsigned, and a name has one account.
//                                   It opens an issue on the benchmark's repository: the maintainers decide there
//   GET  /api/entries               what was brought, the latest first, each with its issue's status
// What is brought is decided on GitHub, by who maintains the repository, and nowhere here: the issue's label
// "unofficial" (checked to run: its results are shown, ranked nowhere official) or "accepted", or the issue closed
// without either (rejected). ISSUES_TOKEN is a token that may read and write the repository's issues.
// An account is its provider and its name there ("hf:name", "github:name"). The provider's token is used once, to
// read that name, and kept nowhere: what the browser holds is a session this Worker signed (SESSION_SECRET).
// Bindings: DB (D1, accounts.sql), ASSETS, and the secrets SESSION_SECRET, HF_CLIENT_ID, HF_CLIENT_SECRET,
// GITHUB_CLIENT_ID, GITHUB_CLIENT_SECRET and ISSUES_TOKEN.
const PROVIDERS = {
  hf: {authorize: "https://huggingface.co/oauth/authorize", token: "https://huggingface.co/oauth/token",
       user: "https://huggingface.co/api/whoami-v2", scope: "openid profile", name: user => user.name},
  github: {authorize: "https://github.com/login/oauth/authorize", token: "https://github.com/login/oauth/access_token",
           user: "https://api.github.com/user", scope: "read:user", name: user => user.login},
};
const VOTES = new Set(["right", "wrong", "side", "unsure"]), ASKED = new Set(["yes", "no", "unsure"]), COMMANDS = new Set(["run", "score", "tune", "submit"]), KINDS = new Set(["method", "dataset"]);
const POINTS = 1;  // a remark settled, as web/scout.js counts it ("unsure" settles nothing)
const DAY = 86400;
const ISSUES = "https://api.github.com/repos/fideus-labs/fidopt/issues";
const github = (env, address, options = {}) => fetch(address, {...options,
  headers: {Authorization: `Bearer ${env.ISSUES_TOKEN}`, Accept: "application/vnd.github+json", "User-Agent": "fidopt.io"}});
const statusOf = issue => { const labels = (issue?.labels ?? []).map(l => l.name);
  return labels.includes("accepted") ? "accepted" : labels.includes("unofficial") ? "unofficial" : issue?.state === "closed" ? "rejected" : "proposed"; };

const text = new TextEncoder();
const base64 = bytes => btoa(String.fromCharCode(...new Uint8Array(bytes))).replaceAll("+", "-").replaceAll("/", "_").replaceAll("=", "");
async function mark(env, body) {
  const key = await crypto.subtle.importKey("raw", text.encode(env.SESSION_SECRET), {name: "HMAC", hash: "SHA-256"}, false, ["sign"]);
  return base64(await crypto.subtle.sign("HMAC", key, text.encode(body)));
}
// What this Worker signed, good for some seconds: a session (an account), or the state of a sign-in under way.
async function seal(env, data, seconds) {
  const body = base64(text.encode(JSON.stringify({...data, until: Math.floor(Date.now() / 1000) + seconds})));
  return `${body}.${await mark(env, body)}`;
}
async function unseal(env, token) {
  const [body, signed] = String(token ?? "").split(".");
  if (!body || signed !== await mark(env, body)) return null;  // ponytail: not a constant-time compare; the mark is a MAC over a public body
  const data = JSON.parse(atob(body.replaceAll("-", "+").replaceAll("_", "/")));
  return data.until > Date.now() / 1000 ? data : null;
}
const json = (data, status = 200) => Response.json(data, {status, headers: {"Cache-Control": "no-store"}});
const shown = account => { const [provider, ...name] = account.split(":"); return {account, provider, name: name.join(":")}; };

async function api(request, env, url) {
  const [, , what, which] = url.pathname.split("/"), provider = PROVIDERS[which], id = which?.toUpperCase();
  const callback = `${url.origin}/api/callback/${which}`;
  if (what === "login" && provider) {  // back: the page to return to, an address of the site's own
    const asked = url.searchParams.get("back") ?? "", back = /^#\/[\w/+@.-]{0,200}$/.test(asked) ? asked : "";
    const state = await seal(env, {provider: which, back}, 600);
    return Response.redirect(`${provider.authorize}?${new URLSearchParams({client_id: env[`${id}_CLIENT_ID`], redirect_uri: callback, scope: provider.scope, response_type: "code", state})}`, 302);
  }
  if (what === "callback" && provider) {
    const state = await unseal(env, url.searchParams.get("state"));
    if (state?.provider !== which || !url.searchParams.get("code")) return json({error: "this sign-in has expired: start again"}, 400);
    const granted = await (await fetch(provider.token, {method: "POST", headers: {Accept: "application/json"},
      body: new URLSearchParams({client_id: env[`${id}_CLIENT_ID`], client_secret: env[`${id}_CLIENT_SECRET`], code: url.searchParams.get("code"),
                                 redirect_uri: callback, grant_type: "authorization_code"})})).json();
    const user = granted.access_token && await (await fetch(provider.user, {headers: {Authorization: `Bearer ${granted.access_token}`, Accept: "application/json", "User-Agent": "fidopt"}})).json();
    const name = user && provider.name(user);
    if (!name) return json({error: "the provider did not say who you are"}, 502);
    const picture = String(user.avatarUrl ?? user.avatar_url ?? ""), avatar = picture.startsWith("/") ? `https://huggingface.co${picture}` : picture;
    const session = await seal(env, {account: `${which}:${name}`, avatar}, 30 * DAY);
    return Response.redirect(`${url.origin}/?session=${session}${state.back}`, 302);
  }
  const session = await unseal(env, (request.headers.get("Authorization") ?? "").replace(/^Bearer /, "")), account = session?.account;
  if (what === "readers") {
    const {results} = await env.DB.prepare("SELECT account, SUM(vote != 'unsure') AS judged FROM votes GROUP BY account HAVING judged > 0 ORDER BY judged DESC, account LIMIT 200").all();
    return json(results.map(r => ({...shown(r.account), judged: r.judged, proposed: 0, accepted: 0, points: POINTS * r.judged})));
  }
  if (what === "users") {
    const {results} = await env.DB.prepare("SELECT account, COUNT(*) AS calls, COUNT(DISTINCT dataset) AS datasets, COALESCE(SUM(cases), 0) AS cases, MAX(at) AS last FROM uses GROUP BY account ORDER BY calls DESC, account LIMIT 200").all();
    return json(results.map(r => ({...shown(r.account), calls: r.calls, datasets: r.datasets, cases: r.cases, last: r.last})));
  }
  if (what === "entries") {
    const {results} = await env.DB.prepare("SELECT kind, name, account, about, issue, at FROM entries ORDER BY at DESC LIMIT 500").all();
    const issues = new Map();
    // ponytail: the issues are read at each call, five pages of them at most; a cache once the page is read often
    for (let page = 1; results.length && page <= 5; page++) {
      const reply = await github(env, `${ISSUES}?labels=brought&state=all&per_page=100&page=${page}`);
      if (!reply.ok) return json({error: "the benchmark's repository cannot be read just now"}, 502);  // never a status made up
      const list = await reply.json();
      for (const issue of list) issues.set(issue.number, issue);
      if (list.length < 100) break;
    }
    return json(results.map(e => ({...e, status: statusOf(issues.get(e.issue)), provider: shown(e.account).provider, by: shown(e.account).name})));  // an entry's name is its own
  }
  if (!account) return json({error: "sign in first"}, 401);
  if (what === "me") return json({...shown(account), avatar: session.avatar ?? ""});
  if (request.method !== "POST") return json({error: "no such address"}, 404);
  if (what === "key") return json({key: await seal(env, {account}, 365 * DAY)});
  const sent = JSON.parse((await request.text()).slice(0, 2000) || "{}"), at = new Date().toISOString();
  if (what === "vote") {
    // a remark of Scout, or one of a synthesis's two questions on it (web/bench.js), each with its own answers
    const remark = /^[0-9a-f]{10}\/o\d{1,4}(#(?:aligned|follows))?$/.exec(sent.remark ?? "");
    if (!remark || !(remark[1] ? ASKED : VOTES).has(sent.vote)) return json({error: "not a vote"}, 400);
    await env.DB.prepare("INSERT INTO votes (account, remark, vote, at) VALUES (?, ?, ?, ?) ON CONFLICT (account, remark) DO UPDATE SET vote = excluded.vote, at = excluded.at")
      .bind(account, sent.remark, sent.vote, at).run();
    return json({kept: true});
  }
  if (what === "use") {
    const cases = Number.isInteger(sent.cases) && sent.cases >= 0 && sent.cases < 1e6 ? sent.cases : null;
    if (!COMMANDS.has(sent.command) || !/^[\w.-]{0,80}$/.test(sent.dataset ?? "")) return json({error: "not a use"}, 400);
    await env.DB.prepare("INSERT INTO uses (account, command, dataset, cases, at) VALUES (?, ?, ?, ?, ?)").bind(account, sent.command, sent.dataset || null, cases, at).run();
    return json({kept: true});
  }
  if (what === "entry") {
    const name = String(sent.name ?? "").trim(), about = String(sent.about ?? "").trim();
    if (!KINDS.has(sent.kind) || !/^\w[\w .()+@-]{1,79}$/.test(name) || about.length < 10 || about.length > 2000) return json({error: "a kind, a name, and a few words on where it is"}, 400);
    const {results: [held]} = await env.DB.prepare("SELECT account, issue FROM entries WHERE kind = ? AND name = ?").bind(sent.kind, name).all();
    if (held && held.account !== account) return json({error: "another account already brought this name"}, 409);
    const {results: [today]} = await env.DB.prepare("SELECT COUNT(*) AS n FROM entries WHERE account = ? AND at > ?").bind(account, new Date(Date.now() - 1000 * DAY).toISOString()).all();
    if (!held && today.n >= 5) return json({error: "five a day at most: bring the next one tomorrow"}, 429);  // each one opens an issue
    // its issue, opened or rewritten; "@" is broken so that what a stranger wrote notifies nobody
    const quiet = said => said.replaceAll("@", "@\u200b"), from = shown(account);
    const reply = await github(env, held ? `${ISSUES}/${held.issue}` : ISSUES, {method: held ? "PATCH" : "POST", body: JSON.stringify({
      title: quiet(`A ${sent.kind} brought: ${name}`), ...(held ? {} : {labels: ["brought", sent.kind]}),
      body: quiet(`${about}\n\nBrought on fidopt.io by ${from.name} (${from.provider === "hf" ? "Hugging Face" : "GitHub"}).`)})});
    if (!reply.ok) return json({error: "the benchmark's repository did not take it: try again later"}, 502);
    const issue = held?.issue ?? (await reply.json()).number;
    await env.DB.prepare("INSERT INTO entries (kind, name, account, about, issue, at) VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (kind, name) DO UPDATE SET about = excluded.about WHERE entries.account = excluded.account")
      .bind(sent.kind, name, account, about, issue, at).run();
    const {results: [kept]} = await env.DB.prepare("SELECT account FROM entries WHERE kind = ? AND name = ?").bind(sent.kind, name).all();
    return kept.account === account ? json({kept: true, issue}) : json({error: "another account already brought this name"}, 409);
  }
  return json({error: "no such address"}, 404);
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (!url.pathname.startsWith("/api/")) return env.ASSETS.fetch(request);
    try { return await api(request, env, url); } catch (error) { return json({error: String(error.message ?? error).slice(0, 200)}, 500); }
  },
};
