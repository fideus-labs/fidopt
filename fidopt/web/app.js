// The router: the address after "#/" names a page and what it shows; a page is drawn again only when that changes.
//   #/TASK[/TRACK|/filter/CHOICE[/WORDS]|/together/D1+D2+…]   #/dataset/NAME[/truth[/CASE]]   #/dataset/NAME/view/PAIR/METHOD   #/method/NAME   #/about   ...
const HOME = document.title;
let drawn = "", from = null;  // `from`: the last page drawn that was not a dataset's, the section a dataset's page lights
let built = true;  // the page is still the one the build drew: home, under the official board
let due = false;  // the page asked for last waits to be drawn: the viewer, which takes its address meanwhile, asks for it again as it closes
const depths = new Map();  // how far each page was read, by its address: Back finds it there
let traversed = false;
window.navigation?.addEventListener("navigate", event => { depths.set(location.href, window.scrollY); traversed = event.navigationType === "traverse"; });
async function route(event) {
  const read = traversed ? depths.get(location.href) : 0;
  if (event?.oldURL && pick("look").open && !lose()) return history.pushState(null, "", event.oldURL);  // Back, on a drawing the reader keeps
  let address = location.hash;
  try { address = decodeURIComponent(address); } catch {}  // a stray % is read as it is: the page of that name is missing
  const [path, board] = address.split("?");
  if (board === "research" || board === "official") RESEARCH = board === "research";  // otherwise the board stays, and the address says so
  else if (RESEARCH && !path.includes("/view/")) history.replaceState(null, "", `${path || "#/"}?research`);
  const [kind = "", name, part, pair, method] = path.replace(/^#\/?/, "").split("/");
  const page = !kind ? "home" : pages[kind] ? kind : "missing", viewing = part === "view";
  const key = [page, name, viewing ? "" : part, viewing ? "" : pair, RESEARCH].join("/");
  const looked = viewing && SETS[name]?.cases?.some(c => slug(c) === pair);  // an address can name a result to look at; a case since removed opens none
  due = key !== drawn;
  // Back, or another address, while one is looked at: closed before the wait for the rows, during which its own close would put the former address back
  if (!looked && pick("look").open) { look.origin = location.hash; pick("look").close(); }
  if (due) {
    const listing = of => pick("find") || ["", "filter"].includes(of?.split("/")[1]), same = drawn?.startsWith(`${page}/`) && listing(drawn) && listing(key) && pick("filters"), sought = same && (history.state?.find ?? pick("find")?.value), held = same && document.activeElement?.closest("#page a")?.firstChild?.textContent;  // a filter or an order chosen: what was typed stays, and the place in the page
    if (page === "dataset") boardsRead(name);
    const asked = location.hash, unread = (page === "dataset" || needsRows(page, name, part)) && await rowsRead();
    if (!due || location.hash !== asked) return;  // drawn meanwhile, or the reader went elsewhere
    drawn = key;
    due = false;
    const kept = built && page === "home" && !RESEARCH;  // the same home drawn again would only paint later, and lose the reader's place
    built = false;
    if (!kept) pick("page").innerHTML = pages[page](name, part, pair);
    if (unread) pick("page").prepend(Object.assign(document.createElement("p"), {className: "note", textContent: unread}));
    document.documentElement.classList.remove("routing");
    // after the page: its links open on the task the page has just entered. A dataset's page is its challenge's
    // leaderboard, opened from the leaderboards or from the datasets: the bar lights the section it was opened from.
    if (page !== "dataset") from = page;
    pick("nav").innerHTML = topnav(page === "dataset" && from === "datasets" ? "datasets" : page);
    pick("nav").classList.remove("open");
    pick("menu").setAttribute("aria-expanded", "false");
    if (!kept && !same) window.scrollTo(0, read ?? 0);
    if (!kept && !same && event) { const top = pick("page").querySelector("h1"); top.tabIndex = -1; top.focus({preventScroll: true}); }  // a screen reader says the page it is on
    document.title = page === "home" ? HOME : `${pick("page").querySelector("h1").firstChild.textContent} · fidopt`;
    if (name === "filter") toShown();
    afterDraw(page, name, part, pair);
    if (sought && pick("find")) { pick("find").value = sought; pick("find").oninput(); }
    if (held) ([...pick("page").querySelectorAll("a.chip, nav a")].find(a => a.checkVisibility() && a.firstChild?.textContent === held) ?? pick("page").querySelector("#filters summary"))?.focus({preventScroll: true});
  }
  if (looked) openViewer(name, pair, method);
}

// The home page's window shows another of the featured challenges every few seconds, in an order drawn at random and
// drawn again once all were shown. It waits while the reader points at it, reads it with the keyboard or looks at
// another tab, and does not turn for a reader who asked for less motion. Its box keeps the height of the tallest card
// shown, so that nothing under it moves.
let turning;
function turn() {
  clearInterval(turning);
  const host = pick("featured");
  if (!host || !MOVING) return;
  let next = [];
  turning = setInterval(() => {
    if (!host.isConnected) return clearInterval(turning);
    if (document.hidden || host.matches(":hover, :focus-within")) return;
    if (!next.length) next = featured().filter(d => d !== host.dataset.dataset).map(d => [Math.random(), d]).sort((a, b) => a[0] - b[0]).map(x => x[1]);
    const d = next.pop();
    if (!d) return;
    host.style.minHeight = `${Math.max(parseFloat(host.style.minHeight) || 0, host.offsetHeight)}px`;
    host.dataset.dataset = d;
    host.className = "turned";
    host.innerHTML = glance(d);
    pick("featured-name").textContent = boardName(d);
  }, 6000);
}

// What a page needs once it is in the document; an address that names a part of it scrolls to that part.
async function afterDraw(page, name, part, pair) {
  const at = page === "dataset" ? (part === "truth" && pair ? "correcting" : part)
    : null;
  const to = at && pick(at), folded = to?.closest("details") ?? to?.querySelector(":scope > details");
  if (folded) folded.open = true;
  to?.scrollIntoView();
  if (page === "method" && part === "run" && pick("run")?.querySelector("[data-here]")) inWindow(name, LINKED[name]);
  restoreDraft();
  sortable();
  if (page === "home") { drawGrid(); turn(); }
  for (const [id, draw] of [["corrections", drawCorrections], ["repairers", drawRepairers]])  // read from Hugging Face, a request or more each: once they are near the screen
    if (pick(id)) new IntersectionObserver((seen, watch) => { if (seen.some(at => at.isIntersecting)) { watch.disconnect(); draw(); } },
      {rootMargin: "400px"}).observe(pick(id));
  const find = pick("find");  // the search of the datasets and of the methods: the cards whose words hold every word typed
  if (find) find.oninput = () => {
    const words = typed(find.value).map(stem);
    pick("page").classList.toggle("sought", words.length > 0);  // the numbers beside a filter or a task count every card
    const show = more => [...document.querySelectorAll("#page [data-find]")].filter(card => { const says = card.dataset.find + (more && card.dataset.set ? toldOf(card.dataset.set) : "");
      return !(card.hidden = !words.every(w => [w, w.replaceAll("-", "")].some(x => says.includes(x)))); }).length;
    const n = show(false) || show(true);
    pick("found").textContent = n;
    pick("nothing").hidden = n > 0 || !words.length;
    history.replaceState({find: find.value}, "");  // for Back
  };
  if (history.state?.find) { find.value = history.state.find; find.oninput(); }
  const clear = document.querySelector("[data-clear]");
  if (clear && find) clear.onclick = () => { find.value = ""; find.oninput(); find.focus(); };
  const measure = pick("pair-metric");
  if (measure) measure.onchange = () => { pick("pairs").innerHTML = pairTable(name, measure.value); fit(); };
}

// Motion, where it is welcome; and a light follows a fine pointer over the cards. One pointer listener, read once a frame.
const MOVING = !matchMedia("(prefers-reduced-motion: reduce)").matches, FINE = matchMedia("(hover: hover) and (pointer: fine)").matches;
let pointer = null, moved = null;  // the pointer on the screen, and the last move not yet read
if (FINE) document.addEventListener("pointermove", event => {
  if (!moved) requestAnimationFrame(() => {
    pointer = [moved.clientX, moved.clientY];
    const lit = moved.target.closest?.(".card, .shot, .method, .steps > div, .glance > div");
    if (lit) { const r = lit.getBoundingClientRect(); lit.style.setProperty("--mx", `${moved.clientX - r.left}px`); lit.style.setProperty("--my", `${moved.clientY - r.top}px`); }
    moved = null;
  });
  moved = event;
}, {passive: true});

// The band's drawing: a regular grid, bent by a smooth field as a registration bends one image onto another, lit by
// diagonal beams in the logo's gray and blue and an orange. The grid drifts, the beams sweep slowly and the grid swells a
// little under the pointer; all of it stands still when motion is reduced.
const BEAMS = [[-0.33, 0.022, 0.5], [-0.2, 0.028, 0.8], [-0.07, 0.025, 1], [0.06, 0.03, 0.95], [0.19, 0.024, 0.75], [0.32, 0.026, 0.45]];
const TINTS = [[128, 128, 128], [61, 130, 239], [245, 146, 31]];  // --gray, --blue, --orange: the faint grid gray, the glow blue, the cores orange
let drawing = 0;  // the frame asked for: one loop at a time
function drawGrid() {
  cancelAnimationFrame(drawing);
  const canvas = pick("grid");
  if (!canvas) return;
  const ratio = Math.min(window.devicePixelRatio || 1, 2), w = canvas.clientWidth, h = canvas.clientHeight, g = canvas.getContext("2d");
  canvas.width = w * ratio; canvas.height = h * ratio;
  const tint = v => { const i = v < 0.5 ? 0 : 1, t = v < 0.5 ? 2 * v : 2 * v - 1; return TINTS[i].map((c, k) => Math.round(c + (TINTS[i + 1][k] - c) * t)); };
  const cx = 0.56 * w, cy = 0.46 * h, size = Math.hypot(w, h);
  const light = (x, y, shift = 0) => { const u = (x - cx - y + cy) / Math.SQRT2 / size - shift, v = (x - cx + y - cy) / Math.SQRT2 / size;
    return Math.min(1, BEAMS.reduce((a, [c, s, k]) => a + k * Math.exp(-((u - c) ** 2) / (2 * s * s)), 0) * Math.exp(-(v * v) / 0.08)); };
  const clear = (x, y) => 1 - 0.8 * Math.exp(-(((x - w / 2) / (0.27 * w)) ** 2 + ((y - 0.42 * h) / (0.2 * h)) ** 2));  // the grid fades behind the title
  // the glow: the beams at an eighth of the resolution, with a margin for the sweep, made once and scaled up smooth
  const q = 8, pad = 64, glow = document.createElement("canvas"), gw = glow.width = Math.ceil((w + 2 * pad) / q), gh = glow.height = Math.ceil((h + 2 * pad) / q);
  const pixels = glow.getContext("2d").createImageData(gw, gh);
  for (let j = 0; j < gh; j++) for (let i = 0; i < gw; i++) { const v = light(i * q - pad, j * q - pad); pixels.data.set([...tint(v), 107 * v], 4 * (j * gw + i)); }
  glow.getContext("2d").putImageData(pixels, 0, 0);
  let shown = -Infinity, swell = 0, at = [w / 2, h / 2];
  const frame = time => {
    if (!canvas.isConnected || document.hidden) return;
    if (MOVING) drawing = requestAnimationFrame(frame);
    const box = canvas.getBoundingClientRect();
    if (time - shown < 40 || box.bottom <= 0) return;  // at most 25 frames a second, none out of sight
    shown = time;
    const t = MOVING ? time / 1000 : 0, sweep = MOVING ? 0.025 * Math.sin(0.12 * t) : 0, slide = sweep * size / Math.SQRT2;
    // the swell follows the pointer over the band, eased in and out
    const inside = pointer && pointer[1] < box.bottom && pointer[1] > box.top;
    swell += ((inside ? 1 : 0) - swell) * 0.12;
    if (inside) at = at.map((c, k) => c + ((k ? pointer[1] - box.top : pointer[0] - box.left) - c) * 0.18);
    const N = 20, paths = Array.from({length: N}, () => new Path2D());
    const bend = (x, y) => {
      const p = [x + 22 * Math.sin(y / 97 + 0.25 * t) + 9 * Math.sin((x + y) / 173 - 0.18 * t), y + 22 * Math.cos(x / 113 - 0.22 * t)];
      if (swell < 0.01) return p;
      const dx = p[0] - at[0], dy = p[1] - at[1], f = 0.32 * swell * Math.exp(-(dx * dx + dy * dy) / 28800);
      return [p[0] + dx * f, p[1] + dy * f];
    };
    for (const along of [true, false]) for (let line = -60; line < (along ? h : w) + 60; line += 26) {
      let last = null;
      for (let s = -60; s <= (along ? w : h) + 60; s += 10) {
        const [x, y] = along ? bend(s, line) : bend(line, s);
        if (last) { const b = Math.min(N - 1, Math.floor(light(x, y, sweep) * clear(x, y) * N)); paths[b].moveTo(...last); paths[b].lineTo(x, y); }
        last = [x, y];
      }
    }
    g.setTransform(ratio, 0, 0, ratio, 0, 0); g.clearRect(0, 0, w, h); g.imageSmoothingQuality = "high";
    g.drawImage(glow, slide - pad, -slide - pad, w + 2 * pad, h + 2 * pad);
    g.globalCompositeOperation = "lighter"; g.lineWidth = 1;
    paths.forEach((path, b) => { const v = (b + 0.5) / N; g.strokeStyle = `rgba(${tint(v)},${0.012 + 0.85 * v})`; g.stroke(path); });
    g.globalCompositeOperation = "source-over";
  };
  frame(performance.now());
}

wireViewer();
// A discussion opened from a correction's form starts with what the form says is wrong.
document.addEventListener("click", event => {
  if (event.target.id !== "correction-say") return;
  const url = new URL(event.target.href), [asked] = url.searchParams.get("description").split("where:\n");
  url.searchParams.set("description", `${asked}where:\n${pick("correction").elements.note.value}`);
  event.target.href = url;
});
// a link to a result opens the viewer over the page, without leaving it
document.addEventListener("click", event => {
  const link = event.target.closest("a[data-view]");
  if (!link || event.ctrlKey || event.metaKey || event.shiftKey) return;
  event.preventDefault();
  openViewer(...link.dataset.view.split("|"));
});
// A dataset's star: kept or forgotten in this browser, every star of that dataset on the page. The page is not drawn
// again: the gallery's row of favorites follows at the next visit.
document.addEventListener("click", event => {
  const button = event.target.closest("button.star");
  if (!button) return;
  const dataset = button.dataset.star;
  favor(dataset);
  document.querySelectorAll(`button.star[data-star="${CSS.escape(dataset)}"]`).forEach(b => b.setAttribute("aria-pressed", FAVORITES.has(dataset)));
});
// On a phone the filters fill the screen: what they left is under them.
const toShown = () => { if (matchMedia("(max-width: 1020px)").matches) pick("shown")?.scrollIntoView(); };
// A task's gallery narrowed to the challenges whose name holds every word typed: the cards, the count, the filter's
// links and the address follow, without drawing the page again.
document.addEventListener("input", event => {
  const input = event.target;
  if (input.id !== "named") return;
  const {task, values} = input.dataset, words = typed(input.value), list = shownBy(input);
  for (const card of document.querySelectorAll("#page .challenge")) card.hidden = !list.includes(card.dataset.dataset);
  for (const kind of document.querySelectorAll("#page .kinds li")) kind.hidden = !kind.dataset.sets.split("+").some(d => list.includes(d));
  const at = (path, board) => galleryLink(path.split("/")[1], path.split("/")[3]?.split("+") ?? [], words) + (board ? `?${board}` : "");
  for (const a of document.querySelectorAll("#filters a, #page .browse .under a, #page .tabs a")) a.setAttribute("href", at(...a.getAttribute("href").split("?")));
  pick("shown").outerHTML = shownLine(task, list, words.length > 0 || values.split("+").some(v => v !== "all"), words);
  history.replaceState(null, "", at(`#/${task}/filter/${values}`, location.hash.split("?")[1]));
  drawn = "";  // the address moved without the router: the next one draws its page
});
document.addEventListener("keydown", event => { if (event.target.id === "named" && event.key === "Enter") { event.target.blur(); toShown(); } });
// The challenges ticked to rank together: every box of a dataset follows the one ticked, Clear unticks
// the task's; the bar at the bottom is drawn again.
function ticked(task) {
  for (const box of document.querySelectorAll('#page input[name="compare"]')) box.checked = PICKED.has(box.value);
  pick("tray").outerHTML = tray(task);
}
document.addEventListener("change", event => {
  const box = event.target;
  if (box.name !== "compare" || !pick("tray")) return;
  box.checked ? PICKED.add(box.value) : PICKED.delete(box.value);
  ticked(inTask);
});
document.addEventListener("click", event => {
  if (event.target.id !== "tray-clear") return;
  for (const d of PICKED) if (SETS[d]?.task === inTask) PICKED.delete(d);
  ticked(inTask);
});
// The window over the page, a method's run box in it: the one asked for as it was left, or a new one. A box whose run
// goes on, or whose result waits (konfai-jobs, viewer.js), stays behind it; any other leaves.
const boxOf = html => document.createRange().createContextualFragment(html).firstElementChild;
const goesOn = app => app && (app.running || document.querySelector("konfai-jobs")?.has(app));
function inWindow(name, config) {
  const over = pick("over"), boxes = [...over.querySelectorAll(".run")], at = {method: name, config};
  const box = boxes.find(box => Object.keys(at).every(key => !at[key] || box.dataset[key] === at[key])) ?? boxOf(runBox(name, config, true));
  for (const other of boxes) {
    if (other === box) continue;
    if (goesOn(other.querySelector("konfai-app"))) { other.hidden = true; continue; }
    other.remove();
  }
  box.hidden = false;
  for (const select of box.querySelectorAll("[data-try]")) select.disabled = false;
  if (!box.isConnected) {
    over.append(box);
    edge(box.querySelector(".edge")).catch(error => { box.querySelector("[data-edge-line]").textContent = failed(error); });
  }
  over.ariaLabel = box.querySelector("h2").textContent;
  if (!over.open) over.showModal();
}
// A method's run box: another preset, the app at work in the window, and there what scores it too. Its picture stays as
// the reader left it. The line over the picture follows the reader's hand.
document.addEventListener("change", event => {
  const select = event.target.closest(".run .which"), box = select?.closest(".run");
  if (!box) return;
  const next = boxOf(runBox(box.dataset.method, select.value));
  next.querySelector(".scene")?.replaceWith(box.querySelector(".scene"));
  box.replaceWith(next);
  next.querySelector(".which").focus();
});
// Another preset chosen in the app at work: the case given is read again, for the channels it takes and the score it has.
document.addEventListener("preset", ({target, detail: {preset}}) => {
  const box = target.closest?.("#over .run"), config = box && `${box.dataset.config.split("#")[0]}${preset ? `#${preset.split("#").pop()}` : ""}`;
  if (!box || !configurations(box.dataset.method).some(([, method]) => method === config)) return;
  box.dataset.config = config;
  const chosen = box.querySelector("[data-try=case]");
  if (chosen?.value) chosen.dispatchEvent(new Event("change", {bubbles: true}));
});
// Is what the app writes scored too; when not, the truth given goes.
const scoring = (app, on) => { app.setAttribute("chain", on ? "inference evaluation" : "inference"); if (!on) app.references = {}; };
document.addEventListener("click", event => { const {to} = event.target.closest?.("a[data-to]")?.dataset ?? {}; if (to) LINKED[known(to)] = to; }, true);  // from a ranking: its line's preset
document.addEventListener("click", event => {
  const pressed = event.target.closest("[data-here]"), box = pressed && (pressed.closest(".run") ?? pick("run"));
  if (!box || event.ctrlKey || event.metaKey || event.shiftKey) return;
  event.preventDefault();
  inWindow(box.dataset.method, box.dataset.config);
});
document.addEventListener("change", event => {  // a case of the benchmark, in the run window
  const {target} = event, box = target.dataset?.try && target.closest(".try");
  if (!box) return;
  if (target.dataset.try === "dataset") box.querySelector("[data-try=case]").innerHTML = casesFor(target.value);
  const state = box.querySelector("small");
  state.textContent = "";
  const read = state.read = tryCase(target);
  read.catch(error => { if (state.read === read) state.textContent = `Not read: ${failed(error)}.`; });  // not once another is read
});
document.addEventListener("input", event => { if (event.target.matches(".scene input")) event.target.parentElement.style.setProperty("--x", `${event.target.value}%`); });
document.addEventListener("click", event => { if (event.target.id === "over" || event.target.closest("#over .shut, #over a[href^='#/']")) pick("over").close(); });  // its ground, the cross, or a link to the page under it
window.addEventListener("hashchange", () => pick("over").close());
document.addEventListener("click", event => { const link = event.target.closest("a[href^=http]"); if (link && !link.target && !event.defaultPrevented && [...document.querySelectorAll("konfai-app")].some(goesOn)) { event.preventDefault(); open(link.href, "_blank", "noopener"); } });  // a run, or its result, ends with its page
window.addEventListener("beforeunload", event => { if ([...document.querySelectorAll("konfai-app")].some(app => app.running)) event.preventDefault(); });  // a run ends with its page: the browser asks
document.addEventListener("pointermove", event => {
  const line = event.pointerType === "mouse" && event.target.closest?.(".method")?.querySelector(".scene span"), r = line?.getBoundingClientRect?.();
  if (r) line.style.setProperty("--x", `${Math.max(0, Math.min(100, 100 * (event.clientX - r.left) / r.width))}%`);
}, {passive: true});
document.addEventListener("click", async event => {  // a command's Copy button
  const button = event.target.closest("button.copy");
  if (!button) return;
  try { await navigator.clipboard.writeText(button.previousElementSibling.textContent); button.textContent = "Copied"; }
  catch { button.textContent = "Select and copy"; }
  setTimeout(() => { button.textContent = "Copy"; }, 1500);
});
// The search in the top bar: the methods, datasets and leaderboards a word of which begins with each word typed (a
// dataset's kind of image and region too), then those that hold them anywhere, then the datasets whose structures, description or cases do;
// Enter opens the first, Escape clears.
{
  const plain = text => spelled(text).replace(/[^\p{L}\p{N}\s]/gu, "");  // IMPACT-Reg, impact_reg and ImpactReg are one name
  const input = pick("search"), list = pick("search-list"), items = [
    ...KNOWN.map(k => ["Method", title(appAt(k)), k, `#/method/${k}`]),
    ...Object.entries(SETS).map(([k, x]) => [TASKS[x.task], x.title, k, `#/dataset/${k}`, [...structuresOf(k), toldOf(k), ...x.cases], `${x.modalities.map(m => MODALITY[m] ?? m).join(" ")} ${x.anatomy.join(" ")}`]),
    ...Object.entries(TRACKS).map(([k, t]) => ["Leaderboard", t.title, k, trackLink(k), [], TASKS[taskOf(k)]]),
  ].map(([kind, text, key, href, holds = [], what = ""]) => ({kind, text, href, holds: plain(holds.join(" ")),
    words: ` ${plain(`${kind} ${key} ${text} ${key.replace(/[_-]|(?<=[a-z])(?=[A-Z])/g, " ")} ${what}`)}`}));  // LungCT is Lung CT too
  const show = () => {
    const words = typed(input.value).map(word => stem(plain(word))).filter(Boolean);
    const hits = !words.length ? [] : [...new Set([x => words.every(w => x.words.includes(` ${w}`)), x => words.every(w => x.words.includes(w)),
      x => words.every(w => `${x.words} ${x.holds}`.includes(w))].flatMap(found => items.filter(found)))];
    list.innerHTML = hits.slice(0, 8).map(x => `<a href="${esc(x.href)}"><span>${x.kind}</span>${esc(x.text)}</a>`).join("") + `<p role="status">${hits.length > 8 ? `The first 8 of ${hits.length}: add a word.` : hits.length ? `${hits.length} found.` : "Nothing by that name."}</p>`;
    list.hidden = !words.length;
  };
  const clear = () => { input.value = ""; show(); input.blur(); };
  input.oninput = show;
  input.onkeydown = list.onkeydown = event => {
    const all = [input, ...list.querySelectorAll("a")], to = all[all.indexOf(event.target) + {ArrowDown: 1, ArrowUp: -1}[event.key]];  // the arrows walk the results, as Tab does
    if (to) { event.preventDefault(); to.focus(); }
    if (event.target === input && event.key === "Enter") { const first = list.querySelector("a"); if (first) location.hash = first.getAttribute("href"); clear(); }
    if (event.key === "Escape") clear();
  };
  list.onclick = event => { if (event.target.closest("a")) clear(); };
  document.addEventListener("click", event => { if (!event.target.closest(".search")) list.hidden = true; });
}
pick("menu").onclick = event => event.currentTarget.setAttribute("aria-expanded", String(pick("nav").classList.toggle("open")));
document.addEventListener("keydown", event => { if (event.key === "Escape" && pick("nav").classList.contains("open")) { pick("menu").click(); pick("menu").focus(); } });
window.addEventListener("hashchange", route);
window.addEventListener("resize", drawGrid);
document.addEventListener("visibilitychange", () => { if (!document.hidden) drawGrid(); });
// The text of a file, asked for once and kept until it is read; one that did not come is asked for again.
const texts = {};
const textOf = (file, options) => texts[file] ??= fetch(file, options).then(reply => reply.ok ? reply.text() : Promise.reject(new Error(reply.status)))
  .catch(error => { delete texts[file]; throw error; });
const jsonOf = file => textOf(file).then(text => { delete texts[file]; return JSON.parse(text); });
// The rows of the results, case by case: megabytes, read once, for the first that shows them, any other page being spared
// their weight. A dataset's page and a ranking of one dataset that has results wait for them (route), as does the viewer,
// which opens from other pages too, before it reads a method's result (show). Each line holds the place of its rows in
// their file. Gives what to say when they could not be read.
let ROWS = null, BOARDS = null;
function rowsRead() {
  return ROWS ??= jsonOf(D.rows).then(rows => {
    for (const set of Object.values(SETS)) for (const line of linesOf(set)) line.rows = rows[line.rows];
  }).catch(() => "The results case by case could not be loaded: the site was just updated, or the connection failed. Reload the page.");
}
// Those of the challenges' own leaderboards, as heavy: read once, for the first page of a dataset that has some, which does
// not wait for them. Fetched beside the rows, at a low priority, they are parsed once these have drawn the page and a frame
// has shown it.
const afterFrame = () => new Promise(done => requestAnimationFrame(() => setTimeout(done)));
function boardsRead(dataset) {
  if (THEIRS && SETS[dataset]?.leaderboards) BOARDS ??= Promise.all([rowsRead(), textOf(THEIRS, {priority: "low"})]).then(afterFrame).then(() => jsonOf(THEIRS)).then(rows => {
    for (const [name, each] of Object.entries(rows)) SETS[name].leaderboards.forEach((board, i) => board.rows = each[i]);
    const box = document.getElementById("challenge");  // only that section: the rest of the page, the reader's input in it, stays
    if (box && SETS[box.dataset.set]) box.innerHTML = challengeTables(box.dataset.set);
    fit();
  }).catch(() => {});
}
// A tab left open: the next deployment takes these files away. Their text is fetched once the page has loaded and the browser
// has nothing else to do (Safari does not say when: a moment later), and parsed only for what shows it.
const ahead = () => (window.requestIdleCallback ?? (run => setTimeout(run, 2000)))(() => {
  for (const [file, read] of [[D.rows, ROWS], [THEIRS, BOARDS]]) if (file && !read) textOf(file, {priority: "low"}).catch(() => {});
});
if (document.readyState === "complete") ahead(); else window.addEventListener("load", ahead);
hfBack().then(route);  // back from a sign-in with Hugging Face, the page the reader left

// A field the form asks for shows itself where it is folded away.
document.addEventListener("invalid", event => { const fold = event.target.closest("details"); if (fold) fold.open = true; }, true);
// The theme switched; the sign-in with Hugging Face; a case of the ground truth chosen, a correction sent (contribute.js).
document.addEventListener("click", event => {
  if (event.target.closest?.("#theme")) {  // the other theme than the one on screen, kept for the next visit
    const root = document.documentElement, now = root.dataset.theme ?? (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    root.dataset.theme = now === "dark" ? "light" : "dark";
    try { localStorage.setItem("fidopt-theme", root.dataset.theme); } catch {}
    return;
  }
  if (event.target.matches?.("[data-save]")) return saveCaseFile(event.target);
  if (event.target.matches?.("[data-take]")) return takeCases(event.target);
  if (event.target.matches?.("[data-csv]")) { const {csv, byCase} = event.target.dataset; return download(new Blob([csvOf(csv.split("+"), byCase != null)], {type: "text/csv"}), `fidopt-${csv.includes("+") ? "together" : csv}${byCase != null ? "-cases" : ""}.csv`); }
  if (event.target.closest?.("[data-remark]")) return onRemark(event.target.closest("[data-remark]"));
  if (event.target.matches?.("[data-shot]")) return onShot(event.target);
  if (event.target.id === "report" || event.target.matches?.("#report .shut")) return pick("report").close();
  if (event.target.matches?.("[data-say]")) return onSay(event.target);
  if (event.target.matches?.("[data-answers]")) return sendAnswers();
  if (event.target.closest?.("[data-play]")) return play(event.target.closest("[data-play]").dataset.play);
  if (event.target.matches?.("[data-retouch]")) {
    const {dataset, case: pair} = event.target.form.dataset;
    return openViewer(dataset, pair, "identity", () => retouch(event.target.dataset.retouch, null));
  }
  if (event.target.id === "hf-sign-in") return keepForm(event.target.form).then(hfSignIn);
  if (event.target.id === "hf-sign-out") return hfSignOut();
});
const keepForm = form => keepDraft(form.dataset.dataset, form.dataset.case, new FormData(form));
document.addEventListener("change", event => {
  if (event.target.form?.id === "correction" && event.target.type === "file") event.target.form.elements.helped.value = event.target.form.elements.at.value = "";  // a file of the reader's own
  if (event.target.form?.id === "correction") keepForm(event.target.form);
  if (event.target.matches('#correction :is([name="file"], [name="kind"])')) return checkCorrection(event.target.form);
  if (event.target.matches("[data-own]")) return scoreOwn(event.target);
  if (event.target.id !== "truth-case") return;  // the form follows in place, and the address with it
  const {dataset} = event.target.dataset, part = event.target.value;
  pick("correcting").innerHTML = correcting(dataset, part);
  history.replaceState(null, "", `#/dataset/${dataset}/truth${part ? `/${part}` : ""}${RESEARCH ? "?research" : ""}`);
  restoreDraft();
  drawn = ["dataset", dataset, "truth", part, RESEARCH].join("/");  // as the router names it: what is written stays when it comes back
});
document.addEventListener("submit", event => {
  if (event.target.matches(".search")) event.preventDefault();  // the search shows as one types
  if (event.target.id === "correction") { event.preventDefault(); sendCorrection(event.target); }
});
