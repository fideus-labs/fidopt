// The router: the address after "#/" names a page and what it shows; a page is drawn again only when that changes.
//   #/TASK[/TRACK|/filter/CHOICE[/WORDS]|/together/D1+D2+…]   #/dataset/NAME[/pairs|/data|/truth[/CASE]]   #/dataset/NAME/view/PAIR/METHOD   #/method/NAME[/scout]   #/about   ...
let drawn = "", from = null;  // `from`: the last page drawn that was not a dataset's, the section a dataset's page lights
async function route() {
  const [path, board] = decodeURIComponent(location.hash).split("?");
  if (board === "research" || board === "official") RESEARCH = board === "research";  // otherwise the board stays
  const [kind = "", name, part, pair, method] = path.replace(/^#\/?/, "").split("/");
  const page = !kind ? "home" : pages[kind] ? kind : "missing", viewing = part === "view";
  const key = [page, name, viewing ? "" : part, viewing ? "" : pair, RESEARCH].join("/");
  if (key !== drawn && bench?.changed && !confirm("Leave the workbench? What you drew has not been sent, and it will be lost.")) {
    return history.replaceState(null, "", bench.address);  // stay: the address goes back to the workbench's
  }
  if (key !== drawn) {
    drawn = key;
    pick("page").innerHTML = viewing ? pages[page](name) : pages[page](name, part, pair);
    document.documentElement.classList.remove("routing");
    // after the page: its links open on the task the page has just entered. A dataset's page is its challenge's
    // leaderboard, opened from the leaderboards or from the datasets: the bar lights the section it was opened from.
    if (page !== "dataset") from = page;
    pick("nav").innerHTML = topnav(page === "dataset" && from === "datasets" ? "datasets" : page);
    pick("nav").classList.remove("open");
    pick("menu").setAttribute("aria-expanded", "false");
    window.scrollTo(0, 0);
    afterDraw(page, name, part, pair);
  }
  if (viewing && SETS[name]) openViewer(name, pair, method);  // an address can name a result to look at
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
  const at = page === "dataset" ? (part === "truth" && pair ? "correcting" : {pairs: "cases"}[part] ?? part) : page === "method" ? part
    : page === "contribute" && !part ? name : null;  // #/contribute/fidlab: the experiments FidLab published
  if (at) pick(at)?.scrollIntoView();
  sortable();
  if (page === "home") { drawGrid(); turn(); }
  if (page === "dataset") { drawCorrections(); drawFixFirst(); }
  bench = null;
  if (page === "retouch") benchLoad(name, part);
  const find = pick("find");  // the datasets page's search: the cards whose words hold every word typed
  if (find) find.oninput = () => {
    const words = find.value.toLowerCase().split(/\s+/).filter(Boolean);
    let n = 0;
    for (const card of pick("sets")?.children ?? []) n += !(card.hidden = !words.every(w => card.dataset.find.includes(w)));
    pick("found").textContent = n;
  };
  const measure = pick("pair-metric");
  if (measure) measure.onchange = () => { pick("pairs").innerHTML = pairTable(name, measure.value); };
  if (page === "contribute") prose(pick("report"));
}

// Markdown from elsewhere (a FidLab report), as written until marked.js sets it in HTML, its tables in the page's
// scroller: sanitized first, by the browser's Sanitizer where it has one, else by DOMPurify.
async function prose(host) {
  if (!host) return;
  try {
    if (!window.marked) await script("/npm/marked-12.0.2/marked.min.js");
    const html = marked.parse(host.textContent);
    if ("setHTML" in Element.prototype) host.setHTML(html);
    else {
      if (!window.DOMPurify) await script("/npm/dompurify-3.1.6/dist/purify.min.js");
      host.innerHTML = DOMPurify.sanitize(html);
    }
    for (const table of host.querySelectorAll("table")) {
      const box = Object.assign(document.createElement("div"), {className: "scroll"});
      table.replaceWith(box);
      box.append(table);
    }
  } catch {}
}

// Motion, where it is welcome: cards and pictures rise in as they scroll in (nothing is hidden without the class this
// sets), and a light follows a fine pointer over the cards. One pointer listener, read once a frame.
const MOVING = !matchMedia("(prefers-reduced-motion: reduce)").matches, FINE = matchMedia("(hover: hover) and (pointer: fine)").matches;
const rising = MOVING && "IntersectionObserver" in window
  && new IntersectionObserver(seen => seen.forEach(e => { if (e.isIntersecting) { e.target.classList.add("in"); rising.unobserve(e.target); } }), {rootMargin: "0px 0px -6% 0px"});
if (rising) {
  document.documentElement.classList.add("reveal");
  new MutationObserver(() => document.querySelectorAll(":is(.cards, .gallery, .steps, .glance, .methods, .figures) > :not(.in)")
    .forEach((el, i) => { el.style.setProperty("--i", i % 4); rising.observe(el); })).observe(pick("page"), {childList: true});
}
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
  for (const b of document.querySelectorAll("button.star")) if (b.dataset.star === dataset) {
    b.setAttribute("aria-pressed", FAVORITES.has(dataset));
  }
});
// A task's gallery narrowed to the challenges whose name holds every word typed: the cards, the count, the filter's
// links and the address follow, without drawing the page again.
document.addEventListener("input", event => {
  const input = event.target;
  if (input.id !== "named") return;
  const {task, values} = input.dataset, words = typed(input.value), list = shownBy(input);
  for (const card of document.querySelectorAll("#page .challenge")) card.hidden = !list.includes(card.dataset.dataset);
  const at = (path, board) => galleryLink(task, path.split("/")[3]?.split("+") ?? [], words) + (board ? `?${board}` : "");
  for (const a of pick("filters").querySelectorAll("search a, p.small a")) a.setAttribute("href", at(...a.getAttribute("href").split("?")));
  pick("shown").outerHTML = shownLine(task, list, words.length > 0 || values.split("+").some(v => v !== "all"));
  history.replaceState(null, "", at(`#/${task}/filter/${values}`, location.hash.split("?")[1]));
  drawn = "";  // the address moved without the router: the next one draws its page
});
// The challenges ticked to rank together: every box of a dataset follows the one ticked, "Select all shown" ticks each
// card a filter leaves, Clear unticks the task's; the bar at the bottom is drawn again.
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
  if (event.target.id === "select-shown") for (const d of shownBy(pick("named"))) { if (ranked(d).length) PICKED.add(d); }  // a card waiting for a method has no box to tick
  else if (event.target.id === "tray-clear") for (const d of PICKED) { if (SETS[d]?.task === inTask) PICKED.delete(d); }
  else return;
  ticked(inTask);
});
// A method's run box: another preset, another way to run it. Its picture stays as the reader
// left it. The line over the picture follows the reader's hand.
document.addEventListener("click", event => {
  const pressed = event.target.closest(".run button:is([data-config], [data-way])");
  if (!pressed) return;
  const box = pressed.closest(".run"), key = "config" in pressed.dataset ? "config" : "way";
  const next = document.createRange().createContextualFragment(runBox(box.dataset.method, pressed.dataset.config ?? box.dataset.config, pressed.dataset.way ?? box.dataset.way, !!box.closest("dialog"))).firstElementChild;
  next.querySelector(".scene")?.replaceWith(box.querySelector(".scene"));
  box.replaceWith(next);
  const runs = next.querySelector(".edge");
  if (runs) edge(runs).catch(error => { runs.querySelector("[data-edge-line]").textContent = error.message; });
  next.querySelector(`button.on[data-${key}]`).focus();
});
// The box that runs a method in the browser (viewer.js, edge): a case of a dataset, the reader's files, Run.
document.addEventListener("click", event => {
  const button = event.target.closest(".edge button:is([data-edge-case], [data-edge-run])");
  if (!button) return;
  const done = "edgeRun" in button.dataset ? edgeRun(button) : edgeCase(button);
  done.catch(error => button.closest(".edge").said(error.message, null));
});
document.addEventListener("change", event => {
  const input = event.target.closest(".edge input[data-edge-file]");
  if (input?.files.length) edgeGiven(input.closest(".edge"), {[input.dataset.edgeFile]: input.files[0]}).catch(error => input.closest(".edge").said(error.message, null));
});
document.addEventListener("input", event => { if (event.target.matches(".scene input")) event.target.parentElement.style.setProperty("--x", `${event.target.value}%`); });
// A card of the methods' catalogue opens its method over the page: its picture and where to run it, its page a link
// away. A click that asks for another tab goes to that page. On a card, the line over the
// picture follows the pointer.
document.addEventListener("click", event => {
  const name = event.target.closest(".methods .method")?.dataset.method;
  if (!name || event.target.closest(".tags a") || event.ctrlKey || event.metaKey || event.shiftKey) return;
  event.preventDefault();
  const over = pick("over") ?? document.body.appendChild(Object.assign(document.createElement("dialog"), {id: "over"}));
  over.setAttribute("aria-labelledby", "over-title");
  over.innerHTML = `<button class="shut" type="button" aria-label="Close">×</button>${runBox(name, undefined, "terminal", true)}`;
  over.showModal();
});
document.addEventListener("click", event => { if (event.target.id === "over" || event.target.closest("#over .shut")) pick("over").close(); });  // its ground, or the cross
window.addEventListener("hashchange", () => pick("over")?.close());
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
// The search in the top bar: the methods, datasets and leaderboards whose name or title holds every word typed;
// Enter opens the first, Escape clears.
{
  const input = pick("search"), list = pick("search-list"), items = [
    ...KNOWN.map(k => ["Method", title(appAt(k)), k, `#/method/${k}`]),
    ...Object.entries(SETS).map(([k, x]) => ["Dataset", x.title, k, `#/dataset/${k}`]),
    ...Object.entries(TRACKS).map(([k, t]) => ["Leaderboard", t.title, k, trackLink(k)]),
  ].map(([kind, text, key, href]) => ({kind, text, href, words: `${key} ${text}`.toLowerCase()}));
  const show = () => {
    const words = input.value.toLowerCase().split(/\s+/).filter(Boolean);
    const hits = words.length ? items.filter(x => words.every(w => x.words.includes(w))).slice(0, 8) : [];
    list.innerHTML = hits.map(x => `<a href="${esc(x.href)}"><span>${x.kind}</span>${esc(x.text)}</a>`).join("") || `<p>Nothing by that name.</p>`;
    list.hidden = !words.length;
  };
  const clear = () => { input.value = ""; show(); input.blur(); };
  input.oninput = show;
  input.onkeydown = event => {
    if (event.key === "Enter") { const first = list.querySelector("a"); if (first) location.hash = first.getAttribute("href"); clear(); }
    if (event.key === "Escape") clear();
  };
  list.onclick = event => { if (event.target.closest("a")) clear(); };
  document.addEventListener("click", event => { if (!event.target.closest(".search")) list.hidden = true; });
}
pick("menu").onclick = event => event.currentTarget.setAttribute("aria-expanded", String(pick("nav").classList.toggle("open")));
pick("foot").textContent = `fidopt ${D.version}. Generated on ${D.generated} from the repository's results.`;
window.addEventListener("hashchange", route);
window.addEventListener("resize", drawGrid);
document.addEventListener("visibilitychange", () => { if (!document.hidden) drawGrid(); });
hfBack().then(route);  // back from a sign-in with Hugging Face, the page the reader left
if (SCREENING) fetch(SCREENING).then(reply => reply.json()).then(list => {  // the datasets page shows it once it is here
  D.screening = list;
  if (!drawn.startsWith("datasets/")) return;
  const typed = pick("find")?.value ?? "", at = scrollY;  // what the reader typed and where they read stay as they were
  drawn = "";
  route().then(() => { const find = pick("find"); if (find && typed) { find.value = typed; find.oninput?.(); } scrollTo(0, at); });
}).catch(() => {});
if (THEIRS) fetch(THEIRS).then(reply => reply.json()).then(rows => {  // a dataset's page shows them once they are here
  for (const [name, each] of Object.entries(rows)) SETS[name].leaderboards.forEach((board, i) => board.rows = each[i]);
  if (!drawn.startsWith("dataset/")) return;
  const at = scrollY;
  drawn = "";
  route().then(() => scrollTo(0, at));
}).catch(() => {});

// KonfAI Scout's remarks on a method's or a dataset's page (scout.js): an answer by its button or, the card in focus,
// its key, the next remark, a view enlarged in place; a case of the ground truth chosen, a correction sent.
document.addEventListener("click", event => {
  if (event.target.closest?.("#theme")) {  // the other theme than the one on screen, kept for the next visit
    const root = document.documentElement, now = root.dataset.theme ?? (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    root.dataset.theme = now === "dark" ? "light" : "dark";
    try { localStorage.setItem("fidopt-theme", root.dataset.theme); } catch {}
    if (bench) benchDraw();
    return;
  }
  if (event.target.closest?.("[data-whole]")) return openWhole();
  if (event.target.id === "hf-sign-in") {  // what is drawn waits in the tab, unless it is too large for it
    if (!benchKeep() && !confirm("What you drew is too large to keep while you sign in with Hugging Face. Leave the page and lose it?")) return;
    return hfSignIn();
  }
  if (event.target.id === "hf-sign-out") return hfSignOut();
  const b = event.target.closest?.("#judge [data-vote], #judge [data-skip], #judge [data-zoom], #next-remark");
  if (!b) return;
  if (b.dataset.vote) vote(b.dataset.vote);
  else if (b.dataset.zoom != null) { const on = !b.closest("figure").classList.contains("wide");
    b.closest(".shots").querySelectorAll("figure").forEach(f => f.classList.toggle("wide", on && f === b.closest("figure"))); }
  else nextRemark("skip" in b.dataset);
});
document.addEventListener("keydown", event => {
  if (!event.target.closest?.("#judge") || event.ctrlKey || event.metaKey || event.altKey) return;  // keys answer once the card has the focus
  const answer = Object.keys(SAID)[+event.key - 1], judged = !pick("told").hidden;
  if (answer) vote(answer);
  else if (judged && (event.key === "Enter" || event.key === "ArrowRight") && !event.target.closest("a")) nextRemark();
  else if (!judged && event.key.toLowerCase() === "s") nextRemark(true);
  else return;
  event.preventDefault();
});
document.addEventListener("change", event => {
  if (event.target.id !== "truth-case") return;  // the form follows in place, and the address with it
  const {dataset} = event.target.dataset, part = event.target.value;
  pick("correcting").innerHTML = correcting(dataset, part);
  history.replaceState(null, "", `#/dataset/${dataset}/truth${part ? `/${part}` : ""}`);
  drawn = "";  // the address moved without the router: the next one draws its page
});
document.addEventListener("submit", event => {
  if (event.target.matches(".search")) event.preventDefault();  // the search shows as one types
  if (event.target.id === "correction") { event.preventDefault(); sendCorrection(event.target); }
  if (event.target.id === "bench-send") { event.preventDefault(); benchSend(event.target); }
});
// The workbench (bench.js): its bar, its questions, its keys.
document.addEventListener("click", event => { const c = event.target.closest?.("#bench [data-set], #bench [data-ask]"); if (c) (c.dataset.ask ? benchAnswer : benchSet)(c); });
document.addEventListener("input", event => { if (event.target.dataset?.set && event.target.closest("#bench")) benchSet(event.target); });
// what was drawn and not sent would be lost with the page: the browser asks first
window.addEventListener("beforeunload", event => { if (bench?.changed) event.preventDefault(); });
document.addEventListener("keydown", benchKey);
document.addEventListener("keyup", event => {
  if (bench && event.key === " ") bench.space = false;
  if (bench && event.key.toLowerCase() === "f") { bench.flick = false; benchDraw(); }
});
window.addEventListener("resize", () => bench && benchDraw());
