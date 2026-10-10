// The router: the address after "#/" names a page and what it shows; a page is drawn again only when that changes.
//   #/track/NAME   #/dataset/NAME[/pairs|/data]   #/dataset/NAME/view/PAIR/METHOD   #/method/NAME   #/corpus   ...
let drawn = "";

async function route() {
  const [kind = "", name, part, pair, method] = decodeURIComponent(location.hash).replace(/^#\/?/, "").split("/");
  const page = !kind ? "home" : pages[kind] ? kind : "missing", viewing = part === "view";
  const key = [page, name, viewing ? "" : part].join("/");
  if (key !== drawn) {
    drawn = key;
    pick("nav").innerHTML = topnav(page);
    pick("nav").classList.remove("open");
    pick("menu").setAttribute("aria-expanded", "false");
    pick("page").innerHTML = pages[page](name, viewing ? undefined : part);
    window.scrollTo(0, 0);
    afterDraw(page, name);
  }
  if (viewing && SETS[name]) openViewer(name, pair, method);  // an address can name a result to look at
}

// What a page needs once it is in the document.
async function afterDraw(page, name) {
  sortable();
  if (page === "home") drawGrid();
  const measure = pick("pair-metric");
  if (measure) measure.onchange = () => { pick("pairs").innerHTML = pairTable(name, measure.value); };
  if (page === "protocol") {
    const host = pick("protocol");
    try {
      if (!window.marked) await script("https://cdnjs.cloudflare.com/ajax/libs/marked/12.0.2/marked.min.js");
      host.innerHTML = marked.parse(D.protocol).replace(/<table>/g, '<div class="scroll"><table>').replace(/<\/table>/g, "</table></div>");
    } catch { host.innerHTML = `<pre>${esc(D.protocol)}</pre>`; }
  }
}

// The band's drawing: a regular grid, bent by a smooth field as a registration bends one image onto another.
function drawGrid() {
  const canvas = pick("grid");
  if (!canvas) return;
  const ratio = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight, g = canvas.getContext("2d");
  canvas.width = w * ratio; canvas.height = h * ratio; g.scale(ratio, ratio);
  const bend = (x, y) => {  // straight on the left, bent to the right
    const s = Math.max(0, (x - 0.38 * w) / (0.62 * w)), a = 26 * s * s;
    return [x + a * Math.sin(y / 61 + x / 137), y + a * Math.cos(x / 73 - y / 119)];
  };
  g.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue("--band-line");
  g.lineWidth = 1; g.globalAlpha = 0.5;
  for (let line = -40; line < Math.max(w, h) + 40; line += 34)
    for (const along of [true, false]) {
      g.beginPath();
      for (let t = -40; t <= (along ? w : h) + 40; t += 8) {
        const [x, y] = along ? bend(t, line) : bend(line, t);
        t === -40 ? g.moveTo(x, y) : g.lineTo(x, y);
      }
      g.stroke();
    }
}

wireViewer();
// a link to a result opens the viewer over the page, without leaving it
document.addEventListener("click", event => {
  const link = event.target.closest("a[data-view]") || (!event.target.closest("a, button") && event.target.closest("tr[data-view]"));
  if (!link || event.ctrlKey || event.metaKey || event.shiftKey) return;
  event.preventDefault();
  openViewer(...link.dataset.view.split("|"));
});
pick("menu").onclick = event => event.currentTarget.setAttribute("aria-expanded", String(pick("nav").classList.toggle("open")));
pick("foot").textContent = `ImagingBenchmarks, imbench ${D.version}. Generated on ${D.generated} from the repository's results.`;
window.addEventListener("hashchange", route);
window.addEventListener("resize", drawGrid);
route();
