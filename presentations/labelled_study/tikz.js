// "Create TikZ code": turns a rendered Plotly figure into a pgfplots/TikZ file, with the settings on screen.
// Everything is read from the figure itself (ranges, ticks, box statistics, bar edges), so the file shows the
// same numbers. Only the page layout is redone: fonts in pt, gaps sized to the labels, legend above the axes.
// window.TIKZ.convert(plotElement, { W, H, F, info }) -> { tex, W, H }; window.TIKZ.attach(...) adds the buttons.
(() => {
  "use strict";
  const PREAMBLE = ["\\usepackage{pgfplots}", "\\pgfplotsset{compat=1.17}", "\\usepgfplotslibrary{statistics}", "\\usetikzlibrary{patterns}"].join("\n");
  const LINE = 0.35, MARK = 0.16, CM = 28.4528;  // pt per px of line width, mark radius in pt per px of marker size, pt per cm
  const num = v => String(+(+v).toPrecision(6)), cm = v => String(+v.toFixed(3));
  const arr = (v, i) => Array.isArray(v) || ArrayBuffer.isView(v) ? v[i] : v;

  // ---- text: the small HTML subset used in the deck -> LaTeX
  const GREEK = { α: "alpha", β: "beta", γ: "gamma", δ: "delta", θ: "theta", κ: "kappa", λ: "lambda", μ: "mu", π: "pi", ρ: "rho", σ: "sigma", Θ: "Theta" };
  const MATH = { "≤": "\\leq", "≥": "\\geq", "×": "\\times", "·": "\\cdot", "−": "-", "↓": "\\downarrow", "↑": "\\uparrow", "→": "\\rightarrow", "±": "\\pm", "∈": "\\in", "≈": "\\approx" };
  const PLAIN = { "–": "--", "—": "---", "“": "``", "”": "''", "‘": "`", "’": "'", "…": "\\ldots{}", "\u00a0": "~", "•": "\\textbullet{}" };
  const ESC = { "\\": "\\textbackslash{}", "{": "\\{", "}": "\\}", "%": "\\%", "&": "\\&", "#": "\\#", "$": "\\$", "_": "\\_", "^": "\\textasciicircum{}", "~": "\\textasciitilde{}", "<": "$<$", ">": "$>$" };
  const escTex = s => [...s].map(ch => ESC[ch] || PLAIN[ch] || (GREEK[ch] ? `$\\${GREEK[ch]}$` : MATH[ch] ? `$${MATH[ch]}$` : ch.charCodeAt(0) > 0x17f ? "" : ch)).join("");
  const parse = html => { const t = document.createElement("template"); t.innerHTML = String(html ?? ""); return t.content; };
  const plain = html => parse(String(html ?? "").replace(/<br\s*\/?>/g, "\n")).textContent;
  function toTex(html, color) {  // color: css color -> name, for colored spans
    const walk = n => [...n.childNodes].map(c => {
      if (c.nodeType === 3) return c.nodeValue.replace(/\s+/g, " ").split(/(\b[a-zA-Z]_[a-zA-Z]\b)/).map((q, i) => i % 2 ? `$${q}$` : escTex(q)).join("");
      const inner = walk(c), tag = (c.tagName || "").toLowerCase();
      if (tag === "br") return "\\\\";
      if (tag === "b" || tag === "strong") return `\\textbf{${inner}}`;
      if (tag === "i" || tag === "em") return `\\textit{${inner}}`;
      if (tag === "sub" || tag === "sup") return `$${tag === "sub" ? "_" : "^"}{${inner.replace(/\$/g, "")}}$`;
      if (tag === "span" && color && c.style.color) return `\\textcolor{${color(c.style.color)}}{${inner}}`;
      return inner;
    }).join("");
    return walk(parse(html)).replace(/\$\$/g, "").trim();
  }
  const lines = html => plain(html).split("\n");
  const widthCm = (text, pt) => Math.max(0, ...String(text).split("\n").map(l => l.length)) * (pt <= 5 ? 0.66 : pt <= 6 ? 0.6 : 0.53) * pt / CM;

  function rgba(css) {
    const s = String(css).trim(), h = s.match(/^#([0-9a-f]{3,8})$/i);
    if (h) { const x = h[1].length < 6 ? [...h[1]].map(c => c + c).join("") : h[1]; return { hex: x.slice(0, 6).toUpperCase(), a: x.length > 6 ? parseInt(x.slice(6, 8), 16) / 255 : 1 }; }
    const m = s.match(/^rgba?\(([^)]+)\)/i);
    if (m) { const v = m[1].split(/[\s,/]+/).map(Number); return { hex: v.slice(0, 3).map(q => Math.round(q).toString(16).padStart(2, "0")).join("").toUpperCase(), a: v[3] ?? 1 }; }
    const c = document.createElement("canvas").getContext("2d"); c.fillStyle = s; return rgba(c.fillStyle);
  }
  function scaleColor(cs, t) {
    t = Math.min(1, Math.max(0, t));
    let i = 1; while (i < cs.length - 1 && cs[i][0] < t) i++;
    const [a, ca] = cs[i - 1], [b, cb] = cs[i], f = b > a ? (t - a) / (b - a) : 0, p = h => [0, 2, 4].map(k => parseInt(rgba(h).hex.slice(k, k + 2), 16)), A = p(ca), B = p(cb);
    return A.map((v, k) => Math.round(v + f * (B[k] - v)).toString(16).padStart(2, "0")).join("").toUpperCase();
  }
  const MARKS = { circle: "*", square: "square*", diamond: "diamond*", "triangle-up": "triangle*", "triangle-down": "triangle*", pentagon: "pentagon*", star: "star", x: "x", cross: "+" };
  const HATCH = { "/": "north east lines", "\\": "north west lines", x: "crosshatch", "+": "grid", ".": "crosshatch dots", "-": "horizontal lines", "|": "vertical lines" };
  function dashOf(dash, w) {
    if (!dash || dash === "solid") return "";
    const u = Math.max(w, 3), named = { dot: [u, u], dash: [3 * u, 3 * u], longdash: [5 * u, 5 * u], dashdot: [3 * u, u, u, u], longdashdot: [5 * u, 2 * u, 2 * u, 2 * u] }[dash];
    const px = named || String(dash).split(/[\s,]+/).map(parseFloat);
    return "dash pattern=" + px.map((v, i) => `${i % 2 ? "off" : "on"} ${num((v * LINE).toFixed(2))}pt`).join(" ");
  }

  function convert(gd, { W = 16, H, F = 7, info = {} } = {}) {
    const L = gd._fullLayout, full = gd._fullData.filter(t => t.visible === true), calc = gd.calcdata;
    const colors = new Map(), fonts = new Set(), out = [];
    const col = css => { const { hex } = rgba(css), name = "c" + hex; colors.set(name, hex); return name; };
    const op = (css, extra = 1) => +(rgba(css).a * extra).toFixed(2);
    const size = (px, max) => { return Math.max(5, Math.min(10, Math.round(Math.min(F * (px || 15) / 15, max ?? 99)))); };
    const fontStyle = s => { fonts.add(s); return `pt${s}`; };
    const fit = (texts, px, slot) => { let s = size(px); while (s > 5 && Math.max(0, ...texts.map(t => widthCm(t, s))) > slot) s--; return s; };

    // ---- panels and page layout
    const panels = Object.values(L._plots).map(p => ({ x: p.xaxis, y: p.yaxis, dx: p.xaxis.domain, dy: p.yaxis.domain }));
    const heat = full.some(t => t.type === "heatmap"), key = d => d.map(v => v.toFixed(4)).join();
    let anns = L.annotations.filter(a => a.visible !== false && a.text && !a.captureevents), frames = L.shapes.filter(s => s.type === "rect" && s.xref === "paper" && s.yref === "paper");
    if (heat) {  // wrap the panels into as many per row as the numbers allow at 5pt
      const nx = Math.max(...panels.map(p => p.x._categories.length)), stars = anns.some(a => a.xref !== "paper" && /\d\*/.test(a.text)), need = Math.max(widthCm(stars ? "0.000*" : "0.000", 5), widthCm("Score", 5)) + 0.06;
      const labels = Math.max(...panels.flatMap(p => p.y._categories).map(c => widthCm(plain(c), size(13)))) + 0.2, most = new Set(panels.map(p => key(p.dx))).size;
      const perRow = Math.max(1, Math.min(most, Math.floor((W - 1.45 - labels + 0.2) / (nx * need + 0.2))));
      const moved = [...panels].sort((a, b) => b.dy[1] - a.dy[1] || a.dx[0] - b.dx[0]).map((p, n) => { const c = n % perRow, q = Math.floor(n / perRow); return { p, x: p.dx, y: p.dy, nx: [c, c + 0.9], ny: [-q - 0.9, -q] }; });
      const map = (v, a, b) => b[0] + (v - a[0]) / (a[1] - a[0]) * (b[1] - b[0]), has = (o, x) => x >= o.x[0] - 1e-6 && x <= o.x[1] + 1e-6;
      anns = anns.map(a => { if (a.xref !== "paper") return a;
        const o = moved.filter(q => has(q, a.x) && a.y > q.y[0]).sort((u, v) => v.y[1] - u.y[1])[0];
        return o ? { ...a, x: map(a.x, o.x, o.nx), y: a.y > o.y[1] ? o.ny[1] + 0.02 : map(a.y, o.y, o.ny) } : a; });
      frames = frames.map(f => { const mx = (f.x0 + f.x1) / 2, my = (f.y0 + f.y1) / 2, o = moved.find(q => has(q, mx) && my > q.y[0] && my < q.y[1]);
        return o ? { ...f, x0: map(f.x0, o.x, o.nx), x1: map(f.x1, o.x, o.nx), y0: map(f.y0, o.y, o.ny), y1: map(f.y1, o.y, o.ny) } : f; });
      moved.forEach(o => { o.p.dx = o.nx; o.p.dy = o.ny; });
    }
    const uniq = k => [...new Map(panels.map(p => [key(p["d" + k]), p["d" + k]])).values()].sort((a, b) => a[0] - b[0]);
    const cols = uniq("x").map(d => ({ d })), rows = uniq("y").map(d => ({ d })).reverse();  // rows from the top
    panels.forEach(p => { p.col = cols.find(c => key(c.d) === key(p.dx)); p.row = rows.find(r => key(r.d) === key(p.dy)); });
    const isPaper = r => r === "paper", EPS = 1e-6;
    const aboveRow = a => rows.find(r => a.y >= r.d[1] - EPS && !rows.some(q => q !== r && q.d[1] > r.d[1] && a.y >= q.d[1] - EPS));
    const inRow = a => rows.find(r => a.y > r.d[0] - EPS && a.y < r.d[1] - EPS);
    const paperAnn = anns.filter(a => isPaper(a.xref) && isPaper(a.yref));
    const titles = paperAnn.filter(a => !inRow(a) && aboveRow(a)), below = paperAnn.filter(a => !inRow(a) && !aboveRow(a)), inside = paperAnn.filter(inRow);
    const lh = (pt, n = 1) => 1.2 * pt * n / CM;
    const ticksOf = ax => ax.visible === false || ax.showticklabels === false ? [] : (ax._vals || []).filter(t => t.text !== undefined && t.text !== "" && !t.noTick);
    const isNum = ax => ax.type === "linear" && ax.tickmode === "auto";
    const tickText = ax => ticksOf(ax).map(t => plain(t.text));
    const titleOf = ax => ax.visible !== false && ax.title && ax.title.text && !/^Click to enter/.test(ax.title.text) ? ax.title.text : "";
    const axisPt = (ax, slot) => {  // categories and given labels shrink to their slot; numbers are thinned out instead
      const t = tickText(ax); if (!t.length || isNum(ax) || !slot) return size((ax.tickfont || {}).size);
      return fit(t, (ax.tickfont || {}).size, slot);
    };
    const leftOf = p => { const t = heat ? (p.col === cols[0] ? p.y._categories.map(plain) : []) : tickText(p.y), pt = size((p.y.tickfont || {}).size); return (t.length ? Math.max(...t.map(s => widthCm(s, pt))) + 0.15 : 0.05) + (titleOf(p.y) ? lh(F) + 0.1 : 0); };
    cols.forEach((c, i) => { c.left = Math.max(...panels.filter(p => p.col === c).map(leftOf)) + (i ? 0.15 : 0);
      if (!i) inside.filter(a => a.xanchor === "right" && a.x < c.d[0]).forEach(a => { c.left = Math.max(c.left, widthCm(plain(a.text), size(a.font.size)) + 0.25); }); });
    const bars = full.filter(t => t.type === "heatmap" && t.showscale), domainRight = anns.filter(a => / domain$/.test(a.xref) && a.x > 1);
    const right = bars.length ? 1.45 : domainRight.length ? Math.max(...domainRight.map(a => widthCm(plain(a.text), size(a.font.size)))) + 0.15 : 0.25;
    const unitW = Math.max(1, W - right - cols.reduce((a, c) => a + c.left, 0)) / cols.reduce((a, c) => a + c.d[1] - c.d[0], 0);
    let x = 0; cols.forEach(c => { x += c.left; c.x = x; c.w = unitW * (c.d[1] - c.d[0]); x += c.w; });
    const slotOf = p => p.col.w / Math.max(1, Math.abs(p.x.range[1] - p.x.range[0]));
    const xTicksCm = p => { const t = tickText(p.x); return t.length ? lh(axisPt(p.x, slotOf(p)), Math.max(...t.map(s => s.split("\n").length))) + 0.1 : 0.05; };
    rows.forEach(r => { const ps = panels.filter(p => p.row === r), top = ps.filter(p => p.x.side === "top"), bot = ps.filter(p => p.x.side !== "top");
      r.ticksTop = Math.max(0, ...top.map(xTicksCm)); r.bottom = Math.max(0.05, ...bot.map(p => xTicksCm(p) + (titleOf(p.x) ? lh(F) + 0.12 : 0)));
      r.top = r.ticksTop + Math.max(0, ...titles.filter(a => aboveRow(a) === r).map(a => lh(size(a.font.size), lines(a.text).length) + 0.12)); });
    const belowCm = below.length ? Math.max(...below.map(a => lh(size(a.font.size), lines(a.text).length))) + 0.1 : 0;
    H = H || (heat ? rows.length * (0.42 * Math.max(...panels.map(p => p.y._categories.length)) + 0.9) : 0) || Math.min(21, Math.max(5, W * L.height / L.width * (rows.length > 2 ? 1.6 : 1.25)));
    const unitH = Math.max(1, H - belowCm - rows.reduce((a, r) => a + r.top + r.bottom, 0)) / rows.reduce((a, r) => a + r.d[1] - r.d[0], 0);
    let y = H; rows.forEach(r => { y -= r.top; r.h = unitH * (r.d[1] - r.d[0]); y -= r.h; r.y = y; y -= r.bottom; });
    const piece = (v, pts) => { let i = 1; while (i < pts.length - 1 && v > pts[i][0]) i++; const [a, A] = pts[i - 1], [b, B] = pts[i]; return A + (B - A) * (v - a) / (b - a || 1); };
    const px = v => piece(v, cols.flatMap(c => [[c.d[0], c.x], [c.d[1], c.x + c.w]])), py = v => piece(v, [...rows].reverse().flatMap(r => [[r.d[0], r.y], [r.d[1], r.y + r.h]]));

    // ---- coordinates on one axis: index for categories, value otherwise (log axes: value, pgfplots takes the log)
    const isLog = ax => ax.type === "log";
    const pos = (ax, v) => ax.type === "category" && typeof v !== "number" ? ax._categories.indexOf(v) : +v;
    const lin = (ax, r) => isLog(ax) ? 10 ** r : r;
    const frac = (ax, f) => lin(ax, ax.range[0] + f * (ax.range[1] - ax.range[0]));
    const cmOn = (p, k, v) => { const ax = p[k], q = isLog(ax) ? Math.log10(v) : pos(ax, v), f = (q - ax.range[0]) / (ax.range[1] - ax.range[0]); return k === "x" ? p.col.x + f * p.col.w : p.row.y + f * p.row.h; };
    const axisOf = (k, ref) => panels.find(p => p[k]._id === String(ref).replace(/ domain$/, ""));
    const stroke = (css, width, dash, extra = 1) => [`draw=${col(css)}`, `line width=${num((Math.max(width, 0.8) * LINE).toFixed(2))}pt`, dashOf(dash, width), op(css, extra) < 1 ? `draw opacity=${op(css, extra)}` : ""].filter(Boolean).join(", ");
    const emit = (s, indent = 1) => out.push("  ".repeat(indent) + s);

    // ---- shapes and notes that belong to a panel
    const shapesOf = (p, layer) => L.shapes.filter(s => s.type === "line" && s.layer === layer && [s.xref, s.yref].some(r => axisOf("x", r) === p && /^x/.test(r) || axisOf("y", r) === p && /^y/.test(r)));
    function drawShape(p, s) {
      const at = (k, v) => num(/ domain$|^paper$/.test(s[k + "ref"]) ? frac(p[k], v) : lin(p[k], pos(p[k], v)));
      emit(`\\draw[${stroke(s.line.color, s.line.width, s.line.dash)}] (axis cs:${at("x", s.x0)},${at("y", s.y0)}) -- (axis cs:${at("x", s.x1)},${at("y", s.y1)});`, 2);
    }

    // ---- traces
    function drawScatter(t) {
      const xs = Array.from(t.x || []), ys = Array.from(t.y || []), hasLines = /lines/.test(t.mode), hasMarkers = /markers/.test(t.mode), hasText = /text/.test(t.mode) && t.text;
      const good = i => xs[i] !== null && ys[i] !== null && Number.isFinite(pos(axisOf("x", t.xaxis || "x").x, xs[i])) && Number.isFinite(+ys[i]), X = axisOf("x", t.xaxis || "x").x, Y = axisOf("y", t.yaxis || "y").y;
      const pt = i => `(${num(pos(X, xs[i]))},${num(pos(Y, ys[i]))})`;
      if (hasLines) {
        const runs = []; let run = [];
        xs.forEach((_, i) => { if (good(i)) run.push(pt(i)); else if (run.length) { runs.push(run); run = []; } }); if (run.length) runs.push(run);
        const merged = []; runs.forEach(r => { const last = merged[merged.length - 1]; if (last && last[last.length - 1] === r[0]) last.push(...r.slice(1)); else merged.push([...r]); });
        merged.filter(r => r.length > 1).forEach(r => emit(`\\addplot[${stroke(t.line.color, t.line.width, t.line.dash, t.opacity)}${t.line.shape === "hv" ? ", const plot" : ""}] coordinates {${wrap(r)}};`, 2));
      }
      if (hasMarkers) {
        const groups = new Map(), m = t.marker, e = t.error_y && t.error_y.visible ? t.error_y : null;
        xs.forEach((_, i) => { if (!good(i)) return;
          const fill = arr(m.color, i), edge = arr(m.line.color, i), w = arr(m.line.width, i) || 0, s = arr(m.size, i), sym = arr(m.symbol, i), base = String(sym).replace(/-open$/, "");
          const style = [`only marks`, `mark=${MARKS[base] || "*"}`, `mark size=${num((s * MARK * (base === "diamond" ? 1.25 : 1)).toFixed(2))}pt`,
            `mark options={solid, fill=${col(fill)}, ${w ? `draw=${col(edge)}, line width=${num((w * LINE).toFixed(2))}pt${op(edge) < 1 ? `, draw opacity=${op(edge)}` : ""}` : `draw=${col(fill)}, line width=0.1pt`}}`, t.opacity < 0.9 ? `opacity=${t.opacity}` : "",
            e ? `error bars/.cd, y dir=both, y explicit, error bar style={${stroke(e.color, e.thickness)}}, error mark options={rotate=90, mark size=1.2pt, draw=${col(e.color)}, line width=0.4pt}` : ""].filter(Boolean).join(", ");
          const up = e ? +arr(e.array, i) || 0 : 0, dn = e ? +arr(e.arrayminus ?? e.array, i) || 0 : 0;
          if (!groups.has(style)) groups.set(style, []); groups.get(style).push(pt(i) + (e ? ` += (0,${num(up)}) -= (0,${num(dn)})` : "")); });
        groups.forEach((pts, style) => emit(`\\addplot[${style}] coordinates {${wrap(pts)}};`, 2));
      }
      if (hasText) xs.forEach((_, i) => { if (good(i)) { const s = size(t.textfont.size ? arr(t.textfont.size, i) * 0.85 : 10); emit(`\\node[${fontStyle(s)}, inner sep=0pt, text=${col(arr(t.textfont.color, i))}] at (axis cs:${pt(i).slice(1, -1)}) {${toTex(arr(t.text, i))}};`, 2); } });
    }
    function drawBox(t, cd) {
      const horizontal = t.orientation === "h", T = cd[0].t;
      if (T.empty || cd[0].empty) return;
      const style = [stroke(t.line.color, t.line.width, "", t.opacity), op(t.fillcolor, t.opacity) > 0 ? `fill=${col(t.fillcolor)}, fill opacity=${op(t.fillcolor, t.opacity)}` : ""].filter(Boolean).join(", ");
      cd.forEach(d => {
        const lo = t.boxpoints === false ? d.min : d.lf, hi = t.boxpoints === false ? d.max : d.uf, far = (d.pts || []).map(q => q.v).filter(v => t.boxpoints !== false && (v < lo || v > hi));
        const pre = [`lower whisker=${num(lo)}`, `lower quartile=${num(d.q1)}`, `median=${num(d.med)}`, `upper quartile=${num(d.q3)}`, `upper whisker=${num(hi)}`, ...(t.boxmean ? [`average=${num(d.mean)}`] : []),
          `draw position=${num(d.pos + (T.bPos || 0))}`, `box extend=${num(2 * T.bdPos)}`, `whisker extend=${num(2 * T.bdPos * (t.whiskerwidth ?? 0.5))}`];
        emit(`\\addplot[deck box ${horizontal ? "x" : "y"}, ${style}, mark options={solid, draw=${col(t.marker.color)}, line width=0.1pt, fill=${col(t.marker.color)}}, boxplot prepared={${pre.join(", ")}}] coordinates {${wrap([...new Set(far.map(v => `(0,${num(v)})`))])}};`, 2);
      });
    }
    function drawBar(t, cd, p) {
      const horizontal = t.orientation === "h", ax = horizontal ? p.x : p.y, perCm = (horizontal ? p.col.w : p.row.h) / Math.abs(ax.range[1] - ax.range[0]);
      const cats = horizontal ? p.y : p.x, catCm = (horizontal ? p.row.h : p.col.w) / Math.abs(cats.range[1] - cats.range[0]);
      cd.forEach((d, i) => {
        const len = +d.s; if (!Number.isFinite(len) || !len) return;
        const b0 = +d.b || 0, a = [d.p0, b0], b = [d.p1, b0 + len], c = q => `(axis cs:${num(q[horizontal ? 1 : 0])},${num(q[horizontal ? 0 : 1])})`;
        const color = arr(t.marker.color, i), edge = arr(t.marker.line.color, i), w = arr(t.marker.line.width, i), hatch = t.marker.pattern && HATCH[arr(t.marker.pattern.shape, i)];
        emit(`\\path[fill=${col(color)}${w ? `, draw=${col(edge)}, line width=${num((w * LINE).toFixed(2))}pt` : ""}] ${c(a)} rectangle ${c(b)};`, 2);
        if (hatch) emit(`\\path[pattern=${hatch}, pattern color=${col(arr(t.marker.pattern.fgcolor, i) || "#ffffff")}] ${c(a)} rectangle ${c(b)};`, 2);
        const text = arr(t.text, i), where = arr(t.textposition, i);
        if (text === undefined || text === "" || where === "none") return;
        const tpx = arr((t.textfont || {}).size, i) || 12, slot = (d.p1 - d.p0) * catCm * 0.95, up = where === "outside" && !horizontal, s = up ? fit([plain(text)], tpx, slot) : size(tpx), turn = up && widthCm(plain(text), s) > slot, mid = (d.p0 + d.p1) / 2, inBar = where !== "outside";
        if (inBar && len * perCm < (horizontal ? widthCm(plain(text), s) : lh(s))) return;  // does not fit inside, as on screen
        const ink = inBar ? arr((t.insidetextfont || t.textfont || {}).color, i) || "#1f2937" : arr((t.outsidetextfont || t.textfont || {}).color, i) || "#1f2937";
        emit(`\\node[${fontStyle(s)}, inner sep=1pt, text=${col(ink)}${inBar ? "" : horizontal ? ", anchor=west" : turn ? ", rotate=90, anchor=west" : ", anchor=south"}] at ${c([mid, inBar ? b0 + len / 2 : b0 + len])} {${toTex(text)}};`, 2);
      });
    }
    function wrap(pts) { const n = 8; if (pts.length <= n) return pts.join(" "); const r = []; for (let i = 0; i < pts.length; i += n) r.push("      " + pts.slice(i, i + n).join(" ")); return `\n${r.join("\n")}\n    `; }

    // ---- one pgfplots axis per panel
    function drawAxis(p) {
      const { x: X, y: Y, col: C, row: R } = p, own = full.filter(t => t.type !== "heatmap" && (t.xaxis || "x") === X._id && (t.yaxis || "y") === Y._id);
      const opt = [`deck axis`, `at={(${cm(C.x)}cm,${cm(R.y)}cm)}`, `width=${cm(C.w)}cm, height=${cm(R.h)}cm`];
      [["x", X, C.w], ["y", Y, R.h]].forEach(([k, ax, len]) => {
        const rev = ax.range[0] > ax.range[1], r = ax.range.map(v => lin(ax, v)); if (rev) { r.reverse(); opt.push(`${k} dir=reverse`); }
        if (isLog(ax)) opt.push(`${k}mode=log`);
        opt.push(`${k}min=${num(r[0])}, ${k}max=${num(r[1])}`);
        let tk = (ax._vals || []).filter(t => !t.noTick && t.x !== undefined), labels = ax.showticklabels !== false;
        const s = axisPt(ax, k === "x" ? slotOf(p) : 0), need = k === "x" ? Math.max(0.1, ...tk.map(t => widthCm(plain(t.text), s))) + 0.12 : lh(s);
        if (isLog(ax)) tk = tk.filter(t => plain(t.text));
        else if (isNum(ax) && tk.length > 1) { const step = Math.ceil(tk.length * need / len); if (step > 1) { const zero = tk.findIndex(t => Math.abs(t.x) < 1e-12); tk = tk.filter((_, i) => (i - Math.max(zero, 0)) % step === 0); } }
        opt.push(`${k}tick={${tk.map(t => num(lin(ax, t.x))).join(",")}}`);
        opt.push(`${k}ticklabels={${labels ? tk.map(t => `{${toTex(t.text)}}`).join(",") : ""}}`);
        opt.push(`${k}ticklabel style={${fontStyle(s)}, text=${col((ax.tickfont || {}).color || "#24334a")}${k === "x" && tk.some(t => /<br/.test(t.text)) ? ", align=center" : ""}}`);
        if (ax.showgrid && tk.length) opt.push(`${k}majorgrids`);
        if (titleOf(ax)) opt.push(`${k}label={${toTex(titleOf(ax))}}`);
      });
      emit(`\\begin{axis}[${opt.join(",\n    ")}]`);
      if (Y.zeroline && Y.type === "linear" && Math.min(...Y.range) < 0 && Math.max(...Y.range) > 0) emit(`\\draw[draw=${col(Y.zerolinecolor)}, line width=0.4pt] (axis cs:${num(frac(X, 0))},0) -- (axis cs:${num(frac(X, 1))},0);`, 2);
      shapesOf(p, "below").forEach(s => drawShape(p, s));
      own.forEach(t => { const cd = calc[gd._fullData.indexOf(t)], n = out.length;
        if (t.type === "scatter") drawScatter(t); else if (t.type === "box") drawBox(t, cd); else if (t.type === "bar") drawBar(t, cd, p);
        if (out.length > n && t.name && !/^trace \d+$/.test(t.name)) out.splice(n, 0, `    % ${plain(t.name).replace(/[^\x20-\x7e]/g, c => GREEK[c] || " ")}`); });
      shapesOf(p, "above").forEach(s => drawShape(p, s));
      emit("\\end{axis}");
    }

    // ---- heatmap panels: one \deckcell per cell, at column, row (from the top)
    let hatched = false;
    function drawHeat(p) {
      const { x: X, y: Y, col: C, row: R } = p, nx = X._categories.length, ny = Y._categories.length, cw = C.w / nx, ch = R.h / ny;
      const own = full.filter(t => t.type === "heatmap" && (t.xaxis || "x") === X._id && (t.yaxis || "y") === Y._id), notes = anns.filter(a => a.xref === X._id && a.yref === Y._id);
      emit(`\\begin{scope}[shift={(${cm(C.x)}cm,${cm(R.y + R.h)}cm)}, x=${cm(cw)}cm, y=-${cm(ch)}cm]`);
      const cells = notes.map(a => ({ a, i: pos(X, a.x), j: pos(Y, a.y), t: a.text.replace(/^<b>Unreliable<\/b><br>/, "").replace(/^<b>No results<\/b>$/, "—") }));
      const values = cells.flatMap(c => lines(c.t)).filter(s => !s.includes("/")), s = fit(values, Math.min(15, ch * CM / 2.5 / F * 15), cw - 0.04);
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        let fill = null, bad = false;
        own.forEach(t => { const v = t.z[j] && t.z[j][i]; if (v === null || v === undefined || !Number.isFinite(+v)) return; if (t.meta === "unreliable") bad = true; else fill = scaleColor(t.colorscale, (v - t.zmin) / (t.zmax - t.zmin)); });
        const c = cells.find(q => q.i === i && q.j === j); if (!fill && !bad && !(c && plain(c.t).trim())) continue;
        if (bad) hatched = true;
        const text = c ? c.t.split(/<br\s*\/?>/).filter(l => !plain(l).includes("/") || widthCm(plain(l), s) <= cw).map(l => toTex(l, col)).filter(Boolean).join("\\\\") : "";
        emit(`\\deck${bad ? "badcell" : "cell"}{${i}}{${j}}{${fill || "FFFFFF"}}{${col(c ? c.a.font.color : "#24334a")}}{${text}}`, 2);
      }
      out.push(`%%HEATFONT${s}`);
      emit("\\end{scope}");
      if (X.showticklabels !== false) ticksOf(X).forEach(t => emit(`\\node[${fontStyle(axisPt(X, cw))}, anchor=${X.side === "top" ? "south" : "north"}, inner sep=1.5pt, text=${col((X.tickfont || {}).color || "#24334a")}] at (${cm(C.x + (t.x + 0.5) * cw)},${cm(X.side === "top" ? R.y + R.h : R.y)}) {${toTex(t.text)}};`));
      if (C === cols[0]) Y._categories.map((c, i) => ({ text: c, x: i })).forEach(t => emit(`\\node[${fontStyle(size(13))}, anchor=east, inner sep=2pt, text=${col("#24334a")}] at (${cm(C.x)},${cm(R.y + R.h - (t.x + 0.5) * ch)}) {${toTex(t.text)}};`));
    }
    function drawColorbar(t) {
      const cb = t.colorbar, lo = rows[rows.length - 1].y, all = rows[0].y + rows[0].h - lo, h = all * cb.len, base = cb.yanchor === "top" ? cb.y - cb.len : cb.yanchor === "middle" ? cb.y - cb.len / 2 : cb.y;
      const x0 = cols[cols.length - 1].x + cols[cols.length - 1].w + 0.25, y0 = lo + all * Math.max(0, base) + 0.1, hh = h - 0.2, span = t.zmax - t.zmin, raw = span / 4, mag = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 5, 10].map(q => q * mag).find(q => q >= raw), s = size(12);
      t.colorscale.slice(1).forEach(([b, cb1], i) => { const [a, ca] = t.colorscale[i]; emit(`\\shade[bottom color=${col(ca)}, top color=${col(cb1)}] (${cm(x0)},${cm(y0 + a * hh)}) rectangle (${cm(x0 + 0.22)},${cm(y0 + b * hh)});`); });
      emit(`\\draw[draw=${col("#8b8b86")}, line width=0.3pt] (${cm(x0)},${cm(y0)}) rectangle (${cm(x0 + 0.22)},${cm(y0 + hh)});`);
      for (let v = Math.ceil(t.zmin / step - 1e-9) * step; v <= t.zmax + 1e-9; v += step) emit(`\\node[${fontStyle(s)}, anchor=west, inner sep=1.5pt] at (${cm(x0 + 0.22)},${cm(y0 + (v - t.zmin) / span * hh)}) {${num(+v.toFixed(6))}};`);
      if (cb.title && cb.title.text) emit(`\\node[${fontStyle(s)}, rotate=90, anchor=north] at (${cm(x0 + 0.85)},${cm(y0 + hh / 2)}) {${toTex(cb.title.text)}};`);
    }

    panels.filter(p => p.x.visible !== false && p.y.visible !== false).forEach(p => full.some(t => t.type === "heatmap" && (t.xaxis || "x") === p.x._id) ? drawHeat(p) : heat ? 0 : drawAxis(p));
    bars.forEach(drawColorbar);
    frames.forEach(s => emit(`\\draw[${stroke(s.line.color, s.line.width)}] (${cm(px(s.x0))},${cm(py(s.y0))}) rectangle (${cm(px(s.x1))},${cm(py(s.y1))});`));
    const note = (a, X, Yy, anchor, pt) => emit(`\\node[${fontStyle(pt || size(a.font.size))}, ${anchor ? `anchor=${anchor}, ` : ""}align=${a.align === "right" || a.xanchor === "right" ? "right" : "center"}, inner sep=1pt, text=${col(a.font.color)}] at (${cm(X)},${cm(Yy)}) {${toTex(a.text, col)}};`);
    const xAnchor = a => a.xanchor === "left" ? "west" : a.xanchor === "right" ? "east" : "";
    titles.forEach(a => { const r = aboveRow(a); note(a, px(a.x), r.y + r.h + r.ticksTop + 0.06, "south" + (xAnchor(a) ? " " + xAnchor(a) : ""), fit(lines(a.text), a.font.size, (cols.find(c => a.x >= c.d[0] - EPS && a.x <= c.d[1] + EPS) || { w: 99 }).w + 0.1)); });
    inside.forEach(a => note(a, a.x < cols[0].d[0] ? cols[0].x - 0.15 : px(a.x), py(a.y), xAnchor(a)));
    below.forEach(a => note(a, px(a.x), belowCm - 0.05, "north"));
    anns.filter(a => !paperAnn.includes(a) && !(heat && !/domain/.test(a.xref))).forEach(a => {
      const p = /^x/.test(a.xref) ? axisOf("x", a.xref) : axisOf("y", a.yref), at = k => / domain$/.test(a[k + "ref"]) ? (k === "x" ? p.col.x + a.x * p.col.w : p.row.y + a.y * p.row.h) : cmOn(p, k, a[k]);
      note(a, at("x") + (a.x > 1 && / domain$/.test(a.xref) ? 0.05 : 0), at("y"), xAnchor(a)); });

    // ---- legend: a wrapped line of keys above the axes
    const seen = new Set(), items = [];
    if (L.showlegend) full.filter(t => t.showlegend && t.name && !seen.has(t.name) && seen.add(t.name)).forEach(t => {
      let k = "";
      if (t.type === "scatter") {
        const m = t.marker || {}, c = m.color !== undefined ? arr(m.color, 0) : t.line.color, w = m.line ? arr(m.line.width, 0) : 0;
        if (/lines/.test(t.mode)) k += `\\draw[${stroke(t.line.color, t.line.width, t.line.dash, t.opacity)}] (0,0) -- (${/markers/.test(t.mode) ? 0.5 : 0.75},0);`;
        if (/markers/.test(t.mode)) { const s = Math.min(12, arr(m.size, 0) || 9) * MARK, e = w ? `draw=${col(arr(m.line.color, 0))}, line width=${num((w * LINE).toFixed(2))}pt` : `draw=${col(c)}, line width=0.1pt`;
          k += `\\path plot[mark=${MARKS[arr(m.symbol, 0)] || "*"}, mark size=${num(s.toFixed(2))}pt, mark options={fill=${col(c)}, ${e}}] coordinates {(${/lines/.test(t.mode) ? 0.25 : 0},0)};`; }
      } else {
        const box = t.type === "box", c = box ? t.fillcolor : arr(t.marker.color, 0), hatch = !box && t.marker.pattern && HATCH[[].concat(t.marker.pattern.shape).find(Boolean)];
        k = `\\path[${box ? stroke(t.line.color, t.line.width, "", t.opacity) + (op(c) ? `, fill=${col(c)}, fill opacity=${op(c)}` : "") : `fill=${col(c)}`}] (0,-0.08) rectangle (0.22,0.08);`;
        if (hatch) k += `\\path[pattern=${hatch}, pattern color=${col(arr(t.marker.pattern.fgcolor, 0) || "#ffffff")}] (0,-0.08) rectangle (0.22,0.08);`;
      }
      items.push(`\\deckkey{${k}}{${toTex(t.name)}}`);
    });
    if (hatched) items.push(`\\deckkey{\\path[fill=${col("#eeede8")}] (0,-0.08) rectangle (0.3,0.08);\\path[pattern=north east lines, pattern color=${col("#bdbbb3")}] (0,-0.08) rectangle (0.3,0.08);}{${toTex(info.hatch || "Unreliable")}}`);
    const legendPt = size(15), title = L.title && L.title.text && !/^Click to enter/.test(L.title.text) ? L.title.text : "";

    // ---- the file
    const hs = [...new Set(out.filter(l => l.startsWith("%%HEATFONT")).map(l => +l.slice(10)))], heatPt = hs.length ? Math.min(...hs) : 5;
    fonts.add(heatPt); fonts.add(size(15));  // used in the header below
    const body = out.filter(l => !l.startsWith("%%HEATFONT")).join("\n"), gridC = col(L.xaxis.gridcolor || "#e6e5e0"), lineC = col(L.xaxis.linecolor || "#8b8b86"), labC = col("#24334a"), badC = heat ? [col("#eeede8"), col("#bdbbb3")] : [];
    const head = [`% ${info.title || gd.id}`, ...(info.settings || []).map(s => `% ${s}`), "% Created by the deck (Create TikZ code). Needs in the preamble:", ...PREAMBLE.split("\n").map(l => `%   ${l}`)].map(l => l.replace(/[^\x20-\x7e]/g, c => GREEK[c] || PLAIN[c] || ({ "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4", "₅": "5", "₆": "6", "≤": "<=", "×": "x" })[c] || " "));
    const tex = [...head, "\\begingroup",
      ...[...colors].sort().map(([n, h]) => `\\definecolor{${n}}{HTML}{${h}}`),
      ...(items.length ? ["\\def\\deckkey#1#2{\\mbox{\\tikz[baseline=-0.6ex]{#1}\\,\\,#2}\\hspace{1.1em plus 0.4em}\\allowbreak}"] : []),
      ...(heat ? ["% \\deckcell{column}{row}{fill}{text color}{text}",
        "\\def\\deckcell#1#2#3#4#5{\\definecolor{deckfill}{HTML}{#3}\\fill[deckfill] (#1+0.03,#2+0.03) rectangle +(0.94,0.94);\\node[deck cell, text=#4] at (#1+0.5,#2+0.5) {#5};}",
        `\\def\\deckbadcell#1#2#3#4#5{\\fill[${badC[0]}] (#1+0.03,#2+0.03) rectangle +(0.94,0.94);\\path[pattern=north east lines, pattern color=${badC[1]}] (#1+0.03,#2+0.03) rectangle +(0.94,0.94);\\node[deck cell, text=#4, fill=${badC[0]}, fill opacity=0.8, text opacity=1] at (#1+0.5,#2+0.5) {#5};}`] : []),
      `\\begin{minipage}{${cm(W + 0.35)}cm}\\centering`,
      ...(title ? [`{\\fontsize{${F + 1}}{${(1.2 * (F + 1)).toFixed(1)}}\\selectfont ${toTex(title)}\\par}\\vspace{3pt}`] : []),
      ...(items.length ? [`{\\fontsize{${legendPt}}{${(1.4 * legendPt).toFixed(1)}}\\selectfont`, ...items.map(i => "  " + i + "%"), "  \\par}\\vspace{4pt}"] : []),
      "\\begin{tikzpicture}[",
      ...[...fonts].sort((a, b) => a - b).map(s => `  ${fontStyle(s)}/.style={font=\\fontsize{${s}}{${(1.2 * s).toFixed(1)}}\\selectfont},`),
      ...(heat ? [`  deck cell/.style={${fontStyle(heatPt)}, align=center, inner sep=0.5pt},`] : []), "]",
      ...(heat ? [] : ["\\pgfplotsset{",
        `  deck axis/.style={scale only axis, anchor=south west, clip mode=individual, scaled ticks=false, axis x line*=bottom, axis y line*=left,`,
        `    axis line style={${lineC}}, tick style={draw=none}, major grid style={${gridC}, line width=0.3pt},`,
        `    xlabel near ticks, ylabel near ticks, label style={${fontStyle(size(15))}, text=${labC}}},`,
        "  deck box y/.style={boxplot/draw direction=y, mark=*, mark size=0.5pt, deck mean},", "  deck box x/.style={boxplot/draw direction=x, mark=*, mark size=0.5pt, deck mean},",
        "  deck mean/.style={boxplot/draw/average/.code={\\draw[densely dashed] (boxplot box cs:\\pgfplotsboxplotvalue{average},0) -- (boxplot box cs:\\pgfplotsboxplotvalue{average},1);}},", "}"]),
      body, "\\end{tikzpicture}%", "\\end{minipage}%", "\\endgroup", ""].join("\n");
    return { tex, W, H: +H.toFixed(1) };
  }

  // ---- button next to each figure, and the dialog
  const slug = s => s.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");
  const snippet = (name, caption, label) => `\\begin{figure}[htbp]\n  \\centering\n  \\resizebox{\\linewidth}{!}{\\input{${name}}}\n  \\caption{${caption}}\n  \\label{fig:${label}}\n\\end{figure}`;
  let open = null;
  function dialog() {
    let d = document.getElementById("tikz-dialog"); if (d) return d;
    d = document.createElement("div"); d.id = "tikz-dialog";
    d.innerHTML = `<div class="tz"><div class="tz-head"><b>TikZ code for this figure</b><button data-tz="close" title="Close">&times;</button></div><p id="tz-set"></p>
      <div class="tz-row"><label>Width <input id="tz-w" type="number" min="6" max="40" step="0.5"> cm</label><label>Height <input id="tz-h" type="number" min="3" max="40" step="0.5"> cm</label>
      <label>Font <select id="tz-f">${[6, 7, 8, 9, 10].map(f => `<option${f === 7 ? " selected" : ""}>${f}</option>`).join("")}</select> pt</label><span id="tz-tip"></span></div>
      <h4>1. The figure file <span id="tz-size"></span></h4><div class="tz-row"><button class="go" data-tz="download">Download <span id="tz-name"></span></button><button data-tz="copy" data-of="tz-code">Copy the full code</button></div><textarea id="tz-code" readonly spellcheck="false" rows="8"></textarea>
      <h4>2. Where the figure goes in your main .tex</h4><div class="tz-row"><button data-tz="copy" data-of="tz-input">Copy</button></div><textarea id="tz-input" readonly spellcheck="false" rows="7"></textarea>
      <h4>3. Once, in the preamble of your main .tex</h4><div class="tz-row"><button data-tz="copy" data-of="tz-pre">Copy</button></div><textarea id="tz-pre" readonly spellcheck="false" rows="4"></textarea></div>`;
    document.body.appendChild(d); d.querySelector("#tz-pre").value = PREAMBLE;
    d.addEventListener("keydown", e => { e.stopPropagation(); if (e.key === "Escape") d.classList.remove("on"); });
    d.addEventListener("change", () => fill(false));
    d.addEventListener("click", e => {
      if (e.target === d) return d.classList.remove("on");
      const b = e.target.closest("[data-tz]"); if (!b) return;
      if (b.dataset.tz === "close") d.classList.remove("on");
      if (b.dataset.tz === "download") { const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([d.querySelector("#tz-code").value], { type: "application/x-tex" })); a.download = open.name + ".tex"; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000); }
      if (b.dataset.tz === "copy") { const t = document.getElementById(b.dataset.of), old = b.textContent, ok = () => { b.textContent = "Copied"; setTimeout(() => { b.textContent = old; }, 1200); };
        const byHand = () => { t.select(); if (document.execCommand("copy")) ok(); }; navigator.clipboard ? navigator.clipboard.writeText(t.value).then(ok, byHand) : byHand(); }
    });
    return d;
  }
  function fill(first) {
    const q = id => document.getElementById(id), val = id => parseFloat(q(id).value);
    const r = convert(open.gd, first ? { W: open.W, info: open.info } : { W: val("tz-w") || open.W, H: val("tz-h") || undefined, F: val("tz-f"), info: open.info });
    if (first) q("tz-f").value = 7;
    q("tz-w").value = r.W; q("tz-h").value = r.H; q("tz-code").value = r.tex; q("tz-input").value = snippet(open.name, open.caption, open.name); q("tz-name").textContent = open.name + ".tex";
    q("tz-size").textContent = `(${Math.ceil(r.tex.length / 1024)} KB)`; q("tz-set").textContent = open.info.settings.join(" · ");
    q("tz-tip").textContent = open.gd._fullData.some(t => t.type === "heatmap") ? "Panels wrap so that the numbers fit: wider = more models per row." : "";
  }
  // describe(plotElement) -> { base, title, settings: [[label, value]], notes: [text], hatch }
  function attach(plots, describe) {
    plots.forEach(gd => {
      const holder = document.createElement("div"); holder.className = "tz-holder" + (gd.closest(".cols") ? " half" : ""); gd.before(holder); holder.appendChild(gd);
      const b = document.createElement("button"); b.className = "tz-open"; b.textContent = "Create TikZ code"; holder.appendChild(b);
      b.addEventListener("click", () => {
        if (!gd.data) return;
        const s = describe(gd), chosen = s.settings.filter(([k, v]) => !/^(all|exact)$/i.test(v));
        const short = chosen.filter(([k]) => !/^(view|panels|compare|curves|x axis|show|right panel)$/i.test(k));
        open = { gd, W: gd._fullLayout.width > 1200 ? 16 : 11, name: slug([s.base, ...chosen.map(([, v]) => plain(v).replace(/π/g, "pi").replace(/λ/g, "lambda"))].join(" ")).slice(0, 70).replace(/-+$/, ""),
          caption: toTex([s.title + ".", short.length ? short.map(([k, v]) => `${k}: ${v}`).join("; ") + "." : "", ...s.notes].filter(Boolean).join(" ")),
          info: { title: plain(s.title), hatch: s.hatch, settings: [...s.settings.map(([k, v]) => `${k}: ${plain(v)}`), ...s.notes.map(plain)] } };
        dialog().classList.add("on");
        try { fill(true); } catch (err) { console.error("TikZ", err); document.getElementById("tz-code").value = ""; document.getElementById("tz-set").textContent = `This figure could not be converted: ${err.message}`; }
      });
    });
  }
  window.TIKZ = { convert, attach, toTex, PREAMBLE };
})();
