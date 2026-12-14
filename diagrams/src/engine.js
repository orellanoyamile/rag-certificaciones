/* Mini motor de diagramas: zonas, nodos y conectores ortogonales sobre un lienzo fijo.
   Cada diagrama define window.DIAGRAM = {title, subtitle, width, height, zones, nodes, edges, notes}. */
(function () {
  const D = window.DIAGRAM;
  const root = document.getElementById("canvas");
  root.style.width = D.width + "px";
  root.style.height = D.height + "px";

  const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
  const place = (e, o) => { e.style.left = o.x + "px"; e.style.top = o.y + "px"; if (o.w) e.style.width = o.w + "px"; if (o.h) e.style.height = o.h + "px"; };

  const head = el("header", "head");
  head.appendChild(el("div", "eyebrow", D.eyebrow || "Desafío técnico · Agente RAG de certificaciones"));
  head.appendChild(el("h1", "", D.title));
  if (D.subtitle) head.appendChild(el("p", "subtitle", D.subtitle));
  root.appendChild(head);

  (D.zones || []).forEach(z => {
    const e = el("div", "zone " + (z.cls || ""));
    place(e, z);
    if (z.color) e.style.setProperty("--zc", z.color);
    if (z.label) e.appendChild(el("div", "zone-label", z.label + (z.sub ? `<span>${z.sub}</span>` : "")));
    root.appendChild(e);
  });

  const nodes = {};
  (D.nodes || []).forEach(n => {
    const e = el("div", "node " + (n.cls || ""));
    place(e, n);
    if (n.color) e.style.setProperty("--nc", n.color);
    let html = "";
    if (n.num != null) html += `<div class="num">${n.num}</div>`;
    if (n.tag) html += `<div class="tag">${n.tag}</div>`;
    html += `<div class="title">${n.icon ? `<span class="ic">${n.icon}</span>` : ""}${n.title}</div>`;
    if (n.sub) html += `<div class="sub">${n.sub}</div>`;
    if (n.items) html += `<ul>${n.items.map(i => `<li>${i}</li>`).join("")}</ul>`;
    if (n.html) html += n.html;
    e.innerHTML = html;
    root.appendChild(e);
    nodes[n.id] = n;
  });

  (D.notes || []).forEach(t => {
    const e = el("div", "note " + (t.cls || ""), t.html);
    place(e, t);
    root.appendChild(e);
  });

  // ---------- conectores ----------
  const svgNS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(svgNS, "svg");
  svg.setAttribute("class", "wires");
  svg.setAttribute("width", D.width); svg.setAttribute("height", D.height);
  svg.innerHTML = `<defs>
    <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="context-stroke"/></marker>
  </defs>`;
  root.appendChild(svg);

  function anchor(n, side, off) {
    off = off || 0;
    switch (side) {
      case "l": return [n.x, n.y + n.h / 2 + off];
      case "r": return [n.x + n.w, n.y + n.h / 2 + off];
      case "t": return [n.x + n.w / 2 + off, n.y];
      case "b": return [n.x + n.w / 2 + off, n.y + n.h];
    }
  }
  function autoSides(a, b) {
    const ax = a.x + a.w / 2, ay = a.y + a.h / 2, bx = b.x + b.w / 2, by = b.y + b.h / 2;
    const dx = bx - ax, dy = by - ay;
    if (Math.abs(dx) * 0.6 >= Math.abs(dy)) return dx > 0 ? ["r", "l"] : ["l", "r"];
    return dy > 0 ? ["b", "t"] : ["t", "b"];
  }

  const labels = [];
  (D.edges || []).forEach(ed => {
    const a = nodes[ed.from], b = nodes[ed.to];
    if (!a || !b) { console.warn("edge", ed); return; }
    const [sa, sb] = ed.sides ? ed.sides.split("") : autoSides(a, b);
    const p1 = anchor(a, sa, ed.o1), p2 = anchor(b, sb, ed.o2);
    let pts = [p1];
    if (ed.via) pts = pts.concat(ed.via);
    else if ((sa === "r" || sa === "l") && (sb === "l" || sb === "r")) {
      if (Math.abs(p1[1] - p2[1]) > 1) { const mx = ed.mx != null ? ed.mx : (p1[0] + p2[0]) / 2; pts.push([mx, p1[1]], [mx, p2[1]]); }
    } else if ((sa === "b" || sa === "t") && (sb === "t" || sb === "b")) {
      if (Math.abs(p1[0] - p2[0]) > 1) { const my = ed.my != null ? ed.my : (p1[1] + p2[1]) / 2; pts.push([p1[0], my], [p2[0], my]); }
    } else if (sa === "r" || sa === "l") pts.push([p2[0], p1[1]]);
    else pts.push([p1[0], p2[1]]);
    pts.push(p2);

    const d = pts.map((p, i) => (i ? "L" : "M") + p[0] + "," + p[1]).join(" ");
    const path = document.createElementNS(svgNS, "path");
    path.setAttribute("d", d);
    path.setAttribute("class", "wire " + (ed.cls || ""));
    if (ed.color) path.style.stroke = ed.color;
    if (!ed.noArrow) path.setAttribute("marker-end", "url(#arr)");
    if (ed.both) path.setAttribute("marker-start", "url(#arr)");
    svg.appendChild(path);

    if (ed.label) {
      // etiqueta en el segmento más largo
      let best = 0, bi = 0;
      for (let i = 0; i < pts.length - 1; i++) {
        const L = Math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]);
        if (L > best) { best = L; bi = i; }
      }
      const t = ed.lt != null ? ed.lt : 0.5;
      const lx = pts[bi][0] + (pts[bi + 1][0] - pts[bi][0]) * t + (ed.lx || 0);
      const ly = pts[bi][1] + (pts[bi + 1][1] - pts[bi][1]) * t + (ed.ly || 0);
      const lab = el("div", "wlabel " + (ed.lcls || ""), ed.label);
      lab.style.left = lx + "px"; lab.style.top = ly + "px";
      if (ed.color) lab.style.color = ed.color;
      labels.push(lab);
    }
  });
  labels.forEach(l => root.appendChild(l));

  if (D.footer) root.appendChild(el("footer", "foot", D.footer));
})();
