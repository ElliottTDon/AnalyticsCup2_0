const F = window.FAMILY;
const people = F.people;
const ROOTS = ["elliott", "harry", "otto"];

function readHomeId() {
  const fromUrl = new URLSearchParams(location.search).get("root");
  if (ROOTS.includes(fromUrl)) return fromUrl;
  try {
    const stored = localStorage.getItem("tong-root");
    if (ROOTS.includes(stored)) return stored;
  } catch (_) {}
  return ROOTS.includes(F.homeId) ? F.homeId : "elliott";
}

const state = {
  tab: "tree",
  layout: "fan",
  generations: 10,
  zoom: 1,
  selected: null,
  artifactMode: "gallery",
  viewerIndex: 0,
  placeId: null,
  panX: 0,
  panY: 0,
  homeId: readHomeId(),
  mapView: null
};

const $ = (id) => document.getElementById(id);
const sourceList = Object.values(F.sources);

function person(id) { return people[id]; }
function homeId() { return state.homeId; }
function siblingsOf(id) {
  const p = person(id);
  if (!p) return [];
  const set = new Set(p.siblings || []);
  [p.father, p.mother].forEach((pid) => {
    const parent = pid && person(pid);
    (parent && parent.children || []).forEach((cid) => { if (cid !== id) set.add(cid); });
  });
  return [...set];
}
function ancestorMap(rootId) {
  const map = new Map();
  const queue = [{ id: rootId, depth: 0, side: "" }];
  const seen = new Set([rootId]);
  while (queue.length) {
    const cur = queue.shift();
    const p = person(cur.id);
    if (!p) continue;
    [["father", p.father], ["mother", p.mother]].forEach(([role, pid]) => {
      if (!pid || seen.has(pid) || !person(pid)) return;
      seen.add(pid);
      const side = cur.depth === 0 ? (role === "father" ? "Paternal" : "Maternal") : cur.side;
      map.set(pid, { depth: cur.depth + 1, side });
      queue.push({ id: pid, depth: cur.depth + 1, side });
    });
  }
  return map;
}
function ancestorLabel(depth, sex, side) {
  const noun = sex === "F" ? "grandmother" : "grandfather";
  if (depth === 1) return sex === "F" ? "Mother" : "Father";
  if (depth === 2) return `${side} ${noun}`;
  if (depth === 3) return `${side} great-${noun}`;
  const n = depth - 2;
  const ord = n === 2 ? "2nd" : n === 3 ? "3rd" : `${n}th`;
  return `${ord} great-${noun}`;
}
function nearFamily(rootId) {
  const root = person(rootId);
  if (!root) return [];
  const out = [];
  const seen = new Set([rootId]);
  const push = (id, linkTo) => {
    if (!id || seen.has(id) || !person(id)) return;
    seen.add(id);
    out.push({ id, linkTo });
  };
  (root.spouses || []).forEach((id) => push(id, rootId));
  (root.children || []).forEach((id) => push(id, rootId));
  siblingsOf(rootId).forEach((sid) => {
    push(sid, rootId);
    const sib = person(sid);
    (sib.spouses || []).forEach((id) => push(id, sid));
    (sib.children || []).forEach((id) => push(id, sid));
  });
  return out;
}
function relationOf(p) {
  if (!p) return "";
  const root = person(state.homeId);
  if (!root) return p.relation || "";
  if (p.id === root.id) return "You";
  if ((root.children || []).includes(p.id)) return p.sex === "F" ? "Daughter" : "Son";
  if ((root.spouses || []).includes(p.id)) return "Partner";
  const sibs = siblingsOf(root.id);
  if (sibs.includes(p.id)) return p.sex === "F" ? "Sister" : "Brother";
  for (const sid of sibs) {
    const sib = person(sid);
    if (sib && (sib.children || []).includes(p.id)) return p.sex === "F" ? "Niece" : "Nephew";
    if (sib && (sib.spouses || []).includes(p.id)) return p.sex === "F" ? "Sister-in-law" : "Brother-in-law";
  }
  const ancestors = ancestorMap(root.id);
  if (ancestors.has(p.id)) {
    const info = ancestors.get(p.id);
    return ancestorLabel(info.depth, p.sex, info.side);
  }
  const father = root.father && person(root.father);
  const mother = root.mother && person(root.mother);
  if (father && siblingsOf(father.id).includes(p.id)) return p.sex === "F" ? "Paternal aunt" : "Paternal uncle";
  if (mother && siblingsOf(mother.id).includes(p.id)) return p.sex === "F" ? "Maternal aunt" : "Maternal uncle";
  for (const [pid, info] of ancestors) {
    if (info.depth < 2 || !siblingsOf(pid).includes(p.id)) continue;
    if (info.depth === 2) return p.sex === "F" ? "Great-aunt" : "Great-uncle";
    const n = info.depth - 1;
    const ord = n === 2 ? "2nd" : n === 3 ? "3rd" : `${n}th`;
    return p.sex === "F" ? `${ord} great-aunt` : `${ord} great-uncle`;
  }
  return state.homeId === "elliott" ? (p.relation || "") : "Relative";
}
function persistHomeId(id) {
  state.homeId = id;
  try { localStorage.setItem("tong-root", id); } catch (_) {}
  const url = new URL(location.href);
  url.searchParams.set("root", id);
  history.replaceState(null, "", url);
  if ($("rootSelect")) $("rootSelect").value = id;
}
function dates(p) {
  if (!p) return "";
  if (p.birth && p.death) return `${p.birth} – ${p.death}`;
  if (p.birth) return p.living ? `b. ${p.birth}` : p.birth;
  return p.living ? "Living" : "";
}
function surnameColor(s) {
  const map = {
    Tong: "var(--tong)",
    Smith: "var(--smith)",
    Dobbs: "var(--dobbs)",
    Wink: "var(--wink)",
    Calvert: "var(--calvert)",
    Cook: "var(--cook)",
    Friel: "var(--friel)",
    Lickiss: "var(--lickiss)",
    Baker: "var(--baker)",
    Ancock: "var(--ancock)",
    Suddaby: "var(--suddaby)",
    Kerk: "var(--kerk)",
    Hobson: "var(--hobson)",
    Hopson: "var(--hobson)",
    Homshaw: "var(--homshaw)",
    Jackson: "var(--jackson)",
    Parker: "var(--parker)",
    Ward: "var(--ward)",
    Greenley: "var(--greenley)",
    Poulsom: "var(--poulsom)",
    Luckup: "var(--luckup)",
    Lundie: "var(--lundie)",
    Pickard: "var(--pickard)",
    Hall: "var(--hall)",
    Gardam: "var(--gardam)",
    Kitching: "var(--kitching)",
    Craven: "var(--craven)"
  };
  return map[s] || "var(--unknown)";
}
function sourceLink(a) {
  if (!a) return "";
  return a.url ? `<a class="ref-link" href="${a.url}" target="_blank" rel="noopener">${a.url.replace(/^https?:\/\//, "")}</a>` : "";
}

function ancestorSlots(rootId, gens) {
  const slots = [{ id: rootId, gen: 0, index: 0 }];
  for (let g = 1; g < gens; g++) {
    const count = 2 ** g;
    for (let i = 0; i < count; i++) {
      const parentSlot = slots.find((s) => s.gen === g - 1 && s.index === Math.floor(i / 2));
      const parent = parentSlot && parentSlot.id ? person(parentSlot.id) : null;
      const id = parent ? (i % 2 === 0 ? parent.father : parent.mother) : null;
      slots.push({ id: id || null, gen: g, index: i, unknownLabel: i % 2 === 0 ? "Unknown father" : "Unknown mother" });
    }
  }
  return slots;
}

function setTab(tab) {
  state.tab = tab;
  document.querySelectorAll(".tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
  ["tree", "artifacts", "timeline", "places", "summary"].forEach((name) => {
    $("view-" + name).classList.toggle("hidden", name !== tab);
  });
  $("treeControls").classList.toggle("hidden", tab !== "tree");
  closeDrawer();
  closePlace();
  hideHover();
  render();
}

function render() {
  if (state.tab === "tree") renderTree();
  if (state.tab === "artifacts") renderArtifacts();
  if (state.tab === "timeline") renderTimeline();
  if (state.tab === "places") renderPlaces();
  if (state.tab === "summary") renderSummary();
}

function renderTree() {
  const view = $("view-tree");
  view.innerHTML = state.layout === "fan" ? fanMarkup() : pedigreeMarkup();
  $("zoomLabel").textContent = Math.round(state.zoom * 100) + "%";
  bindTree();
}

function fanMetrics(gens) {
  const rings = Math.max(1, gens - 1);
  const inner = gens >= 9 ? 88 : gens >= 7 ? 80 : gens >= 5 ? 80 : 108;
  const maxR = gens >= 11 ? 760 : gens >= 9 ? 720 : gens >= 7 ? 560 : gens >= 5 ? 470 : 420;
  const ring = (maxR - inner) / rings;
  const pad = 72;
  const cx = maxR + pad;
  const cy = maxR + 48;
  const vbW = cx * 2;
  const vbH = cy + 130;
  return { rings, inner, ring, maxR, cx, cy, vbW, vbH };
}

function slotKey(g, i) { return g + ":" + i; }

function fanMarkup() {
  const gens = Math.min(Math.max(state.generations, 2), 11);
  const slots = ancestorSlots(homeId(), gens);
  const m = fanMetrics(gens);
  const byGI = new Map(slots.map((s) => [slotKey(s.gen, s.index), s]));
  const drawn = new Set();
  let paths = "";
  let labels = "";

  function isDeepEmpty(slot) {
    if (slot.gen < 5 || slot.id) return false;
    const parent = byGI.get(slotKey(slot.gen - 1, Math.floor(slot.index / 2)));
    return !parent || !parent.id;
  }

  function wedgePath(gen, index, span) {
    const n = 2 ** gen;
    const start = Math.PI - (index / n) * Math.PI;
    const end = Math.PI - ((index + span) / n) * Math.PI;
    const r0 = m.inner + (gen - 1) * m.ring;
    const r1 = r0 + m.ring - 3;
    return { start, end, r0, r1, d: arc(m.cx, m.cy, r0, r1, start, end) };
  }

  slots.filter((s) => s.gen > 0).forEach((slot) => {
    if (drawn.has(slotKey(slot.gen, slot.index))) return;
    if (isDeepEmpty(slot)) {
      let span = 1;
      while (true) {
        const next = byGI.get(slotKey(slot.gen, slot.index + span));
        if (!next || !isDeepEmpty(next) || drawn.has(slotKey(slot.gen, slot.index + span))) break;
        span += 1;
      }
      for (let k = 0; k < span; k++) drawn.add(slotKey(slot.gen, slot.index + k));
      const w = wedgePath(slot.gen, slot.index, span);
      paths += `<path class="wedge-bg" d="${w.d}" fill="#e4ddd0" opacity="0.42"></path>`;
      return;
    }
    drawn.add(slotKey(slot.gen, slot.index));
    const w = wedgePath(slot.gen, slot.index, 1);
    const p = slot.id ? person(slot.id) : null;
    const fill = p ? surnameColor(p.surname) : "#e4ddd0";
    const label = p ? p.name : slot.unknownLabel;
    paths += `<path class="wedge${p ? "" : " wedge-unknown"}" role="button" tabindex="0" data-id="${slot.id || ""}" data-label="${label}" d="${w.d}" fill="${fill}" opacity="${p ? 0.92 : 0.58}"></path>`;
    if (p) labels += surnameLabel(p, slot, w, m);
  });

  const home = person(homeId());
  const near = nearFamily(home.id).map((item) => person(item.id)).filter(Boolean);
  const chipTop = (((m.cy - m.inner * 0.35) / m.vbH) * 100).toFixed(2);
  const displayW = Math.round(m.vbW * state.zoom);
  const displayH = Math.round(m.vbH * state.zoom);
  return `
    <div class="fan-wrap" id="fanWrap">
      <div class="fan-inner" style="width:${displayW}px;">
        <div class="fan-stage" style="width:${displayW}px;height:${displayH}px;">
          <svg class="fan-svg" viewBox="0 0 ${m.vbW.toFixed(0)} ${m.vbH.toFixed(0)}" width="${displayW}" height="${displayH}" preserveAspectRatio="xMidYMax meet">${paths}${labels}</svg>
          <button class="person-chip" data-id="${home.id}" type="button" style="top:${chipTop}%;">
            <div class="avatar">${home.initials}</div>
            <strong>${home.name}</strong>
            <span>${relationOf(home)}</span>
          </button>
        </div>
        ${near.length ? `<div class="family-branch">${near.map((p) => `<button class="family-chip" data-id="${p.id}" type="button"><strong>${p.short}</strong><span>${relationOf(p)}</span></button>`).join("")}</div>` : ""}
      </div>
    </div>`;
}

function surnameLabel(p, slot, w, m) {
  const span = w.start - w.end;
  const mid = (w.start + w.end) / 2;
  const rr = (w.r0 + w.r1) / 2;
  const name = p.surname || p.short;
  if (!name) return "";
  const px = m.cx + Math.cos(mid) * rr;
  const py = m.cy - Math.sin(mid) * rr;
  if (slot.gen <= 2) {
    return `<text class="wedge-label" x="${px.toFixed(1)}" y="${py.toFixed(1)}" text-anchor="middle" dominant-baseline="middle" font-size="${slot.gen === 1 ? 20 : 15}">${name}</text>`;
  }
  if (slot.gen <= 6 && span > 0.07) {
    const id = `tp-${slot.gen}-${slot.index}`;
    const x0 = m.cx + Math.cos(w.start) * rr;
    const y0 = m.cy - Math.sin(w.start) * rr;
    const x1 = m.cx + Math.cos(w.end) * rr;
    const y1 = m.cy - Math.sin(w.end) * rr;
    // Clockwise along the upper semicircle: left → right, letters sit upright (heads outward).
    const d = `M ${x0.toFixed(1)} ${y0.toFixed(1)} A ${rr.toFixed(1)} ${rr.toFixed(1)} 0 0 1 ${x1.toFixed(1)} ${y1.toFixed(1)}`;
    const size = slot.gen <= 3 ? 12 : slot.gen === 4 ? 10 : 8;
    return `<path id="${id}" d="${d}" fill="none"></path><text class="wedge-label curved" font-size="${size}"><textPath href="#${id}" startOffset="50%" text-anchor="middle">${name}</textPath></text>`;
  }
  let deg = -mid * 180 / Math.PI;
  if (deg < -90 || deg > 90) deg += 180;
  const size = slot.gen >= 8 ? 6.5 : slot.gen === 7 ? 7.5 : 8;
  return `<text class="wedge-label radial" x="${px.toFixed(1)}" y="${py.toFixed(1)}" text-anchor="middle" dominant-baseline="middle" font-size="${size}" transform="rotate(${deg.toFixed(2)} ${px.toFixed(1)} ${py.toFixed(1)})">${name}</text>`;
}

function arc(cx, cy, r0, r1, a0, a1) {
  const p = (r, a) => [cx + Math.cos(a) * r, cy - Math.sin(a) * r];
  const [x0, y0] = p(r1, a0);
  const [x1, y1] = p(r1, a1);
  const [x2, y2] = p(r0, a1);
  const [x3, y3] = p(r0, a0);
  const large = a0 - a1 > Math.PI ? 1 : 0;
  return `M ${x0} ${y0} A ${r1} ${r1} 0 ${large} 1 ${x1} ${y1} L ${x2} ${y2} A ${r0} ${r0} 0 ${large} 0 ${x3} ${y3} Z`;
}

function compactPositions(slots, gens) {
  const byGI = new Map(slots.map((s) => [slotKey(s.gen, s.index), s]));
  const visible = new Set();
  slots.forEach((slot) => {
    if (slot.gen === 0) {
      visible.add(slotKey(0, 0));
      return;
    }
    const parent = byGI.get(slotKey(slot.gen - 1, Math.floor(slot.index / 2)));
    if (slot.id || (parent && parent.id)) visible.add(slotKey(slot.gen, slot.index));
  });
  const yMap = {};
  let leaf = 0;
  const maxGen = gens - 1;
  function hasKids(g, i) {
    return visible.has(slotKey(g + 1, i * 2)) || visible.has(slotKey(g + 1, i * 2 + 1));
  }
  function walk(g, i) {
    const k = slotKey(g, i);
    if (!visible.has(k)) return;
    if (g === maxGen || !hasKids(g, i)) {
      yMap[k] = leaf;
      leaf += 1;
      return;
    }
    walk(g + 1, i * 2);
    walk(g + 1, i * 2 + 1);
  }
  walk(0, 0);
  function yOf(g, i) {
    const k = slotKey(g, i);
    if (yMap[k] != null) return yMap[k];
    const ys = [];
    if (visible.has(slotKey(g + 1, i * 2))) ys.push(yOf(g + 1, i * 2));
    if (visible.has(slotKey(g + 1, i * 2 + 1))) ys.push(yOf(g + 1, i * 2 + 1));
    yMap[k] = ys.length ? ys.reduce((a, b) => a + b, 0) / ys.length : 0;
    return yMap[k];
  }
  yOf(0, 0);
  return { yMap, leafCount: Math.max(leaf, 1), visible, byGI };
}

function pedigreeMarkup() {
  const gens = Math.min(Math.max(state.generations, 2), 11);
  const slots = ancestorSlots(homeId(), gens);
  const { yMap, leafCount, visible, byGI } = compactPositions(slots, gens);
  const cards = [];
  const lines = [];
  const colW = gens >= 8 ? 168 : 188;
  const cardW = gens >= 8 ? 152 : 168;
  const cardH = 52;
  const rowH = 58;
  const top = 28;
  const near = nearFamily(homeId());
  const descW = near.length ? 188 : 0;
  const originX = 20 + descW;
  const rootY = top + yMap[slotKey(0, 0)] * rowH - cardH / 2;
  const stackH = near.length * 58;
  const stackTop = near.length ? Math.max(8, rootY + cardH / 2 - stackH / 2) : rootY;
  const height = Math.max(top + leafCount * rowH + 24, stackTop + stackH + 24);
  const cardPos = { [homeId()]: { x: originX, y: rootY } };
  slots.forEach((slot) => {
    const k = slotKey(slot.gen, slot.index);
    if (!visible.has(k)) return;
    const x = originX + slot.gen * colW;
    const y = top + yMap[k] * rowH - cardH / 2;
    const p = slot.id ? person(slot.id) : null;
    if (!p) {
      cards.push(`<g class="pedigree-card" transform="translate(${x} ${y})"><rect width="${cardW}" height="${cardH}" rx="8"></rect><text x="10" y="22">${slot.unknownLabel || "Unknown"}</text><text class="sub" x="10" y="38">Untraced</text></g>`);
    } else {
      const label = p.name.length > 22 ? p.short + " " + p.surname : p.name;
      cards.push(`<g class="pedigree-card" role="button" tabindex="0" data-id="${p.id}" transform="translate(${x} ${y})"><rect width="${cardW}" height="${cardH}" rx="8"></rect><text x="10" y="20">${label}</text><text class="sub" x="10" y="38">${dates(p)}</text></g>`);
    }
    if (slot.gen > 0) {
      const parent = byGI.get(slotKey(slot.gen - 1, Math.floor(slot.index / 2)));
      if (!parent || !visible.has(slotKey(parent.gen, parent.index))) return;
      const px = originX + parent.gen * colW + cardW;
      const py = top + yMap[slotKey(parent.gen, parent.index)] * rowH;
      const cy = y + cardH / 2;
      lines.push(`<path d="M${px} ${py} H${px + 8} V${cy} H${x}" fill="none" stroke="#cfc6b6"/>`);
    }
  });
  if (near.length) {
    near.forEach((item, i) => {
      const p = person(item.id);
      const y = stackTop + i * 58;
      cardPos[item.id] = { x: 20, y };
      const label = p.name.length > 22 ? p.short + " " + p.surname : p.name;
      cards.push(`<g class="pedigree-card" role="button" tabindex="0" data-id="${p.id}" transform="translate(20 ${y})"><rect width="${cardW}" height="${cardH}" rx="8"></rect><text x="10" y="20">${label}</text><text class="sub" x="10" y="38">${relationOf(p)}</text></g>`);
    });
    near.forEach((item) => {
      const from = cardPos[item.id];
      const to = cardPos[item.linkTo];
      if (!from || !to) return;
      const y1 = from.y + cardH / 2;
      const y2 = to.y + cardH / 2;
      if (from.x === to.x) {
        const x = from.x + cardW;
        lines.push(`<path d="M${x} ${y1} H${x + 10} V${y2} H${x}" fill="none" stroke="#cfc6b6"/>`);
      } else {
        const x1 = from.x + cardW;
        const x2 = to.x;
        const mid = (x1 + x2) / 2;
        lines.push(`<path d="M${x1} ${y1} H${mid} V${y2} H${x2}" fill="none" stroke="#cfc6b6"/>`);
      }
    });
  }
  const extras = [person("richard"), person("stanley"), person("edna")].filter(Boolean);
  const extraY = height + 18;
  extras.forEach((p, i) => {
    cards.push(`<g class="pedigree-card" role="button" tabindex="0" data-id="${p.id}" transform="translate(${20 + i * 176} ${extraY})"><rect width="168" height="46" rx="8"></rect><text x="10" y="18">${p.name}</text><text class="sub" x="10" y="34">${relationOf(p)}</text></g>`);
  });
  const width = originX + gens * colW + 24;
  const svgH = extraY + 64;
  return `
    <div class="pedigree-wrap">
      <svg class="pedigree-svg" viewBox="0 0 ${width} ${svgH}" width="${width}" height="${svgH}" style="transform: scale(${state.zoom}); transform-origin: 20% 0;">
        ${lines.join("")}
        ${cards.join("")}
      </svg>
    </div>`;
}

function bindTree() {
  $("view-tree").querySelectorAll("[data-id]").forEach((el) => {
    if (!el.dataset.id) return;
    el.onclick = () => openPerson(el.dataset.id);
  });
  $("view-tree").querySelectorAll(".wedge").forEach((el) => {
    el.onmousemove = (e) => showHover(e, el.dataset.label);
    el.onmouseleave = hideHover;
    if (el.dataset.id) el.onclick = () => openPerson(el.dataset.id);
  });
  if (state.layout === "pedigree") {
    const wrap = $("view-tree").querySelector(".pedigree-wrap");
    const homeCard = $("view-tree").querySelector(`.pedigree-card[data-id="${homeId()}"]`);
    if (wrap && homeCard) {
      const wrapBox = wrap.getBoundingClientRect();
      const cardBox = homeCard.getBoundingClientRect();
      wrap.scrollTop = Math.max(0, cardBox.top - wrapBox.top + wrap.scrollTop - wrap.clientHeight * 0.45);
      wrap.scrollLeft = 0;
    }
  }
  if (state.layout === "fan") {
    const wrap = $("fanWrap");
    const chip = wrap && wrap.querySelector(".person-chip");
    if (wrap && chip) {
      wrap.scrollLeft = Math.max(0, chip.offsetLeft + chip.offsetWidth / 2 - wrap.clientWidth / 2);
      wrap.scrollTop = Math.max(0, chip.offsetTop + chip.offsetHeight / 2 - wrap.clientHeight * 0.72);
    }
  }
}

function showHover(e, label) {
  let tag = $("hoverTag");
  if (!tag) {
    tag = document.createElement("div");
    tag.id = "hoverTag";
    tag.className = "hover-tag";
    $("app").appendChild(tag);
  }
  tag.textContent = label;
  tag.style.left = e.clientX + 12 + "px";
  tag.style.top = e.clientY + 12 + "px";
}
function hideHover() { const tag = $("hoverTag"); if (tag) tag.remove(); }

function openPerson(id) {
  const p = person(id);
  if (!p) return;
  state.selected = id;
  const drawer = $("drawer");
  drawer.classList.remove("hidden");
  drawer.innerHTML = personDrawer(p, "story");
  bindDrawer(p);
}

function personDrawer(p, tab) {
  const arts = (p.sources || []).map((id) => F.sources[id]).filter(Boolean);
  const family = [
    p.father && person(p.father),
    p.mother && person(p.mother),
    ...(p.spouses || []).map(person),
    ...(p.siblings || []).map(person),
    ...(p.children || []).map(person)
  ].filter(Boolean);
  let body = "";
  if (tab === "story") {
    body = `<p class="story">${p.story}</p>
      <h3>Artifacts</h3>
      ${arts.map((a) => `<div class="artifact-row" data-artifact="${a.id}"><div class="thumb">${a.kind}</div><div><strong>${a.title}</strong><div class="meta">${a.year} · ${a.place}</div></div></div>`).join("")}
      <h3>Life events</h3>
      ${(p.events || []).map((e) => `<div class="event" data-id="${p.id}"><div><div class="when">${e.date} · ${F.places[e.place]?.name || ""}</div><strong>${e.title}</strong><div class="meta">${e.detail}</div>${e.source && F.sources[e.source] ? `<div class="cite" data-artifact="${e.source}">Source: ${F.sources[e.source].title}</div>` : ""}</div></div>`).join("")}`;
  } else if (tab === "family") {
    body = family.map((rel) => `<div class="family-link" data-id="${rel.id}"><div class="avatar">${rel.initials}</div><div><strong>${rel.name}</strong><div class="meta">${relationOf(rel)} · ${dates(rel)}</div></div></div>`).join("") || "<p class='meta'>No further relatives attached.</p>";
  } else if (tab === "sources") {
    body = arts.map((a) => `<div class="source-link" data-artifact="${a.id}"><div><strong>${a.title}</strong><div class="meta">${a.citation}</div>${sourceLink(a)}</div></div>`).join("");
  } else {
    body = `<div class="note">${p.notes || ""}</div>`;
  }
  return `
    <header>
      <div>
        <div class="avatar">${p.initials}</div>
        <h2>${p.name}</h2>
        <div class="meta">${relationOf(p)} · ${dates(p)}</div>
      </div>
      <button class="icon-btn" id="closeDrawer">×</button>
    </header>
    <div class="drawer-actions">
      <button class="btn" id="showInTree">Show in tree</button>
    </div>
    <div class="subtabs">
      ${["story", "family", "sources", "notes"].map((t) => `<button data-sub="${t}" class="${t === tab ? "active" : ""}">${t[0].toUpperCase() + t.slice(1)}</button>`).join("")}
    </div>
    ${body}`;
}

function bindDrawer(p) {
  $("closeDrawer").onclick = closeDrawer;
  $("showInTree").onclick = () => { setTab("tree"); openPerson(p.id); };
  document.querySelectorAll("#drawer [data-sub]").forEach((b) => {
    b.onclick = () => { $("drawer").innerHTML = personDrawer(p, b.dataset.sub); bindDrawer(p); };
  });
  document.querySelectorAll("#drawer [data-id]").forEach((el) => el.onclick = () => openPerson(el.dataset.id));
  document.querySelectorAll("#drawer [data-artifact]").forEach((el) => el.onclick = (ev) => { ev?.stopPropagation(); openViewer(el.dataset.artifact); });
  document.querySelectorAll("#drawer .ref-link").forEach((el) => el.onclick = (ev) => ev?.stopPropagation());
}

function closeDrawer() { $("drawer").classList.add("hidden"); }

function renderArtifacts() {
  const view = $("view-artifacts");
  const tools = `<div class="gallery-tools"><button data-mode="gallery" class="${state.artifactMode === "gallery" ? "active" : ""}">Gallery</button><button data-mode="index" class="${state.artifactMode === "index" ? "active" : ""}">Index</button></div>`;
  if (state.artifactMode === "index") {
    view.innerHTML = `<div class="gallery">${tools}<table class="index-table"><thead><tr><th>Title</th><th>Kind</th><th>Year</th><th>Place</th></tr></thead><tbody>
      ${sourceList.map((a) => `<tr data-artifact="${a.id}"><td>${a.title}</td><td>${a.kind}</td><td>${a.year}</td><td>${a.place}</td></tr>`).join("")}
    </tbody></table></div>`;
  } else {
    view.innerHTML = `<div class="gallery">${tools}<div class="masonry">
      ${sourceList.map((a) => `<article class="artifact-card" data-artifact="${a.id}"><div class="paper">${(a.transcription || "").slice(0, 220)}</div><h3>${a.title}</h3><p>${a.kind} · ${a.year}</p></article>`).join("")}
    </div></div>`;
  }
  view.querySelectorAll("[data-mode]").forEach((b) => b.onclick = () => { state.artifactMode = b.dataset.mode; renderArtifacts(); });
  view.querySelectorAll("[data-artifact]").forEach((el) => el.onclick = () => openViewer(el.dataset.artifact));
}

function openViewer(id) {
  const idx = sourceList.findIndex((a) => a.id === id);
  state.viewerIndex = idx < 0 ? 0 : idx;
  drawViewer();
}

function drawViewer() {
  const a = sourceList[state.viewerIndex];
  if (!a) return;
  const viewer = $("viewer");
  viewer.classList.remove("hidden");
  viewer.innerHTML = `
    <div class="viewer-stage">
      <button class="viewer-close" id="closeViewer">×</button>
      <button class="viewer-nav prev" id="prevArt">‹</button>
      <button class="viewer-nav next" id="nextArt">›</button>
      <div class="viewer-paper">${a.transcription}</div>
    </div>
    <aside class="viewer-side">
      <div class="meta">${a.kind} · ${a.year}</div>
      <h2>${a.title}</h2>
      <p>${a.citation}</p>
      ${a.url ? `<p><a class="ref-link light" href="${a.url}" target="_blank" rel="noopener">Open source</a></p>` : ""}
      <h3>People</h3>
      ${(a.people || []).map((id) => person(id) ? `<span class="chip" data-id="${id}">${person(id).name}</span>` : "").join("")}
      <h3>Place</h3>
      <p>${a.place}</p>
    </aside>`;
  $("closeViewer").onclick = () => viewer.classList.add("hidden");
  $("prevArt").onclick = () => { state.viewerIndex = (state.viewerIndex + sourceList.length - 1) % sourceList.length; drawViewer(); };
  $("nextArt").onclick = () => { state.viewerIndex = (state.viewerIndex + 1) % sourceList.length; drawViewer(); };
  viewer.querySelectorAll("[data-id]").forEach((el) => el.onclick = () => { viewer.classList.add("hidden"); setTab("tree"); openPerson(el.dataset.id); });
}

function allEvents() {
  return Object.values(people).flatMap((p) => (p.events || []).map((e) => ({ ...e, person: p }))).sort((a, b) => (a.year || 0) - (b.year || 0) || String(a.date).localeCompare(String(b.date)));
}

function renderTimeline() {
  $("view-timeline").innerHTML = `<div class="timeline"><h1>Timeline</h1>
    ${allEvents().map((e) => `<div class="t-item" data-id="${e.person.id}"><div class="yr">${e.year}</div><div><strong>${e.person.name}</strong> · ${e.title}<div class="meta">${e.date} · ${F.places[e.place]?.name || ""}</div><div>${e.detail}</div>${e.source && F.sources[e.source] ? `<div class="cite">Source: ${F.sources[e.source].title}</div>` : ""}</div></div>`).join("")}
  </div>`;
  $("view-timeline").querySelectorAll("[data-id]").forEach((el) => el.onclick = () => openPerson(el.dataset.id));
}

function placeEvents(placeId) {
  return allEvents().filter((e) => e.place === placeId);
}

const MAP = { lon0: -2.95, lon1: 1.15, lat0: 51.05, lat1: 54.45, w: 1000, h: 700 };
const COUNTY_FILL = {
  "East Riding of Yorkshire": "#efe4cc",
  "North Yorkshire": "#e4ead4",
  "South Yorkshire": "#e7e0d2",
  "West Yorkshire": "#ebe4d4",
  "Lincolnshire": "#efe6d0",
  "Greater London": "#eadfd4",
  "Nottinghamshire": "#e8e3d4",
  "Derbyshire": "#e6e2d6",
  "Leicestershire": "#e9e4d6",
  "Cambridgeshire": "#e7ead8",
  "Norfolk": "#efe8d6",
  "Suffolk": "#ece6d4"
};
const COUNTY_LABEL = {
  "East Riding of Yorkshire": "East Riding",
  "North Yorkshire": "North Yorkshire",
  "South Yorkshire": "South Yorkshire",
  "West Yorkshire": "West Yorkshire",
  "Lincolnshire": "Lincolnshire",
  "Greater London": "London",
  "Nottinghamshire": "Nottinghamshire",
  "Derbyshire": "Derbyshire"
};
const CONTEXT_TOWNS = [
  { name: "York", lat: 53.959, lon: -1.082 },
  { name: "Sheffield", lat: 53.381, lon: -1.470 },
  { name: "Bradford", lat: 53.796, lon: -1.759 },
  { name: "Wakefield", lat: 53.683, lon: -1.498 },
  { name: "Barnsley", lat: 53.553, lon: -1.479 },
  { name: "Grimsby", lat: 53.567, lon: -0.080 },
  { name: "Bridlington", lat: 54.083, lon: -0.192 },
  { name: "Scarborough", lat: 54.283, lon: -0.399 },
  { name: "Goole", lat: 53.703, lon: -0.874 },
  { name: "Scunthorpe", lat: 53.581, lon: -0.650 },
  { name: "Lincoln", lat: 53.231, lon: -0.541 },
  { name: "Hornsea", lat: 53.911, lon: -0.168 },
  { name: "Withernsea", lat: 53.731, lon: 0.034 },
  { name: "Driffield", lat: 54.005, lon: -0.439 },
  { name: "Selby", lat: 53.783, lon: -1.069 },
  { name: "Louth", lat: 53.366, lon: -0.006 },
  { name: "Boston", lat: 52.978, lon: -0.027 },
  { name: "Peterborough", lat: 52.573, lon: -0.248 },
  { name: "Nottingham", lat: 52.954, lon: -1.158 },
  { name: "Leicester", lat: 52.637, lon: -1.139 },
  { name: "Cambridge", lat: 52.205, lon: 0.122 },
  { name: "Harrogate", lat: 53.992, lon: -1.542 }
];
const DENSE_PLACES = new Set(["sculcoates", "drypool", "holderness", "hessle", "skirlaugh", "fitling", "keyingham", "patrington", "welwick", "easington", "aldbrough", "greatlimber", "keelby", "immingham", "southyorkshire", "chelsea"]);
const LABEL_DIRS = [
  [10, 4], [-10, 4], [10, -12], [-10, -12],
  [0, 16], [0, -14], [16, 0], [-16, 0],
  [14, 12], [-14, 12], [14, -16], [-14, -16],
  [0, 24], [0, -22], [22, 6], [-22, 6]
];

function project(lat, lon) {
  return {
    x: ((lon - MAP.lon0) / (MAP.lon1 - MAP.lon0)) * MAP.w,
    y: ((MAP.lat1 - lat) / (MAP.lat1 - MAP.lat0)) * MAP.h
  };
}

function ringPath(ring) {
  return ring.map(([lon, lat], i) => {
    const p = project(lat, lon);
    return `${i ? "L" : "M"} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`;
  }).join(" ") + " Z";
}

function countyPath(county) {
  return county.rings.map(ringPath).join(" ");
}

function pointInRing(lon, lat, ring) {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const xi = ring[i][0], yi = ring[i][1];
    const xj = ring[j][0], yj = ring[j][1];
    const hit = ((yi > lat) !== (yj > lat)) && (lon < (xj - xi) * (lat - yi) / ((yj - yi) || 1e-12) + xi);
    if (hit) inside = !inside;
  }
  return inside;
}

function onLand(lon, lat) {
  const counties = (window.MAP_GEO && window.MAP_GEO.counties) || [];
  return counties.some((county) => county.rings.some((ring) => pointInRing(lon, lat, ring)));
}

function unproject(x, y) {
  return {
    lon: MAP.lon0 + (x / MAP.w) * (MAP.lon1 - MAP.lon0),
    lat: MAP.lat1 - (y / MAP.h) * (MAP.lat1 - MAP.lat0)
  };
}

function countyCentroid(county) {
  let best = county.rings[0];
  for (const ring of county.rings) if (ring.length > best.length) best = ring;
  let x = 0, y = 0;
  for (const [lon, lat] of best) {
    const p = project(lat, lon);
    x += p.x;
    y += p.y;
  }
  return { x: x / best.length, y: y / best.length };
}

function defaultMapView() {
  return { k: 1, cx: MAP.w / 2, cy: MAP.h / 2 };
}

function mapViewBox(view) {
  const w = MAP.w / view.k;
  const h = MAP.h / view.k;
  return `${(view.cx - w / 2).toFixed(2)} ${(view.cy - h / 2).toFixed(2)} ${w.toFixed(2)} ${h.toFixed(2)}`;
}

function mapUnitsPerPx(view) {
  const wrap = document.querySelector(".map-wrap");
  const width = wrap ? wrap.clientWidth : 1000;
  return (MAP.w / view.k) / Math.max(width, 1);
}

function boxesOverlap(a, b) {
  return !(a.x2 < b.x1 || a.x1 > b.x2 || a.y2 < b.y1 || a.y1 > b.y2);
}

function layoutMapLabels(view) {
  const unit = mapUnitsPerPx(view);
  const placed = [];
  const labels = [];
  const addBox = (box) => placed.push(box);

  const family = Object.values(F.places).map((pl) => {
    const { x, y } = project(pl.lat, pl.lon);
    return { ...pl, x, y, count: placeEvents(pl.id).length, priority: 2 };
  }).sort((a, b) => b.count - a.count);

  family.forEach((pl) => {
    const r = (10 + Math.min(pl.count, 8)) * unit;
    addBox({ x1: pl.x - r, y1: pl.y - r, x2: pl.x + r, y2: pl.y + r });
  });

  Object.entries(COUNTY_LABEL).forEach(([name, short]) => {
    const county = ((window.MAP_GEO && window.MAP_GEO.counties) || []).find((c) => c.name === name);
    if (!county) return;
    const c = countyCentroid(county);
    const w = short.length * 7.2 * unit;
    const h = 14 * unit;
    const tries = [[0, 0], [0, -22], [0, 22], [-36, 0], [36, 0], [-28, -18], [28, -18], [0, -40], [0, 40]];
    let chosen = c;
    for (const [dx, dy] of tries) {
      const x = c.x + dx * unit;
      const y = c.y + dy * unit;
      const box = { x1: x - w / 2, y1: y - h / 2, x2: x + w / 2, y2: y + h / 2 };
      if (placed.some((b) => boxesOverlap(box, b))) continue;
      chosen = { x, y };
      addBox(box);
      break;
    }
    if (chosen === c) addBox({ x1: c.x - w / 2, y1: c.y - h / 2, x2: c.x + w / 2, y2: c.y + h / 2 });
    labels.push({ kind: "county", name: short, x: chosen.x, y: chosen.y });
  });

  const towns = CONTEXT_TOWNS.map((t) => {
    const { x, y } = project(t.lat, t.lon);
    return { ...t, x, y, priority: 1 };
  });

  const candidates = [
    ...family.filter((pl) => view.k >= (DENSE_PLACES.has(pl.id) ? 2.05 : 1)),
    ...towns.filter((t) => view.k >= 1.15 || ["York", "Grimsby", "Sheffield", "Lincoln", "Bridlington"].includes(t.name))
  ];

  candidates.forEach((item) => {
    const text = item.name;
    const tw = Math.max(28, text.length * 6.6) * unit;
    const th = 14 * unit;
    let chosen = null;
    for (const [dx, dy] of LABEL_DIRS) {
      const lx = item.x + dx * unit * view.k / view.k;
      const ly = item.y + dy * unit;
      const geo = unproject(lx, ly);
      if (!onLand(geo.lon, geo.lat)) continue;
      const box = {
        x1: lx + (dx < 0 ? -tw : dx === 0 ? -tw / 2 : 0),
        y1: ly - th,
        x2: lx + (dx < 0 ? 0 : dx === 0 ? tw / 2 : tw),
        y2: ly + 4 * unit
      };
      if (placed.some((b) => boxesOverlap(box, b))) continue;
      chosen = { dx, dy, box, anchor: dx < 0 ? "end" : dx === 0 ? "middle" : "start" };
      break;
    }
    if (!chosen && item.priority === 2) {
      for (const [dx, dy] of LABEL_DIRS) {
        const lx = item.x + dx * unit;
        const ly = item.y + dy * unit;
        const geo = unproject(lx, ly);
        if (!onLand(geo.lon, geo.lat)) continue;
        chosen = {
          dx,
          dy,
          box: {
            x1: lx + (dx < 0 ? -tw : dx === 0 ? -tw / 2 : 0),
            y1: ly - th,
            x2: lx + (dx < 0 ? 0 : dx === 0 ? tw / 2 : tw),
            y2: ly + 4 * unit
          },
          anchor: dx < 0 ? "end" : dx === 0 ? "middle" : "start"
        };
        break;
      }
    }
    if (!chosen) return;
    addBox(chosen.box);
    labels.push({
      kind: item.priority === 2 ? "place" : "town",
      id: item.id,
      name: text,
      x: item.x,
      y: item.y,
      dx: chosen.dx,
      dy: chosen.dy,
      anchor: chosen.anchor
    });
  });
  return labels;
}

function mapMarkup() {
  const view = state.mapView || defaultMapView();
  const counties = (window.MAP_GEO && window.MAP_GEO.counties) || [];
  const labels = layoutMapLabels(view);
  const places = Object.values(F.places).map((pl) => {
    const { x, y } = project(pl.lat, pl.lon);
    return { ...pl, x, y, count: placeEvents(pl.id).length };
  }).filter((pl) => pl.id !== "chelsea" || view.k >= 2.05);
  const inv = (1 / view.k).toFixed(4);
  return `
    <div class="map-wrap">
      <svg class="map-svg" viewBox="${mapViewBox(view)}" preserveAspectRatio="xMidYMid meet">
        <rect x="-400" y="-400" width="1800" height="1500" fill="#d5e3e8"></rect>
        <g class="map-counties">
          ${counties.map((c) => `<path d="${countyPath(c)}" fill="${COUNTY_FILL[c.name] || "#f3eee3"}" fill-rule="evenodd"></path>`).join("")}
        </g>
        <g class="map-labels">
          ${labels.filter((l) => l.kind === "county").map((l) => `<text class="county-name" transform="translate(${l.x} ${l.y}) scale(${inv})" text-anchor="middle">${l.name}</text>`).join("")}
          ${labels.filter((l) => l.kind === "town").map((l) => `<g transform="translate(${l.x} ${l.y}) scale(${inv})"><circle class="town-dot" r="2.2"></circle><text class="town-name" x="${l.dx}" y="${l.dy}" text-anchor="${l.anchor}">${l.name}</text></g>`).join("")}
        </g>
        <g class="map-places">
          ${places.map((c) => {
            const lab = labels.find((l) => l.kind === "place" && l.id === c.id);
            const r = 8 + Math.min(c.count, 8);
            return `<g class="cluster" data-place="${c.id}" role="button" tabindex="0" transform="translate(${c.x} ${c.y}) scale(${inv})"><circle r="${r}"></circle><text class="cluster-count" y="4">${c.count}</text>${lab ? `<text class="place-name" x="${lab.dx}" y="${lab.dy}" text-anchor="${lab.anchor}">${lab.name}</text>` : ""}</g>`;
          }).join("")}
        </g>
      </svg>
      <div class="map-zoom zoom">
        <button type="button" id="mapZoomOut">−</button>
        <span id="mapZoomLabel">${Math.round(view.k * 100)}%</span>
        <button type="button" id="mapZoomIn">+</button>
      </div>
      <div class="places-tools">
        <button type="button" id="mapReset">Reset</button>
        <span>Scroll to zoom</span>
      </div>
    </div>`;
}

function applyMapView() {
  const svg = document.querySelector(".map-svg");
  if (!svg || !state.mapView) return;
  svg.setAttribute("viewBox", mapViewBox(state.mapView));
  const inv = 1 / state.mapView.k;
  svg.querySelectorAll(".map-labels > *, .map-places > *").forEach((el) => {
    const t = el.getAttribute("transform") || "";
    const m = t.match(/translate\(([-\d.]+)[ ,]([-\d.]+)\)/);
    if (!m) return;
    el.setAttribute("transform", `translate(${m[1]} ${m[2]}) scale(${inv})`);
  });
  if ($("mapZoomLabel")) $("mapZoomLabel").textContent = Math.round(state.mapView.k * 100) + "%";
}

function clampMapView(view) {
  view.k = Math.max(0.85, Math.min(10, view.k));
  const w = MAP.w / view.k;
  const h = MAP.h / view.k;
  view.cx = Math.max(w / 2 - 80, Math.min(MAP.w - w / 2 + 80, view.cx));
  view.cy = Math.max(h / 2 - 80, Math.min(MAP.h - h / 2 + 80, view.cy));
  return view;
}

function zoomMapAt(factor, clientX, clientY) {
  const wrap = document.querySelector(".map-wrap");
  const svg = document.querySelector(".map-svg");
  if (!wrap || !svg || !state.mapView) return;
  const rect = svg.getBoundingClientRect();
  const view = state.mapView;
  const vb = mapViewBox(view).split(" ").map(Number);
  const px = (clientX - rect.left) / rect.width;
  const py = (clientY - rect.top) / rect.height;
  const mx = vb[0] + px * vb[2];
  const my = vb[1] + py * vb[3];
  const next = clampMapView({ k: view.k * factor, cx: view.cx, cy: view.cy });
  const nw = MAP.w / next.k;
  const nh = MAP.h / next.k;
  next.cx = mx - (px - 0.5) * nw;
  next.cy = my - (py - 0.5) * nh;
  state.mapView = clampMapView(next);
  renderPlaces(true);
}

function renderPlaces(keepView) {
  if (!state.mapView) state.mapView = defaultMapView();
  $("view-places").innerHTML = mapMarkup();
  bindMap();
}

function placeNear(clientX, clientY) {
  const hits = [...document.querySelectorAll(".map-wrap [data-place]")].map((el) => {
    const box = el.querySelector("circle").getBoundingClientRect();
    const cx = box.left + box.width / 2;
    const cy = box.top + box.height / 2;
    return {
      id: el.dataset.place,
      dist: Math.hypot(clientX - cx, clientY - cy),
      radius: Math.max(box.width, box.height) / 2
    };
  }).filter((hit) => hit.dist <= hit.radius + 4);
  hits.sort((a, b) => a.dist - b.dist);
  return hits[0] ? hits[0].id : null;
}

function bindMap() {
  const wrap = document.querySelector(".map-wrap");
  const svg = document.querySelector(".map-svg");
  if (!wrap || !svg) return;
  let dragging = false;
  let moved = false;
  let lastX = 0;
  let lastY = 0;
  let pressedPlace = null;
  wrap.querySelectorAll("[data-place]").forEach((el) => {
    el.onclick = (ev) => {
      if (moved) {
        ev.preventDefault();
        return;
      }
      openPlace(placeNear(ev.clientX, ev.clientY) || el.dataset.place);
    };
    el.onkeydown = (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        openPlace(el.dataset.place);
      }
    };
  });
  $("mapZoomIn").onclick = () => {
    const rect = wrap.getBoundingClientRect();
    zoomMapAt(1.25, rect.left + rect.width / 2, rect.top + rect.height / 2);
  };
  $("mapZoomOut").onclick = () => {
    const rect = wrap.getBoundingClientRect();
    zoomMapAt(0.8, rect.left + rect.width / 2, rect.top + rect.height / 2);
  };
  $("mapReset").onclick = () => {
    state.mapView = defaultMapView();
    renderPlaces(true);
  };
  wrap.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    zoomMapAt(ev.deltaY < 0 ? 1.12 : 0.89, ev.clientX, ev.clientY);
  }, { passive: false });
  wrap.addEventListener("pointerdown", (ev) => {
    if (ev.target.closest("button")) return;
    const cluster = ev.target.closest("[data-place]");
    pressedPlace = cluster ? cluster.dataset.place : null;
    dragging = true;
    moved = false;
    lastX = ev.clientX;
    lastY = ev.clientY;
    wrap.classList.add("dragging");
    wrap.setPointerCapture(ev.pointerId);
  });
  wrap.addEventListener("pointermove", (ev) => {
    if (!dragging || !state.mapView) return;
    const dx = ev.clientX - lastX;
    const dy = ev.clientY - lastY;
    if (Math.abs(dx) + Math.abs(dy) > 3) moved = true;
    lastX = ev.clientX;
    lastY = ev.clientY;
    const rect = svg.getBoundingClientRect();
    const vbW = MAP.w / state.mapView.k;
    const vbH = MAP.h / state.mapView.k;
    state.mapView.cx -= dx * (vbW / rect.width);
    state.mapView.cy -= dy * (vbH / rect.height);
    clampMapView(state.mapView);
    applyMapView();
  });
  const endDrag = () => {
    if (!dragging) return;
    dragging = false;
    wrap.classList.remove("dragging");
    if (moved) renderPlaces(true);
    else {
      const id = placeNear(lastX, lastY) || pressedPlace;
      if (id) openPlace(id);
    }
    pressedPlace = null;
  };
  wrap.addEventListener("pointerup", endDrag);
  wrap.addEventListener("pointercancel", endDrag);
}

function openPlace(id) {
  const pl = F.places[id];
  const events = placeEvents(id);
  const drawer = $("placeDrawer");
  drawer.classList.remove("hidden");
  drawer.innerHTML = `
    <header style="display:flex;justify-content:space-between"><div class="meta">${events.length} events</div><button class="icon-btn" id="closePlace">×</button></header>
    <h2>${pl.name}</h2>
    <div class="meta">${pl.region} · ${pl.years}</div>
    <h3>People & events</h3>
    ${events.map((e) => `<div class="event" data-id="${e.person.id}"><div class="avatar">${e.person.initials}</div><div><strong>${e.person.name}</strong><div class="meta">${relationOf(e.person)}</div><div>${e.date} · ${e.title}</div><div class="meta">${pl.name}${e.source && F.sources[e.source] ? " · " + F.sources[e.source].title : ""}</div></div></div>`).join("")}`;
  $("closePlace").onclick = closePlace;
  drawer.querySelectorAll("[data-id]").forEach((el) => el.onclick = () => openPerson(el.dataset.id));
}
function closePlace() { $("placeDrawer").classList.add("hidden"); }

function renderSummary() {
  const cited = [];
  const n = (id) => {
    if (!cited.includes(id)) cited.push(id);
    return `<sup data-artifact="${id}">${cited.indexOf(id) + 1}</sup>`;
  };
  $("view-summary").innerHTML = `
    <div class="summary">
      <div class="summary-inner">
        <h1>The Tong Family</h1>

        <div class="kicker">Tong · Chapter 1 · Doncaster and Hull, generations 1–3</div>
        <h2>A household in Doncaster</h2>
        <p>The published electoral roll places Graeme B Tong, Tracey J Tong, Harry J Tong and Elliott J Tong in the same Doncaster household across more than twenty years.${n("electoral")} Elliott Tong — the Doncaster, Leeds and London Elliott, not anyone else of that name — was born on 25 August 1998; Harry on 7 June 1995.${n("powerof10")} Graeme’s birth was registered in Hull in the September quarter of 1963, mother’s maiden name Calvert.${n("freebmd-graeme-birth")} Five years later Richard James Tong was registered in Holderness with the same maiden name.${n("freebmd-richard-birth")}</p>
        <p>In September quarter 1962 Bernard Tong married Sheila Calvert at St Martin, Hull (FreeBMD 2a/784; Yorkshire BMD WSH/5/90).${n("ybmd-marriage-1962")} They still share a Hull HU12 electoral-roll household.${n("electoral-hull")} Bernard’s birth is the Holderness March 1940 registration, mother’s maiden name Cook, after a second Hull Bernard who married Doreen Johnson in 1951 is set aside.${n("freebmd-bernard-birth")}${n("freebmd-bernard-doreen")}</p>
        <p>Sheila Calvert’s own birth is now attached: September quarter 1940, Hull 9d/552, Paragon PAR/8/322, mother’s maiden name Greenley.${n("freebmd-sheila-birth")}${n("ybmd-sheila-birth")} The 1934 Sheila M Calvert, mother’s maiden name Howlett, married Cecil G Robinson in 1955 (Hull 2a/366, HW/12/378) and is excluded.${n("freebmd-sheila-robinson")} Her parents are John Walter Calvert and Vera Greenley, married at St Columba in June quarter 1940.${n("ybmd-calvert-greenley")}</p>

        <div class="kicker">Tong · Chapter 2 · Sculcoates and Holderness, generations 4–6</div>
        <h2>James Bernard Tong and the Lickiss household</h2>
        <p>James Bernard Tong was registered in Sculcoates in March quarter 1905 (9d/195, SCU/68/379).${n("freebmd-james-birth")} The 1911 census (collection 2352) indexes him as James Bunard Long with George David Long and Emily Long; the 1921 census (collection 63150) restores James Bernard Tong with George David Tong and Emily Tong.${n("census-1911-tong")}${n("census-1921-tong")} He married Elsie M Cook at St Andrew, Drypool, in 1929 (JF/22/319, Sculcoates 9d/272)${n("ybmd-marriage-1929")} and died in Holderness in March quarter 1967, aged 62.${n("freebmd-james-death")} George David Tong was born Skirlaugh December 1871, christened at Fitling on 5 November 1871, married Emily Lickiss in 1897 (SRO/53/1), and died Holderness June 1946, aged 74.${n("freebmd-gdt-birth")}${n("alan-tong-ged")}${n("freebmd-gdt-marriage")}</p>
        <p>Suddaby Tong, christened Keyingham 29 October 1837, married Elizabeth Baker at Patrington in 1862, was buried at Fitling on 4 March 1895, and his death was registered at Skirlaugh in March 1896, aged 58.${n("freebmd-suddaby-marriage")}${n("freebmd-suddaby-death")} His father David Tong was christened at Welwick on 13 May 1799, married at Keyingham on 3 January 1829, and died there on 1 November 1862.${n("freebmd-david1799-death")}</p>

        <div class="kicker">Tong · Chapter 3 · Across the Humber, generations 6–12</div>
        <h2>Great Limber, Keelby, Immingham, then Welwick, Keyingham, Fitling and Easington</h2>
        <p>The next David Tong was christened at Great Limber, Lincolnshire, on 26 March 1767, married Sarah Suddaby at Welwick on 31 August 1794, and died on 12 June 1848 (Patrington 23/53).${n("freebmd-david1767-death")}${n("tongefamily-alan")} His father John Tong, christened about 1736 at Immingham, married Mary Kerk at Keelby on 25 November 1760 after banns on 19 October, 2 November and 16 November, and was buried at Keelby on 7 May 1819.${n("alan-tong-ged")} William Tong and Ann Smith, married at Immingham on 14 May 1734, close the Tong male line on this ten-generation fan.${n("alan-tong-ged")}</p>
        <p>Sarah Suddaby was christened at Welwick on 6 November 1774, daughter of William Suddaby of Easington and Elizabeth Hobson. William Hopson, christened at Easington on 1 July 1694, is the outermost proven ancestor drawn here. His GEDCOM parents Robert Hobson and Hannah Clark, and Hannah’s parents Michaell Clarke and Hannah Brown, sit one and two generations beyond the fan and are kept in his notes only.${n("alan-tong-ged")}</p>

        <div class="kicker">Cook · Chapter 4 · Cook, Jackson, Parker, Ward</div>
        <h2>Elsie May Cook’s parents</h2>
        <p>Elsie May Cook, registered Sculcoates September 1904 and locally at Hessle, is the only East Riding Elsie May Cook of that year in the 1911 and 1921 indexes, each time 1-of-1 with Charles H and Amelia.${n("census-1911-cook")}${n("census-1921-cook")} Charles Herbert Cook was registered Sculcoates March 1876 and married Amelia Jackson in March 1896 (Sculcoates 9d/239).${n("freebmd-chc-birth")}${n("freebmd-chc-marriage")} Amelia was registered Hull June 1877, daughter of James Jackson of Lincolnshire and Eliza Ward of Durham, who married in Hull in 1876 (KS/1/344).${n("freebmd-amelia-birth")}${n("ybmd-jackson-marriage")} Edward Cook, born about 1844 in Hull, married Sarah Jane Parker there in 1872 (SJH/5/259); the 1851 Hull census (collection 8862) places him with George Cook, about 1815, and Mary Cook, about 1813.${n("freebmd-edward-cook-marriage")}${n("census-1851-cook")}</p>

        <div class="kicker">Calvert · Chapter 5 · Calvert, Greenley, Poulsom, Luckup, Lundie</div>
        <h2>Sheila’s Hull and Malton lines</h2>
        <p>John Walter Calvert, registered Sculcoates June 1915 with mother’s maiden name Poulsom (DRY/113/106), married Vera Greenley at St Columba in 1940.${n("freebmd-jwc1915-birth")}${n("ybmd-calvert-greenley")} Vera was registered Sculcoates September 1916, mother’s maiden name Luckup (SOC/19/362).${n("freebmd-vera-birth")} His father John Walter Calvert senior, Hull June 1883 (MYT/139/448), married Maud Mary Poulsom in 1907; Maud was registered Sculcoates June 1883, daughter of Richard Poulsom and Mary Ann Lundie, who married at Beverley in 1873.${n("freebmd-jwc1883-birth")}${n("freebmd-calvert-poulsom")}${n("freebmd-poulsom-marriage")} The 1891 and 1901 Sculcoates censuses (collections 6598 and 7814) show a three-generation Calvert household headed by John, born about 1824.${n("census-1891")}</p>
        <p>Alfred Francis Greenley, Malton March 1877, married Florence Emma Luckup in Hull in 1904 (SJH/10/159).${n("freebmd-alfred-birth")}${n("ybmd-greenley-luckup")} His parents Richard Greenley and Ann Pickard married at Pickering in 1870; Richard’s parents Francis Greenley and Esther Kitching married at Malton in 1841, and Esther is in the 1841 Old Malton census (collection 8978) with John and Martha Kitching.${n("freebmd-greenley-pickard")}${n("freebmd-greenley-kitching")}${n("census-1841")} Florence’s father William Luckup married Ada Hall in Hull in 1878 (HRO/20/177); Ada’s birth is Hull March 1859 (MYT/41/264), and the 1871 Hull census lists her with Thomas Hall and Jane.${n("ybmd-luckup-hall")}${n("ybmd-ada-birth")}${n("census-1871")} Stabler Luckup and Hannah Craven married at Pocklington in 1857; Henry Lundie and Susanna Gardam married there in 1844.${n("freebmd-stabler-marriage")}${n("freebmd-lundie-gardam")}</p>

        <div class="kicker">Smith · Chapter 6 · Keyingham and Hull</div>
        <h2>Tracey Jane Smith</h2>
        <p>Tracey Jane Smith was born on 24 October 1966. The family confirms her parents as Helen Dobbs and Arthur E Smith, and names her father in full as Arthur Edmund Smith.${n("family-tracey")} The only Yorkshire Tracey Jane Smith birth in 1966 is Holderness, December quarter, mother’s maiden name Dobbs, volume 2A page 90.${n("freebmd-tracey-birth-1966")} That Monday falls in the December quarter, so the family date is consistent with the index, which does not give the day. The birth is Probable. Doncaster 1967 and 1969 are excluded by the birth year.${n("freebmd-tracey-leads")} On 3 September 1988 she married Graeme B Tong in Hull; the GRO index records both parties in September 1988, volume 7 page 792.${n("freebmd-marriage-1988")} Indexes shorten middle names, so Arthur Edmund Smith appears as Arthur E Smith. The Probable index father is Arthur E Smith, who married Helen Dobbs at St Michael and All Angels, North Hull, in March 1948.${n("ybmd-smith-dobbs-1948")} Holderness Smith births with mother’s maiden name Dobbs then run from 1949 to 1966.${n("freebmd-smith-dobbs-holderness")} Helen Dobbs’s birth is Probable as Sculcoates March 1929, mother’s maiden name Townend; the other Hull Helen Dobbs, born 1923, married George Griffin in 1941.${n("freebmd-helen-dobbs-births")}${n("ybmd-helen-dobbs-marriages")}${n("freebmd-griffin-dobbs")} Arthur E Smith’s birth is Probable as Hull March 1923, mother’s maiden name Mears.${n("freebmd-arthur-e-smith-birth")} Their own parents are not attached.</p>

        <div class="kicker">Tong · Chapter 7 · Leeds and London</div>
        <h2>Two brothers leave Yorkshire</h2>
        <p>Harry James Tong studied mathematics at Leeds, founded Leeds Community Consulting, and later worked in London.${n("linkedin-harry")} Elliott followed to Leeds for Mathematics with Finance, graduated in 2019, and moved through EY and Accenture to JPMorganChase.${n("leeds-grad")} He had already spent eight years running for Doncaster Athletics Club, and in 2023 he ran the London Marathon.${n("marathon")} Family information records that in the past month Harry James Tong and Alexandra Wink had a son, Otto Arthur Tong, in Chelsea.${n("family-otto")}</p>

        <h3>What is still missing</h3>
        ${F.researchGaps.map((g) => `<p>${g}</p>`).join("")}
        <h3>References</h3>
        <ol class="bibliography">
          ${sourceList.map((a) => `<li><button class="bib-link" data-artifact="${a.id}" type="button">${a.title}</button> · ${a.kind} · ${a.year}. ${a.citation}${a.url ? ` <a class="ref-link" href="${a.url}" target="_blank" rel="noopener">Source</a>` : ""}</li>`).join("")}
        </ol>
      </div>
      <button class="download" id="downloadBtn">Download</button>
    </div>`;
  $("view-summary").querySelectorAll("[data-artifact]").forEach((el) => el.onclick = (ev) => { ev?.stopPropagation(); openViewer(el.dataset.artifact); });
  $("view-summary").querySelectorAll(".ref-link").forEach((el) => el.onclick = (ev) => ev?.stopPropagation());
  $("downloadBtn").onclick = downloadSummary;
}

function downloadSummary() {
  const text = $("view-summary").innerText;
  const blob = new Blob([text], { type: "text/plain" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "tong-family-summary.txt";
  a.click();
}

function search(q) {
  const panel = $("searchPanel");
  if (!q) { panel.classList.add("hidden"); return; }
  const hits = [
    ...Object.values(people).filter((p) => (p.name + " " + (p.surname || "") + " " + (p.maiden || "")).toLowerCase().includes(q)).map((p) => ({ type: "person", id: p.id, label: p.name, sub: relationOf(p) })),
    ...sourceList.filter((a) => (a.title + a.transcription + a.citation).toLowerCase().includes(q)).map((a) => ({ type: "artifact", id: a.id, label: a.title, sub: a.kind })),
    ...Object.values(F.places).filter((p) => p.name.toLowerCase().includes(q)).map((p) => ({ type: "place", id: p.id, label: p.name, sub: p.region }))
  ].slice(0, 8);
  panel.classList.remove("hidden");
  panel.innerHTML = hits.map((h) => `<button data-type="${h.type}" data-id="${h.id}"><strong>${h.label}</strong><div class="meta">${h.sub}</div></button>`).join("") || "<div class='meta' style='padding:10px'>No matches</div>";
  panel.querySelectorAll("button").forEach((b) => {
    b.onclick = () => {
      panel.classList.add("hidden");
      $("searchInput").value = "";
      if (b.dataset.type === "person") { setTab("tree"); openPerson(b.dataset.id); }
      if (b.dataset.type === "artifact") { setTab("artifacts"); openViewer(b.dataset.id); }
      if (b.dataset.type === "place") { setTab("places"); openPlace(b.dataset.id); }
    };
  });
}

function toast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.remove("hidden");
  setTimeout(() => t.classList.add("hidden"), 2200);
}

document.querySelectorAll(".tabs button").forEach((b) => b.onclick = () => setTab(b.dataset.tab));
$("homeBtn").onclick = () => setTab("tree");
$("rootSelect").value = state.homeId;
$("rootSelect").onchange = (e) => { persistHomeId(e.target.value); closeDrawer(); renderTree(); };
$("layoutSelect").onchange = (e) => { state.layout = e.target.value; renderTree(); };
$("genSelect").onchange = (e) => { state.generations = Number(e.target.value); renderTree(); };
$("zoomIn").onclick = () => { state.zoom = Math.min(1.8, state.zoom + 0.1); renderTree(); };
$("zoomOut").onclick = () => { state.zoom = Math.max(0.6, state.zoom - 0.1); renderTree(); };
$("fullBtn").onclick = () => document.documentElement.requestFullscreen?.();
$("searchInput").oninput = (e) => search(e.target.value.trim().toLowerCase());
$("addBtn").onclick = () => { setTab("summary"); toast("Gaps are listed at the end of the summary."); };
window.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") { e.preventDefault(); $("searchInput").focus(); }
  if (e.key === "Escape") { closeDrawer(); closePlace(); $("viewer").classList.add("hidden"); $("searchPanel").classList.add("hidden"); }
});

render();
