/* In-browser demo for "Right answer, wrong reasoning".
   Three tools: an exact step checker, a reliability-gap simulator and an audit planner.
   The checker follows src/stepaudit/checker.py; the simulator follows src/stepaudit/reasoners.py. */
(function () {
  "use strict";

  // ---------- seeded RNG ----------
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  let rnd = mulberry32(20261223);
  const randint = (lo, hi) => lo + Math.floor(rnd() * (hi - lo + 1)); // inclusive
  const pick = (arr) => arr[Math.floor(rnd() * arr.length)];
  function shuffle(arr) {
    for (let i = arr.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [arr[i], arr[j]] = [arr[j], arr[i]]; }
    return arr;
  }

  // ---------- problems ----------
  const LETTERS = "ABCD";
  const VERB = { "+": "Add", "-": "Subtract", "*": "Multiply by", "/": "Divide by" };
  function apply(op, a, b) {
    if (op === "+") return a + b;
    if (op === "-") return a - b;
    if (op === "*") return a * b;
    if (b === 0 || a % b !== 0) return null;
    return a / b;
  }
  function drawStep(cur, givens) {
    for (let t = 0; t < 60; t++) {
      const u = rnd();
      const op = u < 0.3 ? "+" : u < 0.55 ? "-" : u < 0.8 ? "*" : "/";
      let b, ref = null;
      if (givens.length > 1 && rnd() < 0.25) { ref = Math.floor(rnd() * givens.length); b = givens[ref]; }
      else if (op === "+" || op === "-") b = randint(2, 59);
      else if (op === "*") b = randint(2, 9);
      else {
        const divs = []; for (let d = 2; d <= 12; d++) if (cur % d === 0) divs.push(d);
        if (!divs.length) continue; b = pick(divs);
      }
      if (op === "-" && cur - b < 1) continue;
      if (op === "/" && (b < 2 || cur % b)) continue;
      if (op === "*" && (b < 2 || cur * b > 100000)) continue;
      if (op === "+" && cur + b > 100000) continue;
      return { op, b, ref };
    }
    const b = randint(2, 59);
    return cur - b >= 1 ? { op: "-", b, ref: null } : { op: "+", b, ref: null };
  }
  function report(p, v) {
    if (p.family === "exact") return v;
    if (p.family === "last_digit") return Math.abs(v) % 10;
    let best = 0;
    p.options.forEach((o, i) => { if (Math.abs(v - o) < Math.abs(v - p.options[best])) best = i; });
    return best;
  }
  function generate(length, family) {
    let cur = randint(6, 59);
    const givens = [cur], steps = [];
    for (let k = 0; k < length; k++) {
      const s = drawStep(cur, givens);
      if (s.ref === null) givens.push(s.b);
      const v = apply(s.op, cur, s.b);
      steps.push({ op: s.op, a: cur, b: s.b, value: v });
      cur = v;
    }
    const p = { givens, steps, family, options: [] };
    if (family === "choice") {
      const lastB = steps[steps.length - 1].b;
      const deltas = shuffle([1, -1, 2, -2, 10, -10, 9, -9, 11, -11]).concat([lastB, -lastB, 20, 30]);
      const opts = [cur];
      for (const d of deltas) { const v = cur + d; if (v > 0 && !opts.includes(v)) opts.push(v); if (opts.length === 4) break; }
      p.options = shuffle(opts);
    }
    p.final = cur;
    p.answer = report(p, cur);
    return p;
  }
  const answerText = (p, a) => (p.family === "choice" ? LETTERS[a] : String(a));
  function problemText(p) {
    const parts = [`Start with ${p.givens[0]}.`];
    p.steps.forEach((s, k) => parts.push(`(${k + 1}) ${VERB[s.op]} ${s.b}.`));
    if (p.family === "exact") parts.push("What is the result?");
    else if (p.family === "last_digit") parts.push("What is the last digit of the result?");
    else parts.push("Which is the result? " + p.options.map((o, i) => `${LETTERS[i]}) ${o}`).join("   "));
    return parts.join(" ");
  }
  const referenceText = (p) => p.steps.map((s) => `${s.a} ${s.op} ${s.b} = ${s.value}`).concat([`Answer: ${answerText(p, p.answer)}`]).join("\n");

  // ---------- simulated reasoner (follows reasoners.py) ----------
  function perturb(v) {
    for (let t = 0; t < 20; t++) {
      const u = rnd(); let w;
      if (u < 0.35) w = v + pick([-1, 1]);
      else if (u < 0.6) w = v + pick([-10, 10]);
      else if (u < 0.75) w = v + pick([-2, 2]);
      else {
        const s = String(Math.abs(v));
        if (s.length < 2) w = v + 1;
        else { const i = Math.floor(rnd() * (s.length - 1)); const tt = s.slice(0, i) + s[i + 1] + s[i] + s.slice(i + 2); w = tt[0] !== "0" ? parseInt(tt, 10) : v + 1; }
      }
      if (w !== v && w > 0) return w;
    }
    return v + 1;
  }
  function loose(op, a, b) {
    if (op === "/") { if (b === 0) return [a, false]; if (a % b) return [Math.round(a / b), false]; }
    return [apply(op, a, b), true];
  }
  function valueForAnswer(p, ans, near) {
    if (p.family === "exact") return ans;
    if (p.family === "last_digit") { const base = Math.abs(near) - (Math.abs(near) % 10); return Math.max(base + ans, ans > 0 ? ans : 10); }
    return p.options[ans];
  }
  function wrongAnswer(p) {
    if (p.family === "exact") return p.answer + pick([-10, -2, -1, 1, 2, 10]);
    const n = p.family === "last_digit" ? 10 : 4; let a;
    do a = randint(0, n - 1); while (a === p.answer);
    return a;
  }
  function simulate(p, prof) {
    const shortcut = rnd() < prof.shortcut, m = shortcut ? 4 : 1;
    const lines = []; let cur = p.givens[0];
    p.steps.forEach((st, k) => {
      let a = cur, b = st.b, c;
      if (k > 0 && rnd() < prof.copy * m) a = perturb(cur);
      if (rnd() < prof.operand * m) { const alts = p.givens.filter((g) => g !== st.b); if (alts.length) b = pick(alts); }
      if ((a !== st.a || b !== st.b) && rnd() < prof.fix) c = st.value;
      else { c = loose(st.op, a, b)[0]; if (rnd() < prof.slip * m) c = perturb(c); }
      lines.push([a, st.op, b, c]); cur = c;
    });
    let ans;
    if (shortcut) {
      ans = rnd() < prof.recall ? p.answer : wrongAnswer(p);
      if (report(p, cur) !== ans && rnd() < 0.5) { cur = valueForAnswer(p, ans, cur); lines[lines.length - 1][3] = cur; }
    } else ans = report(p, cur);
    // valid exactly when the written chain is the reference chain and the answer follows from it
    let valid = report(p, lines[lines.length - 1][3]) === ans;
    lines.forEach((l, k) => { const st = p.steps[k]; if (l[0] !== st.a || l[2] !== st.b || l[3] !== st.value) valid = false; });
    return { lines, answer: ans, correct: ans === p.answer, valid };
  }
  const traceText = (p, t) => t.lines.map((l) => `${l[0]} ${l[1]} ${l[2]} = ${l[3]}`).concat([`Answer: ${answerText(p, t.answer)}`]).join("\n");

  // ---------- exact checker (follows checker.py) ----------
  const gcd = (a, b) => { a = Math.abs(a); b = Math.abs(b); while (b) [a, b] = [b, a % b]; return a || 1; };
  function Q(n, d = 1) { if (d < 0) { n = -n; d = -d; } const g = gcd(n, d); return { n: n / g, d: d / g }; }
  const qadd = (x, y) => Q(x.n * y.d + y.n * x.d, x.d * y.d);
  const qsub = (x, y) => Q(x.n * y.d - y.n * x.d, x.d * y.d);
  const qmul = (x, y) => Q(x.n * y.n, x.d * y.d);
  const qdiv = (x, y) => { if (y.n === 0) throw new Error("division by zero"); return Q(x.n * y.d, x.d * y.n); };
  const qeq = (x, y) => x.n === y.n && x.d === y.d;
  const qkey = (x) => x.n + "/" + x.d;
  function parseNum(s) { if (s.includes(".")) { const [i, f] = s.split("."); const d = 10 ** f.length; return Q(parseInt(i + f, 10), d); } return Q(parseInt(s, 10)); }
  function tokens(expr) {
    expr = expr.replace(/×/g, "*").replace(/÷/g, "/").replace(/(\d)\s*[xX]\s*(?=[\d(])/g, "$1*").replace(/(\d),(?=\d{3}\b)/g, "$1");
    const out = []; let i = 0;
    while (i < expr.length) {
      const c = expr[i];
      if (/\s/.test(c)) i++;
      else if ("+-*/()".includes(c)) { out.push(c); i++; }
      else if (/\d/.test(c)) { const m = /^\d+(\.\d+)?/.exec(expr.slice(i)); out.push(m[0]); i += m[0].length; }
      else throw new Error(`unexpected character "${c}"`);
    }
    return out;
  }
  function evaluate(expr) {
    const t = tokens(expr); let i = 0; const nums = [];
    const peek = () => t[i], take = () => t[i++];
    const isNum = (s) => s !== undefined && /^\d+(\.\d+)?$/.test(s);
    function factor() {
      const tok = take();
      if (tok === "-") { if (isNum(peek())) { const v = parseNum(take()); const nv = Q(-v.n, v.d); nums.push(nv); return nv; } const v = factor(); return Q(-v.n, v.d); }
      if (tok === "(") { const v = ex(); if (take() !== ")") throw new Error("missing )"); return v; }
      if (!isNum(tok)) throw new Error(`expected a number, got ${tok === undefined ? "end" : tok}`);
      const v = parseNum(tok); nums.push(v); return v;
    }
    function term() { let v = factor(); while (peek() === "*" || peek() === "/") { const op = take(); const w = factor(); v = op === "*" ? qmul(v, w) : qdiv(v, w); } return v; }
    function ex() { let v = term(); while (peek() === "+" || peek() === "-") { const op = take(); const w = term(); v = op === "+" ? qadd(v, w) : qsub(v, w); } return v; }
    if (!t.length) throw new Error("empty expression");
    const v = ex(); if (i < t.length) throw new Error(`unexpected "${t[i]}"`);
    return { value: v, nums };
  }
  const STEP = /^\s*(?:step\s*\d+\s*[:.)]\s*)?([-+*/×÷xX()\d\s.]+?)\s*=\s*(-?\d+(?:\.\d+)?)\s*\.?\s*$/i;
  const ANSWER = /^\s*(?:final\s+)?answer\s*(?:is)?\s*[:=]?\s*\(?(-?\d+|[A-Da-d])\)?\s*\.?\s*$/i;
  function check(p, text) {
    const known = new Set(p.givens.map((g) => qkey(Q(g))));
    const steps = []; let answer = null; const notes = [];
    text.split(/\r?\n/).forEach((raw) => {
      const line = raw.trim(); if (!line) return;
      let m = ANSWER.exec(line);
      if (m) {
        const s = m[1].toUpperCase();
        if (p.family === "choice") answer = LETTERS.includes(s) ? LETTERS.indexOf(s) : p.options.indexOf(parseInt(s, 10));
        else answer = parseInt(s, 10);
        return;
      }
      m = STEP.exec(line);
      if (!m) { notes.push(`Not a step: ${line}`); steps.push({ line, ok: false, why: "not in the form  expression = number" }); return; }
      const stated = parseNum(m[2].replace("-", "")); if (m[2].startsWith("-")) stated.n = -stated.n;
      try {
        const r = evaluate(m[1]);
        const arith = qeq(r.value, stated);
        const ung = r.nums.filter((x) => !known.has(qkey(x)));
        const why = [];
        if (!arith) why.push(`the left side equals ${r.value.d === 1 ? r.value.n : (r.value.n / r.value.d).toFixed(3)}, not ${m[2]}`);
        if (ung.length) why.push(`${ung.map((x) => (x.d === 1 ? x.n : x.n / x.d)).join(", ")} is not in the problem or an earlier result`);
        steps.push({ line, ok: arith && !ung.length, why: why.join("; "), stated });
      } catch (e) { steps.push({ line, ok: false, why: e.message, stated }); }
      known.add(qkey(stated));
    });
    const last = steps.length ? steps[steps.length - 1].stated : null;
    const consistent = !!last && last.d === 1 && answer !== null && report(p, last.n) === answer;
    const correct = answer !== null && answer === p.answer;
    const valid = steps.length > 0 && answer !== null && !notes.length && consistent && steps.every((s) => s.ok);
    return { steps, answer, consistent, correct, valid, notes };
  }

  // ---------- UI helpers ----------
  const $ = (sel, root = document) => root.querySelector(sel);
  const el = (tag, attrs = {}, ...kids) => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) { if (k === "class") e.className = v; else if (k === "text") e.textContent = v; else e.setAttribute(k, v); }
    kids.forEach((k) => e.append(k));
    return e;
  };
  const pct = (x, d = 1) => (100 * x).toFixed(d) + "%";

  // ---------- tool 1: checker ----------
  function initChecker(root) {
    let prob = null;
    const PROF = { slip: 0.06, copy: 0.02, operand: 0.05, fix: 0.6, shortcut: 0.15, recall: 0.8 };
    const famSel = $("#ck-family", root), probText = $("#ck-problem", root), area = $("#ck-trace", root), out = $("#ck-result", root);
    function newProblem() { prob = generate(randint(4, 7), famSel.value); probText.textContent = problemText(prob); loadFlawed(); }
    function loadFlawed() {
      for (let t = 0; t < 4000; t++) { const tr = simulate(prob, PROF); if (tr.correct && !tr.valid) { area.value = traceText(prob, tr); run(); return; } }
      area.value = referenceText(prob); run();
    }
    function run() {
      const r = check(prob, area.value);
      out.replaceChildren();
      const badge = el("p", { class: "verdict " + (r.correct && !r.valid ? "warn" : r.valid && r.correct ? "good" : "bad") });
      badge.textContent = `${r.correct ? "Correct answer" : r.answer === null ? "No answer found" : "Wrong answer"} · ${r.valid ? "valid reasoning" : "invalid reasoning"}`;
      out.append(badge);
      const tbl = el("table", { class: "checks" });
      tbl.append(el("thead", {}, el("tr", {}, el("th", { text: "Step" }), el("th", { text: "Line" }), el("th", { text: "Check" }))));
      const tb = el("tbody");
      r.steps.forEach((s, k) => tb.append(el("tr", { class: s.ok ? "" : "fail" }, el("td", { text: String(k + 1) }), el("td", {}, el("code", { text: s.line })), el("td", { text: s.ok ? "✓ exact and grounded" : "✗ " + s.why }))));
      tb.append(el("tr", { class: r.consistent ? "" : "fail" }, el("td", { text: "—" }), el("td", { text: r.answer === null ? "(no answer line)" : "Answer: " + answerText(prob, r.answer) }), el("td", { text: r.consistent ? "✓ follows from the last step" : "✗ does not follow from the last step" })));
      tbl.append(tb); out.append(el("div", { class: "table-scroll" }, tbl));
      out.append(el("p", { class: "note", text: `Correct answer: ${answerText(prob, prob.answer)}. The checker cannot see a wrong number that does appear in the problem; the study measures that blind spot.` }));
    }
    $("#ck-new", root).addEventListener("click", newProblem);
    $("#ck-flawed", root).addEventListener("click", loadFlawed);
    $("#ck-ref", root).addEventListener("click", () => { area.value = referenceText(prob); run(); });
    $("#ck-run", root).addEventListener("click", run);
    famSel.addEventListener("change", newProblem);
    newProblem();
  }

  // ---------- tool 2: reliability gap ----------
  function initGap(root) {
    const ids = ["slip", "fix", "shortcut"], out = $("#gap-out", root), chart = $("#gap-chart", root);
    const fmt = { slip: (v) => v.toFixed(1) + "%", fix: (v) => v + "%", shortcut: (v) => v + "%" };
    function run() {
      const v = Object.fromEntries(ids.map((k) => [k, parseFloat($("#gap-" + k, root).value)]));
      ids.forEach((k) => ($("#gap-" + k + "-v", root).textContent = fmt[k](v[k])));
      const fam = $("#gap-family", root).value;
      const prof = { slip: v.slip / 100, copy: v.slip / 300, operand: v.slip * 0.75 / 100, fix: v.fix / 100, shortcut: v.shortcut / 100, recall: 0.8 };
      rnd = mulberry32(7);
      const L = [3, 4, 5, 6, 7, 8, 9, 10], acc = [], cv = []; let nc = 0, ninv = 0, n = 0;
      for (const len of L) {
        let a = 0, b = 0; const reps = 500;
        for (let r = 0; r < reps; r++) {
          const f = fam === "mix" ? (rnd() < 0.5 ? "exact" : rnd() < 0.5 ? "last_digit" : "choice") : fam;
          const p = generate(len, f), t = simulate(p, prof);
          if (t.correct) { a++; nc++; if (t.valid) b++; else ninv++; }
          n++;
        }
        acc.push(a / reps); cv.push(b / reps);
      }
      out.replaceChildren(
        el("div", { class: "stat" }, el("strong", { text: pct(nc / n) }), el("span", { text: "final answers correct" })),
        el("div", { class: "stat" }, el("strong", { text: pct((nc - ninv) / n) }), el("span", { text: "correct with valid reasoning" })),
        el("div", { class: "stat hl" }, el("strong", { text: pct(nc ? ninv / nc : 0) }), el("span", { text: "of correct answers rest on invalid reasoning" })));
      drawGap(chart, L, acc, cv);
    }
    ids.concat(["family"]).forEach((k) => $("#gap-" + k, root).addEventListener("input", run));
    run();
  }
  function drawGap(svg, L, acc, cv) {
    const W = 560, H = 270, m = { l: 46, r: 14, t: 16, b: 40 };
    const x = (i) => m.l + (i * (W - m.l - m.r)) / (L.length - 1);
    const lo = Math.max(0, Math.floor(Math.min(...cv) * 10) / 10 - 0.05);
    const y = (v) => m.t + (1 - (v - lo) / (1 - lo)) * (H - m.t - m.b);
    const ns = "http://www.w3.org/2000/svg";
    const mk = (tag, a) => { const e = document.createElementNS(ns, tag); for (const k in a) e.setAttribute(k, a[k]); return e; };
    svg.replaceChildren(); svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    for (let g = Math.ceil(lo * 10) / 10; g <= 1.0001; g += 0.1) {
      svg.append(mk("line", { x1: m.l, x2: W - m.r, y1: y(g), y2: y(g), class: "grid" }));
      const t = mk("text", { x: m.l - 8, y: y(g) + 4, "text-anchor": "end", class: "tick" }); t.textContent = Math.round(g * 100) + "%"; svg.append(t);
    }
    L.forEach((l, i) => { const t = mk("text", { x: x(i), y: H - m.b + 18, "text-anchor": "middle", class: "tick" }); t.textContent = l; svg.append(t); });
    const xl = mk("text", { x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle", class: "tick" }); xl.textContent = "steps in the problem"; svg.append(xl);
    const area = L.map((_, i) => `${x(i)},${y(acc[i])}`).concat(L.map((_, i) => `${x(L.length - 1 - i)},${y(cv[L.length - 1 - i])}`).join(" "));
    svg.append(mk("polygon", { points: area, class: "gap" }));
    const path = (arr) => arr.map((v, i) => `${i ? "L" : "M"}${x(i)},${y(v)}`).join("");
    svg.append(mk("path", { d: path(acc), class: "acc" }), mk("path", { d: path(cv), class: "cv" }));
    const e = L.length - 1;
    const la = mk("text", { x: x(e), y: y(acc[e]) - 9, "text-anchor": "end", class: "lab" }); la.textContent = "answer correct";
    const lb = mk("text", { x: x(e), y: Math.min(y(cv[e]) + 20, H - m.b - 4), "text-anchor": "end", class: "lab" }); lb.textContent = "correct with valid reasoning";
    svg.append(la, lb);
  }

  // ---------- tool 3: audit planner ----------
  function initPlanner(root, model) {
    const out = $("#pl-out", root);
    const defaults = model && model.planner ? model.planner : { counts: [1250, 180, 120, 150], p: [0.01, 0.2, 0.75, 0.98] };
    [0, 1, 2, 3].forEach((h) => { $(`#pl-n${h}`, root).value = defaults.counts[h]; $(`#pl-p${h}`, root).value = Math.round(defaults.p[h] * 100); });
    function allocate(N, n, p) {
      const w = N.map((Nh, h) => Nh * Math.sqrt(Math.min(0.99, Math.max(0.01, p[h])) * (1 - Math.min(0.99, Math.max(0.01, p[h])))));
      const a = N.map((Nh) => Math.min(Nh, Nh > 0 ? 1 : 0)); let rem = Math.min(n, N.reduce((s, v) => s + v, 0)) - a.reduce((s, v) => s + v, 0);
      while (rem > 0) {
        let best = -1, bestv = -1;
        N.forEach((Nh, h) => { if (a[h] < Nh) { const gain = w[h] * w[h] / (a[h] * (a[h] + 1)); if (gain > bestv) { bestv = gain; best = h; } } });
        if (best < 0) break; a[best]++; rem--;
      }
      return a;
    }
    function halfWidth(N, a, p) {
      const T = N.reduce((s, v) => s + v, 0); let v = 0;
      N.forEach((Nh, h) => { if (a[h] > 0) { const W = Nh / T; v += W * W * (1 - a[h] / Nh) * p[h] * (1 - p[h]) / a[h]; } });
      return 1.96 * Math.sqrt(v);
    }
    function run() {
      const N = [0, 1, 2, 3].map((h) => Math.max(0, parseInt($(`#pl-n${h}`, root).value, 10) || 0));
      const p = [0, 1, 2, 3].map((h) => Math.min(100, Math.max(0, parseFloat($(`#pl-p${h}`, root).value) || 0)) / 100);
      const margin = parseFloat($("#pl-margin", root).value) / 100;
      $("#pl-margin-v", root).textContent = (margin * 100).toFixed(1) + " pp";
      const T = N.reduce((s, v) => s + v, 0); if (!T) return;
      const theta = N.reduce((s, Nh, h) => s + Nh * p[h], 0) / T;
      let n = 1; while (n < T && halfWidth(N, allocate(N, n, p), p) > margin) n++;
      const a = allocate(N, n, p);
      let ns = 1; while (ns < T && 1.96 * Math.sqrt(theta * (1 - theta) / ns * (1 - ns / T)) > margin) ns++;
      out.replaceChildren(
        el("p", { class: "verdict good", text: `Audit ${n} correct answers (${a.join(" / ")} from the 0 / 1 / 2 / 3-flag groups) for ±${(margin * 100).toFixed(1)} pp.` }),
        el("p", { class: "note", text: `A simple random audit would need about ${ns}. Expected invalid share: ${pct(theta)}. The flag-group sizes are known after the verifiers run; the guessed shares only steer the allocation, and the estimate stays unbiased if they are wrong. Sizes use the normal approximation; the interval the toolkit reports is conservative for small audits, so it will usually be somewhat wider than the target.` }));
    }
    root.querySelectorAll("input").forEach((i) => i.addEventListener("input", run));
    run();
  }

  async function init() {
    const root = document.getElementById("demo");
    if (!root) return;
    let model = null;
    try { model = await (await fetch("assets/model.json")).json(); } catch (e) { model = null; }
    const status = $(".demo-status", root); if (status) status.remove();
    initChecker($("#tool-checker", root));
    initGap($("#tool-gap", root));
    initPlanner($("#tool-planner", root), model);
    root.classList.add("ready");
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
  window.stepauditDemo = { generate, check, simulate, evaluate };
})();
