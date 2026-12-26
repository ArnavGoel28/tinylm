{
  const $ = (id) => document.getElementById(id);
  let session, tok, meta, stopFlag = false;
  const steps = [];   // per generated token: {id, top: [[id, prob], ...], att: [[id, weight], ...]}

  // Small seeded random generator, so the same seed gives the same text.
  function rng(seed) {
    let a = seed >>> 0;
    return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }

  async function fetchWithProgress(url, label) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
    const total = Number(res.headers.get("Content-Length")) || 0;
    const reader = res.body.getReader(), chunks = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value); got += value.length;
      $("status").textContent = `Loading ${label}: ${(got / 1048576).toFixed(1)}${total ? " / " + (total / 1048576).toFixed(1) : ""} MB`;
    }
    const buf = new Uint8Array(got); let o = 0;
    for (const c of chunks) { buf.set(c, o); o += c.length; }
    return buf;
  }

  async function load() {
    try {
      const getJson = async (u) => { const r = await fetch(u); if (!r.ok) throw new Error(`${u}: HTTP ${r.status}`); return r.json(); };
      meta = await getJson("model.json");
      tok = new TinyTokenizer.Tokenizer(await getJson("tokenizer.json"));
      if (tok.vocabSize !== meta.vocab_size) throw new Error(`tokenizer has ${tok.vocabSize} tokens but the model expects ${meta.vocab_size}`);
      ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 1);
      const bytes = await fetchWithProgress("model.onnx", "model");
      session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
      $("status").textContent = "Ready.";
      if (meta.params) $("params").textContent = `${(meta.params / 1e6).toFixed(1)}M-parameter`;
      $("info").textContent = `Run ${meta.run} · ${meta.vocab_size} tokens · context ${meta.block_size} · ${meta.size_mb} MB · ONNX matches PyTorch to ${meta.max_abs_diff.toExponential(1)}`;
      $("go").disabled = false;
    } catch (e) {
      const hint = location.protocol === "file:" ? " Browsers block loading files from disk: in this folder run `python -m http.server` and open http://localhost:8000." : "";
      $("status").textContent = `Could not load the model: ${e.message}.${hint}`;
    }
  }

  function softmax(logits, temp) {
    let m = -Infinity;
    for (const v of logits) if (v > m) m = v;
    const p = new Float64Array(logits.length);
    let s = 0;
    for (let i = 0; i < logits.length; i++) { p[i] = Math.exp((logits[i] - m) / temp); s += p[i]; }
    for (let i = 0; i < p.length; i++) p[i] /= s;
    return p;
  }

  function topIndices(p, k) {
    const idx = Array.from(p.keys());
    idx.sort((a, b) => p[b] - p[a]);
    return idx.slice(0, k);
  }

  function render() {
    const out = $("out");
    out.textContent = "";
    const pr = document.createElement("span");
    pr.className = "p";
    pr.textContent = $("prompt").value;
    out.append(pr);
    steps.forEach((s, i) => {
      const sp = document.createElement("span");
      sp.className = "t";
      sp.textContent = s.id === tok.eotId ? " ⏎ end" : tok.decode([s.id]);
      sp.dataset.i = i;
      out.append(sp);
    });
  }

  function bars(el, rows, picked) {
    el.textContent = "";
    for (const [id, p] of rows) {
      const row = document.createElement("div");
      row.className = "bar";
      const track = document.createElement("div");
      const fill = document.createElement("span");
      fill.style.width = `${Math.max(2, p * 100)}%`;
      fill.textContent = JSON.stringify(id === tok.eotId ? "<end>" : tok.decode([id]));
      if (id === picked) fill.style.outline = "2px solid currentColor";
      track.append(fill);
      const pct = document.createElement("b");
      pct.textContent = `${(p * 100).toFixed(1)}%`;
      row.append(track, pct);
      el.append(row);
    }
  }

  function showAlts(i) {
    document.querySelectorAll("#out .t").forEach((e) => e.classList.toggle("sel", Number(e.dataset.i) === i));
    const s = steps[i];
    $("alth").textContent = `Choices for token ${i + 1}`;
    bars($("alts"), s.top, s.id);
    bars($("att"), s.att);
  }

  async function generate() {
    const temp = Number($("temp").value), topk = Number($("topk").value), n = Number($("len").value);
    const rand = rng(Number($("seed").value) || 0);
    let ids = tok.encode($("prompt").value);
    if (!ids.length) ids = [tok.eotId];
    steps.length = 0; stopFlag = false;
    $("go").disabled = true; $("stop").disabled = false;
    render();
    const t0 = performance.now();
    for (let k = 0; k < n && !stopFlag; k++) {
      const ctx = ids.slice(-meta.block_size);
      const input = new ort.Tensor("int64", BigInt64Array.from(ctx.map(BigInt)), [1, ctx.length]);
      const res = await session.run({ idx: input });
      const logits = res.logits.data, V = meta.vocab_size;
      const last = logits.subarray((ctx.length - 1) * V, ctx.length * V);
      const full = softmax(last, 1.0);
      const top = topIndices(full, 5).map((i) => [i, full[i]]);
      const w = res.att.data, att = topIndices(w, 5).map((i) => [ctx[i], w[i]]);
      let next;
      if (temp === 0) next = top[0][0];
      else {
        const p = softmax(last, temp), keep = topIndices(p, topk);
        let s = 0; for (const i of keep) s += p[i];
        let r = rand() * s; next = keep[keep.length - 1];
        for (const i of keep) { r -= p[i]; if (r <= 0) { next = i; break; } }
      }
      ids.push(next); steps.push({ id: next, top, att });
      render();
      $("speed").textContent = `${(steps.length / ((performance.now() - t0) / 1000)).toFixed(1)} tokens per second`;
      if (next === tok.eotId) break;
    }
    $("go").disabled = false; $("stop").disabled = true;
    if (steps.length) showAlts(steps.length - 1);
  }

  for (const [r, o] of [["temp", "tempv"], ["topk", "topkv"], ["len", "lenv"]])
    $(r).addEventListener("input", () => { $(o).textContent = $(r).value; });
  $("go").addEventListener("click", generate);
  $("stop").addEventListener("click", () => { stopFlag = true; });
  $("out").addEventListener("click", (e) => { const t = e.target.closest(".t"); if (t) showAlts(Number(t.dataset.i)); });
  load();
}
