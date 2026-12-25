// Byte-level BPE encoder and decoder, matching src/tinylm/tokenizer.py exactly.
// Works in the browser (window.TinyTokenizer) and in Node (module.exports).
(function (root) {
  const PATTERN = "'(?:[sdmt]|ll|ve|re)| ?[\\p{L}\\p{M}]+| ?\\p{N}+| ?[^\\s\\p{L}\\p{M}\\p{N}]+|\\s+(?!\\S)|\\s+";
  const EOT = "<|endoftext|>";
  const enc = new TextEncoder();

  class Tokenizer {
    constructor(data) {
      if (data.version !== 1 || data.type !== "bpe") throw new Error("Unsupported tokenizer file");
      this.re = new RegExp(PATTERN, "gu");
      this.ranks = new Map();
      this.vocab = [];
      for (let i = 0; i < 256; i++) this.vocab.push(new Uint8Array([i]));
      data.merges.forEach(([a, b], i) => {
        this.ranks.set(a * 65536 + b, i);
        const v = new Uint8Array(this.vocab[a].length + this.vocab[b].length);
        v.set(this.vocab[a]);
        v.set(this.vocab[b], this.vocab[a].length);
        this.vocab.push(v);
      });
      this.eotId = this.vocab.length;
      this.vocabSize = this.vocab.length + 1;
      this.cache = new Map();
    }

    encodeChunk(chunk) {
      const hit = this.cache.get(chunk);
      if (hit) return hit;
      let ids = Array.from(enc.encode(chunk));
      while (ids.length >= 2) {
        let best = -1, bestRank = Infinity;
        for (let i = 0; i < ids.length - 1; i++) {
          const r = this.ranks.get(ids[i] * 65536 + ids[i + 1]);
          if (r !== undefined && r < bestRank) { bestRank = r; best = i; }
        }
        if (best < 0) break;
        const a = ids[best], b = ids[best + 1], out = [];
        for (let i = 0; i < ids.length;) {
          if (i < ids.length - 1 && ids[i] === a && ids[i + 1] === b) { out.push(256 + bestRank); i += 2; }
          else { out.push(ids[i]); i += 1; }
        }
        ids = out;
      }
      if (this.cache.size < 100000) this.cache.set(chunk, ids);
      return ids;
    }

    encode(text) {
      const out = [];
      for (const m of text.matchAll(this.re)) for (const id of this.encodeChunk(m[0])) out.push(id);
      return out;
    }

    tokenBytes(id) { return id === this.eotId ? enc.encode(EOT) : this.vocab[id]; }

    decode(ids) {
      const parts = ids.map((i) => this.tokenBytes(i));
      const all = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
      let o = 0;
      for (const p of parts) { all.set(p, o); o += p.length; }
      return new TextDecoder("utf-8", { fatal: false }).decode(all);
    }
  }

  const api = { Tokenizer, EOT };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.TinyTokenizer = api;
})(typeof self !== "undefined" ? self : this);
