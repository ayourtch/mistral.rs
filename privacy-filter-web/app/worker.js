// Runs the privacy-filter model off the UI thread. Loads the wasm + model once, caches the
// weights so a reload is instant, and answers pseudonymize / restore messages.
import init, { Analyzer, restore } from "./privacy_filter_wasm.js";

let analyzer = null;

async function cachedBytes(url, onProgress) {
  const cache = await caches.open("pf-model-v1");
  let resp = await cache.match(url);
  if (!resp) {
    resp = await fetch(url);
    if (!resp.ok) throw new Error(`fetch ${url}: ${resp.status}`);
    await cache.put(url, resp.clone());
  }
  // stream so we can report download progress on the big weights file
  const total = Number(resp.headers.get("content-length")) || 0;
  const reader = resp.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    if (onProgress) onProgress(got, total);
  }
  const out = new Uint8Array(got);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.length;
  }
  return out;
}

async function load() {
  await init();
  postMessage({ type: "status", stage: "download" });
  const gguf = await cachedBytes("./model/model-q4_0.gguf", (got, total) =>
    postMessage({ type: "progress", got, total })
  );
  const tokBytes = await cachedBytes("./model/tokenizer.json");
  const tok = new TextDecoder().decode(tokBytes);
  postMessage({ type: "status", stage: "build" });
  analyzer = new Analyzer(gguf, tok);
  postMessage({ type: "ready" });
}

self.onmessage = (e) => {
  const m = e.data;
  try {
    if (m.type === "pseudonymize") {
      const out = analyzer.pseudonymize(m.text, m.beIds);
      postMessage({ type: "result", id: m.id, kind: "pseudonymize", data: JSON.parse(out) });
    } else if (m.type === "restore") {
      const out = restore(m.text, m.mapping);
      postMessage({ type: "result", id: m.id, kind: "restore", data: out });
    }
  } catch (err) {
    postMessage({ type: "error", id: m.id, error: String((err && err.message) || err) });
  }
};

load().catch((err) => postMessage({ type: "loaderror", error: String((err && err.message) || err) }));
