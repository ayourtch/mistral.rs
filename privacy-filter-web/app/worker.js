// Runs the privacy-filter model off the UI thread. Loads the wasm + model once, caches the
// weights so a reload is instant, and answers pseudonymize / restore messages.
import init, { Analyzer, restore } from "./privacy_filter_wasm.js";

const VERSION = "v8-drop-input";
const log = (...a) => console.log("[pf]", ...a);
log("worker start", VERSION);

let analyzer = null;

async function cachedBytes(url, onProgress) {
  // Cache API needs a secure context (https or localhost); over a LAN IP it is absent, so degrade.
  const cache =
    typeof caches !== "undefined" ? await caches.open("pf-model-v2").catch(() => null) : null;
  const hit = cache ? await cache.match(url) : null;

  const resp = hit || (await fetch(url));
  if (!resp.ok) throw new Error(`fetch ${url}: ${resp.status}`);

  // stream the body so progress is reported as bytes arrive, not after; then cache the result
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
  for (let i = 0; i < chunks.length; i++) {
    out.set(chunks[i], off);
    off += chunks[i].length;
    chunks[i] = null; // let the chunk be reclaimed as we go; halves peak memory on mobile
  }
  if (cache && !hit) {
    await cache
      .put(url, new Response(out, { headers: { "content-length": String(got) } }))
      .catch(() => {});
  }
  return out;
}

async function load() {
  log("init wasm...");
  await init();
  log("wasm ready; fetching model...");
  postMessage({ type: "status", stage: "download" });
  const gguf = await cachedBytes("./model/model-q4_0.gguf", (got, total) =>
    postMessage({ type: "progress", got, total })
  );
  log("model bytes:", gguf.length);
  const tokBytes = await cachedBytes("./model/tokenizer.json");
  log("tokenizer bytes:", tokBytes.length);
  const tok = new TextDecoder().decode(tokBytes);
  postMessage({ type: "status", stage: "build" });
  log("building analyzer...");
  analyzer = new Analyzer(gguf, tok, (done, total) => {
    log("build", done + "/" + total);
    postMessage({ type: "build", done, total });
  });
  log("analyzer READY");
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

load().catch((err) => { console.error("[pf] load error:", err); postMessage({ type: "loaderror", error: String((err && err.message) || err) }); });
