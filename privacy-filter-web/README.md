# privacy-filter-web

The privacy-filter running **fully in the browser** (WebAssembly): de-identify text, get a mapping
to keep, restore the reply later. No server, no upload -- the model runs client-side.

```
make dist    # build wasm + bindings, stage the page, quantize the model into dist/
make zip     # archive dist/ into privacy-filter-web.zip for a static host
make clean   # remove dist/ and the zip
```

`dist/` is gitignored. Serve it with any static file server and open `index.html`, or drop the zip
on a host. Everything after the first load is cached (the ~935 MB model is fetched once).

## Prerequisites

```
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.126   # match wasm/Cargo.lock
```

Point at a different checkpoint with `make model MODEL_DIR=/path/to/privacy-filter`.

## Layout

- `wasm/` -- standalone crate: the CPU inference path extracted from mistralrs-core, serialized (no
  rayon), loading the GGUF from an in-memory byte slice. Exposes `Analyzer.pseudonymize` and
  `restore` via wasm-bindgen.
- `app/` -- `index.html` (the tool) and `worker.js` (loads the model + runs inference off the UI
  thread, caches the weights).
- `Makefile` -- assembles `dist/`.

The wasm build is numerically identical to the native q4_0 path (verified against the safetensors
reference). Belgian NISS/IBAN/BTW detection (checksum-validated) runs alongside the model.
