# privacy-filter-web

Assembles a self-contained, zippable static bundle for the local privacy-filter demo.

```
make dist    # stage dist/ (the page + tokenizer/config)
make model   # quantize the checkpoint into dist/model/ (q4_0 GGUF, ~935 MB)
make zip     # zip dist/ into privacy-filter-web.zip for a static host
make clean   # remove dist/ and the zip
```

`dist/` is gitignored. The page to serve lives at `dist/index.html`; today that is the findings
report, and the in-browser WASM app will replace it. Point at a different checkpoint with
`make model MODEL_DIR=/path/to/privacy-filter`.

## Status

The in-browser WASM inference app is not built yet. Extracting the CPU inference path into a
standalone `wasm-bindgen` crate (serial kernels, local softmax, GGUF fetched into OPFS, run in a
Web Worker) is the next milestone. Until then this bundle serves the report and stages the model
metadata the browser build will need; `make model` produces the quantized weights it will fetch.
