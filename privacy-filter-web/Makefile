# Assembles a gitignored, zippable static bundle that runs the privacy-filter model fully
# in-browser (WebAssembly). `make dist` builds everything; `make zip` archives it for a static host.
#
# Needs: rustup target add wasm32-unknown-unknown, and wasm-bindgen-cli (matching the wasm-bindgen
# crate version in wasm/Cargo.lock): cargo install wasm-bindgen-cli --version 0.2.126

MODEL_DIR    ?= $(HOME)/models/privacy-filter
QUANT        ?= q4_0
EMBED_QUANT  ?= f16
DIST         := dist
REPO         := ..
ZIP          := privacy-filter-web.zip
WASM_BINDGEN ?= wasm-bindgen
WASM         := wasm/target/wasm32-unknown-unknown/release/privacy_filter_wasm.wasm

.PHONY: all dist wasm app model zip clean

all: dist

# Compile the model to wasm and emit the browser bindings (privacy_filter_wasm.js + _bg.wasm).
wasm:
	cd wasm && cargo build --release --target wasm32-unknown-unknown
	@mkdir -p $(DIST)
	$(WASM_BINDGEN) --target web --out-dir $(DIST) $(WASM)
	@echo "wasm + bindings -> $(DIST)/"

# The page and its worker.
app:
	@mkdir -p $(DIST)
	cp app/index.html app/worker.js $(DIST)/
	@[ -f $(DIST)/report.html ] || echo "note: drop the findings report at $(DIST)/report.html to link it"

# Quantize the checkpoint the page fetches, and stage the tokenizer alongside it.
model:
	@mkdir -p $(DIST)/model
	cargo run --release --manifest-path $(REPO)/Cargo.toml -p mistralrs-core \
		--example privacy_filter_convert -- \
		--model "$(MODEL_DIR)" --out "$(DIST)/model/model-q4_0.gguf" \
		--quant $(QUANT) --embed-quant $(EMBED_QUANT)
	cp "$(MODEL_DIR)/tokenizer.json" $(DIST)/model/

dist: wasm app model
	@echo "dist ready at $(DIST)/  -- serve it (any static host) or run 'make zip'"

zip: dist
	rm -f $(ZIP)
	cd $(DIST) && zip -qr ../$(ZIP) . -x '.*'
	@echo "wrote $(ZIP) ($$(du -h $(ZIP) | cut -f1))"

clean:
	rm -rf $(DIST) $(ZIP)
