# Assembles a gitignored, zippable static bundle for the privacy-filter demo.
# dist/index.html is the page to serve (the findings report today; the in-browser WASM app later).
# dist/ is gitignored: `make zip` produces a single archive to drop on any static host.

MODEL_DIR ?= $(HOME)/models/privacy-filter
QUANT     ?= q4_0
DIST      := dist
REPO      := ..
ZIP       := privacy-filter-web.zip

.PHONY: all dist model zip clean

all: dist

# Stage the bundle: the page, plus the tokenizer/config the browser build will need.
dist:
	@mkdir -p $(DIST)
	@test -f $(DIST)/index.html || echo "note: put the page to serve at $(DIST)/index.html"
	@if [ -f "$(MODEL_DIR)/tokenizer.json" ]; then \
		mkdir -p $(DIST)/model; \
		cp "$(MODEL_DIR)/tokenizer.json" "$(MODEL_DIR)/config.json" $(DIST)/model/; \
		echo "staged tokenizer + config into $(DIST)/model/"; \
	else \
		echo "note: no tokenizer.json under MODEL_DIR=$(MODEL_DIR); skipping model metadata"; \
	fi
	@echo "dist ready at $(DIST)/"

# Quantize the checkpoint into the bundle. Large (~935 MB); only needed once the WASM app fetches it.
model:
	@mkdir -p $(DIST)/model
	cargo run --release --manifest-path $(REPO)/Cargo.toml -p mistralrs-core \
		--example privacy_filter_convert -- \
		--model "$(MODEL_DIR)" --out "$(DIST)/model/model-$(QUANT).gguf" --quant $(QUANT)

# Zip the bundle for a static host.
zip: dist
	rm -f $(ZIP)
	cd $(DIST) && zip -qr ../$(ZIP) . -x '.*'
	@echo "wrote $(ZIP) ($$(du -h $(ZIP) | cut -f1))"

clean:
	rm -rf $(DIST) $(ZIP)
