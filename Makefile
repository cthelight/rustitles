# Makefile for rustitles.
#
#   make                 build the debug binary (default)
#   make release         build the release binary
#   make vulkan          build the release binary with Vulkan GPU support
#                        (own target dir target/vulkan, so CPU and GPU
#                        flavours stay cached side by side; needs Vulkan
#                        headers, loader dev files and glslc — see README)
#   make install         install the release binary to $(PREFIX) (default: ~/.local)
#   make install-vulkan  install the Vulkan release binary (same name and
#                        path, so it replaces a CPU install — pick one)
#   make test            run the test suite
#   make clippy          lint with clippy
#   make fmt             format the code
#   make fmt-check       check formatting without modifying files
#   make clean           remove build artifacts

CARGO   ?= cargo
PREFIX  ?= $(HOME)/.local
BINDIR  ?= $(PREFIX)/bin
DESTDIR ?=

BIN := rustitles
# Separate target dir for the vulkan flavour: flipping cargo features in
# the shared target dir recompiles whisper.cpp/ggml every time (~3 min).
VULKAN_TARGET := target/vulkan

.PHONY: all release vulkan install install-vulkan test clippy fmt fmt-check clean
.DELETE_ON_ERROR:

all:
	$(CARGO) build

release:
	$(CARGO) build --release

# GPU-enabled release build (needs Vulkan headers, loader dev files and
# glslc — see README). The binary links libvulkan.so.1 at runtime.
vulkan:
	CARGO_TARGET_DIR=$(VULKAN_TARGET) $(CARGO) build --release --features vulkan

install: release
	install -d "$(DESTDIR)$(BINDIR)"
	install -m 0755 "target/release/$(BIN)" "$(DESTDIR)$(BINDIR)/$(BIN)"

install-vulkan: vulkan
	install -d "$(DESTDIR)$(BINDIR)"
	install -m 0755 "$(VULKAN_TARGET)/release/$(BIN)" "$(DESTDIR)$(BINDIR)/$(BIN)"

test:
	$(CARGO) test

clippy:
	$(CARGO) clippy --all-targets

fmt:
	$(CARGO) fmt

fmt-check:
	$(CARGO) fmt --check

clean:
	$(CARGO) clean
	rm -rf $(VULKAN_TARGET)
