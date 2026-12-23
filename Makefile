# agentius-dnn-rl-rs — bare verbs act on this repo.
#
#   make train    train the policy in POLICY, save a new weights version
#   make dev      server (debug) + deck with hot reload; one Ctrl-C stops both
#   make serve    full release build, then the same pair
#   make build    release build: trainer, server, deck
#   make ui       the deck alone (shows SERVER DOWN honestly without a server)
#   make check | test | fmt | clippy | clean | touch | deploy
#
#   GPU=1 make train    train on the GPU (Metal on macOS, Vulkan on Linux)

SHELL := /bin/bash
.DEFAULT_GOAL := help

# Private git+SSH crates are fetched with the git CLI (no .cargo/config.toml).
export CARGO_NET_GIT_FETCH_WITH_CLI := true

FRONTEND := crates/rl-frontend
FLY_CONFIG ?= deploy/fly.toml
POLICY ?= policies/corridor-dqn.toml

ifdef GPU
FEATURES := --features gpu
export RL_DEVICE := gpu
endif

.PHONY: help tools touch build check test fmt clippy clean ui dev serve deploy train

help:
	@sed -n '3,10p' Makefile | sed 's/^# \{0,1\}//'

# Installs what the deck build needs, only when missing. Every verb that
# needs it depends on it, so there is nothing to install by hand.
tools:
	@rustup target list --installed | grep -q '^wasm32-unknown-unknown$$' \
		|| rustup target add wasm32-unknown-unknown
	@command -v trunk >/dev/null 2>&1 || cargo install trunk --locked

# Restamp source mtimes. Files copied in from a zip keep the archive's
# timestamps, which can be older than the last build; Cargo and trunk would
# then skip the rebuild and the change would silently not appear.
touch:
	@find crates policies schemas -type f -exec touch {} +
	@touch Cargo.toml

build: touch tools
	cargo build --release $(FEATURES)
	cd $(FRONTEND) && trunk build --release

check: touch
	cargo check --workspace --all-targets

test: touch
	cargo test

fmt:
	cargo fmt --all

clippy: touch
	cargo clippy --workspace --all-targets -- -D warnings

clean:
	cargo clean
	rm -rf $(FRONTEND)/dist

# Writes weights/<policy>/vNNNN and runs/<policy>-vNNNN in this directory.
train: touch
	cargo run --release -p rl-trainer $(FEATURES) -- train $(POLICY)

ui: tools
	cd $(FRONTEND) && trunk serve

dev: touch tools
	@trap 'kill 0' EXIT INT TERM; \
	cargo run -p rl-server $(FEATURES) & \
	(cd $(FRONTEND) && trunk serve) & \
	wait

serve: build
	@trap 'kill 0' EXIT INT TERM; \
	./target/release/agentius-rl-server & \
	(cd $(FRONTEND) && trunk serve --release) & \
	wait

deploy:
	fly deploy --config $(FLY_CONFIG) --dockerfile containers/Containerfile
