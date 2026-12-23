# agentius-dnn-rl-rs

A reference project structure for a **reinforcement-learning agent in Rust**,
built on [Burn](https://burn.dev). No language model, no tokens: a small
neural network learns by acting in an environment, and the trained weights
run as a frozen, deterministic policy.

It is the logical twin of `agentius-rs` (the single LLM agent): the same
workspace shape, the same typed-TOML pattern, the same server and deck. What
changes is the engine in the middle.

Source-available for study. Production or commercial use requires a license;
see [LICENSE](LICENSE).

## Status: iteration 1

| | |
|---|---|
| Works now | DQN on Burn, a reference environment, versioned safetensors weights with promotion, frozen inference policy, policy server, operator deck |
| Proven end to end | `make train` learns the reference task in seconds on a CPU and promotes the weights; the server loads them and answers `act` requests |
| Left for iteration 2 | Real environments (the agent's actual work), more algorithms (SAC, PPO), Cap'n Proto transport for telemetry, decision logging from the hot path, Kubernetes package |

## Structure

```
agentius-dnn-rl-rs/
├── Cargo.toml          # workspace, pinned dependency versions, lints
├── Makefile            # train + touch build check test fmt clippy clean ui dev serve deploy
├── containers/         # Containerfile (Podman), build context is the repo root
├── deploy/             # fly.toml, fly.test.toml, kubernetes/ (reserved)
├── schemas/            # *.capnp: telemetry up, knobs down
├── policies/           # *.toml: policy and training definitions
├── weights/            # versioned safetensors (build output, git-ignored)
└── crates/
    ├── rl-core         # Environment, Policy, Learner traits; TrainPlan; no tensors, no I/O
    ├── rl-spec         # TOML -> PlanSpec -> TryFrom -> validated TrainPlan
    ├── rl-envs         # reference environment and the environment registry
    ├── rl-buffer       # replay buffer, deterministic sampling
    ├── rl-nets         # Burn modules (Q-network) and device selection
    ├── rl-algos        # learning algorithms on Burn autodiff: DQN
    ├── rl-weights      # versioned weights: safetensors + manifest + promotion
    ├── rl-policy       # the frozen inference policy: weights in, action out
    ├── rl-telemetry    # decision records up, bounded typed knobs down
    ├── rl-trainer      # command line: train, eval, promote (binary: agentius-rl)
    ├── rl-server       # Axum: act, runs, knobs, serves the deck (binary: agentius-rl-server)
    └── rl-frontend     # Leptos CSR deck, built by trunk
```

### How it maps to `agentius-rs`

| `agentius-rs` (LLM agent) | `agentius-dnn-rl-rs` (RL agent) | Shared idea |
|---|---|---|
| `agent-core` | `rl-core` | traits and domain types, no I/O, wasm-safe |
| `agent-skills` + `skills/*.toml` | `rl-spec` + `policies/*.toml` | typed TOML -> `TryFrom` -> validated value |
| `agent-tools` | `rl-envs` | what the agent acts on |
| `agent-memory` | `rl-buffer` | what the agent remembers while working |
| `agent-runtime` (Rig) | `rl-algos` + `rl-nets` (Burn) | the engine |
| the model provider | `rl-policy` + `rl-weights` | where the decision comes from |
| `agent-a2a` | `rl-telemetry` | the interface to other parties |
| `agent-server`, `agent-frontend` | `rl-server`, `rl-frontend` | API and deck |

### Training and inference are separate crates

```
training:   rl-spec -> rl-algos -> rl-weights        (autodiff device, gradients)
inference:  rl-weights -> rl-policy -> act()         (plain device, no gradients)
```

The same `QNetwork` type is used on both sides. Training puts it on a device
that records gradients; `FrozenPolicy` holds it on a plain device. A product
links `rl-policy` and nothing from the training side.

## The stack

| Role | Choice | Crate here |
|---|---|---|
| Tensors, autodiff, optimizers | Burn 0.22 | `rl-nets`, `rl-algos` |
| CPU execution | Burn `flex` (pure Rust), always built | `rl-nets` |
| GPU execution | Burn `wgpu`: Metal on macOS, Vulkan on Linux; opt-in with `GPU=1` | `rl-nets` |
| Algorithm | DQN: replay buffer, target network, Huber loss, Adam | `rl-algos` |
| Weights | safetensors + a TOML manifest per version | `rl-weights` |
| Server | Axum | `rl-server` |
| Deck | Leptos CSR, trunk | `rl-frontend` |

## A policy is typed, not a loose config

```toml
id = "corridor-dqn"
environment = "corridor"
algorithm = "dqn"
seed = 7

[network]
hidden = [32, 32]

[training]
episodes = 300
gamma = 0.99
learning_rate = 0.001
# ...

[promotion]
eval_episodes = 20
min_mean_return = 0.9
```

The file is parsed into `PlanSpec` with unknown keys rejected, then converted
with `TryFrom` into a `TrainPlan`. A `TrainPlan` can only exist if every
value is in range, so a typo (`gama = 0.99`) or a bad value (`gamma = 1.5`)
stops the run before any compute is spent.

## Quick start

```
make train
make dev
```

`make train` trains `policies/corridor-dqn.toml`, writes
`weights/corridor-dqn/v0001/` and `runs/corridor-dqn-v0001/`, scores the
frozen policy on evaluation episodes, and promotes it if it clears the bar in
the policy file. `make dev` then starts the server on `:8080` and the deck on
`:8081`; the deck shows the active policy and the reward curve of each run.

| Verb | Does |
|---|---|
| `make train` | train `POLICY` (default `policies/corridor-dqn.toml`) |
| `GPU=1 make train` | the same on the GPU |
| `make dev` | server (debug) + deck with hot reload; one Ctrl-C stops both |
| `make serve` | full release build, then the same pair |
| `make build` | release build: trainer, server, deck |
| `make ui` | the deck alone |
| `make check` / `test` / `fmt` / `clippy` | the usual |
| `make deploy` | deploy to fly.io with `deploy/fly.toml` |

The trainer has three more verbs for use by hand:

```
agentius-rl eval corridor-dqn          # re-score the active version
agentius-rl promote corridor-dqn 1     # roll back, or forward, to a version
agentius-rl list
```

### Promotion

Weights versions are never overwritten. A new version becomes active only
when its greedy evaluation return is at least `min_mean_return` **and** at
least the return of the version it would replace. Rolling back is
`promote` with an older number.

### API

| Route | Purpose |
|---|---|
| `GET /healthz` | liveness |
| `GET /api/status` | device, active policies, knobs |
| `POST /api/act` | `{ "policy": "...", "observation": [...] }` -> `{ "action": n }` |
| `POST /api/knobs` | `{ "knob": "exploration_floor", "value": 0.05 }`; refused outside bounds |
| `GET /api/runs`, `GET /api/runs/{run}` | training run records |

### Hot path and cold path

A frozen policy answers in the hot path. Anything that watches it (an
operator, or a language-model observer such as an `agentius-rs` agent) sits
on the cold path and has exactly two channels, both in `rl-telemetry`:

- **up**: decision records it can read;
- **down**: knobs with hard bounds. A value outside the bounds is refused by
  code, so an observer can suggest a bad value but cannot apply one.

## The same project in Python

For comparison, this is the usual layout of the same system with PyTorch and
PyTorch Ignite.

```
agentius-dnn-rl-py/
├── pyproject.toml
├── Makefile
├── containers/
├── deploy/
├── configs/
│   └── corridor_dqn.yaml       # YAML; checked when a key is read
├── checkpoints/                # *.pt
├── web/                        # TypeScript/React UI, separate toolchain
└── src/agentius_rl/
    ├── core/                   # Protocol classes: Env, Policy
    ├── config/                 # config schema (pydantic or Hydra)
    ├── envs/                   # gymnasium.Env subclasses
    ├── buffer/                 # replay buffer (numpy / torch)
    ├── nets/                   # torch.nn.Module
    ├── algos/                  # the DQN update: loss, optimizer.step()
    ├── training/               # PyTorch Ignite
    │   ├── engine.py           # Engine(update_fn); trainer.run(...)
    │   ├── handlers.py         # ModelCheckpoint, EarlyStopping, loggers
    │   └── evaluate.py         # evaluator Engine + Metrics
    ├── policy/                 # inference wrapper, TorchScript / ONNX export
    ├── weights/                # checkpoint registry
    ├── telemetry/              # metrics, runtime settings
    └── server/                 # FastAPI + uvicorn
```

| Concern | PyTorch + Ignite | This repository |
|---|---|---|
| Network | `torch.nn.Module` | `#[derive(Module)]` struct in `rl-nets` |
| Autodiff | `loss.backward()` on the global graph | a device with `.autodiff()`; `loss.backward()` returns the gradients |
| Optimizer step | `optimizer.step()` mutates the module | `optimizer.step(lr, module, grads)` returns the new module |
| Training loop | Ignite `Engine(update_fn)` | `Learner::train` in `rl-algos` |
| Per-iteration hooks | Ignite events and handlers | `MetricsSink` trait |
| Checkpointing | Ignite `ModelCheckpoint` | `rl-weights`: numbered versions, `ACTIVE` pointer, promotion rule |
| Config | YAML, validated when read | `policies/*.toml` -> `PlanSpec` -> `TrainPlan`, validated before the run starts |
| Weights file | `.pt` (pickle, can execute code on load) or safetensors | safetensors only |
| Inference | `torch.inference_mode()`, or export to TorchScript/ONNX to leave Python | the same `QNetwork` on a no-gradient device, in `rl-policy` |
| GPU | CUDA first; MPS on Apple silicon | wgpu: Metal, Vulkan, DirectX from one build flag |
| Reproducibility | seed Python, NumPy and Torch separately | one seed in the policy file |
| Deployment | interpreter + PyTorch wheels | one static server binary plus the weights file |

## What was verified

Built and checked on Linux with Rust 1.97, CPU only:

- `cargo check`, `cargo clippy -D warnings` and `cargo test` pass for the
  workspace. One test trains DQN and asserts the greedy action is correct in
  every state.
- `agentius-rl train policies/corridor-dqn.toml` ran end to end: 300 episodes
  in about 5 seconds in an unoptimised build, mean greedy return 0.968
  against a bar of 0.9, weights promoted. The weights file is about 6 KB.
- Two runs with the same seed wrote byte-identical episode records.
- The server was built and run: status, `act`, knobs (in and out of bounds),
  run records and error paths were exercised.
- `--features gpu` type-checks.
- `schemas/telemetry.capnp` parses with the Cap'n Proto compiler library.

Not verified here, because the hardware or tools were not available:

- Training on a GPU. The `gpu` feature compiles; it was not run.
- The deck's wasm build (`trunk build`). It was type-checked for the host target only.
- The container build and the fly.io deploy.

## Conventions

- No `unwrap`, `expect` or `panic!` outside tests; `unsafe` is forbidden. Both
  are enforced by workspace lints.
- `thiserror` enums in libraries; `anyhow` only in the binaries.
- Nothing is written outside the repository: weights go to `weights/`, run
  records to `runs/`, test scratch files to `target/`.
- Dotfiles ship as `dot.gitignore`, `dot.env.template` and
  `containers/dot.containerignore`; rename them after copying.
