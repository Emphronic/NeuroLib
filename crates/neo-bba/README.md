# neo-bba — Broadband Analog

Function-valued neural-network building blocks on top of [Burn](https://github.com/tracel-ai/burn):
a connection carries a **waveform** — a spectrum of `K` frequency channels, each a complex
coefficient (amplitude + phase) — not a scalar (ANN) and not a spike event (SNN).

Mapping: **waveform → waveform**.

## ANN vs SNN vs BBA

| | ANN | SNN (`neo-snn`) | BBA (`neo-bba`) |
|---|---|---|---|
| What a connection carries | one scalar per interval | spike events (times) | a spectrum: `K` complex channels per interval |
| Neuron value | scalar activation | membrane potential + spike | complex envelope per bin (amplitude + phase) |
| Linear step | `y = W x` | `mem' = β·mem + W x`, then spike | `Y[b,o,k] = Σᵢ H[o,i,k]·X[b,i,k]` (per-bin MAC) |
| Nonlinearity | pointwise `σ(·)` | spike + surrogate gradient | saturation on magnitude, mixers, Kerr, comb… |
| State between steps | (stateless layer) | membrane/current | complex envelope per bin (rotating frame) |
| Scalars / interval @ 1000 neurons, fan-out 100 | 100k | ≤100k events (sparse in practice) | K=10: 1M · K=100: 10M · K=100 + phase: up to 20M* |

\* realized only if the `K` channels stay separable — this crate ships
`functional::crosstalk_matrix` and `functional::effective_capacity` to measure exactly that,
and `FrequencyGrid` enforces orthogonality (bins = integer multiples of `1/T`) by construction.

## Architecture

```
waveform ──encode──▶ spectrum [batch, units, K] ──▶ SpectralSynapse ──▶ ResonatorNeuron ──▶ …
                        (re, im tensors)            per-bin gains H      pole a_k = r·e^{iθ}   │
                              ▲                                        nonlinearity (tanh on |z|)│
                              └──────────── MixerNeuron (time-domain multiply) ◀──────────────┘
decoders ◀── magnitude / power / phase / matched filter
bridges:  spike train ⇄ spectrum (feature `snn`) · neo-core SignalChunk ⇄ Waveform ⇄ spectrum (feature `signal`)
kernels:  neo-synk::bba — spectral_mix_forward, complex_scan_forward (reference path; fused CubeCL kernel is the M5 follow-up)
```

Research basis: frequency-domain analog computing in the spirit of MIT's MAFT-ONN
(amplitude+phase modes, multiplicative mixing), Cornell's microwave neural networks
(comb-like amplitude/phase response), spintronic-resonator frequency multiplexing,
parametrical (frequency-phase coding) networks, and RLC/resonator neurons with
phase-locking oscillators. See `DESIGN.md` for the envelope model, its limits, and
where the 10M/20M capacity claim can break.

## Quick start

```rust
use neo_bba::prelude::*;
use burn::tensor::Device;

let device = Device::flex();
let layer = SpectralLinear::new(
    &SpectralSynapseConfig::new(4, 8, 16),
    &ResonatorConfig::new(0.9),
    &device,
);
let mut state = layer.init_state(2, &device);
let x = SpectralTensor::zeros(2, 4, 16, &device);
let (y, next) = layer.step(x, state); // y: [2, 8, 16]
```

## Examples

```text
cargo run -p neo-bba --example capacity_table
cargo run -p neo-bba --example frequency_layer_vs_ann
cargo run -p neo-bba --features demo --example synthetic_bba
cargo run -p neo-bba --features demo --example mixer_xor
cargo run -p neo-bba --example phase_locking
cargo run -p neo-bba --features snn --example snn_bridge_roundtrip
cargo run -p neo-bba --features snn --example resonator_reservoir
```

In the facade: `neurolib` feature `bba` → `neurolib::bba::...` (not in the prelude,
which stays `neo-snn`'s, to avoid name clashes).
