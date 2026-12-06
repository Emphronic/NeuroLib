# neo-bba design notes

## Envelope (rotating-frame) representation

**One step = one signaling interval** of length `T`. Between steps the state is the
complex **envelope** per bin: the carrier `e^{i 2π f_k t}` is factored out, so a bin's
coefficient is (slowly varying) amplitude × phase relative to its own bin carrier.
Consequences, all deliberate:

- Phase is coherent across steps; a per-step pole angle `θ` is an envelope rotation rate.
- A pure delay `τ` is a linear phase slope across bins, `-2π f_k τ` (`DelaySynapse`).
- The `θ = 0` resonator is exactly the `Leaky` membrane recurrence (verified against
  `neo_synk::snn::leaky_scan_reference` and, under feature `snn`, `neo_snn::Leaky`).

### Limits

1. **Aliasing at interval rate.** Sampling the envelope once per interval cannot
   distinguish detunings that differ by integer multiples of `1/T`: `θ` and
   `θ + 2πm` are the same pole. `RLCNeuron` selectivity is therefore measured against
   envelope rotation rate (detuning), not absolute bin index — on an orthogonal grid
   all bin pole angles wrap consistently. Intra-interval dynamics would need
   sub-steps (the mixer does exactly this internally with an `M = 2K` frame).
2. **Envelope bandwidth.** The envelope model assumes each bin's content varies slowly
   over one interval (narrowband per bin). Wideband-per-bin signals need smaller `T`
   or, equivalently, more bins.
3. **No carrier recovery.** Absolute carrier phase (e.g. LO phase noise between two
   independent front-ends) is not modeled; phase is meaningful *within* the bundle,
   relative between bins/units sharing the frame. `noise::phase_noise` models per-bin
   jitter on top.

## The capacity claim, honestly

`functional::capacity(1000, 100, K, phase)` counts scalars per interval:
100k (ANN) → 1M (K=10) → 10M (K=100) → 20M (K=100, complex). This is an upper bound
that holds **iff the K channels are separable**, i.e.:

- the grid is orthogonal over one interval (bins = integer multiples of `1/T`;
  `FrequencyGrid::linear` enforces this, `FrequencyGrid::log` typically violates it —
  `crosstalk_matrix` gives the Gram matrix `|sinc(π Δf T)|`, identity on orthogonal grids);
- per-bin SNR is adequate to resolve the coefficient (`noise`, `functional::per_bin_snr`);
- nonlinearities don't mix bins faster than the model accounts for (mixer intermodulation
  is real signal, not leakage to be wished away).

`functional::effective_capacity` (participation ratio of per-bin energies, ×K) is the
measurable version of the claim: run your layer, read how many channels are actually
carrying separable energy.

## Verified deviations from initial assumptions (Burn 0.22)

Checked against the workspace Burn 0.22.1 sources:

- **No complex tensor type, no FFT op.** Spectra are paired real tensors
  (`SpectralTensor { re, im }`); all complex math is real arithmetic, so autodiff is free.
- **`atan2` exists** (`Tensor::atan2`), used for `phase()`. Its gradient is singular at
  `z = 0`; `magnitude()` carries an eps guard (`MAG_EPS`) so polar paths stay finite there.
- **Batched matmul** (rank-3) works as needed for per-bin MACs (bin axis → batch axis).
- Scalars: own copy of the `neo_snn::scalar::Scalar` pattern (without its `StatsScalar`
  bound) so the crate builds without feature `snn`; `Scalar: Copy` added.

## neo-synk kernels: status

`neo_synk::bba` ships the **reference path first**, mirroring `snn::leaky_scan_forward`'s
contract: `spectral_mix_forward` (batched real matmuls; on a CubeCL device Burn's GPU
matmul does the work) and `complex_scan_forward` (doubling scan over the complex affine
monoid, same algorithm as `leaky_scan_reference`). Both are verified in `neo-synk` tests
against host loops / the sibling reference (`max|diff|` ≲ 1e-4 in f32).

**Not yet done (M5 follow-up):** fused CubeCL kernels for both ops (sequential-chain
per-(batch,feature) kernel like `snn::gpu::leaky_scan_forward`, with hand-written
backward), and GPU-vs-reference diff reporting from `bba_scan_bench`
(`cargo run --release -p neo-synk --features wgpu --example bba_scan_bench` currently
times the reference path). The entry-point signatures are already the dispatch-shaped
ones, so adding the kernels later is an internal change only.

## Other simplifications worth knowing

- `MixerNeuron` band-limit policy: sum frequencies ≥ K are **truncated, not folded**
  (no aliasing into the kept band; the energy is lost, documented on the type).
- `OscillatorNeuron` coupling is mean-field Kuramoto against a drive phase;
  pairwise locking uses the free `kuramoto_pair_step`.
- The `signal` bridge converts whole frames on the host (recording front-end), never
  per-step; `SampleRate`/`RationalTime` are carried exactly, never via f64 durations.
