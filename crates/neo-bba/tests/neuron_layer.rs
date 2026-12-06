//! Integration tests for neurons + layer contract (M2): resonator ==
//! leaky scan at theta=0, RLC peak/width, mixer sum/difference,
//! saturation phase preservation, Session/reset/detach, gradient checks.

use burn::tensor::{Device, Tensor};
use neo_bba::prelude::*;
use neo_bba::reference::{Cplx, resonator_response};

fn dev() -> Device {
    Device::flex()
}
fn v3(t: Tensor<3>) -> Vec<f32> {
    t.into_data().try_to_vec::<f32>().unwrap()
}
fn close(a: &[f32], b: &[f32], eps: f32, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() < eps, "{what}[{i}]: {x} vs {y}");
    }
}

#[test]
fn resonator_theta_zero_equals_leaky_scan() {
    let device = dev();
    let bins = 3usize;
    // r = 0.8 all bins, theta = 0, gain = 1: z[t] = 0.8 z[t-1] + x[t]
    let neuron = ResonatorNeuron::with_tensors(
        Tensor::<1>::from_floats([1.3862944f32; 3], &device), // logit(0.8)
        Tensor::<1>::zeros([bins], &device),
        Tensor::<1>::ones([bins], &device),
    );
    let xs: Vec<SpectralTensor> = (0..5)
        .map(|t| {
            SpectralTensor::from_host(
                1,
                1,
                bins,
                vec![t as f32 * 0.3 - 0.2; bins],
                vec![0.0; bins],
                &device,
            )
        })
        .collect();
    let mut state = ResonatorState::zeros(1, 1, bins, &device);
    let mut outs = Vec::new();
    for x in &xs {
        let (y, next) = neuron.step(x, &state);
        state = next;
        outs.push(y);
    }
    // reference: leaky_scan over [1, T, bins] with beta = sigmoid(logit 0.8)
    let seq: Vec<f32> = xs.iter().flat_map(|x| x.to_host().unwrap().0).collect();
    let input = Tensor::<1>::from_floats(seq.as_slice(), &device).reshape([1, 5, bins]);
    let beta = Tensor::<1>::from_floats([0.8f32], &device);
    let mem0 = Tensor::<2>::zeros([1, bins], &device);
    let want = neo_synk::snn::leaky_scan_reference(input, mem0, beta);
    let got: Vec<f32> = outs.iter().flat_map(|y| v3(y.re.clone())).collect();
    let want_v = want.into_data().try_to_vec::<f32>().unwrap();
    close(&got, &want_v, 1e-4, "resonator vs leaky scan");
}

#[test]
fn mixer_produces_sum_and_difference_only() {
    let device = dev();
    let mixer = MixerNeuron::new(4, &device);
    // a = bin1 cosine, b = bin2 cosine: cos1*cos2 = 0.5 cos1 + 0.5 cos3
    let a = SpectralTensor::from_host(1, 1, 4, vec![0.0, 1.0, 0.0, 0.0], vec![0.0; 4], &device);
    let b = SpectralTensor::from_host(1, 1, 4, vec![0.0, 0.0, 1.0, 0.0], vec![0.0; 4], &device);
    let y = mixer.forward(&a, Some(&b));
    let mags = v3(y.magnitude());
    assert!(mags[0] < 1e-5 && mags[2] < 1e-5, "only bins 1,3: {mags:?}");
    assert!(
        (mags[1] - 0.5).abs() < 1e-5 && (mags[3] - 0.5).abs() < 1e-5,
        "{mags:?}"
    );
    // self-mix of bin1: DC + bin2
    let y2 = mixer.forward(&a, None);
    let m2 = v3(y2.magnitude());
    assert!(
        (m2[0] - 0.5).abs() < 1e-5 && (m2[2] - 0.5).abs() < 1e-5 && m2[1] < 1e-5,
        "{m2:?}"
    );
}

#[test]
fn rlc_peaks_at_f0_and_minus_3db_width_matches() {
    let device = dev();
    let grid = FrequencyGrid::linear(5, 1000.0, 1000.0, 1e-3);
    let rlc = RLCConfig::with_grid(3000.0, 10.0, grid.clone()).init(&device);
    assert_eq!(rlc.f0_hz(), 3000.0);
    assert!((rlc.bandwidth_hz() - 300.0).abs() < 1e-9);

    // Envelope-domain selectivity: drive the center bin (3000 Hz, pole
    // angle 0) with an envelope rotating at rate phi per step (a tone
    // detuned by phi/(2πT) Hz from bin center). Steady-state magnitude
    // peaks at phi = 0 (tone exactly at f0) — see DESIGN.md for the
    // mod-2π aliasing limit at one step per interval.
    let steady = |phi: f64| -> f32 {
        let mut state = ResonatorState::zeros(1, 1, 5, &device);
        for t in 0..300 {
            let ang = phi * t as f64;
            let mut re = vec![0.0f32; 5];
            let mut im = vec![0.0f32; 5];
            re[2] = ang.cos() as f32;
            im[2] = ang.sin() as f32;
            let x = SpectralTensor::from_host(1, 1, 5, re, im, &device);
            let (_, next) = rlc.step(&x, &state);
            state = next;
        }
        state.z.magnitude().into_data().try_to_vec::<f32>().unwrap()[2]
    };
    let peak = steady(0.0);
    let at_half_width = steady(std::f64::consts::PI * 300.0 * 1e-3);
    let far = steady(1.2);
    assert!(
        peak > at_half_width && at_half_width > far,
        "peak {peak} half {at_half_width} far {far}"
    );
    // -3 dB point: |H(phi_h)| = |H(0)| / sqrt(2)
    let ratio = at_half_width / peak;
    assert!(
        (ratio - std::f32::consts::FRAC_1_SQRT_2).abs() < 0.05,
        "ratio {ratio}"
    );

    // -3 dB width via reference response of the same pole:
    // |H(phi_h)|^2 = |H(0)|^2 / 2 at phi_h = pi * BW * T.
    let r = rlc_radius(3000.0, 10.0, 1e-3) as f64;
    let a = Cplx::new(r, 0.0);
    let phi_h = std::f64::consts::PI * 300.0 * 1e-3;
    let ratio_ref = resonator_response(a, phi_h) / resonator_response(a, 0.0);
    assert!(
        (ratio_ref - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.02,
        "ratio {ratio_ref}"
    );
}

#[test]
fn saturation_preserves_phase() {
    let device = dev();
    let z = SpectralTensor::from_host(1, 1, 2, vec![3.0, 0.1], vec![4.0, -0.2], &device);
    for kind in [SaturationKind::Tanh, SaturationKind::Softsign] {
        let y = AmplitudeSaturation::new(kind).forward(&z);
        let (pin, pout) = (v3(z.phase()), v3(y.phase()));
        close(&pin, &pout, 1e-4, "phase preserved");
        let mags = v3(y.magnitude());
        assert!(mags[0] < 5.0, "saturated: {mags:?}");
    }
}

#[test]
fn session_reset_detach_and_deferred_contract() {
    let device = dev();
    let layer = SpectralLinear::new(
        &SpectralSynapseConfig::new(2, 3, 4).with_seed(3),
        &ResonatorConfig::new(0.9),
        &device,
    );
    let sess = Session::new(layer, 2, &device);
    assert!(sess.state().is_pending());
    let x = SpectralTensor::from_host(2, 2, 4, vec![0.5; 16], vec![0.0; 16], &device);
    let y1 = sess.step(x.clone());
    assert_eq!(y1.dims(), [2, 3, 4]);
    assert!(!sess.state().is_pending());
    let snap = sess.state();
    // detach does not change values
    sess.detach_hidden();
    let binding = sess.state();
    let (after_re, after_im) = {
        let after = binding.get().unwrap();
        (v3(after.z.re.clone()), v3(after.z.im.clone()))
    };
    let snap_state = snap.get().unwrap();
    close(
        &v3(snap_state.z.re.clone()),
        &after_re,
        1e-7,
        "detach values re",
    );
    close(
        &v3(snap_state.z.im.clone()),
        &after_im,
        1e-7,
        "detach values im",
    );
    // reset returns to pending; stepping again reproduces y1
    sess.reset(2, &device);
    assert!(sess.state().is_pending());
    let y2 = sess.step(x);
    close(&v3(y1.re), &v3(y2.re), 1e-6, "reset reproduces");
    // into_parts
    let (layer2, _) = sess.into_parts();
    assert_eq!(layer2.physical_connections(), 6);
}

#[test]
#[should_panic(expected = "did not match the init_state batch")]
fn deferred_state_rejects_wrong_batch() {
    let device = dev();
    let neuron = ResonatorConfig::new(0.9).init(4, &device);
    let st = neuron.init_state(3, &device);
    let _ = <ResonatorNeuron as SpectralLayer>::step(
        &neuron,
        SpectralTensor::zeros(2, 2, 4, &device),
        st,
    );
}

#[test]
fn resonator_gradient_matches_finite_differences() {
    let device = Device::flex().autodiff();
    let neuron = ResonatorNeuron::with_tensors(
        Tensor::<1>::from_floats([1.0f32, 1.0], &device),
        Tensor::<1>::from_floats([0.3f32, -0.2], &device),
        Tensor::<1>::ones([2], &device),
    );
    let x = SpectralTensor::from_host(1, 1, 2, vec![0.6, -0.2], vec![0.4, 0.1], &device);
    let state = ResonatorState::from_host_state(&device);
    let (y, _) = neuron.step(&x, &state);
    let loss = y.re.clone().mul_scalar(2.0).add(y.im.clone()).sum();
    let grads = loss.backward();
    let g = neuron
        .theta
        .grad(&grads)
        .map(|t| t.into_data().try_to_vec::<f32>().unwrap())
        .unwrap_or_default();
    // finite difference on theta[0]
    let plain = dev();
    let loss_at = |d: f32| -> f32 {
        let th = Tensor::<1>::from_floats([0.3 + d, -0.2], &plain);
        let n2 = ResonatorNeuron::with_tensors(
            Tensor::<1>::from_floats([1.0f32, 1.0], &plain),
            th,
            Tensor::<1>::ones([2], &plain),
        );
        let x2 = SpectralTensor::from_host(1, 1, 2, vec![0.6, -0.2], vec![0.4, 0.1], &plain);
        let st2 = ResonatorState::zeros(1, 1, 2, &plain);
        let (y2, _) = n2.step(&x2, &st2);
        let (re, im) = y2.to_host().unwrap();
        2.0 * re[0] + im[0]
    };
    let eps = 1e-3f32;
    let fd = (loss_at(eps) - loss_at(-eps)) / (2.0 * eps);
    assert!(
        (g[0] - fd).abs() < 2e-2 * (1.0 + fd.abs()),
        "theta grad {} vs fd {fd}",
        g[0]
    );
}

#[test]
fn mixer_gradient_matches_finite_differences() {
    let device = Device::flex().autodiff();
    let mixer = MixerNeuron::new(4, &device);
    let a_re = Tensor::<1>::from_floats([0.0f32, 1.0, 0.5, 0.0], &device)
        .reshape([1, 1, 4])
        .require_grad();
    let a = SpectralTensor {
        re: a_re.clone(),
        im: Tensor::zeros([1, 1, 4], &device),
    };
    let b = SpectralTensor::from_host(1, 1, 4, vec![0.0, 0.0, 1.0, 0.0], vec![0.0; 4], &device);
    let y = mixer.forward(&a, Some(&b));
    let loss = y.re.clone().mul(y.re.clone()).sum();
    let grads = loss.backward();
    let g = a_re
        .grad(&grads)
        .map(|t| t.into_data().try_to_vec::<f32>().unwrap())
        .unwrap_or_default();
    let plain = dev();
    let loss_at = |d: f32| -> f32 {
        let a2 =
            SpectralTensor::from_host(1, 1, 4, vec![0.0, 1.0 + d, 0.5, 0.0], vec![0.0; 4], &plain);
        let b2 = SpectralTensor::from_host(1, 1, 4, vec![0.0, 0.0, 1.0, 0.0], vec![0.0; 4], &plain);
        let y2 = MixerNeuron::new(4, &plain).forward(&a2, Some(&b2));
        y2.to_host().unwrap().0.iter().map(|v| v * v).sum()
    };
    let eps = 1e-3f32;
    let fd = (loss_at(eps) - loss_at(-eps)) / (2.0 * eps);
    assert!(
        (g[1] - fd).abs() < 3e-2 * (1.0 + fd.abs()),
        "mixer grad {} vs fd {fd}",
        g[1]
    );
}

// helper used above (kept impl-local so the test reads top-down)
trait HostState {
    fn from_host_state(device: &Device) -> ResonatorState;
}
impl HostState for ResonatorState {
    fn from_host_state(device: &Device) -> ResonatorState {
        ResonatorState::zeros(1, 1, 2, device)
    }
}

#[cfg(feature = "snn")]
#[test]
fn resonator_theta_zero_matches_neo_snn_leaky_membrane() {
    use neo_snn::neuron::{Leaky, LeakyConfig};
    use neo_snn::state::NeuronState;
    use neo_snn::surrogate::FastSigmoid;
    let device = dev();
    let beta = 0.85f32;
    // no spikes: huge threshold
    let leaky = LeakyConfig::new(beta).with_threshold(1e9).init(&device);
    let neuron = ResonatorNeuron::with_tensors(
        Tensor::<1>::from_floats([(beta / (1.0 - beta)).ln()], &device),
        Tensor::<1>::zeros([1], &device),
        Tensor::<1>::ones([1], &device),
    );
    let surrogate = FastSigmoid::default();
    let mut lstate = NeuronState::zeros_mem_only(&device, 1, 1);
    let mut rstate = ResonatorState::zeros(1, 1, 1, &device);
    for t in 0..6 {
        let v = (t as f32) * 0.2 - 0.5;
        let (_, ns) = leaky.step(
            Tensor::<1>::from_floats([v], &device).reshape([1, 1]),
            &lstate,
            &surrogate,
        );
        lstate = ns;
        let (y, ns2) = neuron.step(
            &SpectralTensor::from_host(1, 1, 1, vec![v], vec![0.0], &device),
            &rstate,
        );
        rstate = ns2;
        let mem = lstate.mem.clone().into_data().try_to_vec::<f32>().unwrap()[0];
        let z = y.to_host().unwrap().0[0];
        assert!(
            (mem - z).abs() < 1e-4,
            "step {t}: leaky {mem} vs resonator {z}"
        );
    }
}
