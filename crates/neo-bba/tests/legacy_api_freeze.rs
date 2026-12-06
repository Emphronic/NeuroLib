//! Public-API freeze test: the core names and signatures that other
//! crates (and the `neurolib::bba` facade) rely on. Change this test
//! deliberately when the public API changes.

use neo_bba::prelude::*;

#[test]
fn core_api_surface_is_stable() {
    // synapse capacity surface
    let cfg = SpectralSynapseConfig::new(2, 3, 4);
    assert_eq!(cfg.bins, 4);
    // grid surface
    let grid = FrequencyGrid::linear(4, 0.0, 1000.0, 1e-3);
    assert_eq!(grid.bins(), 4);
    assert!(grid.is_orthogonal());
    // capacity surface
    assert_eq!(
        neo_bba::functional::capacity(1000, 100, 100, true).scalars_per_interval,
        20_000_000
    );
    // kernel re-exports exist at the crate root
    let _: fn(
        burn::tensor::Tensor<3>,
        burn::tensor::Tensor<3>,
        burn::tensor::Tensor<3>,
        burn::tensor::Tensor<3>,
    ) -> (burn::tensor::Tensor<3>, burn::tensor::Tensor<3>) = neo_bba::spectral_mix_forward;
    // VERSION is a &'static str and non-empty
    assert!(!neo_bba::VERSION.is_empty());
    // error enum variants used by callers
    let _ = BbaError::Bins {
        op: "x",
        expected: 1,
        actual: 2,
    };
    let _ = BbaError::EmptySequence { op: "x" };
}
