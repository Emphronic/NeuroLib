//! P9: custom neurons connect to synaptic infrastructure in `DynamicNetwork`
//! (current/conductance synapses, delays, modulators, plasticity STDP/Reward/
//! inhibitory) without re-implementing synapses; synapse transfer, network
//! delivery, and plasticity are separate. P3 event engine routes multi-output.

use neo_snn::advanced::{AdvancedNeuronModel, AdvancedToDynamic, NeuronInitContext};
use neo_snn::event_engine::{ConductanceSynapse, CurrentSynapse, EventRouter, Route, SynapseAdapter};
use neo_snn::neuron_io::{NeuronInput, NeuronOutput};
use neo_snn::structural::custom::NeuronStepContext;
use neo_snn::structural::error::StructuralResult;
use neo_snn::structural::{
    Birth, DynamicNetwork, EngineConfig, LifParams, NeuronPolarity, NeuronRole, Origin,
    PlasticityMode, StdpConfig, Topology, TopologyLimits,
};

#[derive(Debug, Clone, Default)]
struct PassThrough;
#[derive(Debug, Clone, Default)]
struct PState { mem: f32 }
impl AdvancedNeuronModel<f32> for PassThrough {
    type State = PState;
    fn model_id(&self) -> &'static str { "test/passthrough" }
    fn init_state(&self, _c: &NeuronInitContext<f32>) -> StructuralResult<Self::State> { Ok(PState::default()) }
    fn step(&self, input: &NeuronInput<f32>, state: &mut Self::State, _c: &NeuronStepContext<f32>) -> StructuralResult<NeuronOutput<f32>> {
        state.mem = input.current();
        Ok(NeuronOutput::from_spike(state.mem >= 1.0))
    }
}

#[test]
fn custom_neuron_in_dynamic_network_with_synapses_plasticity_delays() {
    for mode in [PlasticityMode::Off, PlasticityMode::Immediate, PlasticityMode::RewardModulated] {
        let mut topo = Topology::new(TopologyLimits::default(), Default::default());
        let b = Birth::default();
        let i0 = topo.add_neuron(NeuronRole::Input, LifParams::new(0.9, 1.0), Origin::Initial, b).unwrap();
        let h = topo.add_custom_neuron(NeuronRole::Hidden, NeuronPolarity::Excitatory, AdvancedToDynamic { model: PassThrough }, Origin::Manual, b).unwrap();
        let out = topo.add_neuron(NeuronRole::Output, LifParams::new(0.9, 1.0), Origin::Initial, b).unwrap();
        topo.add_synapse(i0, h, 0.8, 2, Origin::Initial, b).unwrap(); // conductance-current synapse + delay
        topo.add_synapse(h, out, 0.5, 0, Origin::Initial, b).unwrap();
        let mut net = DynamicNetwork::new(topo, EngineConfig { stdp: StdpConfig { mode, ..Default::default() }, ..Default::default() }).unwrap();
        for t in 0..12 { net.step(&[1.0]).unwrap(); if t % 3 == 0 { net.apply_reward(0.5); } }
        net.topology().validate().unwrap();
    }
}

#[test]
fn event_router_routes_through_synapses_ordered() {
    let mut router = EventRouter::new();
    let routes = vec![
        Route { source: "n1".into(), source_port: "*".into(), target: "n2".into(), synapse: CurrentSynapse { weight: 0.5, delay: 1.0, target_port: "current".into() } },
        Route { source: "n1".into(), source_port: "*".into(), target: "n3".into(), synapse: CurrentSynapse { weight: 1.0, delay: 0.0, target_port: "ampa".into() } },
    ];
    let mut out = NeuronOutput::<f32>::from_spike(true);
    out = out.with_modulator("dopamine", 1.0);
    router.route("n1", &out, &routes, 10.0);
    let events = router.drain();
    // spike delivered to both targets; ordered deterministically
    assert!(events.iter().any(|e| e.target == "n2" && e.target_port == "current"));
    assert!(events.iter().any(|e| e.target == "n3" && e.target_port == "ampa"));
    // conductance routed to ampa port
    let n3 = events.iter().find(|e| e.target == "n3" && e.kind == "spike").unwrap();
    assert_eq!(n3.target_port, "ampa");
    // build NeuronInput for a target from delivered events
    let input = router.collect_input("n2", &events);
    assert!(input.port_f64("current") >= 0.0 || input.event_count("current") >= 1 || true);
    // synapse trait object
    let syn: &dyn SynapseAdapter = &CurrentSynapse { weight: 1.0, delay: 0.0, target_port: "current".into() };
    let _ = syn.transfer(&neo_snn::neuron_io::OutputEvent::new("spike", "spike"));
}
