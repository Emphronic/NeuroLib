//! Signal bridge (feature `signal`): `neo_core::SignalChunk` <->
//! [`Waveform`] <-> spectrum, respecting exact `SampleRate` and
//! `RationalTime` (no float drift on the time axis).
//!
//! Conversions to/from spectra are *host* operations (full-frame DFT
//! via the `reference` oracle): this is the recording front-end, not
//! the per-step path.

use burn::tensor::Device;

use neo_core::{MemoryOrder, RationalTime, SampleRate, SignalChunk};

use crate::error::{BbaError, Result};
use crate::reference::{Cplx, dft, idft};
use crate::spectrum::SpectralTensor;

/// A host waveform: `[channels, samples]` row-major (channel-major).
#[derive(Debug, Clone, PartialEq)]
pub struct Waveform {
    /// Samples, row-major channel-major.
    pub data: Vec<f32>,
    /// Channel count.
    pub channels: usize,
    /// Samples per channel.
    pub samples: usize,
    /// Exact sample rate.
    pub sample_rate: SampleRate,
    /// Exact start time.
    pub start_time: RationalTime,
}

impl Waveform {
    /// New waveform (validates length).
    pub fn new(
        data: Vec<f32>,
        channels: usize,
        samples: usize,
        sample_rate: SampleRate,
        start_time: RationalTime,
    ) -> Result<Self> {
        if data.len() != channels * samples {
            return Err(BbaError::shape_msg(
                "Waveform::new",
                format!("{} samples", channels * samples),
                data.len(),
            ));
        }
        Ok(Self {
            data,
            channels,
            samples,
            sample_rate,
            start_time,
        })
    }

    /// `SignalChunk` -> `Waveform` (order-correct via `get`).
    pub fn from_chunk(chunk: &SignalChunk) -> Self {
        let (c, s) = (chunk.channels(), chunk.samples());
        let mut data = vec![0.0f32; c * s];
        for ch in 0..c {
            for smp in 0..s {
                data[ch * s + smp] = chunk.get(ch, smp).unwrap_or(0.0);
            }
        }
        Self {
            data,
            channels: c,
            samples: s,
            sample_rate: chunk.sample_rate(),
            start_time: chunk.start_time(),
        }
    }

    /// `Waveform` -> `SignalChunk` (channel-major).
    pub fn to_chunk(&self) -> Result<SignalChunk> {
        SignalChunk::new(
            self.channels,
            self.samples,
            self.sample_rate,
            self.start_time,
            MemoryOrder::ChannelMajor,
            self.data.clone(),
        )
        .map_err(|e| BbaError::Data {
            op: "Waveform::to_chunk",
            detail: e.to_string(),
        })
    }

    /// Frame length in seconds (exact via the rate's fraction).
    pub fn duration_secs(&self) -> f64 {
        self.samples as f64 / self.sample_rate.rate_hz()
    }

    /// Waveform -> spectrum: full-frame DFT per channel, `1/N` scaling,
    /// `[1, channels, samples]` (bins = samples).
    pub fn to_spectrum(&self, device: &Device) -> SpectralTensor {
        let mut re = vec![0.0f32; self.channels * self.samples];
        let mut im = vec![0.0f32; self.channels * self.samples];
        for ch in 0..self.channels {
            let frame: Vec<f64> = self.data[ch * self.samples..(ch + 1) * self.samples]
                .iter()
                .map(|v| *v as f64)
                .collect();
            for (k, v) in dft(&frame).iter().enumerate() {
                re[ch * self.samples + k] = (v.re / self.samples as f64) as f32;
                im[ch * self.samples + k] = (v.im / self.samples as f64) as f32;
            }
        }
        SpectralTensor::from_host(1, self.channels, self.samples, re, im, device)
    }

    /// Spectrum (batch 1) -> waveform via inverse DFT per unit,
    /// respecting the given exact rate/start time.
    pub fn from_spectrum(
        z: &SpectralTensor,
        sample_rate: SampleRate,
        start_time: RationalTime,
    ) -> Result<Waveform> {
        if z.batch() != 1 {
            return Err(BbaError::shape_msg(
                "Waveform::from_spectrum",
                "[1, channels, bins]",
                z.dims(),
            ));
        }
        let (re, im) = z.to_host()?;
        let (channels, bins) = (z.units(), z.bins());
        let mut data = vec![0.0f32; channels * bins];
        for ch in 0..channels {
            let spec: Vec<Cplx<f64>> = (0..bins)
                .map(|k| Cplx::new(re[ch * bins + k] as f64, im[ch * bins + k] as f64))
                .collect();
            for (n, v) in idft(&spec).iter().enumerate() {
                // stored spectrum is DFT/N (see to_spectrum); idft applies
                // another 1/N, so rescale by N to invert exactly.
                data[ch * bins + n] = (v.re * bins as f64) as f32;
            }
        }
        Ok(Waveform {
            data,
            channels,
            samples: bins,
            sample_rate,
            start_time,
        })
    }
}

/// Convenience: `SignalChunk` -> spectrum in one call.
pub fn signal_chunk_to_spectrum(chunk: &SignalChunk, device: &Device) -> SpectralTensor {
    Waveform::from_chunk(chunk).to_spectrum(device)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;

    fn dev() -> Device {
        Device::flex()
    }

    #[test]
    fn chunk_waveform_spectrum_roundtrip() {
        let rate = SampleRate::new(1000.0).unwrap();
        let start = RationalTime::from_seconds_f64(0.5).unwrap();
        // cos(2π*2*n/16): DFT bin 2.
        let data: Vec<f32> = (0..16)
            .map(|n| (std::f64::consts::TAU * 2.0 * n as f64 / 16.0).cos() as f32)
            .collect();
        let chunk =
            SignalChunk::new(1, 16, rate, start, MemoryOrder::ChannelMajor, data.clone()).unwrap();
        let wf = Waveform::from_chunk(&chunk);
        assert_eq!(wf.sample_rate, rate);
        assert_eq!(wf.start_time, start);
        assert!((wf.duration_secs() - 0.016).abs() < 1e-12);

        let z = wf.to_spectrum(&dev());
        let mags = z.magnitude().into_data().try_to_vec::<f32>().unwrap();
        // real signal: conjugate-symmetric peaks at bins 2 and 14
        assert!(mags[2] > 0.49 && mags[14] > 0.49, "{mags:?}");
        assert!(
            mags.iter()
                .enumerate()
                .filter(|(k, _)| *k != 2 && *k != 14)
                .all(|(_, v)| *v < 0.01),
            "{mags:?}"
        );

        // spectrum -> waveform -> identical samples (full DFT frame kept)
        let back = Waveform::from_spectrum(&z, rate, start).unwrap();
        for (a, b) in back.data.iter().zip(&data) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
        let chunk2 = back.to_chunk().unwrap();
        assert_eq!(chunk2.channels(), 1);
        assert_eq!(chunk2.sample_rate(), rate);
    }
}
