//! Micro-benchmarks for the `neo-synk` kernels used by
//! `neo-parrhesia`, on CPU (flex) vs GPU (wgpu, feature `wgpu`):
//!
//! * `pairwise_distances` — fused CubeCL kernel
//!   (`parrhesia::gpu`) vs the Burn-op reference formula;
//! * `leaky_scan_forward` — fused scan kernel vs the doubling
//!   reference (from the `snn` module), the established synk bench;
//! * plain `matmul` in executor shapes (seq=32 tokens,
//!   SmolLM2-135M dims) — what the abliteration inner loop
//!   actually spends its time on.
//!
//! Batched mode only: calls are enqueued without per-call
//! synchronization and synced once at the end, so the numbers
//! are pure kernel throughput (launch/readback overhead is
//! amortized away — the per-call latency variant was removed
//! on purpose, it mostly measured synchronization).
//!
//! Run: `cargo run -p neo-synk --features wgpu --example parrhesia_bench`
//! (add `--release` for representative numbers).

use std::time::Instant;

use burn::tensor::{Device, Tensor, TensorData};
use neo_synk::parrhesia::{pairwise_distances, pairwise_distances_reference, row_normalize};
use neo_synk::snn::{leaky_scan_forward, leaky_scan_reference};

fn data(n: usize, seed: u32) -> Vec<f32> {
    let mut x = seed.wrapping_add(1);
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            ((x >> 8) as f32 / (1u32 << 24) as f32) - 0.5
        })
        .collect()
}

/// Batched throughput for any tensor rank: enqueue `iters`
/// calls without syncing, synchronize once at the end.
fn bench_batched<const D: usize, F: FnMut() -> Tensor<D>>(name: &str, iters: usize, mut f: F) {
    // warmup (kernel JIT happens here, with sync)
    for _ in 0..3 {
        let t = f();
        std::hint::black_box(t.into_data().try_to_vec::<f32>().unwrap());
    }
    let t0 = Instant::now();
    let mut last = f();
    for i in 1..iters {
        last = f();
        // Periodic sync: without it the Fusion client's queued
        // graph grows unboundedly for multi-op chains
        // (row_normalize) and its processing dominates the timing.
        if i % 4 == 0 {
            std::hint::black_box(last.clone().into_data().try_to_vec::<f32>().unwrap());
        }
    }
    let acc = last.into_data().try_to_vec::<f32>().unwrap()[0];
    let dt = t0.elapsed();
    println!(
        "{name:<58} {:>10.3} ms/call  (checksum {acc:.4})",
        dt.as_secs_f64() * 1000.0 / iters as f64
    );
}

fn main() {
    let flex = Device::flex();
    #[cfg(feature = "wgpu")]
    let wgpu = Device::wgpu(burn::tensor::DeviceKind::DefaultDevice);
    #[cfg(feature = "wgpu")]
    println!("wgpu device: {wgpu:?}\n");

    // ── pairwise distances: n=m=128, d=576 (ARA loss shape) ──
    {
        let (n, m, d) = (128usize, 128usize, 576usize);
        let a_f = Tensor::<2>::from_data(TensorData::new(data(n * d, 7), [n, d]), &flex);
        let b_f = Tensor::<2>::from_data(TensorData::new(data(m * d, 13), [m, d]), &flex);
        bench_batched("pairwise_distances  flex reference [128x576]", 20, || {
            pairwise_distances_reference(&a_f, &b_f)
                
        });
        #[cfg(feature = "wgpu")]
        {
            let a_g = Tensor::<2>::from_data(TensorData::new(data(n * d, 7), [n, d]), &wgpu);
            let b_g = Tensor::<2>::from_data(TensorData::new(data(m * d, 13), [m, d]), &wgpu);
            bench_batched("pairwise_distances  wgpu fused kernel [128x576]", 200, || {
                pairwise_distances(a_g.clone(), b_g.clone())
            });
        }
    }

    // ── leaky scan: [batch=4, steps=128, features=256] ──
    {
        let (b, t, f) = (4usize, 128usize, 256usize);
        let mk = |dev: &Device| {
            (
                Tensor::<3>::from_data(TensorData::new(data(b * t * f, 3), [b, t, f]), dev),
                Tensor::<2>::from_data(TensorData::new(data(b * f, 5), [b, f]), dev),
                Tensor::<1>::from_data(TensorData::new(vec![0.9f32], [1]), dev),
            )
        };
        let (x_f, m_f, beta_f) = mk(&flex);
        bench_batched("leaky_scan_forward  flex reference [4,128,256]", 10, || {
            leaky_scan_reference(x_f.clone(), m_f.clone(), beta_f.clone())
                
        });
        #[cfg(feature = "wgpu")]
        {
            let (x_g, m_g, beta_g) = mk(&wgpu);
            bench_batched("leaky_scan_forward  wgpu fused kernel", 10, || {
                leaky_scan_forward(x_g.clone(), m_g.clone(), beta_g.clone())
                    
            });
        }
    }

    // ── executor-shape matmuls: seq=32 tokens, SmolLM2 dims ──
    {
        let (seq, hid, inter) = (32usize, 576usize, 1536usize);
        let x_f = Tensor::<2>::from_data(TensorData::new(data(seq * hid, 21), [seq, hid]), &flex);
        let w_f = Tensor::<2>::from_data(TensorData::new(data(hid * inter, 23), [hid, inter]), &flex);
        bench_batched("matmul [32,576]x[576,1536]  flex", 50, || {
            x_f.clone().matmul(w_f.clone())
        });
        #[cfg(feature = "wgpu")]
        {
            let x_g = Tensor::<2>::from_data(TensorData::new(data(seq * hid, 21), [seq, hid]), &wgpu);
            let w_g = Tensor::<2>::from_data(TensorData::new(data(hid * inter, 23), [hid, inter]), &wgpu);
            bench_batched("matmul [32,576]x[576,1536]  wgpu (cubek)", 50, || {
                x_g.clone().matmul(w_g.clone())
            });
        }
    }

    // ── row_normalize [4096, 576] (burn ops) ──
    {
        let x_f = Tensor::<2>::from_data(TensorData::new(data(4096 * 576, 31), [4096, 576]), &flex);
        bench_batched("row_normalize [4096,576]  flex", 10, || {
            row_normalize(x_f.clone())
        });
        #[cfg(feature = "wgpu")]
        {
            let x_g = Tensor::<2>::from_data(TensorData::new(data(4096 * 576, 31), [4096, 576]), &wgpu);
            bench_batched("row_normalize [4096,576]  wgpu", 10, || {
                row_normalize(x_g.clone())
            });
        }
    }

    // ── large shapes ──
    println!("\n--- large ---");

    // pairwise 1024×1024×576: 1M pairs
    {
        let (n, m, d) = (1024usize, 1024usize, 576usize);
        let a_f = Tensor::<2>::from_data(TensorData::new(data(n * d, 41), [n, d]), &flex);
        let b_f = Tensor::<2>::from_data(TensorData::new(data(m * d, 43), [m, d]), &flex);
        bench_batched("pairwise [1024x1024x576]  flex reference", 5, || {
            pairwise_distances_reference(&a_f, &b_f)
                
        });
        #[cfg(feature = "wgpu")]
        {
            let a_g = Tensor::<2>::from_data(TensorData::new(data(n * d, 41), [n, d]), &wgpu);
            let b_g = Tensor::<2>::from_data(TensorData::new(data(m * d, 43), [m, d]), &wgpu);
            bench_batched("pairwise [1024x1024x576]  wgpu fused", 20, || {
                pairwise_distances(a_g.clone(), b_g.clone())
            });
        }
    }

    // leaky scan larger: [16, 512, 512]
    {
        let (b, t, f) = (16usize, 512usize, 512usize);
        let mk = |dev: &Device| {
            (
                Tensor::<3>::from_data(TensorData::new(data(b * t * f, 47), [b, t, f]), dev),
                Tensor::<2>::from_data(TensorData::new(data(b * f, 53), [b, f]), dev),
                Tensor::<1>::from_data(TensorData::new(vec![0.9f32], [1]), dev),
            )
        };
        let (x_f, m_f, beta_f) = mk(&flex);
        bench_batched("leaky_scan [16,512,512]  flex reference", 5, || {
            leaky_scan_reference(x_f.clone(), m_f.clone(), beta_f.clone())
                
        });
        #[cfg(feature = "wgpu")]
        {
            let (x_g, m_g, beta_g) = mk(&wgpu);
            bench_batched("leaky_scan [16,512,512]  wgpu fused", 5, || {
                leaky_scan_forward(x_g.clone(), m_g.clone(), beta_g.clone())
                    
            });
        }
    }

    // matmul larger shapes
    {
        let (seq, hid, inter) = (256usize, 576usize, 1536usize);
        let x_f = Tensor::<2>::from_data(TensorData::new(data(seq * hid, 59), [seq, hid]), &flex);
        let w_f = Tensor::<2>::from_data(TensorData::new(data(hid * inter, 61), [hid, inter]), &flex);
        bench_batched("matmul [256,576]x[576,1536]  flex", 20, || {
            x_f.clone().matmul(w_f.clone())
        });
        #[cfg(feature = "wgpu")]
        {
            let x_g = Tensor::<2>::from_data(TensorData::new(data(seq * hid, 59), [seq, hid]), &wgpu);
            let w_g = Tensor::<2>::from_data(TensorData::new(data(hid * inter, 61), [hid, inter]), &wgpu);
            bench_batched("matmul [256,576]x[576,1536]  wgpu (cubek)", 20, || {
                x_g.clone().matmul(w_g.clone())
            });
        }
        let n = 1024usize;
        let x_f = Tensor::<2>::from_data(TensorData::new(data(n * n, 67), [n, n]), &flex);
        let w_f = Tensor::<2>::from_data(TensorData::new(data(n * n, 71), [n, n]), &flex);
        bench_batched("matmul [1024,1024]x[1024,1024]  flex", 10, || {
            x_f.clone().matmul(w_f.clone())
        });
        #[cfg(feature = "wgpu")]
        {
            let x_g = Tensor::<2>::from_data(TensorData::new(data(n * n, 67), [n, n]), &wgpu);
            let w_g = Tensor::<2>::from_data(TensorData::new(data(n * n, 71), [n, n]), &wgpu);
            bench_batched("matmul [1024,1024]x[1024,1024]  wgpu (cubek)", 10, || {
                x_g.clone().matmul(w_g.clone())
            });
        }
    }

    // row_normalize large: [16384, 1024]
    {
        let x_f = Tensor::<2>::from_data(TensorData::new(data(16384 * 1024, 73), [16384, 1024]), &flex);
        bench_batched("row_normalize [16384,1024]  flex", 3, || {
            row_normalize(x_f.clone())
        });
        #[cfg(feature = "wgpu")]
        {
            let x_g = Tensor::<2>::from_data(TensorData::new(data(16384 * 1024, 73), [16384, 1024]), &wgpu);
            bench_batched("row_normalize [16384,1024]  wgpu", 3, || {
                row_normalize(x_g.clone())
            });
        }
    }

    // ── XL shapes ──
    println!("\n--- XL ---");

    // pairwise 2048×2048×576 (4.2M pairs) and 1024×1024×4096 (deep inner dim)
    for (n, m, d) in [(2048usize, 2048usize, 576usize), (1024usize, 1024usize, 4096usize)] {
        let a_f = Tensor::<2>::from_data(TensorData::new(data(n * d, 79), [n, d]), &flex);
        let b_f = Tensor::<2>::from_data(TensorData::new(data(m * d, 83), [m, d]), &flex);
        bench_batched(&format!("pairwise {n}x{m}x{d}  flex reference"), 3, || {
            pairwise_distances_reference(&a_f, &b_f)
        });
        #[cfg(feature = "wgpu")]
        {
            let a_g = Tensor::<2>::from_data(TensorData::new(data(n * d, 79), [n, d]), &wgpu);
            let b_g = Tensor::<2>::from_data(TensorData::new(data(m * d, 83), [m, d]), &wgpu);
            bench_batched(&format!("pairwise {n}x{m}x{d}  wgpu fused"), 5, || {
                pairwise_distances(a_g.clone(), b_g.clone())
            });
        }
    }

    // leaky scan XL: [32, 1024, 512]
    {
        let (b, t, f) = (32usize, 1024usize, 512usize);
        let mk = |dev: &Device| {
            (
                Tensor::<3>::from_data(TensorData::new(data(b * t * f, 89), [b, t, f]), dev),
                Tensor::<2>::from_data(TensorData::new(data(b * f, 97), [b, f]), dev),
                Tensor::<1>::from_data(TensorData::new(vec![0.9f32], [1]), dev),
            )
        };
        let (x_f, m_f, beta_f) = mk(&flex);
        bench_batched("leaky_scan [32,1024,512]  flex reference", 1, || {
            leaky_scan_reference(x_f.clone(), m_f.clone(), beta_f.clone())
        });
        #[cfg(feature = "wgpu")]
        {
            let (x_g, m_g, beta_g) = mk(&wgpu);
            bench_batched("leaky_scan [32,1024,512]  wgpu fused", 3, || {
                leaky_scan_forward(x_g.clone(), m_g.clone(), beta_g.clone())
            });
        }
    }

    // matmul cubes 2048³ and 4096³
    for n in [2048usize, 4096usize] {
        let x_f = Tensor::<2>::from_data(TensorData::new(data(n * n, 101), [n, n]), &flex);
        let w_f = Tensor::<2>::from_data(TensorData::new(data(n * n, 103), [n, n]), &flex);
        bench_batched(&format!("matmul {n}x{n}x{n}  flex"), 3, || {
            x_f.clone().matmul(w_f.clone())
        });
        #[cfg(feature = "wgpu")]
        {
            let x_g = Tensor::<2>::from_data(TensorData::new(data(n * n, 101), [n, n]), &wgpu);
            let w_g = Tensor::<2>::from_data(TensorData::new(data(n * n, 103), [n, n]), &wgpu);
            bench_batched(&format!("matmul {n}x{n}x{n}  wgpu (cubek)"), 3, || {
                x_g.clone().matmul(w_g.clone())
            });
        }
    }

    // row_normalize XL: [32768, 2048] (67M elements, 256 MiB f32)
    {
        let x_f = Tensor::<2>::from_data(TensorData::new(data(32768 * 2048, 107), [32768, 2048]), &flex);
        bench_batched("row_normalize [32768,2048]  flex", 2, || {
            row_normalize(x_f.clone())
        });
        #[cfg(feature = "wgpu")]
        {
            let x_g = Tensor::<2>::from_data(TensorData::new(data(32768 * 2048, 107), [32768, 2048]), &wgpu);
            bench_batched("row_normalize [32768,2048]  wgpu", 2, || {
                row_normalize(x_g.clone())
            });
        }
    }
}
