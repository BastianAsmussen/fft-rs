use criterion::{
    AxisScale, BenchmarkId, Criterion, PlotConfiguration, criterion_group, criterion_main,
};
use rand::RngExt;
use spektra_fft::numbers::complex::Complex;
use spektra_fft::{Fft, float::Float};
use std::hint::black_box;

fn generate_sine_wave<T: Float>(freq: T, samples: usize) -> Vec<Complex<T>> {
    (0..samples)
        .map(|i| {
            let t = T::from_usize(i) / T::from_usize(samples);
            let (sin, _) = ((T::PI + T::PI) * freq * t).sin_cos();

            Complex::new(sin, T::ZERO)
        })
        .collect()
}

fn generate_noise(num_samples: usize) -> Vec<Complex<f64>> {
    let mut rng = rand::rng();

    (0..num_samples)
        .map(|_| Complex::new(rng.random_range(-1.0..1.0), 0.0))
        .collect()
}

fn plan<T: Float>(size: usize) -> Fft<T> {
    Fft::new(size).expect("benchmark sizes are powers of two")
}

fn bench_fft_sizes(c: &mut Criterion) {
    let mut group = c.benchmark_group("FFT Size Scaling");
    group.plot_config(PlotConfiguration::default().summary_scale(AxisScale::Logarithmic));

    for size in [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192] {
        let fft = plan::<f64>(size);
        let sine = generate_sine_wave(1.0_f64, size);

        group.bench_with_input(BenchmarkId::new("sine_wave", size), &sine, |b, input| {
            b.iter(|| fft.transform(black_box(input)));
        });
    }

    group.finish();
}

/// The allocating API against the in-place one, at the size a Welch chain at
/// 2.4 MSPS actually runs. This is the number that says what owning the buffer
/// is worth.
fn bench_allocation(c: &mut Criterion) {
    const SIZE: usize = 8192;

    let mut group = c.benchmark_group("FFT Allocation");

    let fft = plan::<f64>(SIZE);
    let sine = generate_sine_wave(1.0_f64, SIZE);

    group.bench_function("transform_allocating", |b| {
        b.iter(|| fft.transform(black_box(&sine)));
    });

    // No copy in this arm on purpose: a signal chain fills its buffer from the
    // sampler, so the copy belongs to the caller, not to the transform. The
    // FFT costs the same regardless of what the buffer already holds.
    let mut scratch = sine.clone();
    group.bench_function("transform_in_place", |b| {
        b.iter(|| fft.transform_in_place(black_box(&mut scratch)));
    });

    group.finish();
}

/// f32 against f64 at the same length: half the memory traffic and twice the
/// SIMD lanes, for precision an 8-bit ADC cannot use.
fn bench_precision(c: &mut Criterion) {
    const SIZE: usize = 8192;

    let mut group = c.benchmark_group("FFT Precision");

    let wide = plan::<f64>(SIZE);
    let mut wide_data = generate_sine_wave(1.0_f64, SIZE);
    group.bench_function("f64_in_place", |b| {
        b.iter(|| wide.transform_in_place(black_box(&mut wide_data)));
    });

    let narrow = plan::<f32>(SIZE);
    let mut narrow_data = generate_sine_wave(1.0_f32, SIZE);
    group.bench_function("f32_in_place", |b| {
        b.iter(|| narrow.transform_in_place(black_box(&mut narrow_data)));
    });

    group.finish();
}

fn bench_fft_signals(c: &mut Criterion) {
    // Fixed size for signal type comparison.
    const SIZE: usize = 1024;

    let mut group = c.benchmark_group("FFT Signal Types");
    let fft = plan::<f64>(SIZE);

    // Single frequency.
    let sine = generate_sine_wave(1.0_f64, SIZE);

    // Multiple frequencies.
    let complex_signal: Vec<Complex<f64>> = generate_sine_wave(1.0_f64, SIZE)
        .iter()
        .zip(generate_sine_wave(10.0_f64, SIZE))
        .map(|(a, b)| *a + b)
        .collect();

    // White noise.
    let noise = generate_noise(SIZE);

    // DC signal (all same value).
    let dc: Vec<Complex<f64>> = vec![Complex::new(1.0, 0.0); SIZE];

    group.bench_function("sine_1hz", |b| b.iter(|| fft.transform(black_box(&sine))));
    group.bench_function("complex_signal", |b| {
        b.iter(|| fft.transform(black_box(&complex_signal)));
    });

    group.bench_function("white_noise", |b| {
        b.iter(|| fft.transform(black_box(&noise)));
    });

    group.bench_function("dc_signal", |b| b.iter(|| fft.transform(black_box(&dc))));

    group.finish();
}

criterion_group!(
    benches,
    bench_fft_sizes,
    bench_allocation,
    bench_precision,
    bench_fft_signals
);
criterion_main!(benches);
