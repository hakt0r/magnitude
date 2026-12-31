//! The TTS entries (`tts_*` in tts.seismic) on the host's accelerator and on
//! the CPU, checked against their portable bodies run by the Seismic
//! interpreter: the llama-arch rotary embedding over the GGUF's RoPE-permuted
//! q/k layout, causal single-row attention over a persistent KV cache and the
//! semantic-condition merge.

mod common;
mod declared;
mod random;

use random::Rng;

use magnitude_kernels::{tts_attention, tts_condition_add, tts_rope};
use seismic::{Device, Element, NativeSpecialization, Tensor};
use seismic_lang::{
    checked::CheckedModule,
    entry::ElementBindings,
    failure::SourceTermination,
    interp::{Arg, Interpreter, OracleOutcome, OutcomeValue, TensorData},
    reference_math::ReferenceScalar,
    registry,
    types::DType,
};

fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits >> 15 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((bits >> 10) & 0x1f);
    let mantissa = f32::from(bits & 0x3ff);
    sign * if exponent == 0 {
        mantissa * 2f32.powi(-24)
    } else {
        (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15)
    }
}

impl Rng {
    fn values(&mut self, count: usize, scale: f32) -> Vec<f32> {
        (0..count).map(|_| self.symmetric() * scale).collect()
    }
}

struct Host {
    dtype: DType,
    shape: Vec<usize>,
    values: Vec<f32>,
}

impl Host {
    fn new(dtype: DType, shape: &[usize], values: Vec<f32>) -> Self {
        assert_eq!(shape.iter().product::<usize>(), values.len());
        let values = values
            .into_iter()
            .map(|value| match dtype {
                DType::F16 => f16_to_f32(registry::f16_bits(value)),
                DType::BF16 => registry::bf16_round(value),
                _ => value,
            })
            .collect();
        Self {
            dtype,
            shape: shape.to_vec(),
            values,
        }
    }
    fn random(dtype: DType, shape: &[usize], scale: f32, rng: &mut Rng) -> Self {
        Self::new(dtype, shape, rng.values(shape.iter().product(), scale))
    }
    fn ints(shape: &[usize], values: impl IntoIterator<Item = i32>) -> Self {
        Self::new(
            DType::I32,
            shape,
            values.into_iter().map(|value| value as f32).collect(),
        )
    }
    fn element(&self) -> Element {
        Element::dense(self.dtype)
    }
    fn tensor(&self, device: &Device) -> Tensor {
        let bytes = self
            .values
            .iter()
            .flat_map(|value| match self.dtype {
                DType::F16 => registry::f16_bits(*value).to_le_bytes().to_vec(),
                DType::BF16 => ((value.to_bits() >> 16) as u16).to_le_bytes().to_vec(),
                DType::F32 => value.to_le_bytes().to_vec(),
                DType::I32 => (*value as i32).to_le_bytes().to_vec(),
                other => panic!("unsupported host dtype {other:?}"),
            })
            .collect::<Vec<_>>();
        let shape = self
            .shape
            .iter()
            .map(|extent| *extent as u64)
            .collect::<Vec<_>>();
        Tensor::from_host(
            &seismic::Charges::tally(device),
            Element::dense(self.dtype),
            &shape,
            &bytes,
        )
        .unwrap()
    }
    fn oracle(&self) -> TensorData {
        TensorData::dense(
            self.dtype,
            self.shape.clone(),
            self.values.iter().map(|value| f64::from(*value)).collect(),
        )
    }
}

fn read_values(tensor: &Tensor) -> Vec<f32> {
    let bytes = tensor.read_to_host().unwrap();
    if tensor.element() == Element::f16() {
        bytes
            .chunks_exact(2)
            .map(|word| f16_to_f32(u16::from_le_bytes(word.try_into().unwrap())))
            .collect()
    } else if tensor.element() == Element::bf16() {
        bytes
            .chunks_exact(2)
            .map(|word| {
                f32::from_bits(u32::from(u16::from_le_bytes(word.try_into().unwrap())) << 16)
            })
            .collect()
    } else {
        bytes
            .chunks_exact(4)
            .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
            .collect()
    }
}

enum Input<'a> {
    Tensor(&'a Host),
    I32(i32),
    F32(f32),
}

fn interpret(
    module: &CheckedModule,
    name: &str,
    bindings: &[(&str, DType)],
    inputs: &[Input<'_>],
) -> Vec<f32> {
    let elements = bindings
        .iter()
        .fold(ElementBindings::new(), |elements, (name, dtype)| {
            elements.bind(name, registry::dense(*dtype))
        });
    let logical = module
        .entry(module.entry_named(name).unwrap(), &elements)
        .unwrap();
    let mut interpreter = Interpreter::new(&logical);
    let arguments = inputs
        .iter()
        .map(|input| match input {
            Input::Tensor(host) => Arg::Tensor(interpreter.add_tensor(host.oracle())),
            Input::I32(value) => Arg::Scalar(ReferenceScalar::I32(*value)),
            Input::F32(value) => Arg::Scalar(ReferenceScalar::F32(value.to_bits())),
        })
        .collect::<Vec<_>>();
    let outcome: OracleOutcome = interpreter
        .run(&arguments)
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    if let SourceTermination::Failed(failure) = outcome.termination() {
        panic!("{name} failed: {failure}");
    }
    let result = outcome.results().next().unwrap();
    let OutcomeValue::Tensor(tensor) = result.value() else {
        panic!("tensor result")
    };
    (0..tensor.element_count())
        .map(|index| tensor.read(index).unwrap() as f32)
        .collect()
}

fn relative_error(label: &str, actual: &[f32], expected: &[f32], maximum: f32, mean: f32) {
    assert_eq!(actual.len(), expected.len(), "{label}: result length");
    let rms = (expected.iter().map(|value| f64::from(*value).powi(2)).sum::<f64>()
        / expected.len() as f64)
        .sqrt();
    let errors = actual
        .iter()
        .zip(expected)
        .map(|(actual, expected)| {
            f64::from((actual - expected).abs()) / rms.max(f64::MIN_POSITIVE)
        })
        .collect::<Vec<_>>();
    let worst = errors.iter().copied().fold(0.0, f64::max);
    let average = errors.iter().sum::<f64>() / errors.len() as f64;
    assert!(
        actual.iter().all(|value| value.is_finite()),
        "{label}: non-finite result"
    );
    assert!(
        worst <= f64::from(maximum) && average <= f64::from(mean),
        "{label}: max {worst:.2e} (bound {maximum:.0e}), mean {average:.2e} (bound {mean:.0e})"
    );
}

fn devices() -> Vec<Device> {
    use seismic::BackendName::{Cpu, Cuda, Metal, Vulkan};
    let accelerator = if cfg!(target_os = "macos") {
        Metal
    } else {
        Cuda
    };
    seismic_native_tests::first_and_cpu(&[accelerator], &[Metal, Cuda, Vulkan, Cpu])
}

fn specialization_on(device: &Device, statics: &[(&str, usize)]) -> NativeSpecialization {
    if device.backend() == seismic::BackendName::Cpu {
        return NativeSpecialization::new();
    }
    statics.iter().fold(
        NativeSpecialization::new(),
        |specialization, (name, value)| specialization.with_static(*name, *value as u64),
    )
}

#[test]
fn rope_matches_its_portable_body() {
    let module = crate::common::kernels();
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let (heads, width, position) = (3usize, 16usize, 7i32);
            let mut rng = Rng::new(41);
            let x = Host::random(dtype, &[heads, width], 1.0, &mut rng);
            let positions = Host::ints(&[1], [position]);
            let log_base = 10_000.0f32.ln();
            let expected = interpret(
                &module,
                "tts_rope",
                &[("A", dtype)],
                &[
                    Input::Tensor(&x),
                    Input::Tensor(&positions),
                    Input::F32(log_base),
                ],
            );
            let kernel = declared::prepared(
                &device,
                &tts_rope::native_entry_with(tts_rope::Elements { A: x.element() }),
                &specialization_on(
                    &device,
                    &[("H", heads), ("W", width), ("P", width / 2)],
                ),
            )
            .unwrap();
            let tensor = |host: &Host| host.tensor(&device);
            let result = kernel
                .call(
                    &charges,
                    tts_rope::Args {
                        x: &tensor(&x),
                        positions: &tensor(&positions),
                        log_base,
                    },
                )
                .unwrap()
                .value;
            relative_error(
                &format!("tts_rope {:?} {dtype:?}", device.backend()),
                &read_values(&result),
                &expected,
                2e-2,
                2e-3,
            );
        }
    }
}

#[test]
fn rope_rotates_adjacent_columns() {
    let module = crate::common::kernels();
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        let (heads, width, position) = (2usize, 8usize, 3i32);
        let mut values = vec![0.0f32; heads * width];
        // Head 1 holds the first member of pair 1 (columns 2, 3) and the second
        // member of pair 2 (columns 4, 5).
        values[width + 2] = 1.0;
        values[width + 5] = 1.0;
        let dtype = DType::F32;
        let x = Host::new(dtype, &[heads, width], values);
        let positions = Host::ints(&[1], [position]);
        let log_base = 10_000.0f32.ln();
        let kernel = declared::prepared(
            &device,
            &tts_rope::native_entry_with(tts_rope::Elements { A: x.element() }),
            &specialization_on(&device, &[("H", heads), ("W", width), ("P", width / 2)]),
        )
        .unwrap();
        let tensor = |host: &Host| host.tensor(&device);
        let result = kernel
            .call(
                &charges,
                tts_rope::Args {
                    x: &tensor(&x),
                    positions: &tensor(&positions),
                    log_base,
                },
            )
            .unwrap()
            .value;
        let mut expected = vec![0.0f32; heads * width];
        let angle1 = position as f32 * (-log_base * 2.0 / width as f32).exp();
        expected[width + 2] = angle1.cos();
        expected[width + 3] = angle1.sin();
        let angle2 = position as f32 * (-log_base * 4.0 / width as f32).exp();
        expected[width + 4] = -angle2.sin();
        expected[width + 5] = angle2.cos();
        relative_error(
            &format!("tts_rope pairs {:?}", device.backend()),
            &read_values(&result),
            &expected,
            2e-2,
            2e-3,
        );
        let interpreted = interpret(
            &module,
            "tts_rope",
            &[("A", dtype)],
            &[
                Input::Tensor(&x),
                Input::Tensor(&positions),
                Input::F32(log_base),
            ],
        );
        relative_error(
            &format!("tts_rope pairs portable {:?}", device.backend()),
            &interpreted,
            &expected,
            2e-2,
            2e-3,
        );
    }
}

#[test]
fn attention_matches_its_portable_body() {
    let module = crate::common::kernels();
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let (heads, width, tokens, at) = (2usize, 64usize, 8usize, 3i32);
            let mut rng = Rng::new(42);
            let query = Host::random(dtype, &[heads, width], 1.0, &mut rng);
            let key = Host::random(dtype, &[heads, width], 1.0, &mut rng);
            let value = Host::random(dtype, &[heads, width], 1.0, &mut rng);
            let key_history = Host::random(dtype, &[tokens, heads, width], 1.0, &mut rng);
            let value_history = Host::random(dtype, &[tokens, heads, width], 1.0, &mut rng);
            let positions = Host::ints(&[1], [at]);
            let scale = 1.0 / (width as f32).sqrt();
            let expected = interpret(
                &module,
                "tts_attention",
                &[("A", dtype)],
                &[
                    Input::Tensor(&query),
                    Input::Tensor(&key),
                    Input::Tensor(&value),
                    Input::Tensor(&key_history),
                    Input::Tensor(&value_history),
                    Input::Tensor(&positions),
                    Input::F32(scale),
                ],
            );
            let kernel = declared::prepared(
                &device,
                &tts_attention::native_entry_with(tts_attention::Elements { A: query.element() }),
                &specialization_on(&device, &[("H", heads), ("W", width), ("T", tokens)]),
            )
            .unwrap();
            let tensor = |host: &Host| host.tensor(&device);
            let mut history_key = tensor(&key_history);
            let mut history_value = tensor(&value_history);
            let result = kernel
                .call(
                    &charges,
                    tts_attention::Args {
                        query: &tensor(&query),
                        key: &tensor(&key),
                        value: &tensor(&value),
                        key_history: &mut history_key,
                        value_history: &mut history_value,
                        positions: &tensor(&positions),
                        scale,
                    },
                )
                .unwrap()
                .value;
            relative_error(
                &format!("tts_attention {:?} {dtype:?}", device.backend()),
                &read_values(&result),
                &expected,
                3e-2,
                3e-3,
            );
        }
    }
}

#[test]
fn condition_add_matches_its_portable_body() {
    let module = crate::common::kernels();
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let (rows, width) = (3usize, 32usize);
            let mut rng = Rng::new(43);
            let projected = Host::random(DType::F32, &[rows, width], 2.0, &mut rng);
            let embeds = Host::random(dtype, &[rows, width], 1.0, &mut rng);
            let spoken = Host::ints(&[rows], [0, 1, 1]);
            let epsilon = 1e-12f32;
            let expected = interpret(
                &module,
                "tts_condition_add",
                &[("A", dtype)],
                &[
                    Input::Tensor(&projected),
                    Input::Tensor(&embeds),
                    Input::Tensor(&spoken),
                    Input::F32(epsilon),
                ],
            );
            let kernel = declared::prepared(
                &device,
                &tts_condition_add::native_entry_with(tts_condition_add::Elements {
                    A: embeds.element(),
                }),
                &specialization_on(&device, &[("M", rows), ("D", width)]),
            )
            .unwrap();
            let tensor = |host: &Host| host.tensor(&device);
            let result = kernel
                .call(
                    &charges,
                    tts_condition_add::Args {
                        projected: &tensor(&projected),
                        embeds: &tensor(&embeds),
                        spoken: &tensor(&spoken),
                        epsilon,
                    },
                )
                .unwrap()
                .value;
            relative_error(
                &format!("tts_condition_add {:?} {dtype:?}", device.backend()),
                &read_values(&result),
                &expected,
                2e-2,
                2e-3,
            );
        }
    }
}
