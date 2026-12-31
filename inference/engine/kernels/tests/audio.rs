//! The Whisper audio entries (`audio_*` in audio.seismic) on the host's
//! accelerator and on the CPU, checked against their portable bodies run by
//! the Seismic interpreter. The entrances cover the two strided convolution
//! stems with GELU-erf, dense projections with bias, ReLU and an F32
//! residual, and the absolute position-table addition.

mod common;
mod declared;
mod random;

use random::Rng;

use magnitude_kernels::{audio_conv1d, audio_linear, audio_position};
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
        let values = rng.values(shape.iter().product(), scale);
        Self::new(dtype, shape, values)
    }
    fn signed_ints(shape: &[usize], values: impl IntoIterator<Item = i32>) -> Self {
        Self::new(
            DType::I32,
            shape,
            values.into_iter().map(|v| v as f32).collect(),
        )
    }
    fn rows(dtype: DType, count: usize, row: &[usize], scale: f32, rng: &mut Rng) -> Self {
        let shape = std::iter::once(count)
            .chain(row.iter().copied())
            .collect::<Vec<_>>();
        Self::new(dtype, &shape, rng.values(shape.iter().product(), scale))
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
            self.values.iter().map(|v| f64::from(*v)).collect(),
        )
    }
}

fn read_values(tensor: &Tensor) -> Vec<f32> {
    let bytes = tensor.read_to_host().unwrap();
    if tensor.element() == Element::f16() {
        bytes
            .chunks_exact(2)
            .map(|b| f16_to_f32(u16::from_le_bytes(b.try_into().unwrap())))
            .collect()
    } else if tensor.element() == Element::bf16() {
        bytes
            .chunks_exact(2)
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(b.try_into().unwrap())) << 16))
            .collect()
    } else {
        bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    }
}

enum Input<'a> {
    Tensor(&'a Host),
    I32(i32),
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
        .map(|i| tensor.read(i).unwrap() as f32)
        .collect()
}

fn relative_error(label: &str, actual: &[f32], expected: &[f32], maximum: f32, mean: f32) {
    assert_eq!(actual.len(), expected.len(), "{label}: result length");
    let rms = (expected.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / expected.len() as f64)
        .sqrt();
    let errors = actual
        .iter()
        .zip(expected)
        .map(|(a, e)| f64::from((a - e).abs()) / rms.max(f64::MIN_POSITIVE))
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

fn is_cpu(device: &Device) -> bool {
    device.backend() == seismic::BackendName::Cpu
}

fn specialization_on(device: &Device, statics: &[(&str, usize)]) -> NativeSpecialization {
    if is_cpu(device) {
        return NativeSpecialization::new();
    }
    statics.iter().fold(
        NativeSpecialization::new(),
        |specialization, (name, value)| specialization.with_static(*name, *value as u64),
    )
}

#[test]
fn conv_stem_matches_its_portable_body() {
    let module = crate::common::kernels();
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        for (t, c, h, k, stride, padding, activation) in [
            (9usize, 4usize, 6usize, 3usize, 1usize, 1usize, 2i32),
            (11, 5, 7, 3, 2, 1, 2),
            (6, 3, 4, 3, 1, 1, 0),
        ] {
            let m = (t + 2 * padding - k) / stride + 1;
            let mut rng = Rng::new(31);
            let input = Host::random(DType::F32, &[t, c], 1.0, &mut rng);
            let weight = Host::random(DType::F16, &[h, c, k], 0.25, &mut rng);
            let bias = Host::new(DType::F32, &[h], rng.values(h, 0.2));
            let positions = Host::signed_ints(
                &[m, k],
                (0..m * k).map(|index| {
                    let row = index / k;
                    let tap = index % k;
                    (row * stride + tap) as i32 - padding as i32
                }),
            );
            let expected = interpret(
                &module,
                "audio_conv1d",
                &[("W", DType::F16), ("B", DType::F32)],
                &[
                    Input::Tensor(&input),
                    Input::Tensor(&weight),
                    Input::Tensor(&bias),
                    Input::Tensor(&positions),
                    Input::I32(activation),
                ],
            );
            let kernel = declared::prepared(
                &device,
                &audio_conv1d::native_entry_with(audio_conv1d::Elements {
                    W: weight.element(),
                    B: bias.element(),
                }),
                &specialization_on(&device, &[("C", c), ("H", h), ("K", k)]),
            )
            .unwrap();
            let t_tensor = |host: &Host| host.tensor(&device);
            let result = kernel
                .call(
                    &charges,
                    audio_conv1d::Args {
                        input: &t_tensor(&input),
                        weight: &t_tensor(&weight),
                        bias: &t_tensor(&bias),
                        positions: &t_tensor(&positions),
                        activation,
                    },
                )
                .unwrap()
                .value;
            relative_error(
                &format!(
                    "audio_conv1d {:?} stride {stride} act {activation}",
                    device.backend()
                ),
                &read_values(&result),
                &expected,
                3e-3,
                3e-4,
            );
        }
    }
}

#[test]
fn linear_matches_its_portable_body() {
    let module = crate::common::kernels();
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        for (m, n, k, biased, residual, activation, a_dtype, y_dtype) in [
            (
                5usize,
                7usize,
                4usize,
                true,
                true,
                6i32,
                DType::F32,
                DType::F32,
            ),
            (3, 5, 6, true, false, 2, DType::BF16, DType::BF16),
            (4, 3, 5, false, false, 0, DType::F32, DType::F32),
            (130, 70, 40, true, true, 6, DType::F32, DType::F32),
            (65, 64, 16, true, false, 0, DType::BF16, DType::BF16),
            (70, 130, 17, true, false, 0, DType::BF16, DType::F32),
            (1, 130, 33, true, false, 2, DType::F32, DType::F32),
        ] {
            let nb = usize::from(biased);
            let nr = usize::from(residual);
            let mut rng = Rng::new(32);
            let x = Host::random(a_dtype, &[m, k], 1.0, &mut rng);
            let weight = Host::random(DType::F16, &[n, k], 0.25, &mut rng);
            let bias = Host::rows(DType::F32, nb, &[n], 0.2, &mut rng);
            let residual_tensor = Host::random(DType::F32, &[nr, m, n], 0.5, &mut rng);
            let expected = interpret(
                &module,
                "audio_linear",
                &[
                    ("A", a_dtype),
                    ("W", DType::F16),
                    ("B", DType::F32),
                    ("Y", y_dtype),
                ],
                &[
                    Input::Tensor(&x),
                    Input::Tensor(&weight),
                    Input::Tensor(&bias),
                    Input::Tensor(&residual_tensor),
                    Input::I32(activation),
                ],
            );
            let kernel = declared::prepared(
                &device,
                &audio_linear::native_entry_with(audio_linear::Elements {
                    A: x.element(),
                    W: weight.element(),
                    B: bias.element(),
                    Y: Element::dense(y_dtype),
                }),
                &specialization_on(&device, &[("N", n), ("K", k), ("NB", nb), ("NR", nr)]),
            )
            .unwrap();
            let t_tensor = |host: &Host| host.tensor(&device);
            let result = kernel
                .call(
                    &charges,
                    audio_linear::Args {
                        x: &t_tensor(&x),
                        weight: &t_tensor(&weight),
                        bias: &t_tensor(&bias),
                        residual: &t_tensor(&residual_tensor),
                        activation,
                    },
                )
                .unwrap()
                .value;
            relative_error(
                &format!(
                    "audio_linear {:?} N{n} K{k} NB{nb} NR{nr} act {activation}",
                    device.backend()
                ),
                &read_values(&result),
                &expected,
                3e-3,
                3e-4,
            );
        }
    }
}

#[test]
fn position_matches_its_portable_body() {
    let module = crate::common::kernels();
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        let (m, h, l) = (6usize, 9usize, 12usize);
        let mut rng = Rng::new(33);
        let source = Host::random(DType::F32, &[m, h], 1.0, &mut rng);
        let table = Host::random(DType::F32, &[l, h], 0.5, &mut rng);
        let indices = Host::signed_ints(&[m], (0..m).map(|row| (row * 3 % l) as i32));
        let expected = interpret(
            &module,
            "audio_position",
            &[("PE", DType::F32)],
            &[
                Input::Tensor(&source),
                Input::Tensor(&table),
                Input::Tensor(&indices),
            ],
        );
        let kernel = declared::prepared(
            &device,
            &audio_position::native_entry_with(audio_position::Elements {
                PE: table.element(),
            }),
            &specialization_on(&device, &[("H", h)]),
        )
        .unwrap();
        let t_tensor = |host: &Host| host.tensor(&device);
        let result = kernel
            .call(
                &charges,
                audio_position::Args {
                    source: &t_tensor(&source),
                    table: &t_tensor(&table),
                    indices: &t_tensor(&indices),
                },
            )
            .unwrap()
            .value;
        relative_error(
            &format!("audio_position {:?}", device.backend()),
            &read_values(&result),
            &expected,
            1e-5,
            1e-5,
        );
    }
}
