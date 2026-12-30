//! TTS decoder kernel preparation.

use super::graph::{activation_element, prepare};
use magnitude_family_contracts::TtsDescription;
use magnitude_kernels::{audio_linear, tts_attention, tts_rope, vision_linear, vision_norm};
use seismic::{Device, Element, NativeKernel};

pub(crate) struct DecoderKernels {
    pub(crate) norm: NativeKernel<vision_norm::Entry>,
    pub(crate) qkv: NativeKernel<audio_linear::Entry>,
    pub(crate) output: NativeKernel<audio_linear::Entry>,
    pub(crate) gate: NativeKernel<audio_linear::Entry>,
    pub(crate) down: NativeKernel<audio_linear::Entry>,
    pub(crate) head: NativeKernel<audio_linear::Entry>,
    pub(crate) swiglu: NativeKernel<vision_linear::Entry>,
    pub(crate) rope: NativeKernel<tts_rope::Entry>,
    pub(crate) attention: NativeKernel<tts_attention::Entry>,
}

pub(crate) fn prepare_decoder(
    device: &Device,
    description: &TtsDescription,
) -> Result<DecoderKernels, String> {
    let hidden = description.hidden;
    let intermediate = description.intermediate;
    let heads = description.heads;
    let head_width = description.head_width;
    let audio_vocabulary = description.audio_vocabulary;
    let context_limit = description.context_limit;
    let act = activation_element(description);
    let norm = prepare(
        device,
        vision_norm::native_entry_with(vision_norm::Elements {
            NWE: Element::f32(),
            NBE: Element::f32(),
            Y: act,
        }),
        &[("G", 1), ("H", hidden), ("NW", 1), ("NB", 0), ("NO", 0)],
    )?;
    let qkv = prepare(
        device,
        audio_linear::native_entry_with(audio_linear::Elements {
            A: act,
            W: Element::f16(),
            B: Element::f32(),
            Y: act,
        }),
        &[("N", hidden), ("K", hidden), ("NB", 0), ("NR", 0)],
    )?;
    let output = prepare(
        device,
        audio_linear::native_entry_with(audio_linear::Elements {
            A: act,
            W: Element::f16(),
            B: Element::f32(),
            Y: Element::f32(),
        }),
        &[("N", hidden), ("K", hidden), ("NB", 0), ("NR", 1)],
    )?;
    let gate = prepare(
        device,
        audio_linear::native_entry_with(audio_linear::Elements {
            A: act,
            W: Element::f16(),
            B: Element::f32(),
            Y: act,
        }),
        &[("N", intermediate), ("K", hidden), ("NB", 0), ("NR", 0)],
    )?;
    let down = prepare(
        device,
        audio_linear::native_entry_with(audio_linear::Elements {
            A: act,
            W: Element::f16(),
            B: Element::f32(),
            Y: Element::f32(),
        }),
        &[("N", hidden), ("K", intermediate), ("NB", 0), ("NR", 1)],
    )?;
    let head = prepare(
        device,
        audio_linear::native_entry_with(audio_linear::Elements {
            A: act,
            W: Element::f16(),
            B: Element::f32(),
            Y: Element::f32(),
        }),
        &[("N", audio_vocabulary), ("K", hidden), ("NB", 0), ("NR", 0)],
    )?;
    let swiglu = prepare(
        device,
        vision_linear::native_entry_with(vision_linear::Elements {
            A: act,
            W: Element::f16(),
            B: Element::f32(),
            Y: act,
        }),
        &[
            ("N", intermediate),
            ("K", hidden),
            ("NB", 0),
            ("NR", 0),
            ("NG", 1),
            ("NC", 0),
        ],
    )?;
    let rope = prepare(
        device,
        tts_rope::native_entry_with(tts_rope::Elements { A: act }),
        &[("H", heads), ("W", head_width)],
    )?;
    let attention = prepare(
        device,
        tts_attention::native_entry_with(tts_attention::Elements { A: act }),
        &[("H", heads), ("W", head_width), ("T", context_limit)],
    )?;
    Ok(DecoderKernels {
        norm,
        qkv,
        output,
        gate,
        down,
        head,
        swiglu,
        rope,
        attention,
    })
}
