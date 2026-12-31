//! MiniCPM-o 5.5 TTS decoder interpretation.

use crate::{Error, invalid};
use magnitude_artifacts::gguf::{Directory, Value};
use magnitude_family_common::{Metadata, Tensors};
use magnitude_family_contracts::{ActivationDType, TtsDescription, TtsLayer, TtsLinear};

const ARCHITECTURE: &str = "llama";
const TEXT_EOS: u64 = 248_101;
const AUDIO_BOS: u64 = 248_100;
const MAX_NEW_TOKENS: u64 = 26;
const TEMPERATURE: f64 = 0.8;
const REPETITION_PENALTY: f64 = 1.05;
const CONDITION_EPSILON: f64 = 1e-12;

/// Interpret a MiniCPM-o TTS decoder GGUF.
pub fn describe_tts(directory: &Directory) -> Result<Box<TtsDescription>, Error> {
    if directory
        .value("general.architecture")
        .and_then(Value::string)
        != Some(ARCHITECTURE)
    {
        return Err(invalid("TTS component is not a Llama decoder"));
    }
    let meta = Metadata::new(directory, ARCHITECTURE);
    let layers = meta.count("block_count")?;
    let context_limit = meta.count("context_length")?;
    let hidden = meta.count("embedding_length")?;
    let intermediate = meta.count("feed_forward_length")?;
    let heads = meta.count("attention.head_count")?;
    let kv_heads = meta.count("attention.head_count_kv")?;
    let head_width = meta.count("attention.key_length")?;
    let value_width = meta.count("attention.value_length")?;
    let rope_width = meta.count("rope.dimension_count")?;
    let rope_base = meta.positive_number("rope.freq_base")?;
    let rms_epsilon = meta.positive_number("attention.layer_norm_rms_epsilon")?;
    let llama_vocabulary = meta.count("vocab_size")?;
    if kv_heads != heads || value_width != head_width || rope_width != head_width {
        return Err(invalid("TTS attention geometry is unsupported"));
    }
    let mut tensors = Tensors::new(&meta)?;
    let mut block_layers = Vec::with_capacity(layers as usize);
    for layer in 0..layers {
        let prefix = format!("blk.{layer}");
        block_layers.push(TtsLayer {
            attention_norm: tensors.bind(&format!("{prefix}.attn_norm.weight"), &[hidden])?,
            feed_forward_norm: tensors.bind(&format!("{prefix}.ffn_norm.weight"), &[hidden])?,
            query: linear(
                &mut tensors,
                &format!("{prefix}.attn_q"),
                hidden,
                hidden,
                false,
            )?,
            key: linear(
                &mut tensors,
                &format!("{prefix}.attn_k"),
                hidden,
                hidden,
                false,
            )?,
            value: linear(
                &mut tensors,
                &format!("{prefix}.attn_v"),
                hidden,
                hidden,
                false,
            )?,
            output: linear(
                &mut tensors,
                &format!("{prefix}.attn_output"),
                hidden,
                hidden,
                false,
            )?,
            gate: linear(
                &mut tensors,
                &format!("{prefix}.ffn_gate"),
                intermediate,
                hidden,
                false,
            )?,
            up: linear(
                &mut tensors,
                &format!("{prefix}.ffn_up"),
                intermediate,
                hidden,
                false,
            )?,
            down: linear(
                &mut tensors,
                &format!("{prefix}.ffn_down"),
                hidden,
                intermediate,
                false,
            )?,
        });
    }
    let output_norm = tensors.bind("output_norm.weight", &[hidden])?;
    let projector_input = projector_input(&tensors, hidden)?;
    let projector = semantic_projector(&mut tensors, hidden, projector_input)?;
    let text_vocabulary = tensors.rows("emb_text.weight")?;
    let audio_vocabulary = tensors.rows("emb_code.0.weight")?;
    let text_embedding = tensors.bind("emb_text.weight", &[text_vocabulary, hidden])?;
    let audio_embedding = tensors.bind("emb_code.0.weight", &[audio_vocabulary, hidden])?;
    let audio_head = tensors.bind("head_code.0.weight", &[audio_vocabulary, hidden])?;
    unseen_tensors(&mut tensors, hidden, projector_input, llama_vocabulary)?;
    tensors.finish()?;
    meta.finish()?;
    let description = Box::new(TtsDescription {
        activation_dtype: ActivationDType::BF16,
        hidden,
        intermediate,
        layers: block_layers,
        heads,
        head_width,
        context_limit,
        projector_input,
        text_vocabulary,
        audio_vocabulary,
        rope_base,
        rms_epsilon,
        condition_epsilon: CONDITION_EPSILON,
        text_eos: TEXT_EOS,
        audio_bos: AUDIO_BOS,
        audio_eos: audio_vocabulary - 1,
        max_new_tokens: MAX_NEW_TOKENS,
        temperature: TEMPERATURE,
        repetition_penalty: REPETITION_PENALTY,
        output_norm,
        text_embedding,
        audio_embedding,
        audio_head,
        projector,
        token2wav: None,
    });
    description
        .validate()
        .map_err(|error| invalid(error.to_string()))?;
    Ok(description)
}

/// The semantic projector stages: 2048 -> hidden -> hidden, each biased.
fn semantic_projector(
    tensors: &mut Tensors,
    hidden: u64,
    projector_input: u64,
) -> Result<Vec<TtsLinear>, Error> {
    Ok(vec![
        linear(
            tensors,
            "projector_semantic.linear1",
            hidden,
            projector_input,
            true,
        )?,
        linear(tensors, "projector_semantic.linear2", hidden, hidden, true)?,
    ])
}

fn projector_input(tensors: &Tensors, hidden: u64) -> Result<u64, Error> {
    let shape = tensors.shape("projector_semantic.linear1.weight")?;
    match shape {
        [outputs, inputs] if *outputs == hidden && *inputs > 0 => Ok(*inputs),
        _ => Err(invalid(
            "TTS semantic projector input width differs from the decoder width",
        )),
    }
}

/// The GGUF carries speaker and norm tensors the 5.5 model disables, plus the
/// Llama placeholder embedding table: accept their exact shapes, read none.
fn unseen_tensors(
    tensors: &mut Tensors,
    hidden: u64,
    projector_input: u64,
    llama_vocabulary: u64,
) -> Result<(), Error> {
    for (name, shape) in [
        ("token_embd.weight", vec![llama_vocabulary, hidden]),
        ("projector_semantic_norm.weight", vec![hidden]),
        ("projector_semantic_norm.bias", vec![hidden]),
        (
            "projector_spk.linear1.weight",
            vec![hidden, projector_input],
        ),
        ("projector_spk.linear1.bias", vec![hidden]),
        ("projector_spk.linear2.weight", vec![hidden, hidden]),
        ("projector_spk.linear2.bias", vec![hidden]),
        ("projector_spk_norm.weight", vec![hidden]),
        ("projector_spk_norm.bias", vec![hidden]),
    ] {
        tensors.bind_unused(name, &shape)?;
    }
    Ok(())
}

fn linear(
    tensors: &mut Tensors,
    name: &str,
    outputs: u64,
    inputs: u64,
    bias: bool,
) -> Result<TtsLinear, Error> {
    let weight = tensors.bind(&format!("{name}.weight"), &[outputs, inputs])?;
    let bias = bias
        .then(|| tensors.bind(&format!("{name}.bias"), &[outputs]))
        .transpose()?;
    Ok(TtsLinear { weight, bias })
}
