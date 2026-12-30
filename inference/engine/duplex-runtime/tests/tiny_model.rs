use std::io::{BufWriter, Write};
use std::path::PathBuf;

use magnitude_duplex::{ListenSpeakConfig, SpecialTokenKey};
use magnitude_duplex_runtime::{DuplexRuntime, DuplexRuntimeConfig};
use magnitude_executor::platform::DeviceRequest;

const HIDDEN: usize = 256;
const Q_HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 64;
const FFN: usize = 256;
const LAYERS: usize = 1;
const VOCAB: usize = 347;

fn push_string(buf: &mut Vec<u8>, text: &str) {
    buf.extend_from_slice(&(text.len() as u64).to_le_bytes());
    buf.extend_from_slice(text.as_bytes());
}

fn push_kv_string(buf: &mut Vec<u8>, key: &str, value: &str) {
    push_string(buf, key);
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_string(buf, value);
}

fn push_kv_u32(buf: &mut Vec<u8>, key: &str, value: u32) {
    push_string(buf, key);
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&value.to_le_bytes());
}

fn push_kv_f32(buf: &mut Vec<u8>, key: &str, value: f32) {
    push_string(buf, key);
    buf.extend_from_slice(&6u32.to_le_bytes());
    buf.extend_from_slice(&value.to_le_bytes());
}

fn tokenizer_pieces() -> (Vec<String>, Vec<i32>) {
    let mut bytes: Vec<u8> = (33..=126).chain(161..=172).chain(174..=255).collect();
    let mut codes: Vec<u32> = bytes.iter().map(|&b| u32::from(b)).collect();
    let mut next = 256u32;
    for byte in 0..=255u8 {
        if !bytes.contains(&byte) {
            bytes.push(byte);
            codes.push(next);
            next += 1;
        }
    }
    let mut byte_pieces = vec![String::new(); 256];
    for (byte, code) in bytes.into_iter().zip(codes) {
        byte_pieces[byte as usize] = char::from_u32(code).unwrap().to_string();
    }
    let mut pieces = byte_pieces;
    let mut kinds = vec![1i32; 256];
    for id in 256..300usize {
        if id == 299 {
            pieces.push("<|eos|>".to_owned());
            kinds.push(1);
        } else {
            pieces.push(format!("t{id}"));
            kinds.push(1);
        }
    }
    for key in SpecialTokenKey::ALL {
        pieces.push(format!("<|{}|>", key.as_str()));
        kinds.push(3);
    }
    assert_eq!(pieces.len(), VOCAB);
    assert_eq!(kinds.len(), VOCAB);
    (pieces, kinds)
}

fn write_tiny_llama(path: &PathBuf) -> std::io::Result<()> {
    use magnitude_artifacts::gguf::Encoding;
    let mut tensors: Vec<(String, Vec<u64>, f32)> = Vec::new();
    let mut add = |name: &str, shape: &[u64], value: f32| {
        tensors.push((name.to_owned(), shape.to_vec(), value));
    };
    add("token_embd.weight", &[VOCAB as u64, HIDDEN as u64], 0.02);
    add("output_norm.weight", &[HIDDEN as u64], 1.0);
    add("output.weight", &[VOCAB as u64, HIDDEN as u64], 0.02);
    let q_rows = (Q_HEADS * HEAD_DIM) as u64;
    let kv_rows = (KV_HEADS * HEAD_DIM) as u64;
    for layer in 0..LAYERS {
        add(
            &format!("blk.{layer}.attn_norm.weight"),
            &[HIDDEN as u64],
            1.0,
        );
        add(
            &format!("blk.{layer}.attn_q.weight"),
            &[q_rows, HIDDEN as u64],
            0.02,
        );
        add(
            &format!("blk.{layer}.attn_k.weight"),
            &[kv_rows, HIDDEN as u64],
            0.02,
        );
        add(
            &format!("blk.{layer}.attn_v.weight"),
            &[kv_rows, HIDDEN as u64],
            0.02,
        );
        add(
            &format!("blk.{layer}.attn_output.weight"),
            &[HIDDEN as u64, q_rows],
            0.02,
        );
        add(
            &format!("blk.{layer}.ffn_norm.weight"),
            &[HIDDEN as u64],
            1.0,
        );
        add(
            &format!("blk.{layer}.ffn_gate.weight"),
            &[FFN as u64, HIDDEN as u64],
            0.02,
        );
        add(
            &format!("blk.{layer}.ffn_up.weight"),
            &[FFN as u64, HIDDEN as u64],
            0.02,
        );
        add(
            &format!("blk.{layer}.ffn_down.weight"),
            &[HIDDEN as u64, FFN as u64],
            0.02,
        );
    }
    let (pieces, kinds) = tokenizer_pieces();
    let mut header = Vec::new();
    header.extend_from_slice(b"GGUF");
    header.extend_from_slice(&3u32.to_le_bytes());
    header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    header.extend_from_slice(&20u64.to_le_bytes());
    push_kv_string(&mut header, "general.architecture", "llama");
    push_kv_u32(&mut header, "llama.block_count", LAYERS as u32);
    push_kv_u32(&mut header, "llama.embedding_length", HIDDEN as u32);
    push_kv_u32(&mut header, "llama.feed_forward_length", FFN as u32);
    push_kv_u32(&mut header, "llama.attention.head_count", Q_HEADS as u32);
    push_kv_u32(
        &mut header,
        "llama.attention.head_count_kv",
        KV_HEADS as u32,
    );
    push_kv_u32(&mut header, "llama.attention.key_length", HEAD_DIM as u32);
    push_kv_u32(&mut header, "llama.attention.value_length", HEAD_DIM as u32);
    push_kv_u32(&mut header, "llama.context_length", 2048);
    push_kv_u32(&mut header, "llama.vocab_size", VOCAB as u32);
    push_kv_u32(&mut header, "llama.rope.dimension_count", HEAD_DIM as u32);
    push_kv_f32(&mut header, "llama.rope.freq_base", 500_000.0);
    push_kv_f32(&mut header, "llama.attention.layer_norm_rms_epsilon", 1e-5);
    push_kv_string(&mut header, "tokenizer.ggml.model", "gpt2");
    push_kv_string(&mut header, "tokenizer.ggml.pre", "qwen35");
    push_string(&mut header, "tokenizer.ggml.tokens");
    header.extend_from_slice(&9u32.to_le_bytes());
    header.extend_from_slice(&8u32.to_le_bytes());
    header.extend_from_slice(&(VOCAB as u64).to_le_bytes());
    for piece in &pieces {
        push_string(&mut header, piece);
    }
    push_string(&mut header, "tokenizer.ggml.token_type");
    header.extend_from_slice(&9u32.to_le_bytes());
    header.extend_from_slice(&5u32.to_le_bytes());
    header.extend_from_slice(&(VOCAB as u64).to_le_bytes());
    for kind in &kinds {
        header.extend_from_slice(&kind.to_le_bytes());
    }
    push_string(&mut header, "tokenizer.ggml.merges");
    header.extend_from_slice(&9u32.to_le_bytes());
    header.extend_from_slice(&8u32.to_le_bytes());
    header.extend_from_slice(&0u64.to_le_bytes());
    push_kv_u32(&mut header, "tokenizer.ggml.eos_token_id", 299);
    push_kv_string(
        &mut header,
        "tokenizer.chat_template",
        "{{ messages[0].content }}",
    );

    let mut offset = 0u64;
    let mut meta = Vec::new();
    for (name, shape, _) in &tensors {
        push_string(&mut meta, name);
        meta.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for &dim in shape.iter().rev() {
            meta.extend_from_slice(&dim.to_le_bytes());
        }
        meta.extend_from_slice(&(Encoding::F32 as u32).to_le_bytes());
        meta.extend_from_slice(&offset.to_le_bytes());
        let bytes = shape.iter().product::<u64>() * 4;
        offset = (offset + bytes).div_ceil(32) * 32;
    }
    header.extend_from_slice(&meta);
    let aligned = header.len().div_ceil(32) * 32;
    header.resize(aligned, 0);
    let mut writer = BufWriter::new(std::fs::File::create(path)?);
    writer.write_all(&header)?;
    for (_, shape, value) in &tensors {
        let count = shape.iter().product::<u64>() as usize;
        let bytes = value.to_le_bytes();
        let mut buffer = Vec::with_capacity(count * 4);
        for _ in 0..count {
            buffer.extend_from_slice(&bytes);
        }
        writer.write_all(&buffer)?;
        let written = count * 4;
        let rem = written % 32;
        if rem != 0 {
            writer.write_all(&vec![0u8; 32 - rem])?;
        }
    }
    writer.flush()?;
    Ok(())
}

#[test]
fn tiny_model_direct_domain_unit_loop_with_masks_and_features() {
    let dir = std::env::temp_dir().join(format!(
        "magnitude-duplex-runtime-tiny-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("tiny.gguf");
    write_tiny_llama(&model).unwrap();

    let mut config = DuplexRuntimeConfig::new(&model)
        .with_device("cpu".parse::<DeviceRequest>().unwrap())
        .with_context_tokens(128)
        .with_system_prompt("hi");
    config.max_spoken_tokens = 2;
    config.non_spoken_budget_listen = 1;
    config.non_spoken_budget_speak = 1;
    config.listen_speak = ListenSpeakConfig {
        force_listen_count: 1,
        speak_threshold: 1e-6,
        ..config.listen_speak
    };
    let mut runtime = DuplexRuntime::open(config).unwrap();

    let first = runtime.process_unit(None, Vec::new()).unwrap();
    assert!(first.is_listen);
    assert_eq!(first.ls_decision.as_deref(), Some("forced_listen"));
    assert!(first
        .non_spoken_token_ids
        .iter()
        .all(|id| *id < VOCAB as u32));

    let second = runtime.process_unit(None, Vec::new()).unwrap();
    assert!(!second.ls_decision.as_deref().unwrap().contains("forced"));
    assert!(!second.spoken_token_ids.is_empty());
    assert!(second.position_after > first.position_after);
    runtime.close().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}
