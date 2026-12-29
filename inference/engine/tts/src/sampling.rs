use crate::AUDIO_EOS;

#[derive(Clone, Debug)]
pub struct SamplingParams {
    pub greedy: bool,
    pub temperature: f32,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub min_p: Option<f32>,
    pub min_tokens_to_keep: usize,
    pub repetition_penalty: f32,
    pub repetition_window: usize,
    pub min_new_tokens: usize,
    pub force_no_stop: bool,
    pub max_new_token: usize,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            greedy: true,
            temperature: 0.8,
            top_p: Some(0.85),
            top_k: Some(25),
            min_p: Some(0.01),
            min_tokens_to_keep: 3,
            repetition_penalty: 1.05,
            repetition_window: 16,
            min_new_tokens: 0,
            force_no_stop: false,
            max_new_token: 26,
            seed: 0,
        }
    }
}

impl SamplingParams {
    /// Duplex defaults: `gen_logits(num_code, repetition_penalty)` in
    /// `utils.ensure_tts_sampling_objects` (top_p 0.7, top_k 20, no min_p).
    pub fn duplex() -> Self {
        Self {
            greedy: false,
            top_p: Some(0.7),
            top_k: Some(20),
            min_p: None,
            ..Self::default()
        }
    }
}

pub(crate) struct Rng {
    state: u64,
}

impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / 16_777_216.0
    }
}

pub(crate) fn select_token(
    logits: &mut [f32],
    generated: &[u16],
    step: usize,
    params: &SamplingParams,
    rng: &mut Rng,
) -> usize {
    apply_repetition_penalty(
        logits,
        generated,
        params.repetition_penalty,
        params.repetition_window,
    );
    mask_eos(logits, step, params);
    if params.greedy {
        return argmax(logits);
    }
    let temperature = params.temperature.max(1e-6);
    for value in logits.iter_mut() {
        *value /= temperature;
    }
    apply_warper(logits, params);
    sample(logits, rng)
}

pub(crate) fn apply_repetition_penalty(
    logits: &mut [f32],
    generated: &[u16],
    penalty: f32,
    window: usize,
) {
    if penalty == 1.0 || generated.is_empty() || window == 0 {
        return;
    }
    let recent = if generated.len() > window {
        &generated[generated.len() - window..]
    } else {
        generated
    };
    let mut counts = vec![0u32; logits.len()];
    for &token in recent {
        let index = token as usize;
        if index < counts.len() {
            counts[index] += 1;
        }
    }
    for (index, &count) in counts.iter().enumerate() {
        if count == 0 {
            continue;
        }
        let alpha = penalty.powf(count as f32);
        let value = logits[index];
        logits[index] = if value < 0.0 {
            value * alpha
        } else {
            value / alpha
        };
    }
}

fn mask_eos(logits: &mut [f32], step: usize, params: &SamplingParams) {
    if params.force_no_stop || step < params.min_new_tokens {
        if let Some(slot) = logits.get_mut(AUDIO_EOS as usize) {
            *slot = f32::NEG_INFINITY;
        }
    }
}

fn argmax(logits: &[f32]) -> usize {
    let mut best_index = 0usize;
    let mut best = f32::NEG_INFINITY;
    for (index, &value) in logits.iter().enumerate() {
        if value > best {
            best = value;
            best_index = index;
        }
    }
    best_index
}

fn apply_warper(logits: &mut [f32], params: &SamplingParams) {
    if let Some(top_k) = params.top_k {
        if top_k > 0 {
            top_k_filter(logits, top_k);
        }
    }
    if let Some(min_p) = params.min_p {
        if min_p > 0.0 {
            min_p_filter(logits, min_p);
        }
    }
    if let Some(top_p) = params.top_p {
        if top_p < 1.0 {
            top_p_filter(logits, top_p, params.min_tokens_to_keep);
        }
    }
}

fn top_k_filter(logits: &mut [f32], top_k: usize) {
    if top_k == 0 || top_k >= logits.len() {
        return;
    }
    let mut sorted = logits.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let threshold = sorted[top_k - 1];
    for value in logits.iter_mut() {
        if *value < threshold {
            *value = f32::NEG_INFINITY;
        }
    }
}

fn min_p_filter(logits: &mut [f32], min_p: f32) {
    let probs = softmax(logits);
    let max_prob = probs.iter().copied().fold(0.0f32, f32::max);
    if max_prob <= 0.0 {
        return;
    }
    let threshold = min_p * max_prob;
    for (index, &prob) in probs.iter().enumerate() {
        if prob < threshold {
            logits[index] = f32::NEG_INFINITY;
        }
    }
}

fn top_p_filter(logits: &mut [f32], top_p: f32, min_tokens_to_keep: usize) {
    let count = logits.len();
    if count == 0 {
        return;
    }
    let mut indices: Vec<usize> = (0..count).collect();
    indices.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    let max = logits[indices[0]];
    if !max.is_finite() {
        return;
    }
    let mut exps = Vec::with_capacity(count);
    let mut sum = 0.0f32;
    for &index in &indices {
        let value = logits[index];
        let exp = if value.is_finite() {
            (value - max).exp()
        } else {
            0.0
        };
        exps.push(exp);
        sum += exp;
    }
    if sum <= 0.0 {
        return;
    }
    let inv = 1.0 / sum;
    let keep = min_tokens_to_keep.max(1).min(count);
    let mut cumulative = 0.0f32;
    for (position, &index) in indices.iter().enumerate() {
        cumulative += exps[position] * inv;
        if position < keep {
            continue;
        }
        if cumulative > top_p {
            logits[index] = f32::NEG_INFINITY;
        }
    }
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let mut max = f32::NEG_INFINITY;
    for &value in logits {
        if value > max {
            max = value;
        }
    }
    if max == f32::NEG_INFINITY {
        return vec![0.0f32; logits.len()];
    }
    let mut exps = Vec::with_capacity(logits.len());
    let mut sum = 0.0f32;
    for &value in logits {
        let exp = if value.is_finite() {
            (value - max).exp()
        } else {
            0.0
        };
        exps.push(exp);
        sum += exp;
    }
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for value in exps.iter_mut() {
        *value *= inv;
    }
    exps
}

fn sample(logits: &[f32], rng: &mut Rng) -> usize {
    let probs = softmax(logits);
    let target = rng.next_unit();
    let mut cumulative = 0.0f32;
    let mut last = 0usize;
    for (index, &prob) in probs.iter().enumerate() {
        if prob > 0.0 {
            last = index;
        }
        cumulative += prob;
        if target < cumulative {
            return index;
        }
    }
    last
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repetition_penalty_uses_frequency_and_sign() {
        let mut logits = vec![2.0, -2.0, 0.0, 5.0];
        apply_repetition_penalty(&mut logits, &[0, 0, 1], 1.05, 16);
        let alpha0 = 1.05f32.powf(2.0);
        let alpha1 = 1.05f32;
        assert!((logits[0] - 2.0 / alpha0).abs() < 1e-5);
        assert!((logits[1] - (-2.0 * alpha1)).abs() < 1e-5);
        assert_eq!(logits[2], 0.0);
        assert_eq!(logits[3], 5.0);
    }

    #[test]
    fn repetition_penalty_respects_window() {
        let mut logits = vec![1.0, 2.0, 3.0];
        apply_repetition_penalty(&mut logits, &[0, 1, 2], 1.05, 2);
        assert_eq!(logits[0], 1.0);
        assert!((logits[1] - 2.0 / 1.05).abs() < 1e-5);
        assert!((logits[2] - 3.0 / 1.05).abs() < 1e-5);
    }

    #[test]
    fn top_k_masks_below_threshold() {
        let mut logits = vec![3.0, 2.0, 1.0, 0.0];
        top_k_filter(&mut logits, 2);
        assert_eq!(logits[0], 3.0);
        assert_eq!(logits[1], 2.0);
        assert_eq!(logits[2], f32::NEG_INFINITY);
        assert_eq!(logits[3], f32::NEG_INFINITY);
    }

    #[test]
    fn min_p_masks_low_probability_tails() {
        let mut logits = vec![10.0, 0.0, 0.0];
        min_p_filter(&mut logits, 0.01);
        assert_eq!(logits[0], 10.0);
        assert_eq!(logits[1], f32::NEG_INFINITY);
        assert_eq!(logits[2], f32::NEG_INFINITY);
    }

    #[test]
    fn top_p_keeps_min_tokens() {
        let mut logits = vec![0.0, 0.0, 0.0, 0.0];
        top_p_filter(&mut logits, 0.5, 3);
        assert_eq!(logits[0], 0.0);
        assert_eq!(logits[1], 0.0);
        assert_eq!(logits[2], 0.0);
        assert_eq!(logits[3], f32::NEG_INFINITY);
    }

    #[test]
    fn eos_mask_applies_min_new_tokens_and_force_no_stop() {
        let params = SamplingParams {
            min_new_tokens: 2,
            ..SamplingParams::default()
        };
        let mut logits = vec![0.0; AUDIO_EOS as usize + 1];
        mask_eos(&mut logits, 1, &params);
        assert_eq!(logits[AUDIO_EOS as usize], f32::NEG_INFINITY);
        let mut logits = vec![0.0; AUDIO_EOS as usize + 1];
        mask_eos(&mut logits, 2, &params);
        assert_eq!(logits[AUDIO_EOS as usize], 0.0);
        let forced = SamplingParams {
            force_no_stop: true,
            ..SamplingParams::default()
        };
        let mut logits = vec![0.0; AUDIO_EOS as usize + 1];
        mask_eos(&mut logits, 99, &forced);
        assert_eq!(logits[AUDIO_EOS as usize], f32::NEG_INFINITY);
    }

    #[test]
    fn greedy_selects_argmax() {
        let params = SamplingParams::default();
        let mut logits = vec![0.0, 5.0, 1.0, 5.0];
        let token = select_token(&mut logits, &[], 0, &params, &mut Rng::new(0));
        assert_eq!(token, 1);
    }

    #[test]
    fn sampling_is_deterministic_for_seed() {
        let params = SamplingParams {
            greedy: false,
            top_p: None,
            top_k: None,
            min_p: None,
            ..SamplingParams::default()
        };
        let logits = vec![0.1, 0.2, 0.3, 0.4];
        let tokens: Vec<usize> = (0..4)
            .map(|_| {
                let mut copy = logits.clone();
                select_token(&mut copy, &[], 0, &params, &mut Rng::new(42))
            })
            .collect();
        assert_eq!(tokens[0], tokens[1]);
        assert_eq!(tokens[1], tokens[2]);
        assert_eq!(tokens[2], tokens[3]);
        let mut logits = vec![0.1, 0.2, 0.3, 0.4];
        let token = select_token(&mut logits, &[], 0, &params, &mut Rng::new(42));
        assert!(token < 4);
    }
}
