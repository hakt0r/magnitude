// t2w_source_mix on CPU (contract in token2wav.seismic).

#[inline(always)]
fn t2w_source_mix<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], _shared: &mut [u8]) {
    let sample = group[0] as usize;
    let frame = sample / 480;
    let voiced = if cx.arg_f0().get([frame]) > 10.0 { 1.0f32 } else { 0.0f32 };
    let noise_amp = voiced * 0.003 + (1.0 - voiced) * 0.1 / 3.0;
    let mut sum = cx.arg_bias().get([0]);
    let sine = cx.arg_sine();
    let noise = cx.arg_noise();
    let weight = cx.arg_weight();
    for k in 0..9 {
        let wave = sine.get([frame, k]) * 0.1 * voiced + noise_amp * noise.get([sample, k]);
        sum = wave.mul_add(weight.get([0, k]), sum);
    }
    let value = 2.0 / (1.0 + (-2.0 * sum).exp()) - 1.0;
    let mut out = unsafe { cx.result_0().span_mut([sample], 1) };
    out.set(0, value);
}
