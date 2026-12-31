// t2w_time_embed on CPU (contract in token2wav.seismic).

#[inline(always)]
fn t2w_time_embed<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    _group: [u64; 3],
    _shared: &mut [u8],
) {
    const D: usize = 256;
    let scaled = cx.arg_state().get([0]) * 1000.0f32;
    let mut out = unsafe { cx.result_0().span_mut([0], D) };
    for i in 0..D {
        let pair = if i < 128 { i } else { i - 128 };
        let freq = ((pair as f32) * -9.2103405f32 / 128.0f32).exp();
        let angle = scaled * freq;
        if i < 128 {
            out.set(i, angle.cos());
        } else {
            out.set(i, angle.sin());
        }
    }
}
