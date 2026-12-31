// tts_rope on CPU (contract and portable body in tts.seismic): one work item
// per head, each rotating its P pairs at the row's position.

use lib::core::activation;

#[inline(always)]
fn tts_rope<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], shared: &mut [u8]) {
    let head = group[0] as usize;
    let width = cx.dim_w() as usize;
    let pairs = width / 2;
    let position = cx.arg_positions().get([0]) as f32;
    let log_base = cx.arg_log_base();
    let shared = seismic::cpu::tensor::floats(shared, 2 * width);
    let (values, rotated) = shared.split_at_mut(width);
    activation::widen::<E::A>(cx.arg_x().row([head, 0]), values);
    for pair in 0..pairs {
        let angle = position * (-log_base * (2 * pair) as f32 / width as f32).exp();
        let (sine, cosine) = angle.sin_cos();
        let (first, second) = (values[2 * pair], values[2 * pair + 1]);
        rotated[2 * pair] = first * cosine - second * sine;
        rotated[2 * pair + 1] = second * cosine + first * sine;
    }
    // SAFETY: each work item writes its own head row.
    activation::store::<E::A>(rotated, unsafe { cx.result_0().row_mut([head, 0]) });
}
