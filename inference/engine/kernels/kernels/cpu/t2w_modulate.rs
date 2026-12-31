// t2w_modulate on CPU (contract in token2wav.seismic).

#[inline(always)]
fn t2w_modulate<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], _shared: &mut [u8]) {
    let row = group[0] as usize;
    let c = cx.dim_c() as usize;
    let x = cx.arg_x();
    let shift = cx.arg_shift();
    let scale = cx.arg_scale();
    let mut out = unsafe { cx.result_0().span_mut([row, 0], c) };
    for col in 0..c {
        out.set(col, x.get([row, col]) * (1.0 + scale.get([col])) + shift.get([col]));
    }
}
