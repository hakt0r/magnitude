// t2w_gated_add on CPU (contract in token2wav.seismic).

#[inline(always)]
fn t2w_gated_add<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], _shared: &mut [u8]) {
    let row = group[0] as usize;
    let c = cx.dim_c() as usize;
    let base = cx.arg_base();
    let delta = cx.arg_delta();
    let gate = cx.arg_gate();
    let mut out = unsafe { cx.result_0().span_mut([row, 0], c) };
    for col in 0..c {
        out.set(col, base.get([row, col]) + gate.get([col]) * delta.get([row, col]));
    }
}
