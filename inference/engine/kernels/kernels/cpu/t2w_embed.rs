// t2w_embed on CPU (contract in token2wav.seismic).

#[inline(always)]
fn t2w_embed<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], _shared: &mut [u8]) {
    let row = group[0] as usize;
    let d = cx.dim_d() as usize;
    let v = cx.dim_v() as i32;
    let token = cx.arg_tokens().get([row, 0]).clamp(0, v - 1) as usize;
    let table = cx.arg_table();
    let mut out = unsafe { cx.result_0().span_mut([row, 0], d) };
    for col in 0..d {
        out.set(col, table.get([token, col]));
    }
}
