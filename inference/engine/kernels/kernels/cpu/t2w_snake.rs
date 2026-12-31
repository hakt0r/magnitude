// t2w_snake on CPU (contract in token2wav.seismic): one work item per row.

#[inline(always)]
fn t2w_snake<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], _shared: &mut [u8]) {
    let row = group[0] as usize;
    let c = cx.dim_c() as usize;
    let x = cx.arg_x();
    let alpha = cx.arg_alpha();
    let mut out = unsafe { cx.result_0().span_mut([row, 0], c) };
    for col in 0..c {
        let v = x.get([row, col]);
        let a = alpha.get([col]);
        let s = (v * a).sin();
        out.set(col, v + s * s / (a + 1.0e-9));
    }
}
