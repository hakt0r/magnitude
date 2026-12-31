// t2w_axpy on CPU (contract in token2wav.seismic): one work item per row.

#[inline(always)]
fn t2w_axpy<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], _shared: &mut [u8]) {
    let row = group[0] as usize;
    let n = cx.dim_n() as usize;
    let alpha = cx.arg_alpha();
    let beta = cx.arg_beta();
    let x = cx.arg_x();
    let y = cx.arg_y();
    let mut out = unsafe { cx.result_0().span_mut([row, 0], n) };
    for col in 0..n {
        out.set(col, alpha * x.get([row, col]) + beta * y.get([row, col]));
    }
}
