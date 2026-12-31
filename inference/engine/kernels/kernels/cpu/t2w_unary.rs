// t2w_unary on CPU (contract in token2wav.seismic): one work item per row,
// applying the coded pointwise activation to its N values.

#[inline(always)]
fn t2w_unary<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], _shared: &mut [u8]) {
    let row = group[0] as usize;
    let n = cx.dim_n() as usize;
    let code = cx.arg_code();
    let alpha = cx.arg_alpha();
    let x = cx.arg_x();
    let mut out = unsafe { cx.result_0().span_mut([row, 0], n) };
    for col in 0..n {
        let a = x.get([row, col]);
        let mut value = a;
        if code == 0 {
            value = a * alpha;
        }
        if code == 1 && a <= 0.0 {
            value = a * alpha;
        }
        if code == 2 && a <= 0.0 {
            value = a.exp() - 1.0;
        }
        if code == 3 {
            let softplus = if a <= 20.0 { (1.0 + a.exp()).ln() } else { a };
            value = a * (2.0 / (1.0 + (-2.0 * softplus).exp()) - 1.0);
        }
        if code == 4 {
            value = a / (1.0 + (-a).exp());
        }
        if code == 5 {
            value = a.exp();
        }
        if code == 6 {
            value = a.sin();
        }
        if code == 7 {
            value = a.cos();
        }
        if code == 8 {
            value = a.abs();
        }
        if code == 9 {
            value = a.clamp(-alpha, alpha);
        }
        if code == 10 {
            value = 2.0 / (1.0 + (-2.0 * a).exp()) - 1.0;
        }
        out.set(col, value);
    }
}
