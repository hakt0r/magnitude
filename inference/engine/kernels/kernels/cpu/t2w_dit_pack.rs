// t2w_dit_pack on CPU (contract in token2wav.seismic).

#[inline(always)]
fn t2w_dit_pack<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], _shared: &mut [u8]) {
    let row = group[0] as usize;
    let c = cx.dim_c() as usize;
    let x = cx.arg_x();
    let mu = cx.arg_mu();
    let spks = cx.arg_spks();
    let cond = cx.arg_cond();
    let mut out = unsafe { cx.result_0().span_mut([row, 0], 4 * c) };
    for col in 0..c {
        out.set(col, x.get([row, col]));
        out.set(c + col, mu.get([row, col]));
        out.set(2 * c + col, spks.get([col]));
        out.set(3 * c + col, cond.get([row, col]));
    }
}
