// t2w_upsample_nearest on CPU (contract in token2wav.seismic).

#[inline(always)]
fn t2w_upsample_nearest<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let row = group[0] as usize;
    let (t, c) = (cx.dim_t() as i32, cx.dim_c() as usize);
    let f = cx.arg_factor().max(1);
    let raw = ((row as i32) / f).clamp(0, t - 1) as usize;
    let x = cx.arg_x();
    let mut out = unsafe { cx.result_0().span_mut([row, 0], c) };
    for col in 0..c {
        out.set(col, x.get([raw, col]));
    }
}
