// t2w_reflection_prefix on CPU (contract in token2wav.seismic).

#[inline(always)]
fn t2w_reflection_prefix<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let row = group[0] as usize;
    let c = cx.dim_c() as usize;
    let x = cx.arg_x();
    let mut out = unsafe { cx.result_0().span_mut([row, 0], c) };
    let source = if row == 0 { 1 } else { row - 1 };
    for col in 0..c {
        out.set(col, x.get([source, col]));
    }
}
