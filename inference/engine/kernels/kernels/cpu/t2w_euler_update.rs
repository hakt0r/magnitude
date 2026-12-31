// t2w_euler_update on CPU (contract in token2wav.seismic).

#[inline(always)]
fn t2w_euler_update<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let row = group[0] as usize;
    let c = cx.dim_c() as usize;
    let dt = cx.arg_state().get([1]);
    let cfg = cx.arg_cfg();
    let x = cx.arg_x();
    let first = cx.arg_first();
    let second = cx.arg_second();
    let mut out = unsafe { cx.result_0().span_mut([row, 0], c) };
    for col in 0..c {
        let delta = (1.0 + cfg) * first.get([row, col]) - cfg * second.get([row, col]);
        out.set(col, dt.mul_add(delta, x.get([row, col])));
    }
}
