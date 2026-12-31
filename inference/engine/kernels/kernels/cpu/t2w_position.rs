// t2w_position on CPU (contract in token2wav.seismic): one work item per row.

#[inline(always)]
fn t2w_position<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let row = group[0] as usize;
    let (s, d) = (cx.dim_s() as i32, cx.dim_d() as usize);
    let start = 5000 - s;
    let global = start + row as i32;
    let signed = if global < 5000 {
        (4999 - global) as f32
    } else {
        -((global - 4999) as f32)
    };
    let factor = -0.017988946f32;
    let mut out = unsafe { cx.result_0().span_mut([row, 0], d) };
    for half in 0..d / 2 {
        let angle = signed * ((2 * half) as f32 * factor).exp();
        out.set(2 * half, angle.sin());
        out.set(2 * half + 1, angle.cos());
    }
}
