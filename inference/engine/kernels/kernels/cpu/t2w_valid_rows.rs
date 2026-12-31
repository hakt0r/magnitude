// t2w_valid_rows on CPU (contract in token2wav.seismic).

#[inline(always)]
fn t2w_valid_rows<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let row = group[0] as i32;
    let c = cx.dim_c() as usize;
    let valid = cx.arg_geometry().get([cx.arg_valid_slot() as usize]);
    let x = cx.arg_x();
    let mut out = unsafe { cx.result_0().span_mut([row as usize, 0], c) };
    for col in 0..c {
        let mut value = 0.0f32;
        if row < valid {
            value = x.get([row as usize, col]);
        }
        out.set(col, value);
    }
}
