// t2w_cache_write on CPU (contract in token2wav.seismic).

#[inline(always)]
fn t2w_cache_write<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let p = group[0] as usize;
    let (t, c) = (cx.dim_t() as i32, cx.dim_c() as usize);
    let parity = cx.arg_geometry().get([0]);
    let step = cx.arg_geometry().get([1]) as usize;
    let branch = cx.arg_geometry().get([12]) as usize;
    let valid = cx.arg_geometry().get([cx.arg_valid_slot() as usize]);
    let layer = cx.arg_layer() as usize;
    let target = 1 - parity;
    let source = valid - cx.dim_p() as i32 + p as i32;
    let value = |col: usize| {
        if source >= 0 && source < t {
            cx.arg_x().get([source as usize, col])
        } else {
            0.0
        }
    };
    let mut row = unsafe { cx.arg_cache().row_mut([branch, step, layer, target as usize, p, 0]) };
    for col in 0..c {
        row.set(col, value(col));
    }
}
