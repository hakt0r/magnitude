// t2w_l2_normalize on CPU (contract in token2wav.seismic).

#[inline(always)]
fn t2w_l2_normalize<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], _shared: &mut [u8]) {
    let row = group[0] as usize;
    let d = cx.dim_d() as usize;
    let x = cx.arg_x();
    let epsilon = cx.arg_epsilon();
    let mut squares = 0.0f32;
    for col in 0..d {
        let v = x.get([row, col]);
        squares += v * v;
    }
    let inverse = 1.0 / squares.sqrt().max(epsilon);
    let mut out = unsafe { cx.result_0().span_mut([row, 0], d) };
    for col in 0..d {
        out.set(col, x.get([row, col]) * inverse);
    }
}
