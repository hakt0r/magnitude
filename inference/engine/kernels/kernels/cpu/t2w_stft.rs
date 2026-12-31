// t2w_stft on CPU (contract in token2wav.seismic): one work item per frame.

#[inline(always)]
fn t2w_stft<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], _shared: &mut [u8]) {
    let frame = group[0] as usize;
    let s = cx.dim_s() as i32;
    let mut out = unsafe { cx.result_0().span_mut([frame, 0], 18) };
    for bin in 0..9 {
        let mut real = 0.0f32;
        let mut imag = 0.0f32;
        for tap in 0..16i32 {
            let p = frame as i32 * 4 + tap - 8;
            let source = if p < 0 {
                -p
            } else if p < s {
                p
            } else {
                2 * s - 2 - p
            };
            let window = 0.5 - 0.5 * (0.39269908f32 * tap as f32).cos();
            let angle = 0.39269908f32 * (bin as i32 * tap) as f32;
            let value = cx.arg_x().get([source as usize]) * window;
            real = value.mul_add(angle.cos(), real);
            imag = (-value).mul_add(angle.sin(), imag);
        }
        out.set(bin, real);
        out.set(9 + bin, imag);
    }
}
