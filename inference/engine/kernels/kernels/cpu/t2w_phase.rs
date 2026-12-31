// t2w_phase on CPU (contract in token2wav.seismic): one work item per
// harmonic, accumulating its fractional oscillator phase across the frames.

#[inline(always)]
fn t2w_phase<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], _shared: &mut [u8]) {
    let k = group[0] as usize;
    let t = cx.dim_t() as usize;
    let harmonic = (k + 1) as f32;
    let start = cx.arg_phase().get([k, 0]);
    let mut running = 0.0f32;
    let mut last = start;
    for frame in 0..t {
        let raw = (cx.arg_f0().get([frame]) * harmonic) / 24000.0;
        let inc = raw - (raw as i32) as f32;
        running += inc;
        let cycles = running * 480.0 + start;
        let frac = cycles - (cycles as i32) as f32;
        let mut slot = unsafe { cx.result_0().span_mut([frame, k], 1) };
        slot.set(0, (frac * 6.2831855f32).sin());
        last = cycles;
    }
    let final_phase = last - (last as i32) as f32;
    let mut next = unsafe { cx.result_1().row_mut([k, 0]) };
    next.set(0, final_phase);
    next.set(1, 0.0);
}
