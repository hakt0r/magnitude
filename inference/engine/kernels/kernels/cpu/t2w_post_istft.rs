// t2w_post_istft on CPU (contract in token2wav.seismic).

#[inline(always)]
fn t2w_post_istft<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let q = group[0] as i32;
    let full = cx.dim_f() as i32;
    let valid = cx.arg_geometry().get([cx.arg_valid_slot() as usize]);
    let frames = valid.clamp(2, full);
    let samples = 4 * (frames - 1);
    if q >= samples {
        let mut out = unsafe { cx.result_0().span_mut([q as usize], 1) };
        out.set(0, 0.0);
        return;
    }
    let b = q + 8;
    let first = if b >= 15 { (b - 12) / 4 } else { 0 };
    let last = (b / 4).min(frames - 1);
    let mut acc = 0.0f32;
    let mut envelope = 0.0f32;
    for offset in 0..4 {
        let frame = first + offset;
        if frame <= last && frame < frames {
            let n = b - 4 * frame;
            let window = 0.5 - 0.5 * (0.39269908f32 * n as f32).cos();
            let mut sum = 0.0f32;
            for bin in 0..9usize {
                let magnitude = cx.arg_post().get([frame as usize, bin]).exp().min(100.0);
                let phase = cx.arg_post().get([frame as usize, 9 + bin]).sin();
                let real = magnitude * phase.cos();
                let imag = magnitude * phase.sin();
                let angle = 0.39269908f32 * (bin as i32 * n) as f32;
                if bin == 0 {
                    sum += real;
                }
                if bin == 8 {
                    let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
                    sum += real * sign;
                }
                if bin >= 1 && bin < 8 {
                    sum += 2.0 * (real * angle.cos() - imag * angle.sin());
                }
            }
            acc = (sum * 0.0625).mul_add(window, acc);
            envelope = window.mul_add(window, envelope);
        }
    }
    let mut value = acc;
    if envelope > 1.0e-8 {
        value = acc / envelope;
    }
    let clamped = value.clamp(-0.99, 0.99);
    let mut out = unsafe { cx.result_0().span_mut([q as usize], 1) };
    out.set(0, clamped);
}
