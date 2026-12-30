// tts_condition_add on CPU (contract and portable body in tts.seismic): one
// work item per condition row, adding its normalized projected row to the
// token embedding when the row is spoken.

#[inline(always)]
fn tts_condition_add<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], shared: &mut [u8]) {
    let row = group[0] as usize;
    let width = cx.dim_d() as usize;
    let spoken = cx.arg_spoken().get([row]) != 0;
    let projected = cx.arg_projected().row([row, 0]);
    let shared = seismic::cpu::tensor::floats(shared, width);
    cx.arg_embeds().decode_row(row, shared);
    let mut norm = 1.0f32;
    if spoken {
        let squares = projected.iter().fold(0.0f32, |sum, value| sum + value * value);
        norm = squares.sqrt().max(cx.arg_epsilon());
    }
    let result = cx.result_0();
    // SAFETY: each work item writes its own row.
    unsafe { result.row_mut([row, 0]) }.compute(|out| {
        for ((target, base), projected) in out.iter_mut().zip(shared.iter()).zip(projected) {
            *target = if spoken {
                *base + *projected / norm
            } else {
                *base
            };
        }
    });
}
