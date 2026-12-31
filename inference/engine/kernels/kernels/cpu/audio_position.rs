// audio_position on CPU (contract and portable body in audio.seismic): one
// work item per row, the row plus its learned position-table row.

#[inline(always)]
fn audio_position<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    shared: &mut [u8],
) {
    let row = group[0] as usize;
    let h = cx.dim_h() as usize;
    let index = cx.arg_indices().get([row]) as usize;
    let shared = seismic::cpu::tensor::floats(shared, 2 * h);
    let (position, summed) = shared.split_at_mut(h);
    cx.arg_table().decode_row(index, position);
    let source = cx.arg_source().row([row, 0]);
    for ((target, &a), &b) in summed.iter_mut().zip(source.iter()).zip(position.iter()) {
        *target = a + b;
    }
    // SAFETY: each work item writes its own row.
    let mut out = unsafe { cx.result_0().span_mut([row, 0], h) };
    for (target, value) in out.iter_mut().zip(summed.iter()) {
        target.set(*value);
    }
}
