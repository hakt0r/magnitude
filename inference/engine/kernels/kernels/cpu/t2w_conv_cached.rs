// t2w_conv_cached on CPU (contract in token2wav.seismic): one work item per
// row over the left-causal ping-pong cache.

#[inline(always)]
fn t2w_conv_cached<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let row = group[0] as i32;
    let (c, o) = (cx.dim_c() as usize, cx.dim_o() as usize);
    let (k, p) = (cx.dim_k() as i32, cx.dim_p() as i32);
    let parity = cx.arg_geometry().get([0]).clamp(0, 1) as usize;
    let step = cx.arg_geometry().get([1]).clamp(0, cx.dim_ns() as i32 - 1) as usize;
    let branch = cx.arg_geometry().get([12]).clamp(0, cx.dim_nb() as i32 - 1) as usize;
    let layer = cx.arg_layer().clamp(0, cx.dim_nl() as i32 - 1) as usize;
    let spread = cx.arg_dilation().max(1);
    let x = cx.arg_x();
    let weight = cx.arg_weight();
    let bias = cx.arg_bias();
    let cache = cx.arg_cache();
    let mut out = unsafe { cx.result_0().span_mut([row as usize, 0], o) };
    for output in 0..o {
        let mut sum = bias.get([output]);
        for channel in 0..c {
            for tap in 0..k {
                let at = row + tap * spread;
                let value = if at >= 0 && at < p {
                    cache.get([
                        branch,
                        step,
                        layer,
                        parity,
                        at.clamp(0, p - 1) as usize,
                        channel,
                    ])
                } else {
                    x.get([(at - p).clamp(0, cx.dim_t() as i32 - 1) as usize, channel])
                };
                sum += value * weight.get([output, channel, tap as usize]);
            }
        }
        out.set(output, sum);
    }
}
