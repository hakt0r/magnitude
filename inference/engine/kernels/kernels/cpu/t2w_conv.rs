// t2w_conv on CPU (contract in token2wav.seismic): one work item per output
// row, computing every output column over its C * K taps.

#[inline(always)]
fn t2w_conv<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], _shared: &mut [u8]) {
    let row = group[0] as usize;
    let (t, c, o) = (cx.dim_t() as i32, cx.dim_c() as usize, cx.dim_o() as usize);
    let (k, pl, pr) = (cx.dim_k() as i32, cx.dim_pl() as i32, cx.dim_pr() as i32);
    let step = cx.arg_stride().max(1);
    let spread = cx.arg_dilation().max(1);
    let x = cx.arg_x();
    let weight = cx.arg_weight();
    let bias = cx.arg_bias();
    let left = cx.arg_left();
    let right = cx.arg_right();
    let mut out = unsafe { cx.result_0().span_mut([row, 0], o) };
    for output in 0..o {
        let mut sum = bias.get([output]);
        for channel in 0..c {
            for tap in 0..k {
                let at = row as i32 * step + tap * spread;
                let value = if pl > 0 && at >= 0 && at < pl {
                    left.get([at.clamp(0, pl - 1) as usize, channel])
                } else if at >= pl && at < pl + t {
                    x.get([(at - pl).clamp(0, t - 1) as usize, channel])
                } else if pr > 0 && at >= pl + t && at < pl + t + pr {
                    right.get([(at - pl - t).clamp(0, pr - 1) as usize, channel])
                } else {
                    0.0
                };
                sum += value * weight.get([output, channel, tap as usize]);
            }
        }
        out.set(output, sum);
    }
}
