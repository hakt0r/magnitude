// audio_conv1d on CPU (contract and portable body in audio.seismic). One
// work item per output channel: its weight row `[C, K]` decoded once into
// shared memory, then each of the M output rows sums its non-padding taps in
// channel-then-tap order, adds the bias and publishes the activation.

use lib::vision::vision;

#[inline(always)]
fn audio_conv1d<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    shared: &mut [u8],
) {
    let output = group[0] as usize;
    let (t, c, h, k, m) = (
        cx.dim_t() as usize,
        cx.dim_c() as usize,
        cx.dim_h() as usize,
        cx.dim_k() as usize,
        cx.dim_m() as usize,
    );
    let shared = seismic::cpu::tensor::floats(shared, c * k + h);
    let (w_shared, bias_shared) = shared.split_at_mut(c * k);
    let weight = cx.arg_weight().joined(c);
    weight.decode_row(output, w_shared);
    let bias = vision::decode_vector(&cx.arg_bias(), bias_shared)[output];
    let code = cx.arg_activation();
    let input = cx.arg_input();
    let positions = cx.arg_positions();
    let result = cx.result_0();
    // SAFETY: each work item writes its own output column of every row.
    for row in 0..m {
        let mut sum = 0.0f32;
        for channel in 0..c {
            for tap in 0..k {
                let at = positions.get([row, tap]);
                if at >= 0 && (at as usize) < t {
                    sum = input
                        .get([at as usize, channel])
                        .mul_add(w_shared[channel * k + tap], sum);
                }
            }
        }
        let value = if code == 0 {
            sum + bias
        } else {
            vision::activate(code, sum + bias)
        };
        // SAFETY: each work item writes its own column of the row.
        let mut slot = unsafe { result.span_mut([row, output], 1) };
        slot.set(0, value);
    }
}
