// audio_linear on CPU (contract and portable body in audio.seismic). One
// work item per output column: its weight row decoded once into shared
// memory, then each input row projected, biased, activated and added to the
// optional F32 residual.

use lib::vision::vision;

#[inline(always)]
fn audio_linear<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    shared: &mut [u8],
) {
    let output = group[0] as usize;
    let (m, k) = (cx.dim_m() as usize, cx.dim_k() as usize);
    let shared = seismic::cpu::tensor::floats(shared, 2 * k);
    let (weights, row_values) = shared.split_at_mut(k);
    cx.arg_weight().decode_row(output, weights);
    let bias = if cx.dim_nb() == 1 {
        let mut value = [0.0f32; 1];
        cx.arg_bias()
            .columns(output..output + 1)
            .1
            .decode_row(0, &mut value);
        value[0]
    } else {
        0.0
    };
    let activation = cx.arg_activation();
    let residual = cx.arg_residual();
    let has_residual = cx.dim_nr() == 1;
    let result = cx.result_0();
    for row in 0..m {
        seismic::cpu::tensor::widen_row::<E::A>(cx.arg_x().row([row, 0]), row_values);
        let mut sum = 0.0f32;
        for (x, w) in row_values.iter().zip(weights.iter()) {
            sum = x.mul_add(*w, sum);
        }
        let mut value = sum + bias;
        if activation != 0 {
            value = vision::activate(activation, value);
        }
        if has_residual {
            value += residual.get([0, row, output]);
        }
        // SAFETY: each work item writes its own output column of every row.
        let mut slot = unsafe { result.span_mut([row, output], 1) };
        slot.set(0, value);
    }
}
