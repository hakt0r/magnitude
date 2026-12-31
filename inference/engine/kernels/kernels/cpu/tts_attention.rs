// tts_attention on CPU (contract and portable body in tts.seismic): one work
// item per head, appending its fresh key and value at `position` and attending
// the causal history through that row.

use lib::core::activation;

#[inline(always)]
fn tts_attention<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], shared: &mut [u8]) {
    let head = group[0] as usize;
    let (width, tokens) = (cx.dim_w() as usize, cx.dim_t() as usize);
    let at = cx.arg_positions().get([0]) as usize;
    let log = at + 1;
    let scale = cx.arg_scale();
    let shared = seismic::cpu::tensor::floats(shared, tokens + 5 * width);
    let (scores, rest) = shared.split_at_mut(tokens);
    let (query, rest) = rest.split_at_mut(width);
    let (key, rest) = rest.split_at_mut(width);
    let (value, rest) = rest.split_at_mut(width);
    let (accumulated, history) = rest.split_at_mut(width);
    activation::widen::<E::A>(cx.arg_query().row([head, 0]), query);
    activation::widen::<E::A>(cx.arg_key().row([head, 0]), key);
    activation::widen::<E::A>(cx.arg_value().row([head, 0]), value);
    // SAFETY: each work item writes its own head row at the current position.
    unsafe {
        activation::store::<E::A>(key, cx.arg_key_history().row_mut([at, head, 0]));
        activation::store::<E::A>(value, cx.arg_value_history().row_mut([at, head, 0]));
    }
    let mut maximum = f32::NEG_INFINITY;
    for token in 0..log {
        let mut dot = 0.0f32;
        if token == at {
            for (q, k) in query.iter().zip(key.iter()) {
                dot = q.mul_add(*k, dot);
            }
        } else {
            activation::widen::<E::A>(cx.arg_key_history().row([token, head, 0]), history);
            for (q, k) in query.iter().zip(history.iter()) {
                dot = q.mul_add(*k, dot);
            }
        }
        scores[token] = dot * scale;
        maximum = maximum.max(scores[token]);
    }
    accumulated.fill(0.0);
    let mut total = 0.0f32;
    for token in 0..log {
        let weight = (scores[token] - maximum).exp();
        total += weight;
        if token == at {
            for (acc, v) in accumulated.iter_mut().zip(value.iter()) {
                *acc = weight.mul_add(*v, *acc);
            }
        } else {
            activation::widen::<E::A>(cx.arg_value_history().row([token, head, 0]), history);
            for (acc, v) in accumulated.iter_mut().zip(history.iter()) {
                *acc = weight.mul_add(*v, *acc);
            }
        }
    }
    for acc in accumulated.iter_mut() {
        *acc /= total;
    }
    // SAFETY: each work item writes its own head row.
    activation::store::<E::A>(accumulated, unsafe { cx.result_0().row_mut([head, 0]) });
}
