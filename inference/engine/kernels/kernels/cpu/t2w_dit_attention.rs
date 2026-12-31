// t2w_dit_attention on CPU (contract in token2wav.seismic): one work item
// per query row, all heads.

#[inline(always)]
fn t2w_dit_attention<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let i = group[0] as usize;
    let (t, h, d, b2, slots, tp, cap) = (
        cx.dim_t() as i32,
        cx.dim_h() as usize,
        cx.dim_d() as usize,
        cx.dim_b2() as i32,
        cx.dim_slots() as i32,
        cx.dim_tp() as i32,
        cx.dim_cap() as i32,
    );
    let geometry = cx.arg_geometry();
    let layer = (cx.arg_layer().clamp(0, 15)) as i32;
    let branch = geometry.get([12]).clamp(0, b2 - 1);
    let step = geometry.get([1]).clamp(0, 4);
    let ring_start = geometry.get([6]).clamp(0, cap - 1);
    let gprev = geometry.get([7]).clamp(0, 302);
    let n_before = geometry.get([8]).clamp(0, 100_000);
    let valid = geometry.get([10]).clamp(0, t);
    let (all_prompt, prefix, prompt_tail) = if n_before <= 100 {
        (302i32, 0i32, 0i32)
    } else {
        (0i32, (302 - n_before).clamp(0, 302), 100i32)
    };
    let prompt_count = all_prompt + prefix + prompt_tail;
    let total = (valid + gprev + prompt_count).min(456) as usize;
    let q = cx.arg_q();
    let k = cx.arg_k();
    let v = cx.arg_v();
    let prompt = cx.arg_prompt();
    for head in 0..h {
        let slot = ((step * 16 + layer) * 8 + head as i32).clamp(0, slots - 1) as usize;
        let mut result_row = [0.0f32; 64];
        for d0 in 0..d {
            result_row[d0] = 0.0;
        }
        if (i as i32) < valid {
            let write_at = ((ring_start + gprev + i as i32).rem_euclid(cap)) as usize;
            {
                let mut out = unsafe {
                    cx.arg_ring()
                        .span_mut([branch as usize, slot, write_at, 0], 2 * d)
                };
                for d0 in 0..d {
                    out.set(d0, k.get([i, head, d0]));
                    out.set(d + d0, v.get([i, head, d0]));
                }
            }
            let key = |j: i32, d0: usize| -> f32 {
                if j < valid {
                    k.get([j.min(t - 1) as usize, head, d0])
                } else if j < valid + gprev {
                    let rp = (ring_start + j - valid).rem_euclid(cap) as usize;
                    cx.arg_ring().get([branch as usize, slot, rp, d0])
                } else {
                    let pk = j - valid - gprev;
                    let frame = if n_before <= 100 {
                        pk.min(tp - 1)
                    } else if pk < prefix {
                        pk.min(tp - 1)
                    } else {
                        (202 + pk - prefix).clamp(0, tp - 1)
                    } as usize;
                    prompt.get([branch as usize, slot, frame, d0])
                }
            };
            let value = |j: i32, d0: usize| -> f32 {
                if j < valid {
                    v.get([j.min(t - 1) as usize, head, d0])
                } else if j < valid + gprev {
                    let rp = (ring_start + j - valid).rem_euclid(cap) as usize;
                    cx.arg_ring().get([branch as usize, slot, rp, d + d0])
                } else {
                    let pk = j - valid - gprev;
                    let frame = if n_before <= 100 {
                        pk.min(tp - 1)
                    } else if pk < prefix {
                        pk.min(tp - 1)
                    } else {
                        (202 + pk - prefix).clamp(0, tp - 1)
                    } as usize;
                    prompt.get([branch as usize, slot, frame, d + d0])
                }
            };
            let mut maximum = f32::NEG_INFINITY;
            for j in 0..total {
                let mut score = 0.0f32;
                for d0 in 0..d {
                    score = q.get([i, head, d0]).mul_add(key(j as i32, d0), score);
                }
                let score = score * 0.125;
                if score > maximum {
                    maximum = score;
                }
            }
            let mut running = 0.0f32;
            let mut acc = [0.0f32; 64];
            for j in 0..total {
                let mut score = 0.0f32;
                for d0 in 0..d {
                    score = q.get([i, head, d0]).mul_add(key(j as i32, d0), score);
                }
                let weight = (score * 0.125 - maximum).exp();
                running += weight;
                for d0 in 0..d {
                    acc[d0] = weight.mul_add(value(j as i32, d0), acc[d0]);
                }
            }
            for d0 in 0..d {
                result_row[d0] = acc[d0] / running;
            }
        }
        let mut out = unsafe { cx.result_0().span_mut([i, head, 0], d) };
        for d0 in 0..d {
            out.set(d0, result_row[d0]);
        }
    }
}
