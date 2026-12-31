// t2w_conformer_attention on CPU (contract in token2wav.seismic): one work
// item per query row, all heads.

#[inline(always)]
fn t2w_conformer_attention<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let i = group[0] as usize;
    let (t, h, d, np, tp, cap, pp) = (
        cx.dim_t() as usize,
        cx.dim_h() as usize,
        cx.dim_d() as usize,
        cx.dim_np() as usize,
        cx.dim_tp() as i32,
        cx.dim_cap() as i32,
        cx.dim_pp() as i32,
    );
    let layer = (cx.arg_layer().clamp(0, np as i32 - 1)) as usize;
    let geometry = cx.arg_geometry();
    let (mut tail_start, mut tail_count, mut valid, use_mel) = (
        geometry.get([2]),
        geometry.get([3]),
        geometry.get([9]),
        cx.arg_use_mel(),
    );
    if use_mel != 0 {
        tail_start = geometry.get([4]);
        tail_count = geometry.get([5]);
        valid = geometry.get([10]);
    }
    let count_tail = tail_count.clamp(0, cap);
    let vvalid = valid.clamp(0, t as i32);
    let ring_start = tail_start.clamp(0, cap - 1);
    let pv = cx.arg_prompt_valid().clamp(0, tp);
    let ktot = (pv + count_tail + vvalid).min(456);
    let smax = (pp + 1) / 2;
    let q = cx.arg_q();
    let k = cx.arg_k();
    let v = cx.arg_v();
    let prompt = cx.arg_prompt();
    let pos = cx.arg_pos();
    let bias_u = cx.arg_bias_u();
    let bias_v = cx.arg_bias_v();
    for head in 0..h {
        let mut result_row = [0.0f32; 64];
        for d0 in 0..d {
            result_row[d0] = 0.0;
        }
        if (i as i32) < vvalid {
            let write_at = ((ring_start + count_tail + i as i32).rem_euclid(cap)) as usize;
            {
                let mut out = unsafe {
                    cx.arg_tail()
                        .span_mut([layer, head, write_at, 0], 2 * d)
                };
                for d0 in 0..d {
                    out.set(d0, k.get([i, head, d0]));
                    out.set(d + d0, v.get([i, head, d0]));
                }
            }
            let mut maximum = f32::NEG_INFINITY;
            for j in 0..ktot as usize {
                let j32 = j as i32;
                let raw = (vvalid - 1 - i as i32 + (smax - ktot) + j32).clamp(0, pp - 1) as usize;
                let mut ac = 0.0f32;
                let mut bc = 0.0f32;
                for d0 in 0..d {
                    let qd = q.get([i, head, d0]);
                    bc = (qd + bias_v.get([head, d0])).mul_add(pos.get([raw, head, d0]), bc);
                    let kv = if j32 < pv {
                        prompt.get([layer, head, j32.clamp(0, tp - 1) as usize, d0])
                    } else if j32 < pv + count_tail {
                        let ti = (ring_start + j32 - pv).rem_euclid(cap) as usize;
                        cx.arg_tail().get([layer, head, ti, d0])
                    } else {
                        let ni = (j32 - pv - count_tail).clamp(0, t as i32 - 1) as usize;
                        k.get([ni, head, d0])
                    };
                    ac = (qd + bias_u.get([head, d0])).mul_add(kv, ac);
                }
                let score = (ac + bc) * 0.125;
                if score > maximum {
                    maximum = score;
                }
            }
            let mut total = 0.0f32;
            let mut acc = [0.0f32; 64];
            for j in 0..ktot as usize {
                let j32 = j as i32;
                let raw = (vvalid - 1 - i as i32 + (smax - ktot) + j32).clamp(0, pp - 1) as usize;
                let mut ac = 0.0f32;
                let mut bc = 0.0f32;
                for d0 in 0..d {
                    let qd = q.get([i, head, d0]);
                    bc = (qd + bias_v.get([head, d0])).mul_add(pos.get([raw, head, d0]), bc);
                    let kv = if j32 < pv {
                        prompt.get([layer, head, j32.clamp(0, tp - 1) as usize, d0])
                    } else if j32 < pv + count_tail {
                        let ti = (ring_start + j32 - pv).rem_euclid(cap) as usize;
                        cx.arg_tail().get([layer, head, ti, d0])
                    } else {
                        let ni = (j32 - pv - count_tail).clamp(0, t as i32 - 1) as usize;
                        k.get([ni, head, d0])
                    };
                    ac = (qd + bias_u.get([head, d0])).mul_add(kv, ac);
                }
                let weight = ((ac + bc) * 0.125 - maximum).exp();
                total += weight;
                for d0 in 0..d {
                    let vv = if j32 < pv {
                        prompt.get([layer, head, j32.clamp(0, tp - 1) as usize, d + d0])
                    } else if j32 < pv + count_tail {
                        let ti = (ring_start + j32 - pv).rem_euclid(cap) as usize;
                        cx.arg_tail().get([layer, head, ti, d + d0])
                    } else {
                        let ni = (j32 - pv - count_tail).clamp(0, t as i32 - 1) as usize;
                        v.get([ni, head, d0])
                    };
                    acc[d0] = weight.mul_add(vv, acc[d0]);
                }
            }
            for d0 in 0..d {
                result_row[d0] = acc[d0] / total;
            }
        }
        let mut out = unsafe { cx.result_0().span_mut([i, head, 0], d) };
        for d0 in 0..d {
            out.set(d0, result_row[d0]);
        }
    }
}
