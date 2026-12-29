pub(crate) struct Rope {
    inv_freq: Vec<f32>,
}

impl Rope {
    pub(crate) fn new(head_dim: usize, theta: f32) -> Self {
        let half = head_dim / 2;
        let mut inv_freq = Vec::with_capacity(half);
        for i in 0..half {
            let exponent = (2 * i) as f32 / head_dim as f32;
            inv_freq.push(1.0 / theta.powf(exponent));
        }
        Self { inv_freq }
    }

    pub(crate) fn apply(&self, x: &mut [f32], heads: usize, head_dim: usize, position: usize) {
        let half = head_dim / 2;
        let pos = position as f32;
        let cos: Vec<f32> = self.inv_freq.iter().map(|f| (pos * *f).cos()).collect();
        let sin: Vec<f32> = self.inv_freq.iter().map(|f| (pos * *f).sin()).collect();
        for h in 0..heads {
            let base = h * head_dim;
            for i in 0..half {
                let a = x[base + i];
                let b = x[base + half + i];
                let c = cos[i];
                let s = sin[i];
                x[base + i] = a * c - b * s;
                x[base + half + i] = b * c + a * s;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() <= 1e-5, "{a} vs {e}");
        }
    }

    #[test]
    fn position_zero_is_identity() {
        let rope = Rope::new(4, 10000.0);
        let mut x = vec![1.0, 2.0, 3.0, 4.0];
        rope.apply(&mut x, 1, 4, 0);
        assert_close(&x, &[1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn rotates_half_split_pairs_at_position_one() {
        let rope = Rope::new(4, 10000.0);
        let mut x = vec![1.0, 2.0, 3.0, 4.0];
        rope.apply(&mut x, 1, 4, 1);
        let c0 = 1.0f32.cos();
        let s0 = 1.0f32.sin();
        let f1 = 10000.0f32.powf(-0.5);
        let c1 = f1.cos();
        let s1 = f1.sin();
        let expected = [
            1.0 * c0 - 3.0 * s0,
            2.0 * c1 - 4.0 * s1,
            3.0 * c0 + 1.0 * s0,
            4.0 * c1 + 2.0 * s1,
        ];
        assert_close(&x, &expected);
    }

    #[test]
    fn applies_same_rotation_to_each_head() {
        let rope = Rope::new(4, 10000.0);
        let mut x = vec![1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0];
        rope.apply(&mut x, 2, 4, 1);
        assert_close(&x[0..4], &x[4..8]);
    }
}
