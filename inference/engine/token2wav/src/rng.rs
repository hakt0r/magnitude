/// PyTorch CPU RNG compatibility (`at::mt19937_engine`, uniform float low-24-bit
/// transform, and `normal_fill` Box-Muller blocks of 16).
pub struct Mt19937 {
    state: [u32; 624],
    index: usize,
    left: usize,
}

impl Mt19937 {
    pub fn new(seed: u64) -> Self {
        let mut state = [0u32; 624];
        state[0] = seed as u32;
        for i in 1..624 {
            let prev = state[i - 1];
            state[i] = 1_812_433_253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        Self {
            state,
            index: 0,
            left: 0,
        }
    }

    fn twist(&mut self) {
        let mt = &mut self.state;
        for i in 0..624 {
            let y = (mt[i] & 0x8000_0000) | (mt[(i + 1) % 624] & 0x7fff_ffff);
            let mut next = mt[(i + 397) % 624] ^ (y >> 1);
            if y & 1 != 0 {
                next ^= 0x9908_b0df;
            }
            mt[i] = next;
        }
        self.index = 0;
        self.left = 624;
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.left == 0 {
            self.twist();
        }
        let mut y = self.state[self.index];
        self.index += 1;
        self.left -= 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    pub fn uniform_f32(&mut self) -> f32 {
        const MASK: u32 = (1 << 24) - 1;
        const DIVISOR: f32 = 1.0 / 16_777_216.0;
        ((self.next_u32() & MASK) as f32) * DIVISOR
    }
}

fn normal_fill_16(block: &mut [f32]) {
    let mut u1 = [0.0f32; 8];
    let mut u2 = [0.0f32; 8];
    for j in 0..8 {
        u1[j] = 1.0 - block[j];
        u2[j] = block[8 + j];
    }
    for j in 0..8 {
        let radius = (-2.0f32 * u1[j].ln()).sqrt();
        let theta = std::f32::consts::TAU * u2[j];
        block[j] = radius * theta.cos();
        block[8 + j] = radius * theta.sin();
    }
}

pub fn torch_randn_1d(seed: u64, len: usize) -> Vec<f32> {
    let mut rng = Mt19937::new(seed);
    let mut data = vec![0.0f32; len];
    for v in data.iter_mut() {
        *v = rng.uniform_f32();
    }
    if len >= 16 {
        let mut i = 0usize;
        while i + 16 <= len {
            normal_fill_16(&mut data[i..i + 16]);
            i += 16;
        }
        if !len.is_multiple_of(16) {
            let start = len - 16;
            for j in 0..16 {
                data[start + j] = rng.uniform_f32();
            }
            normal_fill_16(&mut data[start..len]);
        }
    }
    data
}

pub const SINE_TABLE_ROWS: usize = 300 * 24_000;

/// Sequential reader of the deterministic SineGen2 uniform noise table
/// `(300*24000, 9)` generated from one seed.
pub struct SineNoiseStream {
    seed: u64,
    rng: Mt19937,
    row: usize,
}

impl SineNoiseStream {
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            rng: Mt19937::new(seed),
            row: 0,
        }
    }

    pub fn reset(&mut self) {
        self.rng = Mt19937::new(self.seed);
        self.row = 0;
    }

    fn next_row(&mut self) -> [f32; 9] {
        [
            self.rng.uniform_f32(),
            self.rng.uniform_f32(),
            self.rng.uniform_f32(),
            self.rng.uniform_f32(),
            self.rng.uniform_f32(),
            self.rng.uniform_f32(),
            self.rng.uniform_f32(),
            self.rng.uniform_f32(),
            self.rng.uniform_f32(),
        ]
    }

    /// Returns `count` rows starting at absolute table row `start_row`
    /// (taken modulo the table length), laid out `[count][9]`.
    pub fn rows(&mut self, start_row: usize, count: usize) -> Vec<f32> {
        let target = start_row % SINE_TABLE_ROWS;
        if target < self.row {
            self.reset();
        }
        while self.row < target {
            let _ = self.next_row();
            self.row += 1;
        }
        let mut out = vec![0.0f32; count * 9];
        let mut produced = 0usize;
        while produced < count {
            if self.row >= SINE_TABLE_ROWS {
                self.reset();
            }
            let take = (count - produced).min(SINE_TABLE_ROWS - self.row);
            for i in 0..take {
                let row = self.next_row();
                out[(produced + i) * 9..(produced + i + 1) * 9].copy_from_slice(&row);
            }
            produced += take;
            self.row += take;
        }
        out
    }
}
