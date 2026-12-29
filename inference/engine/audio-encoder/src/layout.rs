#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncoderDims {
    pub n_mel: usize,
    pub hidden: usize,
    pub output_hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub layers: usize,
    pub position_rows: usize,
    pub pool_kernel: usize,
    pub pool_stride: usize,
}

impl EncoderDims {
    pub fn tokens_for_frames(&self, encoder_frames: usize) -> usize {
        if encoder_frames < self.pool_kernel || self.pool_kernel == 0 || self.pool_stride == 0 {
            return 0;
        }
        (encoder_frames - self.pool_kernel) / self.pool_stride + 1
    }
}

pub(crate) const SAMPLE_RATE: usize = 16_000;
pub(crate) const HOP_LENGTH: usize = 160;
pub(crate) const CHUNK_MILLIS: usize = 1_000;
pub(crate) const FIRST_CHUNK_MILLIS: usize = 1_035;
pub(crate) const CNN_REDUNDANCY_MILLIS: usize = 20;
pub(crate) const DYNAMIC_BUFFER_SECONDS: usize = 5;
pub(crate) const SLIDE_TRIGGER_SECONDS: usize = 30;
pub(crate) const SLIDE_STRIDE_SECONDS: usize = 10;
pub(crate) const GUARD_SECONDS: usize = 1;
pub(crate) const LOG_MINIMUM: f64 = 1e-10;
pub(crate) const LOG_FLOOR_DB: f64 = -10.0;
pub(crate) const DYNAMIC_RANGE_DB: f64 = 8.0;
pub(crate) const NORMALIZATION_OFFSET: f64 = 4.0;
pub(crate) const NORMALIZATION_SCALE: f64 = 4.0;
pub(crate) const LAYER_NORM_EPSILON: f64 = 1e-5;
pub(crate) const SUFFIX_EXTRA_FRAMES: usize = 2;
pub(crate) const LATER_PREFIX_EXTRA_FRAMES: usize = 2;

pub(crate) fn conv_extra_remove(
    prefix_extra_frames: usize,
    suffix_extra_frames: usize,
) -> (usize, usize) {
    let prefix = if prefix_extra_frames > 0 {
        prefix_extra_frames.div_ceil(2)
    } else {
        0
    };
    let suffix = if suffix_extra_frames > 0 {
        suffix_extra_frames.div_ceil(2)
    } else {
        0
    };
    (prefix, suffix)
}
