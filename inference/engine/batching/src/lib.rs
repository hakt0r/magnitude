//! Family-neutral row packing and physical launch-class contracts.

mod audio;
mod classes;
mod demand;
mod head;
mod rows;
mod state;
mod target;
mod vision;

pub use audio::{AudioBatchError, ValidatedAudioBatch, audio_frame_class, audio_frame_classes};
pub use classes::{
    ClassError, ClassLimits, LaunchClass, MAX_CLASS_ROWS, PREFILL_QUANTUM_LIMIT,
    PREFILL_ROW_QUANTUM, RowClassConfig, SMALL_CLASS_ROWS, power_of_two_class,
    power_of_two_classes, row_class, row_class_with, row_classes, row_classes_with, slot_class,
    slot_classes,
};
pub use demand::Demand;
pub use head::{BlockSlot, FrontContinuation, FrontSlot, HeadPasses, HeadSlot, ValidatedHeadBatch};
pub use rows::{
    Draw, DrawKind, HISTORY_WIDTH, HistoryTables, PackError, PackedRowTables, Row, RowHistory,
    SHAPING_WIDTH, Select, Shaping, Slot, coalesce_spans, history_tiles,
};
pub use state::{StateBatchError, StateBatchKind, ValidatedStateBatch};
pub use target::{SlotHistory, TargetBatchSlot, TargetBatchUpload, ValidatedTargetBatch};
pub use vision::{ValidatedVisionBatch, VisionBatchError, image_cell_class, image_cell_classes};
