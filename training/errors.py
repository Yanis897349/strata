"""Only fixed reasons may cross the command-line error boundary."""

from enum import Enum


class Reason(Enum):
    SYMLINKED_DIRECTORY = "Use a local directory without symlinks"
    INSIDE_CHECKOUT = "Use a private directory outside all checkouts"
    DIRECTORY_PERMISSIONS = "Use an owner-only directory"
    RUN_BUSY = "Run directory is busy"
    INVALID_FILE = "Expected a bounded regular file"
    FILE_LENGTH = "Unexpected file length"
    UNKNOWN_EXPORT = "Unrecognized export"

    INVALID_CONTRACT = "Invalid model release contract"

    UNKNOWN_PARTITION = "Unknown partition"
    ARCHIVE_LENGTH = "Archive length mismatch"
    ARCHIVE_DIGEST = "Archive hash mismatch"
    EXCESS_DOWNLOAD = "Download exceeded expected length"
    INVALID_LANDMARKS = "Invalid reference landmarks"
    ROTATION_MISMATCH = "Inconsistent rotation reference"
    INVALID_SUBJECT_OR_IMAGE = "Missing subject, repeated image or unknown partition"
    UNEXPECTED_EXCLUSION = "Unexpected exclusion"
    TEST_SUBJECT_OVERLAP = "Test subject overlap"
    COHORT_SIZE = "Unexpected cohort size"
    UNSUPPORTED_DIMENSIONS = "Unsupported image dimensions"
    LOW_CONTRAST = "Insufficient contrast"
    EXPECTED_GRAYSCALE = "Expected 8-bit grayscale"
    EXPECTED_PNG = "Expected PNG input"
    PNG_LENGTH = "Invalid PNG length or end marker"
    UNSUPPORTED_PNG = "Unsupported PNG"
    TRAILING_PNG_DATA = "Trailing PNG data"
    INVALID_EXIF = "Invalid image orientation metadata"
    INVALID_JPEG = "Invalid or unsupported JPEG"
    PNG_PROFILE = "Unsupported PNG text profile"
    PNG_PRESENTATION = "Unsupported PNG presentation"
    NON_SQUARE_PIXELS = "Non-square pixels"
    PNG_ENCODING = "Unsupported PNG encoding"
    INVALID_PNG = "Invalid PNG"
    INVALID_MASK = "Invalid mask"
    EMPTY_FOREGROUND = "Missing foreground"
    INVALID_FINGERPRINT = "Invalid duplicate fingerprint"
    INCOMPLETE_AUDIT = "Incomplete pixel audit"
    INVALID_PARTITIONS = "Incomplete reference or cluster overlap"

    TRAINING_CONFIG = "Invalid training configuration"
    TRAINING_PRECISION = "Use float32 without autocast or conflicting precision overrides"
    NO_GPU = "No supported GPU available. Use --device cpu for an explicit CPU fit"
    MPS_UNAVAILABLE = "MPS requires Apple Silicon and a working MPS build of PyTorch"
    CUDA_UNAVAILABLE = "CUDA requires an NVIDIA GPU, driver and CUDA build of PyTorch"
    MPS_OPTIONS = (
        "Unset PYTORCH_ENABLE_MPS_FALLBACK, PYTORCH_MPS_FAST_MATH and PYTORCH_MPS_PREFER_METAL"
    )
    MPS_FALLBACK = "An MPS operation requested CPU fallback. Training stopped"
    CUDA_OPTIONS = (
        "Restart with the required cuBLAS workspace and unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"
    )
    DEVICE_MISMATCH = "Training tensors must use the selected device"
    NON_DEVELOPMENT_DATA = "Non-development partition"
    PYTHON_VERSION = "Use Python 3.14"
    DEPENDENCY_VERSION = "Dependency version mismatch"
    INVALID_RESUME = "Invalid resume file"
    CHECKPOINT_CHECKSUMS = "Enable PyTorch checkpoint checksums before saving"
    CHANGED_CONFIG = "Run configuration changed"
    NONFINITE_TRAINING = "Nonfinite training run"
    CHECKPOINT_EXISTS = "Checkpoint already exists"

    TRAINING_MODE = "Switch the model to evaluation mode before inference"
    INVALID_MODEL_INPUT = "Invalid model input"
    INVALID_MEASUREMENTS = "Invalid model measurements"

    INVALID_SCORES = "Invalid labels or scores"
    NO_THRESHOLD = "Cannot select a threshold"
    MEASUREMENT_SHAPE = "Invalid measurement shape"
    INVALID_MODEL_OUTPUT = "Invalid model output"
    INVALID_DECISIONS = "Invalid decisions"
    INVALID_GROUPS = "Invalid bootstrap groups"
    NONFINITE_LOCALIZATION = "Nonfinite localization metric"
    MISSING_GROUPS = "Missing bootstrap groups"
    INVALID_CONTROL = "Invalid paired control"

    READERS_OUTSIDE_TEST = "Reader results are reserved for the frozen test"
    INCOMPLETE_READERS = "Incomplete reader panel"
    UNMATCHED_READERS = "Unmatched reader panel"
    INVALID_COHORT = "Invalid reference cohort"
    EMPTY_PARTITION = "Empty partition"

    STALE_PROBE = "Rebuild check_quality with the current model contract and image rules"
    SHORT_RESPONSE = "Incomplete Rust response"
    PREPROCESSING_MISMATCH = "Rust preprocessing mismatch"
    COMPARISON_SHAPE = "Invalid comparison shape"
    PARITY_MISMATCH = "Export parity failed"
    MISSING_PIPES = "Missing Rust pipes"
    PROBE_FAILED = "Rust probe failed"

    TRAINING_RECORD = "Wrong training record"
    ARCHIVED_EVALUATION = "Archived records cannot authorize a new evaluation"
    CHECKPOINT_CHANGED = "Checkpoint changed"
    SOURCES_CHANGED = "Sources or training records changed after freeze"
    FROZEN_RUN_CHANGED = "Run or artifact changed after freeze"
    NO_EXPORT = "No ONNX export"
    GRAPH_INTERFACE = "Incompatible graph interface"
    EXTERNAL_DATA = "External data not supported"
    GRAPH_SIZE = "Invalid graph size"


class PipelineError(ValueError):
    def __init__(self, reason: Reason) -> None:
        if not isinstance(reason, Reason):
            raise TypeError("Expected a fixed failure reason")
        self.reason = reason
        super().__init__(reason.value)
