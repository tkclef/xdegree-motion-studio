from .base import EstimatorInfo, PoseEstimator, PoseResult

__all__ = ["EstimatorInfo", "PoseEstimator", "PoseResult", "create_estimator"]


def create_estimator(kind: str, *, model_path: str | None = None, variant: str = "full") -> PoseEstimator:
    """Factory. 'mediapipe' is the real backend; 'synthetic' is a TEST-ONLY generator (not tracking)."""
    if kind == "mediapipe":
        from .mediapipe_estimator import MediaPipePoseEstimator
        return MediaPipePoseEstimator(model_path=model_path, variant=variant)
    if kind == "synthetic":
        from .synthetic import SyntheticPoseEstimator
        return SyntheticPoseEstimator()
    raise ValueError(f"Unknown estimator '{kind}'")
