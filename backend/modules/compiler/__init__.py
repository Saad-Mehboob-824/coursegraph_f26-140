"""A. Course Compiler (owner: M1).

Public interface:
    compile_playlist(config_path, playlist_path, run_dir, on_stage=None) -> CourseGraph
    compile_run(config_path, playlist_path, run_dir, on_stage=None) -> {artifact: value}
    run_single_stage(stage_name, run_dir, config_path=None) -> artifact
    load_run(run_dir) -> {artifact: value}       (every main artifact of a finished run)
    required_models(config_path) -> list[ModelSpec]   (models the config's plugs load)
    model_path(spec) -> local folder, downloading into models/ the first time
    GpuUnavailable    raised when the lab GPU API cannot be reached (retry later)
    preview_playlist(url_or_id) -> title, channel, videos, duration (YouTube Data API)
    playlist_id_from(url_or_id) -> playlist id
    pipeline_stages(config_path) -> plug names in run order
"""
from modules.compiler.pipeline import compile_playlist, compile_run, load_run, pipeline_stages, run_single_stage
from modules.compiler.models import ModelSpec, model_path, required_models
from modules.compiler.gpu_api import GpuUnavailable
from modules.compiler.stages.ingest.youtube import playlist_id_from, preview as preview_playlist

__all__ = ["compile_playlist", "compile_run", "load_run", "run_single_stage", "ModelSpec", "model_path",
           "required_models", "GpuUnavailable", "preview_playlist", "playlist_id_from", "pipeline_stages"]
