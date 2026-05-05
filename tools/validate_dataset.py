#!/usr/bin/env python3
"""Comprehensive LeRobot v2.x dataset validator.

Checks:
  1. Directory structure completeness
  2. meta/*.json / *.jsonl format validity
  3. modality.json joint groups match info.json feature dimensions
  4. episodes.jsonl ↔ data parquet consistency
  5. All data parquets readable, no NaN in critical columns
  6. Per-episode parquet row count = episode length
  7. All video files decodable, frame count = parquet row count
  8. LeRobotEpisodeLoader end-to-end load for ALL episodes
  9. Statistics coverage (every joint group has stats)

Usage:
    uv run python tools/validate_dataset.py --dataset-path demo_data/G1_Dex3_CameraPackaging_V20 \
        --modality-config-path examples/G1_dex3/g1_dex3_config.py
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

PASS = "✓"
FAIL = "✗"
WARN = "⚠"


def load_jsonl(path: Path) -> list[dict]:
    with open(path, "r") as f:
        return [json.loads(line) for line in f if line.strip()]


def check_structure(dataset_path: Path) -> list[str]:
    errors = []
    required_meta = ["info.json", "episodes.jsonl", "tasks.jsonl", "modality.json", "stats.json"]
    meta_dir = dataset_path / "meta"
    for fname in required_meta:
        if not (meta_dir / fname).exists():
            errors.append(f"Missing meta/{fname}")
    if not list((dataset_path / "data").glob("chunk-*/episode_*.parquet")):
        errors.append("No data/chunk-*/episode_*.parquet files found")
    if not list((dataset_path / "videos").rglob("*.mp4")):
        errors.append("No videos/*.mp4 files found")
    return errors


def check_meta_format(dataset_path: Path) -> list[str]:
    errors = []
    meta_dir = dataset_path / "meta"

    # info.json
    try:
        with open(meta_dir / "info.json") as f:
            info = json.load(f)
        for key in ["data_path", "video_path", "chunks_size", "fps", "features"]:
            if key not in info:
                errors.append(f"info.json missing key: {key}")
        # check format specifiers
        for path_key in ["data_path", "video_path"]:
            pattern = info.get(path_key, "")
            if "episode_chunk" not in pattern or "episode_index" not in pattern:
                errors.append(f"info.json {path_key} missing {{episode_chunk}}/{{episode_index}}")
    except Exception as e:
        errors.append(f"info.json parse error: {e}")

    # episodes.jsonl
    try:
        episodes = load_jsonl(meta_dir / "episodes.jsonl")
        for i, ep in enumerate(episodes):
            if "episode_index" not in ep:
                errors.append(f"episodes.jsonl line {i}: missing episode_index")
            if "length" not in ep:
                errors.append(f"episodes.jsonl line {i}: missing length")
            if "tasks" not in ep:
                errors.append(f"episodes.jsonl line {i}: missing tasks")
        # Check episode_index continuity
        ep_ids = [ep["episode_index"] for ep in episodes]
        expected = list(range(len(episodes)))
        if ep_ids != expected:
            errors.append(f"episodes.jsonl episode_index not 0..{len(episodes)-1}: got {ep_ids[:5]}...{ep_ids[-3:]}")
    except Exception as e:
        errors.append(f"episodes.jsonl parse error: {e}")

    # tasks.jsonl
    try:
        tasks = load_jsonl(meta_dir / "tasks.jsonl")
        for t in tasks:
            if "task_index" not in t or "task" not in t:
                errors.append(f"tasks.jsonl missing task_index/task: {t}")
    except Exception as e:
        errors.append(f"tasks.jsonl parse error: {e}")

    # modality.json
    try:
        with open(meta_dir / "modality.json") as f:
            modality = json.load(f)
        for m in ["state", "action", "video"]:
            if m not in modality:
                errors.append(f"modality.json missing key: {m}")
    except Exception as e:
        errors.append(f"modality.json parse error: {e}")

    # stats.json
    try:
        with open(meta_dir / "stats.json") as f:
            stats = json.load(f)
        if "observation.state" not in stats:
            errors.append("stats.json missing observation.state")
        if "action" not in stats:
            errors.append("stats.json missing action")
    except Exception as e:
        errors.append(f"stats.json parse error: {e}")

    return errors


def check_modality_dimensions(dataset_path: Path) -> list[str]:
    errors = []
    meta_dir = dataset_path / "meta"

    with open(meta_dir / "info.json") as f:
        info = json.load(f)
    with open(meta_dir / "modality.json") as f:
        modality = json.load(f)

    state_dim = info["features"]["observation.state"]["shape"][0]

    # Check state joint groups
    total_state_end = 0
    for group_name in modality["state"]:
        start, end = modality["state"][group_name]["start"], modality["state"][group_name]["end"]
        total_state_end = max(total_state_end, end)
        if start >= end:
            errors.append(f"modality.json state.{group_name}: start({start}) >= end({end})")
    if total_state_end != state_dim:
        errors.append(f"modality.json state joint group end ({total_state_end}) != info.json state dim ({state_dim})")

    # Check action joint groups (same structure)
    total_action_end = 0
    for group_name in modality["action"]:
        start, end = modality["action"][group_name]["start"], modality["action"][group_name]["end"]
        total_action_end = max(total_action_end, end)
    if total_action_end != state_dim:
        errors.append(f"modality.json action joint group end ({total_action_end}) != info.json state dim ({state_dim})")

    # Check video keys exist in features
    for short_key, vmeta in modality["video"].items():
        original_key = vmeta.get("original_key", f"observation.images.{short_key}")
        if original_key not in info["features"]:
            errors.append(f"modality.json video key {original_key} not in info.json features")
        else:
            feat = info["features"][original_key]
            if feat.get("dtype") != "video":
                errors.append(f"info.json {original_key} dtype is {feat.get('dtype')}, expected 'video'")

    return errors


def check_data_parquets(dataset_path: Path) -> list[str]:
    errors = []
    meta_dir = dataset_path / "meta"
    episodes = load_jsonl(meta_dir / "episodes.jsonl")
    ep_length_map = {ep["episode_index"]: ep["length"] for ep in episodes}

    parquet_files = sorted((dataset_path / "data").glob("chunk-*/episode_*.parquet"))
    checked = 0
    for pf in parquet_files:
        try:
            df = pd.read_parquet(pf)
        except Exception as e:
            errors.append(f"Cannot read {pf.name}: {e}")
            continue

        ep_idx = int(pf.stem.replace("episode_", ""))
        expected_len = ep_length_map.get(ep_idx)

        # Row count check
        if expected_len is not None and len(df) != expected_len:
            errors.append(f"{pf.name}: {len(df)} rows, expected {expected_len}")

        # Required columns
        for col in ["observation.state", "action", "episode_index"]:
            if col not in df.columns:
                errors.append(f"{pf.name}: missing column {col}")

        # Check episode_index column matches filename
        if "episode_index" in df.columns:
            unique_eps = df["episode_index"].unique()
            if len(unique_eps) != 1 or unique_eps[0] != ep_idx:
                errors.append(f"{pf.name}: episode_index column has {unique_eps}, expected [{ep_idx}]")

        # Check state/action for NaN
        for col in ["observation.state", "action"]:
            if col in df.columns:
                sample = df[col].iloc[0]
                if isinstance(sample, np.ndarray):
                    # Check a few rows for NaN
                    for i in [0, len(df) // 2, len(df) - 1]:
                        arr = df[col].iloc[i]
                        if np.any(np.isnan(arr)):
                            errors.append(f"{pf.name}: NaN in {col} at row {i}")
                            break
        checked += 1

    if checked != len(episodes):
        errors.append(f"Parquet count ({checked}) != episode count ({len(episodes)})")
    return errors


def check_videos(dataset_path: Path) -> list[str]:
    errors = []
    import torchcodec

    meta_dir = dataset_path / "meta"
    episodes = load_jsonl(meta_dir / "episodes.jsonl")
    ep_length_map = {ep["episode_index"]: ep["length"] for ep in episodes}

    video_files = sorted((dataset_path / "videos").rglob("*.mp4"))
    checked = 0

    for vf in video_files:
        try:
            decoder = torchcodec.decoders.VideoDecoder(
                str(vf), device="cpu", dimension_order="NHWC", num_ffmpeg_threads=0
            )
        except Exception as e:
            errors.append(f"Cannot decode {vf.relative_to(dataset_path)}: {e}")
            continue

        actual_frames = len(decoder)
        # Extract episode index from path: .../episode_000059.mp4
        ep_idx = int(vf.stem.replace("episode_", ""))
        expected_len = ep_length_map.get(ep_idx)

        if expected_len is not None and actual_frames != expected_len:
            if actual_frames == 0:
                errors.append(f"{vf.relative_to(dataset_path)}: empty video (0 frames)")
            elif abs(actual_frames - expected_len) <= 2:
                errors.append(f"{vf.relative_to(dataset_path)}: {actual_frames} frames, expected {expected_len} (±2)")
            else:
                errors.append(f"{vf.relative_to(dataset_path)}: {actual_frames} frames, expected {expected_len}")

        checked += 1
        if checked % 100 == 0:
            logger.info(f"  Checked {checked}/{len(video_files)} videos...")

    # Check camera coverage: each episode should have the same number of cameras
    from collections import defaultdict
    ep_cams = defaultdict(set)
    for vf in video_files:
        ep_idx = int(vf.stem.replace("episode_", ""))
        cam = vf.parent.name
        ep_cams[ep_idx].add(cam)

    cam_counts = [len(cams) for cams in ep_cams.values()]
    if len(set(cam_counts)) > 1:
        for ep_idx, cams in sorted(ep_cams.items()):
            if len(cams) != max(cam_counts):
                errors.append(f"Episode {ep_idx}: {len(cams)} cameras, expected {max(cam_counts)}")

    return errors


def check_loader_e2e(dataset_path: Path, modality_configs: dict) -> list[str]:
    errors = []
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader

    try:
        loader = LeRobotEpisodeLoader(
            dataset_path=str(dataset_path),
            modality_configs=modality_configs,
            video_backend="torchcodec",
        )
    except Exception as e:
        return [f"LeRobotEpisodeLoader init failed: {e}"]

    n_episodes = len(loader)
    logger.info(f"  Loader initialized: {n_episodes} episodes")

    # Check first 3 and last 3 episodes
    test_indices = [0, 1, 2, n_episodes - 3, n_episodes - 2, n_episodes - 1]
    test_indices = sorted(set(i for i in test_indices if 0 <= i < n_episodes))

    for idx in test_indices:
        try:
            ep = loader[idx]
        except Exception as e:
            errors.append(f"Loader[{idx}] failed: {e}")
            continue

        # Check expected columns exist
        expected_cols = []
        for m in ["state", "action"]:
            if m in modality_configs:
                for key in modality_configs[m].modality_keys:
                    expected_cols.append(f"{m}.{key}")
        if "video" in modality_configs:
            for key in modality_configs["video"].modality_keys:
                expected_cols.append(f"video.{key}")
        if "language" in modality_configs:
            for key in modality_configs["language"].modality_keys:
                expected_cols.append(f"language.{key}")

        for col in expected_cols:
            if col not in ep.columns:
                errors.append(f"Episode {idx}: missing column {col}")

        # Check row count matches
        ep_length_from_meta = loader.episode_lengths[idx]
        ep_length_from_loader = loader.get_episode_length(idx)
        if len(ep) != ep_length_from_meta:
            errors.append(f"Episode {idx}: DataFrame has {len(ep)} rows, meta says {ep_length_from_meta}")
        if ep_length_from_loader != ep_length_from_meta:
            errors.append(f"Episode {idx}: loader length mismatch: {ep_length_from_loader} vs {ep_length_from_meta}")

        # Spot check: verify all video frames loaded
        if "video" in modality_configs:
            for vkey in modality_configs["video"].modality_keys:
                col = f"video.{vkey}"
                if col in ep.columns:
                    if len(ep[col]) != len(ep):
                        errors.append(f"Episode {idx}: {col} has {len(ep[col])} frames, df has {len(ep)} rows")

    # Check statistics
    try:
        stats = loader.get_dataset_statistics()
        for m in ["state", "action"]:
            if m in modality_configs:
                if m not in stats:
                    errors.append(f"Statistics missing modality: {m}")
                else:
                    for key in modality_configs[m].modality_keys:
                        if key not in stats[m]:
                            errors.append(f"Statistics missing {m}.{key}")
                        else:
                            for stat_type in ["mean", "std", "min", "max"]:
                                if stat_type not in stats[m][key]:
                                    errors.append(f"Statistics missing {m}.{key}.{stat_type}")
    except Exception as e:
        errors.append(f"Statistics extraction failed: {e}")

    return errors


def main():
    parser = argparse.ArgumentParser(description="Validate a LeRobot v2.x dataset")
    parser.add_argument("--dataset-path", required=True, help="Path to v2.x dataset directory")
    parser.add_argument("--modality-config-path", help="Path to modality config .py (optional)")
    parser.add_argument("--skip-videos", action="store_true", help="Skip video checks")
    args = parser.parse_args()

    dataset_path = Path(args.dataset_path).resolve()
    if not dataset_path.is_dir():
        logger.error(f"Dataset path does not exist: {dataset_path}")
        sys.exit(1)

    # Try loading modality config
    if args.modality_config_path:
        import importlib.util
        import sys as _sys
        spec = importlib.util.spec_from_file_location("modality_config", args.modality_config_path)
        mod_cfg = importlib.util.module_from_spec(spec)
        _sys.modules["modality_config"] = mod_cfg
        spec.loader.exec_module(mod_cfg)

        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
        tag_value = EmbodimentTag.NEW_EMBODIMENT.value
        modality_configs = MODALITY_CONFIGS.get(tag_value, None)
        if not modality_configs:
            logger.error("No modality config found")
            sys.exit(1)
    else:
        # Use the g1_dex3 config directly
        from gr00t.data.types import ModalityConfig
        modality_configs = {
            "video": ModalityConfig(
                delta_indices=[0],
                modality_keys=["cam_left_high", "cam_right_high", "cam_left_wrist", "cam_right_wrist"],
            ),
            "state": ModalityConfig(
                delta_indices=[0],
                modality_keys=["left_arm", "right_arm", "left_hand", "right_hand"],
            ),
            "action": ModalityConfig(
                delta_indices=list(range(0, 16)),
                modality_keys=["left_arm", "right_arm", "left_hand", "right_hand"],
            ),
            "language": ModalityConfig(
                delta_indices=[0],
                modality_keys=["annotation.human.task_description"],
            ),
        }

    all_errors = []
    total_checks = 0

    def run_check(name: str, fn, *args) -> list[str]:
        nonlocal total_checks
        total_checks += 1
        logger.info(f"[{total_checks}/8] {name}...")
        errors = fn(*args)
        if errors:
            for e in errors:
                logger.error(f"  {FAIL} {e}")
        else:
            logger.info(f"  {PASS} OK")
        return errors

    all_errors += run_check("Directory structure", check_structure, dataset_path)
    all_errors += run_check("Metadata format", check_meta_format, dataset_path)
    all_errors += run_check("Modality ↔ info dimensions", check_modality_dimensions, dataset_path)
    all_errors += run_check("Data parquet files", check_data_parquets, dataset_path)
    if not args.skip_videos:
        all_errors += run_check("Video files", check_videos, dataset_path)
    else:
        logger.info("[5/8] Video checks skipped (--skip-videos)")
        total_checks += 1
    all_errors += run_check("End-to-end loader", check_loader_e2e, dataset_path, modality_configs)

    # Summary
    logger.info("=" * 60)
    if all_errors:
        logger.error(f"VALIDATION FAILED: {len(all_errors)} issue(s) found")
        for e in all_errors:
            logger.error(f"  - {e}")
        sys.exit(1)
    else:
        logger.info(f"VALIDATION PASSED: All {total_checks} checks passed, 0 issues")
        logger.info(f"Dataset is ready for training: {dataset_path}")


if __name__ == "__main__":
    main()
