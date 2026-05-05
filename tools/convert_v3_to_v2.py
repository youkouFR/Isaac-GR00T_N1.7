#!/usr/bin/env python3
"""
Convert a LeRobot v3.0 dataset to v2.x format.

v3.0 differences from v2.x:
  - Metadata stored as parquet (episodes, tasks) instead of JSONL
  - Single data parquet with all episodes (keyed by episode_index column)
  - Multiple episodes share video files (segmented by timestamps)
  - info.json uses {chunk_index}/{file_index} format specifiers

Usage:
    uv run python tools/convert_v3_to_v2.py \
        --src-dir demo_data/G1_Dex3_CameraPackaging_V30 \
        --dst-dir demo_data/G1_Dex3_CameraPackaging_V20
"""

import argparse
import json
import logging
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Known v3.0 episode columns
EPISODE_COL_EPISODE_INDEX = "episode_index"
EPISODE_COL_LENGTH = "length"
EPISODE_COL_TASKS = "tasks"
EPISODE_COL_DATA_CHUNK = "data/chunk_index"
EPISODE_COL_DATA_FILE = "data/file_index"
EPISODE_COL_DATASET_FROM = "dataset_from_index"
EPISODE_COL_DATASET_TO = "dataset_to_index"

# v2.x path patterns
V2_DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
V2_VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"


def check_ffmpeg():
    if shutil.which("ffmpeg") is None:
        logger.error("ffmpeg not found. Please install ffmpeg to convert videos.")
        sys.exit(1)
    # Test that ffmpeg works
    result = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
    if result.returncode != 0:
        logger.error("ffmpeg is installed but not working.")
        sys.exit(1)


def create_modality_json(dst_meta_dir: Path, info_json: dict):
    """Create modality.json with joint group definitions inferred from info.json."""
    feature_names = info_json.get("features", {}).get("observation.state", {}).get("names", [])
    if isinstance(feature_names, list) and len(feature_names) == 1 and isinstance(feature_names[0], list):
        feature_names = feature_names[0]

    total_dims = len(feature_names)
    logger.info(f"State/action dimension: {total_dims}")

    # Heuristic: split into left_arm, right_arm, left_hand, right_hand
    # based on naming patterns.  Default split for G1 is 7+7+7+7 = 28.
    # If naming doesn't match, fall back to equal quarters.
    left_arm_names = []
    right_arm_names = []
    left_hand_names = []
    right_hand_names = []

    for name in feature_names:
        nl = name.lower()
        if "left" in nl and ("shoulder" in nl or "elbow" in nl or "wrist" in nl):
            left_arm_names.append(name)
        elif "right" in nl and ("shoulder" in nl or "elbow" in nl or "wrist" in nl):
            right_arm_names.append(name)
        elif "left" in nl and ("hand" in nl or "thumb" in nl or "index" in nl or "middle" in nl):
            left_hand_names.append(name)
        elif "right" in nl and ("hand" in nl or "thumb" in nl or "index" in nl or "middle" in nl):
            right_hand_names.append(name)

    if left_arm_names and right_arm_names and left_hand_names and right_hand_names:
        n_left_arm = len(left_arm_names)
        n_right_arm = len(right_arm_names)
        n_left_hand = len(left_hand_names)
        n_right_hand = len(right_hand_names)
    else:
        # Fallback: equal split
        quarter = total_dims // 4
        n_left_arm = quarter
        n_right_arm = quarter
        n_left_hand = quarter
        n_right_hand = total_dims - 3 * quarter
        logger.warning(
            f"Could not auto-detect joint groups from names. "
            f"Using equal split: {n_left_arm}/{n_right_arm}/{n_left_hand}/{n_right_hand}"
        )

    state_action = {
        "left_arm": {"start": 0, "end": n_left_arm},
        "right_arm": {"start": n_left_arm, "end": n_left_arm + n_right_arm},
        "left_hand": {
            "start": n_left_arm + n_right_arm,
            "end": n_left_arm + n_right_arm + n_left_hand,
        },
        "right_hand": {
            "start": n_left_arm + n_right_arm + n_left_hand,
            "end": total_dims,
        },
    }
    logger.info(
        f"Joint groups: left_arm[0:{n_left_arm}] right_arm[{n_left_arm}:{n_left_arm+n_right_arm}] "
        f"left_hand[{n_left_arm+n_right_arm}:{n_left_arm+n_right_arm+n_left_hand}] "
        f"right_hand[{n_left_arm+n_right_arm+n_left_hand}:{total_dims}]"
    )

    # Detect camera keys from info.json features
    video_keys = {}
    for feat_key, feat_info in info_json.get("features", {}).items():
        if feat_key.startswith("observation.images.") and feat_info.get("dtype") == "video":
            camera_short = feat_key.replace("observation.images.", "")
            video_keys[camera_short] = {"original_key": feat_key}

    logger.info(f"Detected cameras: {list(video_keys.keys())}")

    # Detect annotation mapping (task_index -> human.task_description)
    annotation = {}
    if "task_index" in info_json.get("features", {}):
        annotation["human.task_description"] = {"original_key": "task_index"}

    modality = {
        "state": state_action,
        "action": dict(state_action),  # same structure
        "video": video_keys,
        "annotation": annotation,
    }

    modality_path = dst_meta_dir / "modality.json"
    with open(modality_path, "w") as f:
        json.dump(modality, f, indent=2)
    logger.info(f"Created {modality_path}")


def convert_tasks(src_meta_dir: Path, dst_meta_dir: Path):
    """Convert tasks.parquet (v3.0) to tasks.jsonl (v2.x)."""
    tasks_parquet = src_meta_dir / "tasks.parquet"
    if not tasks_parquet.exists():
        logger.warning(f"tasks.parquet not found at {tasks_parquet}, skipping tasks.jsonl")
        return

    df = pd.read_parquet(tasks_parquet)
    tasks = []
    for idx, row in df.iterrows():
        # v3.0: index = task description string, "task_index" column = numeric index
        task_desc = str(idx)
        task_index = int(row.get("task_index", row.name if isinstance(row.name, int) else 0))
        tasks.append({"task_index": task_index, "task": task_desc})

    tasks_path = dst_meta_dir / "tasks.jsonl"
    with open(tasks_path, "w") as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    logger.info(f"Created {tasks_path} with {len(tasks)} tasks: {[t['task'] for t in tasks]}")


def _safe_task_list(val) -> list:
    """Convert task value from parquet cell to a list of strings."""
    import numpy as np
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, (list, tuple)):
        return list(val)
    return [str(val)]


def convert_episodes(src_meta_dir: Path, dst_meta_dir: Path):
    """Convert episodes parquet (v3.0) to episodes.jsonl (v2.x)."""
    episodes_dir = src_meta_dir / "episodes"
    chunk_files = sorted(episodes_dir.glob("chunk-*/*.parquet"))
    if not chunk_files:
        logger.warning(f"No episode parquet files found in {episodes_dir}")
        return None

    all_episodes = []
    for chunk_file in chunk_files:
        df = pd.read_parquet(chunk_file)
        all_episodes.append(df)

    episodes_df = pd.concat(all_episodes, ignore_index=True)
    episodes_df = episodes_df.sort_values(EPISODE_COL_EPISODE_INDEX)

    episodes_path = dst_meta_dir / "episodes.jsonl"
    with open(episodes_path, "w") as f:
        for _, row in episodes_df.iterrows():
            ep_meta = {
                "episode_index": int(row[EPISODE_COL_EPISODE_INDEX]),
                "tasks": _safe_task_list(row[EPISODE_COL_TASKS]),
                "length": int(row[EPISODE_COL_LENGTH]),
            }
            f.write(json.dumps(ep_meta, ensure_ascii=False) + "\n")

    logger.info(f"Created {episodes_path} with {len(episodes_df)} episodes")
    return episodes_df


def split_data_parquet(src_dir: Path, dst_dir: Path, chunk_size: int = 1000):
    """Split a v3.0 single data parquet into per-episode parquet files (v2.x)."""
    data_dir = src_dir / "data"
    chunk_dirs = sorted(data_dir.glob("chunk-*"))
    if not chunk_dirs:
        logger.error(f"No data chunk directories in {data_dir}")
        return

    total_episodes = 0
    for chunk_dir in chunk_dirs:
        parquet_files = sorted(chunk_dir.glob("*.parquet"))
        for pf in parquet_files:
            df = pd.read_parquet(pf)
            if EPISODE_COL_EPISODE_INDEX not in df.columns:
                logger.warning(f"File {pf} has no '{EPISODE_COL_EPISODE_INDEX}' column, copying as-is")
                continue

            for ep_idx, group in df.groupby(EPISODE_COL_EPISODE_INDEX):
                ep_chunk = int(ep_idx) // chunk_size
                out_chunk_dir = dst_dir / f"data/chunk-{ep_chunk:03d}"
                out_chunk_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_chunk_dir / f"episode_{int(ep_idx):06d}.parquet"
                group.to_parquet(out_path, index=False)
                total_episodes += 1

    logger.info(f"Split data into {total_episodes} per-episode parquet files")


def _get_video_frame_count(video_path: str) -> int:
    """Get the number of frames in a video file using torchcodec."""
    try:
        import torchcodec
        decoder = torchcodec.decoders.VideoDecoder(
            video_path, device="cpu", dimension_order="NHWC", num_ffmpeg_threads=0
        )
        return len(decoder)
    except Exception:
        return -1


def _extract_video_segment(args: tuple) -> tuple[str, bool, str]:
    """Extract one episode's video segment using ffmpeg.  Runs in a subprocess."""
    src_video, dst_video, from_sec, to_sec, expected_frames = args
    dst_path = Path(dst_video)

    # Check existing file: if it decodes and has the right frame count, skip
    if dst_path.exists():
        actual = _get_video_frame_count(str(dst_path))
        if actual == expected_frames:
            return (str(dst_video), True, "")
        dst_path.unlink(missing_ok=True)

    duration = to_sec - from_sec

    # Pass 1: fast input seeking (unreliable for large timestamps but fast)
    cmd_fast = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", str(from_sec),
        "-i", str(src_video),
        "-t", str(duration),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-an", "-pix_fmt", "yuv420p",
        "-avoid_negative_ts", "make_zero", "-fflags", "+genpts",
        str(dst_video),
    ]
    result = subprocess.run(cmd_fast, capture_output=True, text=True)
    if result.returncode != 0:
        return (str(dst_video), False, result.stderr.strip())

    actual = _get_video_frame_count(str(dst_video))
    if actual == expected_frames:
        return (str(dst_video), True, "")

    # Pass 2: output seeking (frame-accurate but slower)
    dst_path.unlink(missing_ok=True)
    cmd_accurate = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(src_video),
        "-ss", str(from_sec), "-t", str(duration),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-an", "-pix_fmt", "yuv420p",
        "-avoid_negative_ts", "make_zero", "-fflags", "+genpts",
        str(dst_video),
    ]
    result = subprocess.run(cmd_accurate, capture_output=True, text=True)
    if result.returncode != 0:
        return (str(dst_video), False, result.stderr.strip())

    actual = _get_video_frame_count(str(dst_video))
    if actual != expected_frames:
        return (str(dst_video), False, f"Frame mismatch: got {actual}, expected {expected_frames}")
    return (str(dst_video), True, "")


def split_videos(src_dir: Path, dst_dir: Path, episodes_df: pd.DataFrame, chunk_size: int = 1000):
    """Split v3.0 shared video files into per-episode video files."""
    if episodes_df is None:
        logger.warning("No episode metadata, skipping video splitting")
        return

    # Build (camera, episode) -> (src_video, from_time, to_time) mapping
    tasks = []
    camera_keys = []
    for col in episodes_df.columns:
        if col.startswith("videos/observation.images.") and col.endswith("/file_index"):
            cam_key = col.replace("videos/", "").replace("/file_index", "")
            camera_keys.append(cam_key)

    if not camera_keys:
        logger.warning("No video columns found in episodes data, skipping video splitting")
        return

    logger.info(f"Detected camera views: {camera_keys}")

    for _, row in episodes_df.iterrows():
        ep_idx = int(row[EPISODE_COL_EPISODE_INDEX])
        ep_chunk = ep_idx // chunk_size
        ep_length = int(row[EPISODE_COL_LENGTH])

        for cam_key in camera_keys:
            fi_col = f"videos/{cam_key}/file_index"
            fr_col = f"videos/{cam_key}/from_timestamp"
            to_col = f"videos/{cam_key}/to_timestamp"

            file_index = int(row[fi_col])
            from_sec = float(row[fr_col])
            to_sec = float(row[to_col])
            duration = to_sec - from_sec

            if duration <= 0:
                continue

            src_video = src_dir / f"videos/{cam_key}/chunk-000/file-{file_index:03d}.mp4"
            if not src_video.exists():
                logger.error(f"Source video not found: {src_video}")
                continue

            # v2.x: videos/chunk-{episode_chunk}/{video_key}/episode_{episode_index}.mp4
            dst_video = dst_dir / f"videos/chunk-{ep_chunk:03d}/{cam_key}/episode_{ep_idx:06d}.mp4"
            dst_video.parent.mkdir(parents=True, exist_ok=True)

            tasks.append((str(src_video), str(dst_video), from_sec, to_sec, ep_length))

    logger.info(f"Video segments to extract: {len(tasks)}")

    success = 0
    failed = 0
    total = len(tasks)

    # Process in parallel
    max_workers = min(8, total)
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_extract_video_segment, t): t for t in tasks}
        for future in as_completed(futures):
            dst, ok, err = future.result()
            if ok:
                success += 1
            else:
                failed += 1
                logger.error(f"Failed to extract {dst}: {err}")

            if (success + failed) % 20 == 0:
                logger.info(f"Video progress: {success + failed}/{total} ({success} ok, {failed} failed)")

    logger.info(f"Video extraction complete: {success} success, {failed} failed / {total} total")


def update_info_json(src_meta_dir: Path, dst_meta_dir: Path, info_json: dict):
    """Update info.json path patterns to v2.x format and copy to destination."""
    info_json["data_path"] = V2_DATA_PATH
    info_json["video_path"] = V2_VIDEO_PATH

    # Update feature shape for video from CHW to HWC (if needed)
    for feat_key, feat_info in info_json.get("features", {}).items():
        if feat_info.get("dtype") == "video" and "shape" in feat_info:
            shape = feat_info["shape"]
            if isinstance(shape, list) and len(shape) == 3:
                if shape[0] == 3 and shape[1] > 3:  # looks like CHW
                    feat_info["shape"] = [shape[1], shape[2], shape[0]]
                    feat_info["names"] = ["height", "width", "channels"]

    info_path = dst_meta_dir / "info.json"
    with open(info_path, "w") as f:
        json.dump(info_json, f, indent=4)
    logger.info(f"Updated {info_path} with v2.x path patterns")


def main():
    parser = argparse.ArgumentParser(
        description="Convert LeRobot v3.0 dataset to v2.x format"
    )
    parser.add_argument(
        "--src-dir",
        required=True,
        help="Source v3.0 dataset directory",
    )
    parser.add_argument(
        "--dst-dir",
        required=True,
        help="Destination v2.x dataset directory",
    )
    parser.add_argument(
        "--skip-videos",
        action="store_true",
        help="Skip video conversion (only convert metadata and data)",
    )
    args = parser.parse_args()

    src_dir = Path(args.src_dir).resolve()
    dst_dir = Path(args.dst_dir).resolve()

    if not src_dir.is_dir():
        logger.error(f"Source directory does not exist: {src_dir}")
        sys.exit(1)

    src_meta_dir = src_dir / "meta"
    if not src_meta_dir.is_dir():
        logger.error(f"No meta/ directory in source: {src_dir}")
        sys.exit(1)

    # Load source info.json
    info_path = src_meta_dir / "info.json"
    if not info_path.exists():
        logger.error(f"Source info.json not found: {info_path}")
        sys.exit(1)
    with open(info_path, "r") as f:
        info_json = json.load(f)

    # Prepare destination
    dst_meta_dir = dst_dir / "meta"
    dst_meta_dir.mkdir(parents=True, exist_ok=True)

    # 1. Create modality.json
    logger.info("=" * 60)
    logger.info("Step 1: Creating modality.json")
    create_modality_json(dst_meta_dir, info_json)

    # 2. Convert tasks
    logger.info("=" * 60)
    logger.info("Step 2: Converting tasks.parquet -> tasks.jsonl")
    convert_tasks(src_meta_dir, dst_meta_dir)

    # 3. Convert episodes
    logger.info("=" * 60)
    logger.info("Step 3: Converting episodes parquet -> episodes.jsonl")
    episodes_df = convert_episodes(src_meta_dir, dst_meta_dir)

    # 4. Split data parquet
    logger.info("=" * 60)
    logger.info("Step 4: Splitting data parquet by episode")
    chunk_size = info_json.get("chunks_size", 1000)
    split_data_parquet(src_dir, dst_dir, chunk_size=chunk_size)

    # 5. Split videos
    if not args.skip_videos:
        logger.info("=" * 60)
        logger.info("Step 5: Splitting videos by episode")
        check_ffmpeg()
        split_videos(src_dir, dst_dir, episodes_df, chunk_size=chunk_size)
    else:
        logger.info("Step 5: Skipping video conversion (--skip-videos)")

    # 6. Copy and update info.json
    logger.info("=" * 60)
    logger.info("Step 6: Updating info.json with v2.x path patterns")
    update_info_json(src_meta_dir, dst_meta_dir, info_json)

    # 7. Copy stats.json
    logger.info("=" * 60)
    logger.info("Step 7: Copying stats.json")
    stats_src = src_meta_dir / "stats.json"
    if stats_src.exists():
        shutil.copy2(stats_src, dst_meta_dir / "stats.json")
        logger.info(f"Copied {stats_src} -> {dst_meta_dir / 'stats.json'}")
    else:
        logger.warning("stats.json not found in source, will be auto-generated during training")

    logger.info("=" * 60)
    logger.info(f"Conversion complete. Output: {dst_dir}")


if __name__ == "__main__":
    main()
