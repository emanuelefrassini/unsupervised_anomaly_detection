import os
import subprocess
from pathlib import Path
import pandas as pd

WORK_ROOT = Path(os.environ.get("CAG_WORK_ROOT", "data")).expanduser().resolve()
LOG_DIR = WORK_ROOT / 'Output' / 'Features' / 'rgbpose'

input_root = WORK_ROOT / "Videos_10s" / "temp_input"
output_root = WORK_ROOT / "Videos_10s_processed" / "temp_output"

def log_message(msg):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with (LOG_DIR / "debug_log.txt").open("a") as f:
        f.write(msg + "\n")

def can_open_video(path):
    log_message(f"Trying to open {path}")
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=index",
        "-of", "csv=p=0",
        str(path)
    ]
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return True
    except subprocess.CalledProcessError:
        return False

def get_shape(input_path):
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "csv=s=x:p=0",
        str(input_path)
    ]
    output = subprocess.check_output(cmd).decode().strip()
    w, h = map(int, output.split('x'))
    return w, h

def compress_video(input_path_str):
    input_path = Path(input_path_str)
    relative_path = input_path.relative_to(input_root)
    output_path = output_root / relative_path.with_suffix(".mp4")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    log_message(f"Output path is {output_path}")

    # If already exists and is readable, skip
    if output_path.exists() and can_open_video(output_path):
        print(f"Video opens fine, skipping: {input_path}")
        log_message(f"Skipping already valid: {output_path}")
        return None

    try:
        w, h = get_shape(input_path)
        target_size = 540
        scale_str = f"-vf scale=-2:{target_size}" if w >= h else f"-vf scale={target_size}:-2"

        cmd_cpu = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(input_path),
            *scale_str.split(),
            "-c:v", "libx264",
            "-crf", "23",
            "-preset", "medium",
            str(output_path)
        ]
        subprocess.run(cmd_cpu, check=True)
        print(f"Compressed video: {input_path} → {output_path}")
        log_message(f"Compressed: {input_path} to {output_path}")
        return None

    except subprocess.CalledProcessError as e_cpu:
        msg = f"Failed to compress {input_path} with CPU encoding: {e_cpu}"
        print(msg)
        log_message(msg)
        return str(input_path)
    except Exception as e:
        msg = f"Failed to process {input_path}: {e}"
        print(msg)
        log_message(msg)
        return str(input_path)

# Read failed folders from text file
file_path = LOG_DIR / "failed_files.txt"
lines = file_path.read_text(encoding="utf-8").splitlines() if file_path.is_file() else []
failed_fileslist = [line.strip().split(":")[1].strip() for line in lines if "Failed config:" in line]

# Main processing
if __name__ == "__main__":
    video_paths = [p for p in input_root.rglob("*.mkv")]# if p.parent.name in failed_fileslist]
    failed_files = []

    for path in video_paths:
        result = compress_video(str(path))
        if result is not None:
            failed_files.append(result)

    failed_folders = set(Path(f).parent.name for f in failed_files)

    if failed_folders:
        df_failed = pd.DataFrame({"Failed folders": list(failed_folders)})
        df_failed.to_excel("failed_folders.xlsx", index=False)
        print("Saved failed folders to failed_folders.xlsx")
    else:
        print("No failed files detected.")

    input_folders = {p.name for p in input_root.iterdir() if p.is_dir()}
    output_folders = {p.name for p in output_root.iterdir() if p.is_dir()}

    missing_folders = input_folders - output_folders - failed_folders

    if missing_folders:
        print(f"Missing folders (not processed and not failed): {missing_folders}")
        df_missing = pd.DataFrame({"Missing folders": list(missing_folders)})
        df_missing.to_excel("missing_folders.xlsx", index=False)
    else:
        print("All folders accounted for (either processed or failed).")
