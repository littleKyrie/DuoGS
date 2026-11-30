"""Sample total NVIDIA GPU memory while running a training command."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys


def sample(nvidia_smi):
    return subprocess.run(
        [nvidia_smi, "--query-gpu=timestamp,index,memory.used", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=5,
    ).stdout


def record(output, command, nvidia_smi):
    baseline = sample(nvidia_smi)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as log:
        log.write("timestamp,gpu_index,device_memory_used_mib\n")
        log.write(baseline)
        log.flush()
        print(f"Recording whole-device GPU memory to {output}", flush=True)
        with subprocess.Popen(command) as training:
            while True:
                try:
                    return training.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
                try:
                    log.write(sample(nvidia_smi))
                    log.flush()
                except (OSError, subprocess.SubprocessError) as error:
                    print(f"GPU memory sampling stopped: {error}", file=sys.stderr, flush=True)
                    return training.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New CSV file")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Command and arguments after --")
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("Supply a training command after --")
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        parser.error("nvidia-smi was not found")
    return record(args.output, command, nvidia_smi)


if __name__ == "__main__":
    sys.exit(main())
