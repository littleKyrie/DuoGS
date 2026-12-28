"""Personal machine defaults for launchers. Print with python experiment_hosts.py.
The GPU lists are allocation examples, not a live inventory or a project rule.
"""
import json

DATA = "/mnt/data0/4DGS_Dataset/DualGS_Dataset"
HOSTS = {
    "linux3090": {
        "project": "/mnt/data0/4DGS_Projects/DuoGS",
        "package": DATA + "/actor4_bass_v1_074_115",
        "original": DATA + "/4K_Actor4_Bass/image_white_undistortion",
        "gpu": "RTX 3090",
        "devices": [0, 1, 2],
        "launch": "detached",
        "auto_resume": False,
        "notes": "V2 Actor4: D, X, D-same. Shared Linux warmup. Enable fused SSIM manually before launch.",
    },
    "win5080": {
        "project": r"E:\3dgs-exp\DuoGS",
        "os": "Windows 10",
        "gpu": "RTX 5080",
        "devices": [0],
        "auto_resume": True,
        "notes": "Local runs: prefer a process watcher and checkpoint resume. V2 manual Binding uses watch_v2_binding.ps1.",
    },
    "win5090d": {
        "project": r"E:\3dgs-exp\DuoGS",
        "os": "Windows 11",
        "gpu": "RTX 5090 D v2",
        "devices": [0],
        "auto_resume": False,
        "notes": "V2 Actor4: independent G/D motion and regular A bindings. Use check_v2_status.ps1 for queue status.",
    },
}

if __name__ == "__main__":
    print(json.dumps(HOSTS, indent=2, ensure_ascii=False))
