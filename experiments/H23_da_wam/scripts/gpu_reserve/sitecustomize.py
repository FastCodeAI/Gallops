"""Hold this process's GPU memory from the start, on a shared card (H23.r2).

On a card other people's jobs fill, out of memory goes to whichever process asks for more when it is full. PyTorch
keeps freed memory in its cache instead of giving it back, so one block of DAWAM_GPU_RESERVE_GB allocated and freed
at start-up stays held by this process and serves the training's own later peaks (validation), while a job that grows
later is the one refused. Runs only when DAWAM_GPU_RESERVE_GB is set and only in run_training.py, so other interpreters that share
the path are untouched; any failure is printed, never raised, so training still starts if the card has less room.
"""

import os
import sys

_gb = os.environ.get("DAWAM_GPU_RESERVE_GB")
# Only the trainer itself: the launcher's other python calls (and any spawned helper) must not each take a block.
if _gb and os.path.basename(sys.argv[0] if sys.argv else "") == "run_training.py":
    try:
        import torch

        if torch.cuda.is_available():
            # And a ceiling: past DAWAM_GPU_CAP_GB (default 32) this process gets out of memory itself rather than
            # growing into the space other people's jobs use.
            _cap = float(os.environ.get("DAWAM_GPU_CAP_GB", "32")) * 1024**3
            _total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1.0, _cap / _total), 0)
            _block = torch.empty(int(float(_gb) * 1024**3), dtype=torch.uint8, device="cuda")
            del _block  # back to PyTorch's cache, not to the card
            print(
                f"[gpu_reserve] holding {torch.cuda.memory_reserved() / 1024**3:.1f} GiB in this process, "
                f"capped at {_cap / 1024**3:.0f} GiB",
                file=sys.stderr,
            )
    except Exception as exc:  # a reservation that fails must not stop the run
        print(f"[gpu_reserve] not reserved: {exc}", file=sys.stderr)
