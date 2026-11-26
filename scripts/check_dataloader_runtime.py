"""Exercise tensor FD sharing and Unix sockets using four CPU DataLoader workers."""

import argparse
import hashlib
import json
import os
import tempfile
from multiprocessing.connection import Listener
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset


def check_caches() -> dict:
    """Use Triton's own cache manager, including its atomic rename/write path."""
    from torch._inductor.runtime.cache_dir_utils import cache_dir
    from triton.runtime.cache import get_cache_manager, get_dump_manager

    cache_variables = (
        "XDG_CACHE_HOME",
        "MPLCONFIGDIR",
        "TORCH_HOME",
        "TRITON_CACHE_DIR",
        "TRITON_DUMP_DIR",
        "TRITON_OVERRIDE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "TORCH_EXTENSIONS_DIR",
        "CUDA_CACHE_PATH",
    )
    checked = {}
    for variable in cache_variables:
        directory = Path(os.environ[variable])
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=directory) as handle:
            handle.write(b"runtime-preflight")
            handle.flush()
        checked[variable] = os.path.relpath(directory)
    key = hashlib.sha256(b"sgc-runtime-cache-preflight").hexdigest()
    for factory in (get_cache_manager, get_dump_manager):
        manager = factory(key)
        path = Path(manager.put("runtime-preflight", "preflight.txt", binary=False))
        assert path.read_text() == "runtime-preflight"
    assert Path(cache_dir()) == Path(os.environ["TORCHINDUCTOR_CACHE_DIR"])
    return checked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--check-caches", action="store_true")
    args = parser.parse_args()
    with Listener() as listener:
        assert len(listener.address.encode()) < 108
        socket_length = len(listener.address.encode())
    data = torch.arange(64 * 16, dtype=torch.float32).reshape(64, 16)
    loader = DataLoader(TensorDataset(data), batch_size=2, num_workers=4)
    observed = torch.cat([batch[0] for batch in loader])
    torch.testing.assert_close(observed, data, rtol=0, atol=0)
    result = {
        "valid": True,
        "workers": 4,
        "batches": 32,
        "tensor_fd_sharing": True,
        "tmpdir": tempfile.gettempdir(),
        "unix_socket_path_bytes": socket_length,
        "scope": "CPU multiprocessing runtime only; no retry of the failed training job",
    }
    if args.check_caches:
        result["writable_caches"] = check_caches()
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
