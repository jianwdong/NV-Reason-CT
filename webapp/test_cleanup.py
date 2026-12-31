"""Uploaded scans must not outlive the server, however it is stopped.

Run with:  python -m pytest webapp
"""

import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

SERVER = Path(__file__).resolve().parent / "server.py"


def start(folder):
    """A mock-mode server that keeps its uploads under `folder`."""
    folder.mkdir()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    process = subprocess.Popen(
        [sys.executable, str(SERVER), "--mock", "--port", str(port)], env={**os.environ, "TMPDIR": str(folder)}
    )
    return process, f"http://127.0.0.1:{port}"


def upload(url, scan):
    head = b'--cut\r\nContent-Disposition: form-data; name="files"; filename="scan.nii.gz"\r\n\r\n'
    request = urllib.request.Request(
        url + "/api/cases", head + scan.read_bytes() + b"\r\n--cut--\r\n",
        {"Content-Type": "multipart/form-data; boundary=cut"},
    )
    for _ in range(160):  # until the server is up
        try:
            return json.load(urllib.request.urlopen(request, timeout=30))
        except urllib.error.HTTPError:
            raise
        except OSError:
            time.sleep(0.25)
    raise AssertionError("The server did not start.")


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="needs POSIX signals")
def test_uploads_are_removed_when_the_server_is_stopped(tmp_path):
    """Closing the Terminal window sends SIGHUP; the launcher sends SIGTERM."""
    scan = tmp_path / "scan.nii.gz"
    hu = np.random.default_rng(0).integers(-1000, 1000, (32, 32, 32)).astype(np.int16)
    nib.save(nib.Nifti1Image(hu, np.diag([2.0, 2.0, 2.0, 1.0])), scan)
    servers = {name: start(tmp_path / name) for name in ("SIGTERM", "SIGHUP")}
    try:
        for name, (process, url) in servers.items():
            upload(url, scan)
            assert list((tmp_path / name).glob("nvreasonct_*/case_*/*"))
            process.send_signal(getattr(signal, name))
            process.wait(20)
        left = [name for name in servers if list((tmp_path / name).glob("nvreasonct_*"))]
        assert not left, f"uploads left behind after {left}"
    finally:
        for process, _ in servers.values():
            process.kill()
