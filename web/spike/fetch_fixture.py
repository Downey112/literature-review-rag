"""Fetch a pinned public test PDF locally; do not redistribute the paper."""
import hashlib
import os
from pathlib import Path
import tempfile
import urllib.request

FIXTURE_URL = 'https://arxiv.org/pdf/1706.03762v7'
EXPECTED_SHA256 = 'bdfaa68d8984f0dc02beaca527b76f207d99b666d31d1da728ee0728182df697'
FIXTURE_PATH = Path(__file__).resolve().parent / 'reading-fixture.pdf'


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_fixture():
    if FIXTURE_PATH.exists():
        if sha256(FIXTURE_PATH) != EXPECTED_SHA256:
            raise RuntimeError('Existing PDF fixture hash mismatch; refusing overwrite')
        return FIXTURE_PATH
    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='wb', dir=FIXTURE_PATH.parent,
                                         prefix='.reading-', suffix='.part', delete=False) as target:
            temporary = Path(target.name)
            with urllib.request.urlopen(FIXTURE_URL, timeout=60) as response:
                for chunk in iter(lambda: response.read(1024 * 1024), b''):
                    target.write(chunk)
        if sha256(temporary) != EXPECTED_SHA256:
            raise RuntimeError('Downloaded PDF fixture hash mismatch; refusing install')
        os.replace(temporary, FIXTURE_PATH)
        return FIXTURE_PATH
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    print(f'PASS: pinned fixture verified: {ensure_fixture()} ({EXPECTED_SHA256})')
