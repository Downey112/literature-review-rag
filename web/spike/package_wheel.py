"""Reject pure fallback wheels and package the compiled test artifact."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

source, destination, license_file = map(Path, sys.argv[1:])
wheels = list(source.glob('*.whl'))
if len(wheels) != 1:
    raise SystemExit(f'Expected one wheel, got {len(wheels)}')
wheel = wheels[0]
if 'cp313' not in wheel.name or 'pyodide' not in wheel.name or 'none-any' in wheel.name:
    raise SystemExit(f'Not a compiled target wheel: {wheel.name}')
with zipfile.ZipFile(wheel) as archive:
    extensions = [name for name in archive.namelist() if name.startswith('rapidfuzz/') and name.endswith('.so')]
    if not any('fuzz_cpp' in name for name in extensions):
        raise SystemExit('No compiled fuzz_cpp extension in wheel')
destination.mkdir(parents=True, exist_ok=True)
shutil.copy2(wheel, destination / wheel.name)
shutil.copy2(license_file, destination / 'LICENSE')
manifest = {'wheel': wheel.name, 'sha256': hashlib.sha256(wheel.read_bytes()).hexdigest(),
            'extensions': extensions, 'sourceVersion': '3.14.7', 'targetPyodide': '0.29.3'}
(destination / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
print(json.dumps(manifest, indent=2))
