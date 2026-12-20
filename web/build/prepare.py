"""Self-host pinned Pyodide 0.29.3 and PDF.js, write licence notices, build web/dist.

Trust chain (no unverified byte is ever written into web/public/vendor):
  1. npm registry metadata gives each tarball's sha512 `integrity`; the tarball is
     verified against it AND against web/build/vendor.lock.json (pinned on the
     first reviewed run with --update-lock).
  2. pyodide.js from the verified tarball must equal the SHA-256 hard-coded in
     web/public/python-worker.js (checked again at runtime by the worker).
  3. Pyodide packages come from the official CDN and must match the sha256 in the
     verified pyodide-lock.json (Pyodide re-checks them at load time).
  4. Every vendored file's SHA-256 is pinned in vendor.lock.json; later runs and
     --check fail on any drift.

Downloads are treated as data: tarballs are read member by member (no extractall,
no path from the archive is used for writing), nothing downloaded is executed.

Usage (from the worktree root):
  python web/build/prepare.py --update-lock   first run: pins integrity values (review the output)
  python web/build/prepare.py                 normal run: fetch/verify, vendor, notices, web/dist
  python web/build/prepare.py --offline       same, from web/build/.cache only
  python web/build/prepare.py --check         offline: verify vendored files against the lock
Standard library only.
"""
import argparse
import base64
import email.parser
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tarfile
import urllib.parse
import urllib.request
import zipfile

WEB = Path(__file__).resolve().parents[1]
PUBLIC = WEB / 'public'
VENDOR = PUBLIC / 'vendor'
DIST = WEB / 'dist'
CACHE = WEB / 'build' / '.cache' / 'downloads'
LOCK = WEB / 'build' / 'vendor.lock.json'
NOTICES = PUBLIC / 'THIRD_PARTY_NOTICES.txt'
DIST_MARKER = '.prepared-by-web-build'

PYODIDE_VERSION = '0.29.3'
PDFJS_VERSION = '4.10.38'
PYODIDE_CDN = f'https://cdn.jsdelivr.net/pyodide/v{PYODIDE_VERSION}/full/'
PYODIDE_LICENSE_URL = f'https://raw.githubusercontent.com/pyodide/pyodide/{PYODIDE_VERSION}/LICENSE'
# Must match py.loadPackage([...]) in web/public/python-worker.js.
PYODIDE_PACKAGES = ['typing-extensions', 'wcwidth', 'lxml', 'pandas', 'micropip']
PYODIDE_CORE = ['pyodide.js', 'pyodide.asm.js', 'pyodide.asm.wasm', 'python_stdlib.zip', 'pyodide-lock.json']
# Served names: .js instead of .mjs so any static server sends a JavaScript MIME type.
PDFJS_FILES = {'build/pdf.min.mjs': 'pdf.min.js', 'build/pdf.worker.min.mjs': 'pdf.worker.min.js',
               'LICENSE': 'LICENSE'}
PDFJS_DIRS = ('cmaps/', 'standard_fonts/', 'wasm/')

ALLOWED_HOSTS = {'registry.npmjs.org', 'cdn.jsdelivr.net', 'raw.githubusercontent.com'}
MAX_TARBALL = 80 * 1024 * 1024
MAX_FILE = 60 * 1024 * 1024
MAX_LICENSE = 256 * 1024
USER_AGENT = 'lr-matrix-prepare/1'


class PrepareError(RuntimeError):
    pass


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def sri_sha512(data):
    return 'sha512-' + base64.b64encode(hashlib.sha512(data).digest()).decode('ascii')


def fetch(url, limit):
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != 'https' or parts.hostname not in ALLOWED_HOSTS:
        raise PrepareError(f'Refusing non-allowlisted URL: {url}')
    request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        final = urllib.parse.urlsplit(response.geturl())
        if final.scheme != 'https' or final.hostname not in ALLOWED_HOSTS:
            raise PrepareError(f'Redirected to non-allowlisted URL: {response.geturl()}')
        data = response.read(limit + 1)
    if len(data) > limit:
        raise PrepareError(f'Download larger than {limit} bytes: {url}')
    return data


def cache_path(url):
    name = re.sub(r'[^A-Za-z0-9._-]', '_', urllib.parse.urlsplit(url).path.rsplit('/', 1)[-1]) or 'download'
    return CACHE / f'{sha256(url.encode())[:12]}-{name}'


def cached_fetch(url, limit, check, offline):
    """Return verified bytes; `check(data)` raises on mismatch. Cache only verified data."""
    path = cache_path(url)
    if path.is_file():
        data = path.read_bytes()
        try:
            check(data)
            return data
        except PrepareError:
            if offline:
                raise
            path.unlink()
    if offline:
        raise PrepareError(f'--offline: not in cache: {url}')
    data = fetch(url, limit)
    check(data)
    CACHE.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.part')
    temporary.write_bytes(data)
    os.replace(temporary, path)
    return data


def npm_tarball(name, version, lock, update, offline):
    pinned = lock.get('npm', {}).get(name)
    if offline:
        if not pinned:
            raise PrepareError(f'--offline needs a pinned lock entry for {name}')
        meta = {'version': pinned['version'], 'dist': {'integrity': pinned['integrity'],
                                                       'tarball': pinned['tarball']}}
    else:
        meta = json.loads(fetch(f'https://registry.npmjs.org/{name}/{version}', 4 * 1024 * 1024))
    dist = meta.get('dist') or {}
    integrity, tarball = dist.get('integrity', ''), dist.get('tarball', '')
    if meta.get('version') != version or not integrity.startswith('sha512-') or not tarball:
        raise PrepareError(f'Unexpected npm metadata for {name}@{version}')
    if urllib.parse.urlsplit(tarball).hostname != 'registry.npmjs.org':
        raise PrepareError(f'Tarball not on registry.npmjs.org: {tarball}')
    entry = {'version': version, 'integrity': integrity, 'tarball': tarball}
    if pinned and pinned != entry:
        raise PrepareError(f'{name}: registry metadata differs from vendor.lock.json '
                           f'(locked {pinned}, got {entry}); review before --update-lock')
    if not pinned and not update:
        raise PrepareError(f'{name}: not pinned; run once with --update-lock and review the values')

    def check(data):
        if sri_sha512(data) != integrity:
            raise PrepareError(f'{name}: tarball sha512 does not match npm integrity')
    data = cached_fetch(tarball, MAX_TARBALL, check, offline)
    print(f'OK  {name}@{version} tarball {len(data)} bytes, {integrity[:30]}...')
    return entry, data


def tar_members(data, select):
    """{archive path relative to package/: bytes} for regular files chosen by select(rel)."""
    out = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as archive:
        for member in archive:
            if not member.isfile():
                continue
            path = PurePosixPath(member.name)
            if path.is_absolute() or '..' in path.parts or len(path.parts) < 2:
                continue
            rel = PurePosixPath(*path.parts[1:]).as_posix()  # strip leading "package/"
            if not select(rel):
                continue
            if member.size > MAX_FILE:
                raise PrepareError(f'Archive member too large: {member.name}')
            handle = archive.extractfile(member)
            out[rel] = handle.read()
    return out


def safe_name(name):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._+-]*', name):
        raise PrepareError(f'Unsafe file name: {name!r}')
    return name


def worker_pyodide_sha():
    text = (PUBLIC / 'python-worker.js').read_text(encoding='utf-8')
    match = re.search(r"PYODIDE_SHA='([0-9a-f]{64})'", text)
    if not match:
        raise PrepareError('PYODIDE_SHA not found in python-worker.js')
    return match.group(1)


def worker_packages():
    text = (PUBLIC / 'python-worker.js').read_text(encoding='utf-8')
    match = re.search(r'loadPackage\(\[([^\]]*)\]\)', text)
    names = re.findall(r"'([^']+)'", match.group(1)) if match else []
    if sorted(names) != sorted(PYODIDE_PACKAGES):
        raise PrepareError(f'python-worker.js loads {names}, prepare.py vendors {PYODIDE_PACKAGES}')


def pyodide_files(lock, update, offline):
    entry, data = npm_tarball('pyodide', PYODIDE_VERSION, lock, update, offline)
    core = tar_members(data, lambda rel: rel in PYODIDE_CORE or rel in ('LICENSE', 'LICENSE.md'))
    missing = [name for name in PYODIDE_CORE if name not in core]
    if missing:
        raise PrepareError(f'pyodide npm tarball lacks {missing}')
    if sha256(core['pyodide.js']) != worker_pyodide_sha():
        raise PrepareError('pyodide.js does not match PYODIDE_SHA pinned in python-worker.js')
    print('OK  pyodide.js matches PYODIDE_SHA in python-worker.js')
    pyodide_lock = json.loads(core['pyodide-lock.json'])
    # 0.29.3 ships metadata reporting 0.28.0.dev0; npm and CDN bytes matched 2026-12-20.
    if sha256(core['pyodide-lock.json']) != '3256ffc76388de0e37f4b34d42ab484268d1afc675179ff97b2a5bb14f84ccac':
        raise PrepareError('pyodide-lock.json SHA-256 mismatch')
    packages = {key.lower(): value for key, value in pyodide_lock['packages'].items()}
    wanted, todo = set(), [p.lower() for p in PYODIDE_PACKAGES]
    while todo:
        name = todo.pop()
        if name in wanted:
            continue
        if name not in packages:
            raise PrepareError(f'{name} not in pyodide-lock.json')
        wanted.add(name)
        todo.extend(d.lower() for d in packages[name].get('depends', []))
    files = {f'pyodide/{name}': core[name] for name in PYODIDE_CORE}
    licence = core.get('LICENSE') or core.get('LICENSE.md')
    extra = {}
    if licence is None:
        pinned = lock.get('extra', {}).get('pyodide/LICENSE')
        if not pinned and not update:
            raise PrepareError('Pyodide LICENSE not in tarball and not pinned; run --update-lock')

        def check(blob):
            if pinned and sha256(blob) != pinned:
                raise PrepareError('Pyodide LICENSE hash differs from vendor.lock.json')
        licence = cached_fetch(PYODIDE_LICENSE_URL, MAX_LICENSE, check, offline)
        extra['pyodide/LICENSE'] = sha256(licence)
    files['pyodide/LICENSE'] = licence
    for name in sorted(wanted):
        info = packages[name]
        file_name, expected = safe_name(info['file_name']), info['sha256']

        def check(blob, expected=expected, file_name=file_name):
            if sha256(blob) != expected:
                raise PrepareError(f'{file_name}: sha256 differs from pyodide-lock.json')
        files[f'pyodide/{file_name}'] = cached_fetch(PYODIDE_CDN + file_name, MAX_FILE, check, offline)
        print(f'OK  {file_name} matches pyodide-lock.json')
    return entry, files, extra, {name: packages[name] for name in wanted}


def pdfjs_files(lock, update, offline):
    entry, data = npm_tarball('pdfjs-dist', PDFJS_VERSION, lock, update, offline)
    members = tar_members(data, lambda rel: rel in PDFJS_FILES or rel.startswith(PDFJS_DIRS))
    missing = [name for name in PDFJS_FILES if name not in members]
    if missing:
        raise PrepareError(f'pdfjs-dist tarball lacks {missing}')
    files = {}
    for rel, blob in members.items():
        target = PDFJS_FILES.get(rel, rel)
        for part in target.split('/'):
            safe_name(part)
        files[f'pdfjs/{target}'] = blob
    print(f'OK  pdfjs-dist: {len(files)} files')
    return entry, files


def install(files):
    """Write into a staging dir, then swap web/public/vendor/{pyodide,pdfjs}."""
    stage = WEB / 'build' / '.cache' / 'stage'
    if stage.exists():
        shutil.rmtree(stage)
    for rel, blob in files.items():
        target = stage / rel
        if stage.resolve() not in target.resolve().parents:
            raise PrepareError(f'Path escapes staging dir: {rel}')
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(blob)
    for top in ('pyodide', 'pdfjs'):
        destination = VENDOR / top
        if destination.exists():
            shutil.rmtree(destination)
        os.replace(stage / top, destination)
    shutil.rmtree(stage, ignore_errors=True)


def vendored_hashes():
    out = {}
    for top in ('pyodide', 'pdfjs'):
        root = VENDOR / top
        if root.is_dir():
            for path in sorted(root.rglob('*')):
                if path.is_file():
                    out[path.relative_to(VENDOR).as_posix()] = sha256(path.read_bytes())
    return out


def wheel_notice(path):
    """Name, version, licence and the licence files embedded in a wheel's dist-info."""
    with zipfile.ZipFile(path) as wheel:
        names = wheel.namelist()
        meta_name = next((n for n in names if re.fullmatch(r'[^/]+\.dist-info/METADATA', n)), None)
        if meta_name is None:
            return f'{path.name}\n  (no METADATA found)\n'
        meta = email.parser.Parser().parsestr(wheel.read(meta_name).decode('utf-8', 'replace'))
        licence = meta.get('License-Expression') or (meta.get('License') or '').strip().splitlines()[0:1]
        if isinstance(licence, list):
            licence = licence[0] if licence else ''
        classifiers = [c.split('::')[-1].strip() for c in meta.get_all('Classifier') or [] if c.startswith('License ::')]
        lines = [f"{meta.get('Name')} {meta.get('Version')}  ({path.name})",
                 f"  Licence: {licence or ', '.join(classifiers) or 'see licence files below'}",
                 f"  Home: {meta.get('Home-page') or ''}".rstrip()]
        dist_info = meta_name.split('/')[0]
        for name in names:
            leaf = name.rsplit('/', 1)[-1].upper()
            if name.startswith(dist_info + '/') and (name.startswith(dist_info + '/licenses/')
                    or leaf.startswith(('LICENSE', 'LICENCE', 'COPYING', 'NOTICE', 'AUTHORS'))):
                info = wheel.getinfo(name)
                if info.is_dir() or info.file_size > MAX_LICENSE:
                    continue
                lines.append(f'  --- {name} ---')
                lines.append(wheel.read(name).decode('utf-8', 'replace').rstrip())
        return '\n'.join(lines) + '\n'


def write_notices(pyodide_packages):
    sections = [
        'THIRD-PARTY NOTICES\n'
        'This site serves, unmodified, the open-source components listed below. Generated by web/build/prepare.py.\n',
        f'=== Pyodide {PYODIDE_VERSION} (Mozilla Public License 2.0) https://pyodide.org ===\n'
        + (VENDOR / 'pyodide' / 'LICENSE').read_text(encoding='utf-8', errors='replace'),
        f'=== PDF.js (pdfjs-dist {PDFJS_VERSION}, Apache License 2.0) https://mozilla.github.io/pdf.js/ ===\n'
        + (VENDOR / 'pdfjs' / 'LICENSE').read_text(encoding='utf-8', errors='replace'),
    ]
    for licence in sorted((VENDOR / 'pdfjs').rglob('LICENSE*')):
        if licence.parent != VENDOR / 'pdfjs':
            sections.append(f'=== PDF.js bundled data: {licence.relative_to(VENDOR).as_posix()} ===\n'
                            + licence.read_text(encoding='utf-8', errors='replace'))
    if (VENDOR / 'RapidFuzz-LICENSE').is_file():
        sections.append('=== RapidFuzz 3.14.7 (compiled wheel vendored in /vendor) ===\n'
                        + (VENDOR / 'RapidFuzz-LICENSE').read_text(encoding='utf-8', errors='replace'))
    wheels = sorted(VENDOR.glob('*.whl')) + sorted((VENDOR / 'pyodide').glob('*.whl'))
    sections.append('=== Python packages (from each wheel\'s own metadata) ===\n'
                    + '\n'.join(wheel_notice(w) for w in wheels))
    shared = sorted(n for n, info in pyodide_packages.items() if not info['file_name'].endswith('.whl'))
    if shared:
        sections.append('=== Shared libraries bundled by Pyodide (licence not embedded in the archive) ===\n'
                        + '\n'.join(f"{n} {pyodide_packages[n].get('version', '')}: see "
                                    f'https://github.com/pyodide/pyodide/tree/{PYODIDE_VERSION}/packages'
                                    for n in shared) + '\n')
    NOTICES.write_text('\n\n'.join(s.rstrip() + '\n' for s in sections), encoding='utf-8', newline='\n')
    print(f'OK  wrote {NOTICES.relative_to(WEB.parent)}')


def build_dist():
    if DIST.exists():
        if not (DIST / DIST_MARKER).is_file():
            raise PrepareError(f'{DIST} exists but was not made by prepare.py; refusing to delete it')
        shutil.rmtree(DIST)
    shutil.copytree(PUBLIC, DIST, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.*'))
    (DIST / DIST_MARKER).write_text('Generated; safe to delete.\n', encoding='utf-8')
    count = sum(1 for p in DIST.rglob('*') if p.is_file())
    print(f'OK  built {DIST.relative_to(WEB.parent)} ({count} files)')


def check_only():
    lock = json.loads(LOCK.read_text(encoding='utf-8')) if LOCK.is_file() else {}
    pinned = lock.get('files')
    if not pinned:
        raise PrepareError('vendor.lock.json has no pinned files; run prepare.py --update-lock')
    actual = vendored_hashes()
    bad = sorted(k for k in set(pinned) | set(actual) if pinned.get(k) != actual.get(k))
    if bad:
        raise PrepareError(f'Vendored files differ from lock: {bad[:10]}{" ..." if len(bad) > 10 else ""}')
    for asset in ('pyodide/pyodide.js', 'pdfjs/pdf.min.js', 'pdfjs/pdf.worker.min.js'):
        if asset not in actual:
            raise PrepareError(f'Missing {asset}')
    if actual['pyodide/pyodide.js'] != worker_pyodide_sha():
        raise PrepareError('pyodide.js differs from PYODIDE_SHA in python-worker.js')
    if not NOTICES.is_file():
        raise PrepareError('THIRD_PARTY_NOTICES.txt missing')
    print(f'PASS: {len(actual)} vendored files match vendor.lock.json')


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--update-lock', action='store_true', help='pin current registry integrity and file hashes')
    mode.add_argument('--offline', action='store_true', help='use web/build/.cache only')
    mode.add_argument('--check', action='store_true', help='verify vendored files against the lock; no network')
    parser.add_argument('--no-dist', action='store_true', help='skip building web/dist')
    args = parser.parse_args()
    if args.check:
        check_only()
        return
    worker_packages()
    lock = json.loads(LOCK.read_text(encoding='utf-8')) if LOCK.is_file() else {}
    py_entry, files, extra, py_packages = pyodide_files(lock, args.update_lock, args.offline)
    pdf_entry, pdf = pdfjs_files(lock, args.update_lock, args.offline)
    files.update(pdf)
    hashes = {rel: sha256(blob) for rel, blob in files.items()}
    if not args.update_lock:
        pinned = lock.get('files', {})
        bad = sorted(k for k in set(pinned) | set(hashes) if pinned.get(k) != hashes.get(k))
        if bad:
            raise PrepareError(f'Verified downloads differ from pinned file hashes: {bad[:10]}')
    install(files)
    if vendored_hashes() != hashes:
        raise PrepareError('Written vendor files do not match verified bytes')
    if args.update_lock:
        new_lock = {
            'comment': 'Pinned by web/build/prepare.py --update-lock. Review diffs before committing.',
            'npm': {'pyodide': py_entry, 'pdfjs-dist': pdf_entry},
            'extra': extra or lock.get('extra', {}),
            'files': dict(sorted(hashes.items())),
        }
        LOCK.write_text(json.dumps(new_lock, indent=2) + '\n', encoding='utf-8', newline='\n')
        print(f'OK  pinned {len(hashes)} files in {LOCK.relative_to(WEB.parent)}')
        print(f"    pyodide {py_entry['integrity']}\n    pdfjs-dist {pdf_entry['integrity']}")
    write_notices(py_packages)
    if not args.no_dist:
        build_dist()
    print(f'PASS: vendored {len(hashes)} verified files (Pyodide {PYODIDE_VERSION}, pdfjs-dist {PDFJS_VERSION})')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f'FAIL: {exc}', file=sys.stderr)
        raise SystemExit(1)
