"""Source-lock regression tests; mutate only an isolated TMPDIR copy."""
import ast
import importlib.util
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from typing import Any
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location('extract_under_test', HERE / 'extract.py')
assert spec is not None and spec.loader is not None
extract: Any = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extract)


class ExtractLockTests(unittest.TestCase):
    def setUp(self):
        scratch = Path(os.environ.get('TMPDIR') or ROOT.parent / 'hermes/cache/scratch')
        scratch.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(prefix='lr-extract-', dir=scratch)
        self.root = Path(self.tmp.name)
        self.original_root = extract.ROOT
        extract.ROOT = self.root
        (self.root / 'web/build').mkdir(parents=True)
        for name in (*extract.WHOLE, *extract.SELECTIONS):
            shutil.copyfile(ROOT / name, self.root / name)
        shutil.copyfile(ROOT / 'web/build/manifest.json', self.root / 'web/build/manifest.json')
        self.output = self.root / 'web/public/python'

    def tearDown(self):
        extract.ROOT = self.original_root
        self.tmp.cleanup()

    def assert_rejected(self, message):
        with self.assertRaisesRegex(RuntimeError, message):
            extract.build()
        self.assertFalse(self.output.exists(), 'Output created before validation')

    def test_current_lock_passes(self):
        extract.build()
        self.assertEqual({p.name for p in self.output.iterdir()},
                         {*extract.WHOLE, *(entry[0] for entry in extract.MODULES)})

    def test_changed_whole_source_fails(self):
        source = self.root / 'apa.py'
        source.write_bytes(source.read_bytes() + b'\n# drift\n')
        self.assert_rejected('Upstream source lock changed')

    def test_changed_selection_fails(self):
        source = self.root / 'streamlit_app.py'
        text = source.read_text(encoding='utf-8')
        self.assertEqual(text.count('EXCEL_WIDTHS ='), 1)
        source.write_text(text.replace('EXCEL_WIDTHS =', 'EXCEL_WIDTHS  ='), encoding='utf-8')
        self.assert_rejected('Upstream source lock changed')

    def test_missing_selection_fails(self):
        source = self.root / 'streamlit_app.py'
        text = source.read_text(encoding='utf-8')
        node = next(n for n in ast.parse(text).body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == 'EXCEL_WIDTHS' for t in n.targets))
        lines = text.splitlines(keepends=True)
        del lines[node.lineno - 1:node.end_lineno]
        source.write_text(''.join(lines), encoding='utf-8')
        self.assert_rejected('Missing names')

    def test_nested_missing_global_rejected(self):
        text = 'def outer():\n    def inner():\n        return missing_dependency()\n    return inner()\n'
        with self.assertRaisesRegex(RuntimeError, 'missing_dependency'):
            extract.verify_globals(text, 'nested.py')

    def test_generated_drift_rejected_without_rewrite(self):
        extract.build()
        extract.build(check=True)
        generated = self.output / 'app_helpers.py'
        generated.write_bytes(generated.read_bytes() + b'\n# unwanted hand edit\n')
        changed = generated.read_bytes()
        with self.assertRaisesRegex(RuntimeError, 'Generated output drift'):
            extract.build(check=True)
        self.assertEqual(generated.read_bytes(), changed)

    def test_whole_file_lf_crlf_equivalence(self):
        source = self.root / 'apa.py'
        canonical = source.read_bytes().replace(b'\r\n', b'\n')
        locks = []
        for data in (canonical, canonical.replace(b'\n', b'\r\n')):
            source.write_bytes(data)
            locks.append(extract.collect()[0])
            extract.build()
            extract.build(check=True)
            self.assertEqual((self.output / 'apa.py').read_bytes(), canonical)
        self.assertEqual(locks[0], locks[1])

    def test_invalid_dependency_fails_before_any_write_or_lock_init(self):
        original_lock = (self.root / 'web/build/manifest.json').read_bytes()
        bad = ('bad.py', 'streamlit_app.py', extract.MATRIX_EXPORTS, 'missing_dependency()\n')
        with patch.object(extract, 'MODULES', extract.MODULES + (bad,)):
            with self.assertRaisesRegex(RuntimeError, 'missing_dependency'):
                extract.build(initialize=True)
        self.assertFalse(self.output.exists())
        self.assertEqual((self.root / 'web/build/manifest.json').read_bytes(), original_lock)


if __name__ == '__main__':
    unittest.main(verbosity=2)
