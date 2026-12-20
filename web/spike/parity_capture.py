"""Run upstream tests and capture exact RapidFuzz calls without changing logic."""
import contextlib
import functools
import io
import json
import time
import pytest


def freeze(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): freeze(v) for k, v in value.items()}
    return [freeze(v) for v in value]


class Capture:
    def __init__(self):
        self.tests = {}

    def pytest_runtest_logreport(self, report):
        if report.when == 'call' or (report.when in ('setup', 'teardown') and report.failed):
            self.tests[report.nodeid] = report.outcome


def run_suite():
    import rapidfuzz.fuzz as fuzz
    original = {name: getattr(fuzz, name) for name in ('ratio', 'partial_ratio_alignment')}
    scores = {}
    def wrap(name):
        @functools.wraps(original[name])
        def capture(*args, **kwargs):
            result = original[name](*args, **kwargs)
            key = json.dumps([name, freeze(args), freeze(kwargs)], sort_keys=True, ensure_ascii=False)
            scores[key] = freeze(result)
            return result
        return capture
    for name in original:
        setattr(fuzz, name, wrap(name))
    plugin = Capture()
    out, err = io.StringIO(), io.StringIO()
    started = time.perf_counter()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = int(pytest.main(['-q', '-p', 'no:cacheprovider', 'test_grounding.py', 'test_auto_flips.py'], plugins=[plugin]))
            from expanded_probes import run_probes
            probes = run_probes(scores)
    finally:
        for name, function in original.items():
            setattr(fuzz, name, function)
    return {'tests': plugin.tests, 'exitCode': code, 'scores': scores, 'probes': probes,
            'elapsedSeconds': time.perf_counter() - started,
            'stdout': out.getvalue(), 'stderr': err.getvalue(),
            'implementations': {name: function.__module__ for name, function in original.items()}}
