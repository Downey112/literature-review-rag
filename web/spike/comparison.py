"""Approved behavioral gate: exact scores, high-score spans and decisions."""
import json
from parity_capture import freeze


def compare(native, actual, diff_path):
    import rapidfuzz.fuzz as fuzz
    differences, allowed = [], []
    scores = native.get('scores', {})
    for key, expected in scores.items():
        function, args, kwargs = json.loads(key)
        result = freeze(getattr(fuzz, function)(*args, **kwargs))
        before = expected[0] if isinstance(expected, list) else expected
        after = result[0] if isinstance(result, list) else result
        if before != after or (function == 'partial_ratio_alignment' and before is not None and before >= 92 and expected != result):
            differences.append({'call': key, 'native': expected, 'actual': result})
        elif expected != result:
            allowed.append({'call': key, 'native': expected, 'actual': result})
    expected_tests, actual_tests = native.get('tests', {}), actual.get('tests', {})
    tests_equal = len(expected_tests) == 124 and expected_tests == actual_tests and native.get('exitCode') == actual.get('exitCode') == 0 and all(value == 'passed' for value in actual_tests.values())
    native_probes, actual_probes = freeze(native.get('probes')), freeze(actual.get('probes'))
    decisions_equal = native_probes == actual_probes and bool(native_probes) and native_probes.get('count', 0) >= 500 and native_probes.get('highScoreRepeatedTieProbes', 0) > 0
    diff = {'scoreDifferences': differences, 'allowedSubthresholdSpanDifferences': allowed,
            'testParity': tests_equal, 'decisionParity': decisions_equal}
    if not decisions_equal:
        diff['nativeProbes'], diff['actualProbes'] = native_probes, actual_probes
    with open(diff_path, 'w', encoding='utf-8') as stream:
        json.dump(diff, stream, ensure_ascii=False, indent=2)
    return {'success': bool(tests_equal and decisions_equal and scores and not differences),
            'testParity': tests_equal, 'decisionParity': decisions_equal,
            'scoreParity': bool(scores and not differences), 'testCount': len(actual_tests),
            'probeCount': (actual_probes or {}).get('count', 0),
            'highScoreRepeatedTieProbes': (actual_probes or {}).get('highScoreRepeatedTieProbes', 0),
            'replayedCalls': len(scores), 'scoreDifferences': len(differences),
            'allowedSubthresholdSpanDifferences': len(allowed)}
