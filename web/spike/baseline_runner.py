"""Produce native/pure baselines; fail on any exact test or score mismatch."""
import argparse
import json
import os
import sys
from pathlib import Path

SPIKE = Path(__file__).resolve().parent
ROOT = SPIKE.parent.parent
args = argparse.ArgumentParser()
args.add_argument('--pure', action='store_true')
pure = args.parse_args().pure
os.environ['RAPIDFUZZ_IMPLEMENTATION'] = 'python' if pure else 'cpp'
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
from parity_capture import freeze, run_suite
result = run_suite()
print(result['stdout'])
name = 'pure' if pure else 'native'
if pure:
    from comparison import compare
    baseline = json.loads((SPIKE / 'native-baseline.json').read_text(encoding='utf-8'))
    result['comparison'] = compare(baseline, result, str(SPIKE / 'expanded-diff.json'))
    result['scoreParity'] = result['comparison']['scoreParity']
    result['testParity'] = result['comparison']['testParity'] and result['comparison']['decisionParity']
(SPIKE / f'{name}-baseline.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps({'mode': name, 'tests': len(result['tests']), 'scores': len(result['scores']), 'exitCode': result['exitCode'], 'elapsedSeconds': result['elapsedSeconds'], 'implementation': result['implementations'], 'comparison': result.get('comparison'), 'probes': result['probes']['count']}, indent=2))
raise SystemExit(0 if result['exitCode'] == 0 and result.get('scoreParity', True) and result.get('testParity', True) else 1)
