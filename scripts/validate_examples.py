"""Reproduce the shipped validation set; run from the project root.

Every preview runs in a fresh process to measure peak RSS independently.
Existing outputs are verified and reused; use a new --output for a new benchmark.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=Path('examples/validated'))
    args = parser.parse_args()
    cases = [
        ('seed-7-log',7,'log',[]),
        ('seed-42-log',42,'log',[]),
        ('seed-93-log',93,'log',[]),
        ('seed-42-linear',42,'linear',[]),
        ('seed-42-backed',42,'log',['--backing','--backing-wrap-radius-mm','3','--backing-margin-mm','0.6']),
        ('seed-42-draft',42,'log',['--pitch-mm','0.1']),
    ]
    results = []
    for name,seed,material,extra in cases:
        directory = args.output/name
        if directory.exists():
            subprocess.run([sys.executable,'-m','glowflake','inspect',str(directory),'--json'],check=True,capture_output=True)
            result = json.loads((directory/'benchmark.json').read_text())
        else:
            command = [sys.executable,'-m','glowflake','preview','snowflake','--filament',f'profiles/illustrative-{material}.toml',
                       '--seed',str(seed),'--output',str(directory),'--json',*extra]
            proc = subprocess.run(command,text=True,capture_output=True)
            if proc.returncode:
                raise RuntimeError(f"{name}: {proc.stderr.strip()}")
            result = json.loads(proc.stdout)
            result['case'] = name
            result.pop('output')
            (directory/'benchmark.json').write_text(json.dumps(result,indent=2)+'\n')
        metadata = json.loads((directory/'relief.json').read_text())
        result.update({'pitch_mm':metadata['grid']['mm_per_pixel'],
                       'lower_clipped_fraction':metadata['quantization']['lower_clipped_fraction'],
                       'removed_relief_fraction':metadata['manufacturing']['relief']['removed_relief_fraction'],
                       'mean_absolute_brightness_error':metadata['quantization']['mean_absolute_brightness_error']})
        results.append(result)
        print(json.dumps(result),flush=True)
    (args.output/'benchmark-summary.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__ == '__main__':
    main()
