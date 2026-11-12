"""Validate archived reliefs and a freshly screened seed-93 preview.

Run from the project root, after the test suite, using a NEW output directory:
    .venv/bin/python -B scripts/validate_mesh_examples.py \
        --output runs/mesh-validation --timeout 180

Five archived pairs must export; legacy seed-93-log must reject its four diagonal
contacts without changing either source file or installing an STL/report. A fresh
seed-93 preview uses the exact archived Printer/Material/Design configuration and
must export with current pre-preview width/topology screening.

Each export and the fresh preview run in separate sys.executable subprocesses.
The timeout applies to EACH worker, not the entire suite. Peak RSS includes that
worker's source inspection and report checks, but never another case or preview.
Full STLs, sidecars, fresh GIF/JSON, and worker stdout/stderr stay under --output.
summary.json contains compact evidence, not full configurations or level tables.
Existing outputs are never reused or overwritten; archived fixtures are read-only.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = ROOT/'examples'/'validated'
CASES = ('seed-7-log', 'seed-42-log', 'seed-93-log', 'seed-42-linear',
         'seed-42-backed', 'seed-42-draft')
LEGACY = 'seed-93-log'
FRESH = 'seed-93-log-fresh'
REJECTION = 'Nonmanifold diagonal terrace contact'


def require(condition, message):
    # Unlike assert, outcome checks must also run with Python optimization enabled.
    if not condition:
        raise ValueError(message)


def positive_seconds(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError('timeout must be finite and positive')
    return seconds


def file_sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def source_hashes(gif):
    return {'gif': file_sha256(gif), 'json': file_sha256(gif.with_suffix('.json'))}


def write_new(path, text):
    with path.open('x', encoding='utf-8') as stream:
        stream.write(text)


def diagonal_contacts(indices):
    """Count singular corners independently; never repair or alter the saved map."""
    import numpy as np
    padded = np.pad(indices, 1)
    a, b = padded[:-1, :-1], padded[:-1, 1:]
    c, d = padded[1:, :-1], padded[1:, 1:]
    return int(np.count_nonzero((np.minimum(a, d) > np.maximum(b, c))
                                | (np.minimum(b, c) > np.maximum(a, d))))


def compact_mesh(report):
    """Require the production validator's evidence, then retain only summary data."""
    require(report['schema'] == 'glowflake.mesh/1' and report['units'] == 'mm',
            'Unexpected mesh report schema/units')
    validation = report['validation']
    topology = validation['topology']
    agreement = validation['agreement']
    precision = validation['precision']
    symmetry = validation['symmetry']
    intersections = validation['self_intersections']
    layers = validation['layers']
    require(all(topology[k] is True for k in ('watertight', 'consistent_winding', 'vertex_manifold'))
            and topology['connected_components'] == 1 and topology['triangles'] > 0,
            'Mesh topology validation missing or failed')
    require(all(agreement[k] is True for k in
                ('exact_surface_coverage', 'top_caps', 'bottom_cap', 'directed_walls'))
            and agreement['triangles_checked'] == topology['triangles'],
            'Canonical surface coverage validation missing or failed')
    require(intersections['checked'] is True and intersections['found'] is False
            and intersections['planar_coverages_valid'] is True,
            'Relief self-intersection certification missing or failed')
    require(precision['serialized'] is True and precision['coordinates_snapped'] is False
            and precision['float32_checked_before_export'] is True,
            'Validated, unsnapped float32 readback is required')
    require(validation['bounds']['checked'] is True
            and all(layers[k] is True for k in ('checked', 'global_schedule', 'exact_mapped_z')),
            'Bed/layer validation missing or failed')
    require(symmetry['checked'] is True and symmetry['includes_hole_boundaries'] is True
            and symmetry['boundary_displacement_bound_mm'] <= symmetry['tolerance_mm'],
            'Final footprint symmetry validation missing or failed')
    require(0 <= agreement['volume_error_mm3'] <= agreement['volume_error_bound_mm3']
            and topology['volume_mm3'] > 0,
            'Volume disagreement exceeds its precision bound')
    require(precision['xy_displacement_bound_mm'] <= precision['contour_tolerance_mm']
            and precision['xy_displacement_bound_mm'] < precision['strict_xy_limit_mm']
            and precision['z_displacement_mm'] <= precision['z_numerical_limit_mm'],
            'Coordinate precision bounds failed')
    require(report['contours']['maximum_approximation_mm'] == 0,
            'Contour approximation is not allowed')
    return {
        'counts': {k: topology[k] for k in ('vertices', 'triangles', 'edges')},
        'contours': {k: report['contours'][k] for k in ('segments', 'terrace_polygons')},
        'volume_mm3': topology['volume_mm3'],
        'volume_error_mm3': agreement['volume_error_mm3'],
        'volume_error_bound_mm3': agreement['volume_error_bound_mm3'],
        'precision_mm': {'xy': precision['xy_displacement_bound_mm'],
                         'xy_strict_limit': precision['strict_xy_limit_mm'],
                         'z': precision['z_displacement_mm'],
                         'z_limit': precision['z_numerical_limit_mm']},
        'symmetry_mm': {'bound': symmetry['boundary_displacement_bound_mm'],
                        'tolerance': symmetry['tolerance_mm']},
        'checks': {'closed_single_shell_vertex_manifold': True,
                   'exact_caps_bottom_walls': True, 'serialized_unsnapped': True,
                   'no_relief_self_intersections': True, 'bed_and_layers': True,
                   'final_footprint_symmetry': True},
        'seconds': report['seconds'], 'stage_seconds': report['timings_seconds'],
    }


def runtime_dependencies():
    import numpy
    import PIL
    import scipy
    import shapely

    from glowflake import __version__
    return {'glowflake': __version__, 'python': platform.python_version(),
            'numpy': numpy.__version__, 'pillow': PIL.__version__,
            'scipy': scipy.__version__, 'shapely': shapely.__version__,
            'geos': shapely.geos_version_string}


def export_worker(source, output, result):
    from glowflake.gif_io import digest, read_intermediate
    from glowflake.mesh import export_stl

    indices, metadata = read_intermediate(source)
    result['diagonal_contacts'] = diagonal_contacts(indices)
    del indices
    # Even the known-invalid archive must go through the real exporter.
    report = export_stl(source, output)
    sidecar = output.with_suffix('.stl.json')
    require(json.loads(sidecar.read_text()) == report, 'Installed report differs from export result')
    require(report['report_sha256'] == digest({k: v for k, v in report.items() if k != 'report_sha256'}),
            'Installed mesh report checksum mismatch')
    for key in ('gif_sha256', 'metadata_sha256', 'configuration_sha256'):
        require(report['source'][key] == metadata[key], f'Export source mismatch: {key}')
    for key in ('configuration', 'grid', 'levels'):
        require(report[key] == metadata[key], f'Export changed source {key}')
    stl_hash = file_sha256(output)
    require(stl_hash == report['stl_sha256'], 'Installed STL checksum mismatch')
    summary = compact_mesh(report)
    stl_bytes = output.stat().st_size
    require(stl_bytes == 84 + 50*summary['counts']['triangles'], 'Unexpected binary STL byte count')
    require(result['diagonal_contacts'] == 0, 'Exporter accepted singular diagonal contacts')
    result.update(mesh=summary, stl_sha256=stl_hash, stl_bytes=stl_bytes)


def preview_worker(source, output, result):
    from glowflake.gif_io import read_intermediate
    from glowflake.pipeline import preview
    from glowflake.profiles import Design, Material, Printer, config_dict, from_dict

    indices, archived = read_intermediate(source)
    del indices
    config = archived['configuration']
    printer = from_dict(Printer, config['printer'])
    material = from_dict(Material, config['material'])
    design = from_dict(Design, config['design'])
    require(config_dict(printer, material, design) == config, 'Profile loading changed archived configuration')
    require(design.seed == 93, 'Fresh regression must use archived seed 93')
    require(not os.path.lexists(output), 'Fresh preview destination already exists')
    saved, seconds = preview(printer, material, design, output)
    indices, metadata = read_intermediate(output, expected_configuration=config)
    require(saved == metadata, 'Fresh preview metadata failed readback')
    require(metadata['configuration_sha256'] == archived['configuration_sha256'],
            'Fresh preview configuration hash differs from archive')
    contacts = diagonal_contacts(indices)
    require(contacts == 0, f'Fresh preview still has {contacts} diagonal contacts')
    correction = metadata['manufacturing']['relief']
    require(correction['screening_passes'] >= 1 and 'width_opening' in correction
            and 'topology' in correction, 'Fixed-point width/topology screening evidence is absent')
    require(metadata['generator']['version'] == result['dependencies']['glowflake'],
            'Fresh preview was not generated by the current implementation')
    result['preview'] = {
        'seconds': seconds, 'stage_seconds': metadata['timings_seconds_before_serialization'],
        'configuration_sha256': metadata['configuration_sha256'],
        'configuration_matches_archive': True, 'diagonal_contacts': contacts,
        # The full report, including thresholds, remains in fresh/relief.json.
        'pre_preview_correction': {k: v for k, v in correction.items() if k != 'thresholds'},
    }


def worker(mode, source, output):
    started = time.perf_counter()
    result = {'ok': False, 'mode': mode}
    peak_memory = None
    try:
        from glowflake.cli import peak_memory_mib
        peak_memory = peak_memory_mib
        result['dependencies'] = runtime_dependencies()
        if mode == 'export':
            export_worker(source, output, result)
        else:
            preview_worker(source, output, result)
        result['ok'] = True
    except (ValueError, OSError, MemoryError, RuntimeError, KeyError, TypeError) as exc:
        result['error'] = {'type': type(exc).__name__, 'message': str(exc)}
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
    result['worker_seconds'] = round(time.perf_counter()-started, 6)
    result['peak_process_rss_mib'] = peak_memory() if peak_memory else None
    print(json.dumps(result, allow_nan=False), flush=True)
    return 0 if result['ok'] else 2


def run_worker(mode, source, destination, directory, timeout):
    command = [sys.executable, '-B', str(Path(__file__).resolve()), '--worker', mode,
               '--source', str(source), '--output', str(destination)]
    started = time.perf_counter()
    timed_out = False
    try:
        process = subprocess.run(command, cwd=ROOT, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'),
                                 capture_output=True, text=True, timeout=timeout, check=False)
        stdout, stderr, returncode = process.stdout, process.stderr, process.returncode
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        # TimeoutExpired can carry bytes even when text=True. run() kills/waits.
        stdout, stderr, returncode = exc.stdout or '', exc.stderr or '', None
        if isinstance(stdout, bytes):
            stdout = stdout.decode('utf-8', errors='replace')
        if isinstance(stderr, bytes):
            stderr = stderr.decode('utf-8', errors='replace')
    elapsed = round(time.perf_counter()-started, 6)
    write_new(directory/f'{mode}.stdout.txt', stdout)
    write_new(directory/f'{mode}.stderr.txt', stderr)
    try:
        payload = json.loads(stdout)
        require(isinstance(payload, dict), 'Worker output is not a JSON object')
    except (ValueError, TypeError):
        payload = {'ok': False, 'error': {'type': 'WorkerProtocolError',
                                        'message': 'Worker did not return JSON; see worker logs'}}
    return {'returncode': returncode, 'timed_out': timed_out, 'elapsed_seconds': elapsed,
            'payload': payload}


def check_job(job):
    require(not job['timed_out'], 'Worker exceeded per-case timeout; peak RSS unavailable')
    payload = job['payload']
    require(job['returncode'] == 0 and payload.get('ok') is True,
            f'Worker failed (exit {job["returncode"]}): {payload.get("error", "see worker logs")}')
    return payload


def check_export(job, expected_rejection, stl_exists, sidecar_exists):
    require(not job['timed_out'], 'Export exceeded per-case timeout; peak RSS unavailable')
    payload = job['payload']
    if expected_rejection:
        error = payload.get('error', {})
        require(job['returncode'] == 2 and payload.get('ok') is False
                and error.get('type') == 'ValueError'
                and error.get('message', '').startswith(REJECTION),
                f'Expected diagonal-contact rejection, got exit {job["returncode"]}: {error}')
        require(payload.get('diagonal_contacts') == 4, 'Legacy seed 93 must have exactly four contacts')
        require(not stl_exists and not sidecar_exists, 'Rejected source left an STL or mesh report')
        return 'expected_rejection'
    check_job(job)
    require(stl_exists and sidecar_exists and 'mesh' in payload, 'Successful export artifacts are missing')
    return 'exported'


def job_metrics(job):
    payload = job['payload']
    return {'elapsed_seconds': job['elapsed_seconds'],
            'peak_rss_mib': payload.get('peak_process_rss_mib') if not job['timed_out'] else None,
            'returncode': job['returncode'], 'timed_out': job['timed_out']}


def record_export(name, source, directory, expected_rejection, timeout, before):
    destination = directory/'relief.stl'
    entry = {'case': name, 'source_sha256': before, 'source_unchanged': False,
             'outcome': 'failed', 'artifact': f'{name}/relief.stl'}
    job = run_worker('export', source, destination, directory, timeout)
    payload = job['payload']
    entry.update(job_metrics(job))
    for key in ('diagonal_contacts', 'stl_sha256', 'stl_bytes', 'mesh', 'error'):
        if key in payload:
            entry[key] = payload[key]
    try:
        after = source_hashes(source)
        entry['source_unchanged'] = after == before
        if after != before:
            entry['source_sha256_after'] = after
        require(entry['source_unchanged'], 'Source GIF or metadata changed during export')
        entry['outcome'] = check_export(job, expected_rejection, os.path.lexists(destination),
                                        os.path.lexists(destination.with_suffix('.stl.json')))
    except (ValueError, OSError) as exc:
        entry['failure'] = str(exc)
    if entry['outcome'] == 'expected_rejection':
        entry.pop('artifact')
        entry['no_stl_or_sidecar'] = True
    return entry, payload.get('dependencies')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, required=True, help='NEW output directory; never overwrite or resume')
    parser.add_argument('--timeout', type=positive_seconds, default=180.0, help='Seconds per subprocess (default: 180)')
    parser.add_argument('--worker', choices=('export', 'preview'), help=argparse.SUPPRESS)
    parser.add_argument('--source', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        if args.source is None:
            parser.error('Internal worker requires --source')
        return worker(args.worker, args.source, args.output)
    output = args.output.expanduser().absolute()
    if os.path.lexists(output):
        parser.error('--output already exists; choose a new directory')
    if output.resolve().is_relative_to(ARCHIVES.resolve()):
        parser.error('--output must not be inside the archived fixtures')
    sources = {name: ARCHIVES/name/'relief.gif' for name in CASES}
    try:
        baseline = {name: source_hashes(source) for name, source in sources.items()}
        output.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        parser.error(str(exc))
    summary = {
        'schema': 'glowflake.mesh-examples/1', 'created_utc': datetime.now(UTC).isoformat(),
        'archives': 'examples/validated', 'timeout_seconds_per_worker': args.timeout,
        'measurement': 'One process per export, separate fresh preview; RSS from cli.peak_memory_mib. '
                       'Elapsed includes subprocess startup/source/report checks; mesh seconds/stages are exporter timings.',
        'dependencies': None, 'cases': [],
    }
    for name, source in sources.items():
        directory = output/name
        directory.mkdir()
        entry, dependencies = record_export(name, source, directory, name == LEGACY, args.timeout, baseline[name])
        if summary['dependencies'] is None:
            summary['dependencies'] = dependencies
        elif dependencies is not None and dependencies != summary['dependencies']:
            entry.update(outcome='failed', failure='Runtime dependencies changed between workers')
        summary['cases'].append(entry)
        print(f'{name}: {entry["outcome"]} ({entry["elapsed_seconds"]:.2f} s)', flush=True)

    directory = output/FRESH
    directory.mkdir()
    fresh: dict = {'case': FRESH, 'outcome': 'failed'}
    preview_job = run_worker('preview', sources[LEGACY], directory/'preview', directory, args.timeout)
    fresh['preview_process'] = job_metrics(preview_job)
    try:
        payload = check_job(preview_job)
        require(payload['dependencies'] == summary['dependencies'], 'Preview runtime dependencies changed')
        preview_summary = payload['preview']
        source = directory/'preview'/'relief.gif'
        fresh, dependencies = record_export(FRESH, source, directory, False, args.timeout, source_hashes(source))
        fresh['preview_process'] = job_metrics(preview_job)
        fresh['preview'] = preview_summary
        require(dependencies == summary['dependencies'], 'Fresh export runtime dependencies changed')
    except (ValueError, OSError, KeyError) as exc:
        fresh.update(outcome='failed', failure=str(exc))
    summary['cases'].append(fresh)
    print(f'{FRESH}: {fresh["outcome"]}', flush=True)
    try:
        unchanged = all(source_hashes(source) == baseline[name] for name, source in sources.items())
        require(unchanged, 'Archived source changed during the overall run')
        summary['all_archived_sources_unchanged'] = True
    except (ValueError, OSError) as exc:
        summary['all_archived_sources_unchanged'] = False
        summary['source_failure'] = str(exc)
    summary['passed'] = (summary['all_archived_sources_unchanged']
                         and all(c['outcome'] != 'failed' for c in summary['cases']))
    # Compact JSON; full evidence/configuration already lives in the sidecars.
    write_new(output/'summary.json', json.dumps(summary, separators=(',', ':'), allow_nan=False)+'\n')
    print(f'Summary: {output / "summary.json"}', flush=True)
    return 0 if summary['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
