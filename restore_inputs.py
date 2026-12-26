"""Import independently obtained local inputs and reconstruct the study panels."""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ENV = dict(os.environ, PYTHONUTF8='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
GRID = HERE / 'extension' / 'grid'
CA = HERE / 'legacy' / 'inputs'


def local_dir(arg):
    if '://' in arg or arg.startswith(('//', '\\\\')):
        raise argparse.ArgumentTypeError('Use a local directory, not a URL or network share.')
    path = Path(arg).expanduser().resolve()
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f'No such directory: {arg}')
    return path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf8'))


def check_copy(folder, row):
    name = row['file']
    path = (folder / name).resolve()
    if not path.is_relative_to(folder) or not path.is_file():
        raise ValueError(f'Missing input {name}. See README.md for the expected layout.')
    data = path.read_bytes()
    # Accept line-ending differences only if the resulting bytes are a pinned match.
    for buf in (data, data.replace(b'\r\n', b'\n')):
        if len(buf) == int(row['bytes']) and sha(buf) == row['sha256']:
            return buf
    raise ValueError(f'Wrong size or SHA-256 for {name}. Check the source revision.')


def run(script, *args):
    subprocess.run([sys.executable, '-B', str(script), *map(str, args)],
                   cwd=HERE, check=True, env=ENV)


def main():
    if not __debug__:
        raise SystemExit('Assertions must be enabled.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--citylearn', required=True, type=local_dir,
                        help='Directory containing Building_1.csv through Building_17.csv')
    parser.add_argument('--enwl', required=True, type=local_dir,
                        help='ENWL directory with license.md, network_*/Feeder_* and Network_14/Feeder_2')
    parser.add_argument('--ausgrid', required=True, nargs='+', type=local_dir,
                        help='One or more directories supplying 2010.csv, 2011.csv and 2012.csv')
    args = parser.parse_args()

    expected = {f'Building_{i}.csv' for i in range(1, 18)}
    files = {}
    for row in read_json(CA / 'manifest.json')['files']:
        if row['file'] in expected:
            files[CA / row['file']] = check_copy(args.citylearn, row)
    assert len(files) == 17
    decks = {}
    for stage, count in [('extension', 64), ('legacy', 20)]:
        grid = HERE / stage / 'grid'
        raw = grid / 'raw'
        source = read_json(grid / 'source.json')['files']
        with (grid / 'hashes.csv').open(encoding='utf8', newline='') as handle:
            entries = list(csv.DictReader(handle))
        assert set(source) == {row['file'] for row in entries} and len(entries) == count + 1
        for row in entries:
            name = row['file']
            assert row['git_blob_sha1'] == source[name]
            if stage == 'extension':
                decks[name] = check_copy(args.enwl, row)
            assert sha(decks[name]) == row['sha256']
            target = (raw / name).resolve()
            if not target.is_relative_to(raw.resolve()):
                raise ValueError('Expected a relative path under the grid data directory.')
            files[target] = decks[name]
    assert len(decks) == 65
    assert len(files) == 17 + 65 + 21
    for target, data in files.items():
        if target.exists() and target.read_bytes() != data:
            raise FileExistsError(f'Will not replace {target.name}. Use a fresh extraction.')
    # Verify the three meter CSVs before importing any files.
    run(HERE / 'extension' / 'profiles' / 'check_sources.py', *args.ausgrid)
    for target, data in files.items():
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as stream:
                stream.write(data)
    print('Verified 17 CityLearn buildings and 64 network files and the source licence. The pilot reuses a subset.', flush=True)
    # Derive all thirteen candidate scores from the local explicit-neutral decks.
    spec = importlib.util.spec_from_file_location('local_screen', GRID / 'screen.py')
    screen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(screen)
    paths = {k: screen.reconstruct(k) for k in screen.samples}
    assert len(paths) == 13
    for stage in ['legacy', 'extension']:
        grid = HERE / stage / 'grid'
        assert read_json(grid / 'candidates.json') == screen.samples
        (grid / 'path_metrics.json').write_text(json.dumps(paths), encoding='utf8')
        run(grid / 'verify_grid.py')
        run(grid / 'screen.py')
    run(GRID / 'check_paths.py')
    run(GRID / 'strata.py')
    run(HERE / 'prepare.py', *args.ausgrid)
    print('PASS. Inputs are ready. Next run python recalc.py all 4, then python verify.py.')


if __name__ == '__main__':
    main()
