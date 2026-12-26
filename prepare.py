"""Rebuild the local half-hour data from checked, user-supplied CSV files."""
from pathlib import Path
import sys, subprocess, os, json
import numpy as np
if __name__ == '__main__':
    if not __debug__ or len(sys.argv)<2:raise SystemExit("Usage: python prepare.py raw_folder [more_folders] (keep assertions enabled)")
    home=Path(__file__).resolve().parent
    if any('://' in p or p.startswith(('//', chr(92)*2)) for p in sys.argv[1:]):
        raise SystemExit('Use local directories.')
    paths=[Path(p).resolve() for p in sys.argv[1:]]
    ext=home/'extension'/'profiles'
    leg=home/'legacy'/'profiles'
    def call(script,*args):
        subprocess.run([sys.executable,str(script),*map(str,args)],check=True,cwd=home,env=dict(os.environ,PYTHONUTF8="1"))
    call(ext/'check_sources.py',*paths)
    files=[next(f/f'{year}.csv' for f in paths if (f/f'{year}.csv').is_file()) for year in [2010,2011,2012]]
    call(ext/'prepare.py',*files)
    call(leg/'prepare_au.py',files[-1])
    with np.load(leg/'ausgrid.npz') as a, np.load(leg/'replacement.npz') as r,np.load(ext/'au2012.npz') as p:
        pilot=json.dumps(a['ids'].tolist()).encode('ascii')
        assert r['id'].item() not in a['ids']
        assert np.count_nonzero(p['ids']==r['id'])==1
        (ext/'pilot.json').write_bytes(pilot)
        i=np.searchsorted(p['ids'],a['ids'])
        assert np.array_equal(p['ids'][i],a['ids'])
        for field in ['L','solar']:
            np.testing.assert_allclose(a[field],p[field][:,i],rtol=0,atol=1e-12)
            np.testing.assert_allclose(r[field],p[field][:,np.where(p['ids']==r['id'])[0][0]],rtol=0,atol=1e-12)
    print('PASS. Both panels were rebuilt. Run the full calculation after restoring grid and building inputs.')
