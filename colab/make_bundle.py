"""Build colab/bundle_unseen.zip (deterministic), split it into 9.5 MB parts + parts.sha256, fill the manifest into
cells/cell01_upload.py, and assemble run_colab.ipynb and cells.md from cells/*.py.   Usage: python colab/make_bundle.py"""
import os, re, json, hashlib, zipfile, glob

C = os.path.dirname(os.path.abspath(__file__))
FILES = ['kit/train.py', 'kit/gen.py', 'kit/model.py', 'kit/holdout.py', 'kit/kagglesync.py', 'kit/eval_unseen.py',
         'kit/make_folds.py', 'kit/vtuad_index.csv', 'kit/data/prep.npz', 'kit/data/val_B2.npz', 'kit/data/folds.json',
         'PREREGISTRATION.md']
PART = 9_500_000
sha = lambda b: hashlib.sha256(b).hexdigest()

zp = os.path.join(C, 'bundle_unseen.zip')
with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for f in FILES:
        zi = zipfile.ZipInfo(f, date_time=(2026, 12, 9, 0, 0, 0)); zi.compress_type = zipfile.ZIP_DEFLATED
        zi.external_attr = 0o644 << 16
        z.writestr(zi, open(os.path.join(C, f), 'rb').read())
data = open(zp, 'rb').read()
for old in glob.glob(zp + '.part*'): os.remove(old)
parts = []
for i in range(0, len(data), PART):
    n = 'bundle_unseen.zip.part%03d' % (i // PART); b = data[i:i + PART]
    open(os.path.join(C, n), 'wb').write(b); parts.append((n, sha(b)))
with open(os.path.join(C, 'bundle_unseen.parts.sha256'), 'w') as m:
    for n, h in parts: m.write(f'{h}  {n}\n')
    m.write(f'{sha(data)}  bundle_unseen.zip\n')

c1 = os.path.join(C, 'cells', 'cell01_upload.py'); t = open(c1).read()
man = ('# <manifest> (written by make_bundle.py)\nPARTS = [\n' + ''.join(f"    ('{n}', '{h}'),\n" for n, h in parts) + ']\n'
       + f"ZIP_NAME, ZIP_SHA = 'bundle_unseen.zip', '{sha(data)}'\n# </manifest>\n")
a, b = t.index('# <manifest>'), t.index('# </manifest>\n') + len('# </manifest>\n')
t = t[:a] + man + t[b:]
open(c1, 'w').write(t)

cells = sorted(glob.glob(os.path.join(C, 'cells', 'cell*.py')))
src = lambda p: open(p).read().rstrip('\n')
nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(accelerator='GPU', colab=dict(gpuType='T4', provenance=[]),
          kernelspec=dict(name='python3', display_name='Python 3'), language_info=dict(name='python')),
          cells=[dict(cell_type='markdown', metadata={}, id='intro', source=[
              '# Unseen-vessel test (G3 recipe, 4 vessel folds)\n', 'Runtime > Change runtime type > GPU, then Runtime > Run all. ',
              'Cell 1 asks for the bundle parts one by one. Pre-registration: PREREGISTRATION.md in the bundle.'])] +
                [dict(cell_type='code', metadata={}, id=f'c{i + 1}', execution_count=None, outputs=[],
                      source=src(p).splitlines(keepends=True)) for i, p in enumerate(cells)])
json.dump(nb, open(os.path.join(C, 'run_colab.ipynb'), 'w'), indent=1)

with open(os.path.join(C, 'cells.md'), 'w') as f:
    f.write('# Notebook cells (paste in order; each is a plain .py file in colab/cells/)\n\n')
    for p in cells:
        f.write(f'- `cells/{os.path.basename(p)}` ({len(src(p).splitlines())} lines): {src(p).splitlines()[0].lstrip("# ")}\n')
    f.write(f'\nBundle: {len(parts)} parts of <= 9.5 MB, total {len(data):,} bytes; manifest `bundle_unseen.parts.sha256`; '
            f'zip sha256 {sha(data)}.\n')
print(f'{len(parts)} parts, zip {len(data):,} bytes, sha256 {sha(data)}')
