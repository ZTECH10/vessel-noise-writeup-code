# Cell 1 - upload the bundle parts (one file per dialog), reassemble, verify sha256, unzip. Safe to re-run.
import os, hashlib, re, zipfile
from google.colab import files
# <manifest> (written by make_bundle.py)
PARTS = [
    ('bundle_unseen.zip.part000', '7786abf7b9d5734d41d148c5fe23af312c74c5fe895e550de445fab8366db24c'),
    ('bundle_unseen.zip.part001', '9202d33e4eba76e48c5f4c7d140088d9d1e54d5d7c81496882951e1528b6aa9b'),
    ('bundle_unseen.zip.part002', '3142f2aa3d4c864f37f5ba85abc9f20c0e1c200c47b5353237c34809c3d471b9'),
    ('bundle_unseen.zip.part003', 'ce6954eb609c5bdaddd47a08d989c9d4a1c6dc5d04ef1c8e9bf98aedf52de6ce'),
    ('bundle_unseen.zip.part004', 'd424c3f1860ffc2ca026c64efba5e93800608bdd9f18dec9521398e601855cfa'),
    ('bundle_unseen.zip.part005', '7e72df6f3ee1f57d2f594d9d131d8f4b09812a3f5769aad8d526e8770a299256'),
    ('bundle_unseen.zip.part006', '8e89cc0a4e331d902223d01dfbaa1a9db701a1db01fd83279215109e27670705'),
    ('bundle_unseen.zip.part007', 'deb3935628a4f48551c43d88fc463f5322a8d09791cbbda7edb4571a6ad292df'),
]
ZIP_NAME, ZIP_SHA = 'bundle_unseen.zip', '2ee09675165ac01b963af060182dc1537c89ff91d06286ab20d22a365b00c5d3'
# </manifest>
UP, BASE = '/content/upload', '/content/vessel_unseen'
os.makedirs(UP, exist_ok=True)
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
ok = lambda n, h: os.path.exists(f'{UP}/{n}') and sha(f'{UP}/{n}') == h
marker = f'{BASE}/.unzipped_{ZIP_SHA[:12]}'
while not os.path.exists(marker):
    missing = [(n, h) for n, h in PARTS if not ok(n, h)]
    if not missing:
        break
    print(f'{len(PARTS) - len(missing)}/{len(PARTS)} parts present - choose {missing[0][0]} (or several)', flush=True)
    for name, data in files.upload().items():
        clean = re.sub(r' \(\d+\)$', '', os.path.basename(name))
        open(f'{UP}/{clean}', 'wb').write(data)
        if os.path.exists(name): os.remove(name)                     # files.upload also saves a copy in /content
        h = dict(PARTS).get(clean)
        print(f'  {clean}: ' + ('ok' if h and sha(f"{UP}/{clean}") == h else 'NOT an expected part / checksum mismatch'))
if not os.path.exists(marker):
    z = f'{UP}/{ZIP_NAME}'
    with open(z, 'wb') as out:
        for n, _ in PARTS: out.write(open(f'{UP}/{n}', 'rb').read())
    assert sha(z) == ZIP_SHA, 'reassembled zip checksum mismatch'
    zipfile.ZipFile(z).extractall(BASE); os.remove(z)
    open(marker, 'w').write('ok')
print(f'{len(PARTS)}/{len(PARTS)} parts verified; bundle unpacked in {BASE}:', sorted(os.listdir(f'{BASE}/kit')))
