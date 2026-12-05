import pycauset as pc, numpy as np, os
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'io'); os.makedirs(D, exist_ok=True)
p = os.path.join(D, 'r_flip.pycauset'); c = pc.causet(n=700, spacetime=pc.spacetime.MinkowskiDiamond(3), seed=4); c.save(p); ref = np.asarray(c.C)
raw = bytearray(open(p, 'rb').read()); print('file size', len(raw))
for pos in (14945, 21019, 100, 37600):
    b = bytearray(raw); b[pos] ^= 0x10; q = os.path.join(D, f'r_flip_bad_{pos}.pycauset'); open(q, 'wb').write(bytes(b))
    try:
        a = pc.CausalSet.load(q); A = np.asarray(a.C); msg = f'loaded without error; entries changed: {(A != ref).sum()}'
        try: a.validate(); msg += '; validate() passes'
        except ValueError as e: msg += '; validate() fails (not transitive)'
    except Exception as e: msg = f'{type(e).__name__}: {e}'
    print(f'one bit flipped at byte {pos}: {msg}')
