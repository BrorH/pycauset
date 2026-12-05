"""Same programs as fz.py with operand sizes biased to block boundaries (63..1025). usage: python fz_big.py START END OUT PROG"""
import sys, fz
def pick_size(rng):
    r = rng.random()
    if r < 0.15: return int(rng.choice(fz.SIZES_SMALL))
    if r < 0.60: return int(rng.choice(fz.SIZES_EDGE))
    if r < 0.90: return int(rng.choice(fz.SIZES_BIG))
    return int(rng.choice(fz.SIZES_HUGE))
fz.pick_size = pick_size
fz.main()
