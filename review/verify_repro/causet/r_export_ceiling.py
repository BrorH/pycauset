import pycauset as pc
c = pc.causet(n=40, seed=1); pc.set_export_max_bytes(10)
for nm, f in [('past(5)', lambda: c.past(5)), ('future(5)', lambda: c.future(5)), ('interval(0,39)', lambda: c.interval(0, 39)), ('coordinates()', lambda: c.coordinates().shape), ('layers()', lambda: len(c.layers())), ('longest_chain()', lambda: len(c.longest_chain())), ('is_chain([0,1])', lambda: c.is_chain([0, 1])), ('plot_causal_matrix()', lambda: type(c.plot_causal_matrix()).__name__)]:
    try: print(nm, '->', f())
    except Exception as e: print(nm, 'RAISES', type(e).__name__, e)
