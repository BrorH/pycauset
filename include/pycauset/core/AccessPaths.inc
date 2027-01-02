// The path table (core/AccessPaths.hpp): one row per style, how a walk of stored bytes reaches them.
//
// PATH(style, passes, mapping, file, why)
//   passes   Once: the operand is read once, its used bytes let go. Again: the walk is made again
//            (an iteration's product), so its first bytes stay in memory where there is room.
//   mapping  the bytes are a file's that cannot be read past its mapping now (ReadRoute's reasons: it
//            stays in memory, it is small, it was written since it was mapped, ...)
//   file     the bytes are a file's past the memory, read with reads of our own
//   why      for a style that leaves the general path (Stream's and Sweeps'): what was measured, or
//            the step of the cleanup that it waits for
// Bytes in memory have no column: every style uses them where they are.

PATH(Once, Once, InPlace, Read,
     "in the mapping each thread faults its own part in: a sum of an 18.4 GB file took 11 s so, 13 s by pieces")
PATH(Stream, Once, Ahead, Read, "")
PATH(Sweeps, Again, Ahead, Read, "")
PATH(Turned, Once, InPlace, Runs,
     "a tile of a turned or mirrored storage is a short run of many stored rows: ONE_READ_PATH.md, phase B")
PATH(Reached, Once, Ahead, Ahead,
     "the value reader's own rows, asked for from any thread: past the memory the band walk (Once) reads them")
PATH(Rewritten, Once, Ahead, Ahead,
     "written back where it is read: with reads of our own lu_factor at n = 8,000 under 500 MB read 2.29 GB, not 1.63")
PATH(Mapped, Again, Ahead, Ahead,
     "not measured: a tiled product's strips and a stepped window wait for step 6 of the cleanup's Part B, and "
     "rows that the value reader takes from the mapping itself are only asked for ahead; the values of an assignment "
     "that the target's stored bytes do not take in their order wait for step 4")
