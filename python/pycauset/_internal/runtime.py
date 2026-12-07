from __future__ import annotations

import atexit
from collections.abc import Callable
from pathlib import Path


class Runtime:
    def __init__(
        self,
        *,
        cleanup_storage: Callable[[Path], None],
    ) -> None:
        self._cleanup_storage = cleanup_storage
        self._storage_root_cache: Path | None = None
        self._storage_roots_seen: set[Path] = set()

    def storage_root(self) -> Path:
        """The backing directory: `./.pycauset` of the working directory at import (fixed then,
        so a later chdir does not move it), or the one set. Not created here: the engine creates
        it with the first file-backed object (importing created it, and failed in a read-only
        working directory)."""
        if self._storage_root_cache is None:
            self._storage_root_cache = Path.cwd().resolve() / ".pycauset"
        self._storage_roots_seen.add(self._storage_root_cache)
        return self._storage_root_cache

    def set_storage_root(self, root: Path) -> Path:
        """Set the directory used for auto-created backing files. Every root used is swept at
        exit (objects made before the switch keep their files in the old one)."""
        root = root.expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        self._storage_root_cache = root
        self._storage_roots_seen.add(root)
        # Remove stale temp files from previous runs in the new root.
        self._cleanup_storage(root)
        return root

    @staticmethod
    def has_own_temp_files(root: Path, live: list[str]) -> bool:
        """Whether objects of this process are file-backed in `root`. `live`: the engine's list of
        this process's live temporary files (`_live_temp_files`; on POSIX their names are no
        longer in the directory, so the directory cannot tell)."""
        try:
            return any(Path(name).resolve().parent == root for name in live)
        except OSError:
            return False

    def initial_cleanup(self) -> None:
        self._cleanup_storage(self.storage_root())

    def register_cleanup(self) -> None:
        def _finalize() -> None:
            # At exit there is no one to report to: a directory that cannot be read or a
            # file that cannot be deleted stays (the next import sweeps again).
            try:
                self.cleanup_all_roots()
            except OSError:
                pass

        atexit.register(_finalize)

    def cleanup_all_roots(self) -> None:
        """Sweep every storage root this process used: its own temporary files (Windows: objects
        still alive at exit keep theirs, and the next import's sweep gets them; POSIX removes a
        temporary file's name once it is mapped) and leftovers of crashed runs (on POSIX only
        from a crash between a file's creation and its mapping). Files of other live processes
        stay."""

        roots = set(self._storage_roots_seen)
        roots.add(self.storage_root())
        for root in roots:
            self._cleanup_storage(root)  # best effort per file (OSError handled inside)

