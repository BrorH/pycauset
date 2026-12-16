"""Saving and loading a BlockMatrix: one container per block in a sibling tree named by a
manifest in the parent's metadata, each save a fresh tree, the parent replaced atomically."""
from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path
from typing import Any

from .container import _HEADER_BYTES, _container_header, _metadata_block, _read_new_container_metadata_and_offset
from .fs import replace as _replace
from .persistence import _fsync_dir, _staging_file, load, save


def _save_blockmatrix(obj: Any, path: Path) -> None:
    from .submatrix_view import SubmatrixView
    from .thunks import ThunkBlock

    # Generations: every save writes a fresh tree `<name>.blocks.<token>/`
    # and names it in the manifest; the parent container is replaced atomically, and only then
    # is the previous tree deleted. A crash at any point leaves the old snapshot whole (the old
    # parent still names the old tree). Children used to be committed into the live `.blocks/`
    # directory, and stale ones deleted, before the parent was replaced.
    def _safe_rmtree(p: Path) -> None:
        try:
            shutil.rmtree(p)
        except OSError:
            pass

    old_tree = None
    if path.exists():
        try:
            old_meta, _ = _read_new_container_metadata_and_offset(path)
            old_manifest = old_meta.get("block_manifest")
            if isinstance(old_manifest, dict):
                old_tree = _blocks_dir_of(path, old_manifest)
        except (OSError, ValueError):
            old_tree = None  # not a readable container: nothing of ours to delete
    tree_name = f"{path.name}.blocks.{uuid.uuid4().hex}"
    blocks_dir = path.parent / tree_name
    blocks_dir.mkdir(parents=True)

    try:
        children: list[list[dict[str, Any]]] = []
        for r in range(obj.block_rows):
            row_entries: list[dict[str, Any]] = []
            for c in range(obj.block_cols):
                blk = obj.get_block(r, c)

                # Evaluate thunks blockwise on save.
                if isinstance(blk, ThunkBlock):
                    blk = blk.materialize()

                # A cut tile is saved as the block layer computes it (`_leaf_operand`): the engine's
                # slice of its leaf (a window of a dense one, the tile of a structured or
                # complex_float16 one), the sub-grid of a nested grid (saved as a nested grid), a
                # slice of an evaluated thunk. It went through NumPy with a dtype table and an
                # element loop, and raised for nested grids and thunks.
                if isinstance(blk, SubmatrixView):
                    from .blockmatrix import _leaf_operand

                    blk = _leaf_operand(blk)

                child_name = f"block_r{r}_c{c}.pycauset"
                child_path = blocks_dir / child_name
                save(blk, child_path)  # a fresh directory: written in place

                # Pin child payload UUID for snapshot/integrity validation on load. The child
                # was just written by `save`: failing to read it back is an error, not a reason to
                # store the block without its integrity pin.
                child_meta, _ = _read_new_container_metadata_and_offset(child_path)
                child_uuid = child_meta.get("payload_uuid")
                if isinstance(child_uuid, str) and child_uuid:
                    row_entries.append({"path": child_name, "payload_uuid": child_uuid})
                else:
                    row_entries.append({"path": child_name})
            children.append(row_entries)
        _fsync_dir(blocks_dir)

        # BlockMatrix containers use an empty payload and store structure in metadata.
        meta: dict[str, Any] = {
            "rows": int(obj.rows()),
            "cols": int(obj.cols()),
            "seed": 0,
            "payload_uuid": uuid.uuid4().hex,
            "view": {"is_transposed": False, "is_conjugated": False, "scalar": 1.0},
            "payload_layout": {"kind": "none", "params": {}},
            "matrix_type": "BLOCK",
            "data_type": "MIXED",
            "block_manifest": {
                "version": 1,
                "blocks_dir": tree_name,
                "row_partitions": list(obj.row_partitions),
                "col_partitions": list(obj.col_partitions),
                "children": children,
            },
        }

        # The container: an empty payload, the header (both slots), the metadata block after it;
        # written atomically through a staging file.
        block = _metadata_block(meta)
        tmp_path = _staging_file(path.parent, f".{path.name}.", ".part")  # a unique name per save
        with tmp_path.open("wb") as out_f:
            out_f.write(_container_header(_HEADER_BYTES, 0, _HEADER_BYTES, len(block)))
            out_f.write(block)
            out_f.flush()
            os.fsync(out_f.fileno())

        _replace(str(tmp_path), str(path))
        _fsync_dir(path.parent)
    except BaseException:
        _safe_rmtree(blocks_dir)  # the new tree is referenced by nothing: the old snapshot stands
        part = locals().get("tmp_path")
        if part is not None:
            Path(part).unlink(missing_ok=True)
        raise
    # The new snapshot is in place: the previous tree is garbage now.
    if old_tree is not None and old_tree != blocks_dir and old_tree.exists():
        _safe_rmtree(old_tree)


def _blocks_dir_of(path: Path, manifest: dict[str, Any]) -> Path:
    """The child tree a manifest names: `<name>.blocks.<token>` beside the file (a simple
    sibling name of that form only), or `<name>.blocks` for files written before generations."""
    name = manifest.get("blocks_dir")
    if name is None:
        return Path(str(path) + ".blocks")
    if (not isinstance(name, str) or name != Path(name).name or not name.startswith(f"{path.name}.blocks.")
            or any(ch in name for ch in "/\\:")):
        raise ValueError("invalid BLOCK file: blocks_dir must be a sibling '<name>.blocks.<token>' directory")
    return path.parent / name


def _load_blockmatrix(path: Path, metadata: dict[str, Any], *, verify: bool) -> Any:
    from .blockmatrix import BlockMatrix

    manifest = metadata.get("block_manifest")
    if not isinstance(manifest, dict):
        raise ValueError("invalid BLOCK file: missing block_manifest")

    row_parts = manifest.get("row_partitions")
    col_parts = manifest.get("col_partitions")
    children = manifest.get("children")
    if not (isinstance(row_parts, list) and isinstance(col_parts, list) and isinstance(children, list)):
        raise ValueError("invalid BLOCK file: malformed manifest")

    blocks_dir = _blocks_dir_of(path, manifest)
    if not blocks_dir.exists():
        raise FileNotFoundError(f"missing blocks directory: {blocks_dir}")

    grid: list[list[Any]] = []
    for row in children:
        if not isinstance(row, list):
            raise ValueError("invalid BLOCK file: children grid must be list-of-lists")
        out_row: list[Any] = []
        for entry in row:
            if not isinstance(entry, dict) or "path" not in entry:
                raise ValueError("invalid BLOCK file: child entry must be a dict with path")
            rel = entry["path"]
            if not isinstance(rel, str) or not rel:
                raise ValueError("invalid BLOCK file: child path must be a non-empty string")
            # Disallow path traversal / absolute references. Child references are filenames
            # within the sibling blocks directory.
            if rel != Path(rel).name or "/" in rel or "\\" in rel or ":" in rel or rel in {".", ".."}:
                raise ValueError("invalid BLOCK file: child path must be a simple filename")
            child_path = blocks_dir / rel

            expected_uuid = entry.get("payload_uuid")
            if expected_uuid is not None:
                if not isinstance(expected_uuid, str) or not expected_uuid:
                    raise ValueError("invalid BLOCK file: child payload_uuid must be a non-empty string")
                try:
                    child_meta, _ = _read_new_container_metadata_and_offset(child_path)
                    actual_uuid = child_meta.get("payload_uuid")
                except Exception as e:
                    raise ValueError("invalid BLOCK file: failed to read child metadata") from e
                if actual_uuid != expected_uuid:
                    raise ValueError("invalid BLOCK file: child payload_uuid mismatch (snapshot violated)")

            out_row.append(load(child_path, verify=verify))
        grid.append(out_row)

    obj = BlockMatrix(grid)
    if list(obj.row_partitions) != list(row_parts) or list(obj.col_partitions) != list(col_parts):
        raise ValueError("invalid BLOCK file: partitions do not match child block shapes")
    return obj
