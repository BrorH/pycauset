"""Rewrite a .pycauset file's metadata (edit(meta) in place), CRCs recomputed: a crafted file."""
from pycauset._internal import persistence as ps


def rewrite(path, edit):
    slot, _, meta = ps._read_active_slot_and_typed_metadata(ps.Path(path))
    data = open(path, "rb").read()
    payload = data[slot["payload_offset"]: slot["payload_offset"] + slot["payload_length"]]
    edit(meta)
    block = ps._metadata_block(meta)
    po = slot["payload_offset"]
    mo = ps._align_up(po + len(payload), 4096)
    head = ps._container_header(po, len(payload), mo, len(block))
    out = head + b"\0" * (po - len(head)) + payload + b"\0" * (mo - po - len(payload)) + block
    open(path, "wb").write(out)
