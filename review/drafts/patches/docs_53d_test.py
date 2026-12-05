

def test_dir_lists_the_native_names_reached_through_getattr():
    # dir(pc) listed only the module's globals: set_num_threads / get_num_threads (and
    # MatrixBase, VectorBase, MemoryHint, AccessPattern), reached through the module's
    # __getattr__, were missing although __all__ names them, so tab completion hid them.
    names = dir(pc)
    assert {"set_num_threads", "get_num_threads", "MatrixBase", "VectorBase"} <= set(names)
    assert set(pc.__all__) <= set(names)
    assert names == sorted(names)
    assert "_native" in names  # private globals stay listed, as for any module
