# Layer enforcement (documentation/dev/design/LAYER_ENFORCEMENT.md). A guard file: a PR that changes
# anything under cmake/enforcement/ needs the `layer-exception` label (tools/check_pr_rules.py).

# The layers' keys (include/pycauset/core/Keys.hpp) grant files by their path under the
# repository root. A relative __FILE__ (Ninja with the build inside the tree, a compiler cache's
# base directory) is relative to the build directory, where the compiler runs; MSVC writes
# __FILE__ in full only with /FC.
add_compile_definitions(PYCAUSET_SOURCE_DIR="${CMAKE_SOURCE_DIR}" PYCAUSET_BINARY_DIR="${CMAKE_BINARY_DIR}")
if(MSVC)
    add_compile_options(/FC)
endif()

# The planted cases (§6): each violation bypasses a key and must not compile; each control must.
# A control and its violation compile the same statement (cases.hpp), so a violation cannot fail
# for another reason than its key. A guard that stops biting fails the configure, on every system
# and compiler. `mock`: compiled with cmake/enforcement/root as the repository root, where the
# case's path decides (a layer directory, a directory no list names, a look-alike directory).
function(pycauset_planted case expect root)
    set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
    set(flags "-DPYCAUSET_SOURCE_DIR=\"${root}\"" "-DPYCAUSET_BINARY_DIR=\"${CMAKE_BINARY_DIR}\"")
    if(MSVC)
        list(APPEND flags /FC)
    endif()
    string(MAKE_C_IDENTIFIER "PYCAUSET_PLANTED_${case}" var)
    unset(${var} CACHE)
    try_compile(${var}
        SOURCES "${CMAKE_SOURCE_DIR}/cmake/enforcement/${case}.cpp"
        CMAKE_FLAGS "-DINCLUDE_DIRECTORIES=${CMAKE_SOURCE_DIR}/include;${CMAKE_SOURCE_DIR}/cmake/enforcement"
        COMPILE_DEFINITIONS ${flags}
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        OUTPUT_VARIABLE out)
    if(expect STREQUAL "compiles" AND NOT ${var})
        message(FATAL_ERROR "Layer enforcement: the control cmake/enforcement/${case}.cpp does not compile, so the planted violations prove nothing:\n${out}")
    elseif(expect STREQUAL "fails" AND ${var})
        message(FATAL_ERROR "Layer enforcement: the planted violation cmake/enforcement/${case}.cpp compiled: a layer's key no longer bites (LAYER_ENFORCEMENT.md)")
    endif()
endfunction()

set(_mock "${CMAKE_SOURCE_DIR}/cmake/enforcement/root")
pycauset_planted(control_read                          compiles "${CMAKE_SOURCE_DIR}")
pycauset_planted(path_forms                            compiles "${CMAKE_SOURCE_DIR}")
pycauset_planted(root/src/core/granted_write           compiles "${_mock}")
pycauset_planted(root/src/math/ungranted_write         fails    "${_mock}")
pycauset_planted(root/src/core_extra/lookalike_directory fails  "${_mock}")
pycauset_planted(raw_key_outside_grant                 fails    "${CMAKE_SOURCE_DIR}")
pycauset_planted(write_through_read_pointer            fails    "${CMAKE_SOURCE_DIR}")
pycauset_planted(forged_grant                          fails    "${CMAKE_SOURCE_DIR}")
pycauset_planted(keyless_raw                           fails    "${CMAKE_SOURCE_DIR}")
pycauset_planted(mapper_without_key                    fails    "${CMAKE_SOURCE_DIR}")
pycauset_planted(root/src/core/granted_read            compiles "${_mock}")
pycauset_planted(root/src/math/ungranted_read          fails    "${_mock}")
pycauset_planted(read_outside_grant                    fails    "${CMAKE_SOURCE_DIR}")
pycauset_planted(mapper_read_without_key               fails    "${CMAKE_SOURCE_DIR}")
pycauset_planted(control_scratch                       compiles "${CMAKE_SOURCE_DIR}")
pycauset_planted(root/src/core/granted_pool            compiles "${_mock}")
pycauset_planted(root/src/math/ungranted_pool          fails    "${_mock}")
pycauset_planted(pool_outside_core                     fails    "${CMAKE_SOURCE_DIR}")
pycauset_planted(root/src/matrix/granted_element       compiles "${_mock}")
pycauset_planted(root/src/math/ungranted_element       fails    "${_mock}")
pycauset_planted(element_outside_grant                 fails    "${CMAKE_SOURCE_DIR}")
pycauset_planted(control_new                           compiles "${CMAKE_SOURCE_DIR}")
pycauset_planted(new_storage_without_plan              fails    "${CMAKE_SOURCE_DIR}")
pycauset_planted(new_storage_by_the_factory            fails    "${CMAKE_SOURCE_DIR}")
pycauset_planted(control_new_bytes                     compiles "${CMAKE_SOURCE_DIR}")
pycauset_planted(new_bytes_by_a_routine                fails    "${CMAKE_SOURCE_DIR}")
pycauset_planted(new_bytes_with_a_key                  fails    "${CMAKE_SOURCE_DIR}")
unset(_mock)
