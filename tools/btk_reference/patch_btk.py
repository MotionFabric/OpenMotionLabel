"""Make BTKCore (commit d4c03aa, with conda-forge's Python 3 patch applied) build with today's
toolchain on macOS (Apple Silicon included) and Linux. Standard library only.

    python patch_btk.py BTKCORE_SOURCE

Each edit is checked (it must match exactly once) and skipped when already applied:

1. ARM is little-endian too (``Code/IO/btkBinaryByteOrderFormat.h``), as in the d4tt1e/BTKCore
   fork.
2. The Python module resolves Python's symbols from the interpreter that imports it instead of
   linking libpython (conda's Python carries its own copy; two copies crash).
3. CMake 3 and later removed ``export_library_dependencies`` and the ``LOCATION`` target
   property.
4. SWIG 4 removed ``%nestedworkaround`` (``%ignore`` does the same here), and SWIG 4.1 and later
   no longer alias ``PyString_Check`` and ``PyInt_Check`` for BTK's bundled ``numpy.i``.
5. conda-forge's patch moves the ``.tpp`` template includes from the headers into .cpp files (a
   workaround for MSVC). With clang that leaves the C3D reader's big-endian and DEC streams
   undefined, so the includes go back into the headers.

None of this changes BTK's computations.
"""

from __future__ import annotations

import sys
from pathlib import Path


def edit(root: Path, name: str, old: str, new: str) -> None:
    path = root / name
    text = path.read_text(encoding="latin-1")
    if new in text:
        print(f"already applied: {name}")
        return
    if text.count(old) != 1:
        raise SystemExit(
            f"{name}: expected the text to patch exactly once, found {text.count(old)}"
        )
    path.write_text(text.replace(old, new), encoding="latin-1")
    print(f"patched: {name}")


def main(root: Path) -> None:
    edit(
        root,
        "Code/IO/btkBinaryByteOrderFormat.h",
        "  #if defined __i386__ || defined __x86_64__\n",
        "  #if defined __i386__ || defined __x86_64__ || defined __aarch64__ || defined __arm64__ || defined __arm__\n",
    )
    edit(
        root,
        "Wrapping/Python/CMakeLists.txt",
        "SWIG_LINK_LIBRARIES(btk ${PYTHON_LIBRARIES} ${BTK_SWIG_LINK_LIBRARIES})",
        "IF(APPLE)\n"
        "  # Resolve Python's symbols from the interpreter at import time (no second libpython).\n"
        "  SWIG_LINK_LIBRARIES(btk ${BTK_SWIG_LINK_LIBRARIES})\n"
        '  SET_TARGET_PROPERTIES(${SWIG_MODULE_btk_REAL_NAME} PROPERTIES LINK_FLAGS "-undefined dynamic_lookup")\n'
        "ELSEIF(UNIX)\n"
        "  SWIG_LINK_LIBRARIES(btk ${BTK_SWIG_LINK_LIBRARIES})\n"
        "ELSE()\n"
        "  SWIG_LINK_LIBRARIES(btk ${PYTHON_LIBRARIES} ${BTK_SWIG_LINK_LIBRARIES})\n"
        "ENDIF()",
    )
    edit(
        root,
        "CMakeLists.txt",
        "\nEXPORT_LIBRARY_DEPENDENCIES(${BTK_BINARY_DIR}/BTKLibraryDepends.cmake)",
        "\n# EXPORT_LIBRARY_DEPENDENCIES(${BTK_BINARY_DIR}/BTKLibraryDepends.cmake)  # removed in CMake 3 (CMP0033)",
    )
    edit(
        root,
        "Packaging/CMakeLists.txt",
        'GET_TARGET_PROPERTY(BTK_SWIG_PYTHON_MODULE_LOCATION "_btk" LOCATION)',
        'SET(BTK_SWIG_PYTHON_MODULE_LOCATION "$<TARGET_FILE:_btk>")  # LOCATION is gone (CMP0026)',
    )
    edit(
        root,
        "Wrapping/Python/btkBasicFiltersSwig.i",
        "\n%nestedworkaround SeparateKnownVirtualMarkersFilter::StringAxes;",
        "\n%ignore SeparateKnownVirtualMarkersFilter::StringAxes;  // was %nestedworkaround (removed in SWIG 4)",
    )
    edit(
        root,
        "Utilities/SWIG/numpy.i",
        "#ifdef SWIGPYTHON\n\n%{\n#ifndef SWIG_FILE_WITH_INIT",
        "#ifdef SWIGPYTHON\n\n%{\n"
        "#if PY_MAJOR_VERSION >= 3 && !defined(PyString_Check)\n"
        "#define PyString_Check PyUnicode_Check  /* SWIG >= 4.1 dropped these aliases */\n"
        "#define PyInt_Check PyLong_Check\n"
        "#endif\n"
        "#ifndef SWIG_FILE_WITH_INIT",
    )
    for name, include in (
        ("Code/IO/btkBSFFileIO.cpp", "btkBinaryStream.tpp"),
        ("Code/IO/btkC3DFileIO.cpp", "btkBinaryStream.tpp"),
        ("Code/IO/btkGRxFileIO.cpp", "btkBinaryStream.tpp"),
        ("Code/IO/btkHPFFileIO.cpp", "btkBinaryStream.tpp"),
        ("Code/IO/btkTDFFileIO.cpp", "btkBinaryStream.tpp"),
        ("Code/IO/btkTRBFileIO.cpp", "btkBinaryFileStream.tpp"),
    ):
        line = f'#include "{include}"'
        edit(root, name, f"\n{line}", f"\n// {line}  (back in the header)")
    for name, include, guard in (
        (
            "Code/IO/btkBinaryFileStream.h",
            "btkBinaryFileStream.tpp",
            "#endif // __btkBinaryFileStream_h",
        ),
        ("Code/IO/btkBinaryStream.h", "btkBinaryStream.tpp", "#endif // __btkBinaryStream_h"),
    ):
        edit(root, name, f"\n{guard}", f'\n#include "{include}"\n\n{guard}')


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]))
