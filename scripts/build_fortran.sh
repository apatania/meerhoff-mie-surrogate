#!/usr/bin/env bash
set -e

mkdir -p src/mie_surrogate/_fortran
touch src/mie_surrogate/_fortran/__init__.py

python -m numpy.f2py -c \
    --f77flags="-std=legacy -O3" \
    --f90flags="-O3" \
    -m _meerhoff_mie \
    fortran/mie_subroutines.f fortran/mie_wrapper.f90

mv _meerhoff_mie*.so src/mie_surrogate/_fortran/
echo "Compiled _meerhoff_mie successfully."
