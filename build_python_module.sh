#!/bin/bash

echo "Building LAPACK solver Python module..."

# Check if f2py is available
if ! command -v f2py &> /dev/null; then
    echo "Error: f2py not found. Please install numpy with f2py support."
    echo "Try: pip install numpy"
    exit 1
fi

# Check if required files exist
if [ ! -f "lapack_solver.pyf" ]; then
    echo "Error: lapack_solver.pyf not found"
    exit 1
fi

if [ ! -f "lapack-3.12.1/SRC/sgesvx.f" ]; then
    echo "Error: sgesvx.f not found"
    exit 1
fi

if [ ! -f "lapack-3.12.1/SRC/sgesvx_gecp.f90" ]; then
    echo "Error: sgesvx_gecp.f90 not found"
    exit 1
fi

if [ ! -f "lapack-3.12.1/build/lib/liblapack.a" ]; then
    echo "Error: LAPACK library not found. Please build LAPACK first."
    exit 1
fi

echo "Installing required build tools..."

# Install ninja if not available (required by meson)
if ! command -v ninja &> /dev/null; then
    echo "Installing ninja..."
    pip install ninja
fi

echo "Compiling with f2py..."

# Set Fortran compiler environment variable (required for meson backend)
export FC=gfortran
export FCFLAGS="-O2"

# Compile the module - standard and custom routines
# f2py will automatically link standard LAPACK/BLAS routines
python3.13 -m numpy.f2py -c lapack_solver.pyf \
    lapack-3.12.1/SRC/sgesvx.f \
    lapack-3.12.1/SRC/sgesvx_gecp.f90 \
    lapack-3.12.1/SRC/sgetf2_CP.f90 \
    -Llapack-3.12.1/build/lib \
    -llapack -lblas

if [ $? -eq 0 ]; then
    echo "Compilation successful!"
    echo "You can now use:"
    echo "  import lapack_solver"
    echo "  import lapack_solver_wrapper"
    echo ""
    echo "Testing the module..."
    python3.13 -c "import lapack_solver; print('Module imported successfully!')"
else
    echo "Compilation failed!"
    exit 1
fi
