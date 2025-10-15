#!/bin/bash

# Detect OS
OS=$(uname -s)
echo "Operating System: $OS"

# Check for OpenMP compiler on macOS
if [[ "$OS" == "Darwin" ]]; then
    echo ""
    echo "macOS detected - checking for GCC with OpenMP support..."
    
    if command -v gcc-15 &> /dev/null; then
        echo "✓ Found gcc-15"
    else
        echo "  Continuing with compilation (OpenMP disabled)..."
    fi
fi

make clean
make all

if [ $? -ne 0 ]; then
    echo ""
    echo "Compilation failed!"
    exit 1
fi

echo "Running performance tests..."

# Set OpenMP threads if not already set
if [ -z "$OMP_NUM_THREADS" ]; then
    # Use number of cores
    if [[ "$OS" == "Darwin" ]]; then
        NUM_CORES=$(sysctl -n hw.ncpu)
    else
        NUM_CORES=$(nproc)
    fi
    export OMP_NUM_THREADS=$NUM_CORES
    echo "Setting OMP_NUM_THREADS=$NUM_CORES"
fi

make run

if [ $? -ne 0 ]; then
    echo ""
    echo "Execution failed!"
    exit 1
fi

echo "Generating roofline plot..."

# Check for Python
if command -v python3 &> /dev/null; then
    python3 roofline_plot_matmul.py
    
    if [ $? -eq 0 ]; then
        echo "Key results:"
        
        # Extract best performance
        if [ -f performance_data.csv ]; then
            echo ""
            best_gflops=$(tail -n +2 performance_data.csv | cut -d',' -f6 | sort -rn | head -1)
            best_strategy=$(tail -n +2 performance_data.csv | awk -F',' -v max="$best_gflops" '$6==max {print $9; exit}')
            echo "  Best performance: $best_gflops GFLOP/s ($best_strategy)"
            
            # Count strategies
            num_strategies=$(tail -n +2 performance_data.csv | cut -d',' -f9 | sort -u | wc -l | tr -d ' ')
            echo "  Strategies tested: $num_strategies"
        fi
        
        echo ""
        echo "View the plot: open roofline_model_matmul.png"
        echo "=========================================="
    else
        echo "Plot generation failed (but data was saved)"
    fi
else
    echo "Python3 not found"
fi

echo "Done!"