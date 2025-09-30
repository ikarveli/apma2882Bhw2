#!/bin/bash
echo "=== Matrix-Vector Performance Analysis ==="

# Compile
echo "Compiling..."
make clean && make all

if [ $? -eq 0 ]; then
    echo "Compilation successful!"
    
    # Run performance test
    echo "Running performance analysis..."
    make run
    
    # Move data to data directory
    mv performance_data.csv data/ 2>/dev/null
    
    # Generate plot if Python is available
    if command -v python3 &> /dev/null; then
        echo "Generating roofline plot..."
        cd scripts
        python3 roofline_plot.py
        mv roofline_model.png ../results/ 2>/dev/null
        cd ..
        echo "Plot saved to results/roofline_model.png"
    else
        echo "Python3 not found. Skipping plot generation."
    fi
    
    echo "Analysis complete!"
    echo "Data saved to: data/performance_data.csv"
    echo "Results saved to: results/"
else
    echo "Compilation failed!"
    exit 1
fi