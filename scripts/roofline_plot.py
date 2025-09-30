import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
import sys

# CPU specifications
PEAK_MEMORY_BW = 160  # GB/s
PEAK_FLOP_RATE = 1.0  # TFLOP/s (1000 GFLOP/s)
RIDGE_POINT = (PEAK_FLOP_RATE * 1000) / PEAK_MEMORY_BW  # ops/byte = GFLOP/s / GB/s

def create_roofline_plot(show_labels='selective'):
    """
    Create roofline plot with performance data
    
    Args:
        show_labels: 'all', 'selective', or 'none'
                    'selective' only labels points where N*M >= 1000000
    """
    fig, ax = plt.subplots(figsize=(16, 10))
    
    # Create theoretical roofline
    ai_range = np.logspace(-2, 2, 1000)
    memory_bound = ai_range * PEAK_MEMORY_BW / 1000.0  # Convert GB/s to TFLOP/s
    compute_bound = np.full_like(ai_range, PEAK_FLOP_RATE)
    roofline = np.minimum(memory_bound, compute_bound)
    
    ax.loglog(ai_range, roofline, 'k-', linewidth=3, label='Theoretical Roofline', zorder=5)
    
    # Mark ridge point at the intersection
    ax.loglog(RIDGE_POINT, PEAK_FLOP_RATE, 'r*', markersize=20,
              label=f'Ridge Point ({RIDGE_POINT:.2f} ops/byte)', zorder=6)
    
    # Load and plot performance data
    try:
        # Try multiple possible paths
        possible_paths = [
            'performance_data.csv',
            os.path.join('..', 'data', 'performance_data.csv'),
            os.path.join('data', 'performance_data.csv'),
        ]
        
        df = None
        for path in possible_paths:
            if os.path.exists(path):
                df = pd.read_csv(path)
                print(f"✓ Loaded data from: {path}")
                break
        
        if df is None:
            raise FileNotFoundError("Could not find performance_data.csv")
        
        print(f"✓ Found {len(df)} data points")
        
        # Check for Strategy column
        if 'Strategy' in df.columns:
            strategies = df['Strategy'].unique()
            colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
            markers = ['o', 's', '^', 'D', 'v', 'p']
            
            print(f"✓ Strategies found: {', '.join(strategies)}")
            
            for idx, strategy in enumerate(strategies):
                subset = df[df['Strategy'] == strategy]
                
                # Plot the points
                ax.loglog(subset['AI'], subset['TFLOPS'], 
                         markers[idx % len(markers)],
                         color=colors[idx % len(colors)],
                         markersize=10, 
                         alpha=0.8,
                         label=strategy,
                         markeredgecolor='black',
                         markeredgewidth=0.8,
                         zorder=4)
                
                # Add labels for points
                if show_labels == 'all':
                    for _, row in subset.iterrows():
                        label = f"{int(row['N'])}×{int(row['M'])}"
                        ax.annotate(label, 
                                   xy=(row['AI'], row['TFLOPS']),
                                   xytext=(3, 3), textcoords='offset points',
                                   fontsize=7, alpha=0.7,
                                   bbox=dict(boxstyle='round,pad=0.3', 
                                           facecolor=colors[idx % len(colors)], 
                                           alpha=0.2, edgecolor='none'))
                elif show_labels == 'selective':
                    # Only label larger matrices (N*M >= 1000000)
                    for _, row in subset.iterrows():
                        if row['N'] * row['M'] >= 1000000:
                            label = f"{int(row['N'])}×{int(row['M'])}"
                            ax.annotate(label, 
                                       xy=(row['AI'], row['TFLOPS']),
                                       xytext=(5, 5), textcoords='offset points',
                                       fontsize=8, alpha=0.8, fontweight='bold',
                                       bbox=dict(boxstyle='round,pad=0.3', 
                                               facecolor=colors[idx % len(colors)], 
                                               alpha=0.3, edgecolor='black', linewidth=0.5))
        else:
            # Plot without strategy differentiation
            print("⚠ No 'Strategy' column found")

        # Print summary statistics
        print(f"\n{'='*70}")
        print("PERFORMANCE SUMMARY")
        print(f"{'='*70}")
        print(f"Test cases: {len(df)}")
        print(f"Peak achieved: {df['TFLOPS'].max():.6f} TFLOP/s ({df['TFLOPS'].max()/PEAK_FLOP_RATE*100:.2f}% of peak)")
        print(f"Average: {df['TFLOPS'].mean():.6f} TFLOP/s")
        print(f"Memory bandwidth: {df['MemBW'].mean():.2f} GB/s avg ({df['MemBW'].mean()/PEAK_MEMORY_BW*100:.1f}% of peak)")
        print(f"Arithmetic Intensity range: {df['AI'].min():.3f} - {df['AI'].max():.3f} ops/byte")
        
        memory_bound = df[df['AI'] < RIDGE_POINT]
        compute_bound = df[df['AI'] >= RIDGE_POINT]
        print(f"\nMemory-bound cases: {len(memory_bound)}/{len(df)} ({len(memory_bound)/len(df)*100:.1f}%)")
        print(f"Compute-bound cases: {len(compute_bound)}/{len(df)} ({len(compute_bound)/len(df)*100:.1f}%)")
        
        if 'Strategy' in df.columns:
            print(f"\n{'Strategy':<20} {'Count':<8} {'Avg (TFLOP/s)':<15} {'Max (TFLOP/s)':<15} {'Speedup':<10}")
            print(f"{'-'*70}")
            basic_avg = df[df['Strategy'] == 'Basic']['TFLOPS'].mean() if 'Basic' in strategies else 1.0
            for strategy in strategies:
                subset = df[df['Strategy'] == strategy]
                speedup = subset['TFLOPS'].mean() / basic_avg if basic_avg > 0 else 1.0
                print(f"{strategy:<20} {len(subset):<8} {subset['TFLOPS'].mean():<15.6f} {subset['TFLOPS'].max():<15.6f} {speedup:<10.2f}x")
        
        # Show matrix size distribution
        if 'N' in df.columns and 'M' in df.columns:
            unique_sizes = df.groupby(['N', 'M']).size()
            print(f"\nMatrix sizes tested: {len(unique_sizes)}")
            print("Largest 5 matrices:")
            size_products = df['N'] * df['M']
            for idx in size_products.nlargest(5).index:
                row = df.loc[idx]
                print(f"  {int(row['N'])}×{int(row['M'])} ({int(row['N']*row['M']/1e6)}M elements) - "
                      f"{row['TFLOPS']:.6f} TFLOP/s ({row.get('Strategy', 'N/A')})")
        
        print(f"{'='*70}\n")
        
    except FileNotFoundError as e:
        print(f"⚠ Warning: {e}")
        print("Run the C program first to generate performance_data.csv")
        print("The roofline model will be plotted without data points.")
    except Exception as e:
        print(f"⚠ Error loading data: {e}")
        import traceback
        traceback.print_exc()
    
    # Shade memory-bound and compute-bound regions
    ax.axvspan(0.01, RIDGE_POINT, alpha=0.1, color='orange', label='Memory Bound Region', zorder=1)
    ax.axvspan(RIDGE_POINT, 100, alpha=0.1, color='lightblue', label='Compute Bound Region', zorder=1)
    
    # Add reference lines
    ax.axhline(y=PEAK_FLOP_RATE, color='red', linestyle='--', alpha=0.3, linewidth=1.5, zorder=2)
    ax.axvline(x=RIDGE_POINT, color='red', linestyle='--', alpha=0.3, linewidth=1.5, zorder=2)
    
    # Formatting
    ax.set_xlabel('Arithmetic Intensity (FLOP/byte)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Performance (TFLOP/s)', fontsize=14, fontweight='bold')
    ax.set_title('Roofline Model: Matrix-Vector Multiplication Performance', 
                 fontsize=16, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, which='both', linestyle='--', linewidth=0.5)
    
    # Improve legend
    ax.legend(fontsize=10, loc='lower right', framealpha=0.95, 
              edgecolor='black', fancybox=True, shadow=True)
    
    ax.set_xlim(0.01, 100)
    ax.set_ylim(0.0001, 2.0)
    
    # Add text annotations for roofline regions
    ax.text(0.03, 0.5, 'Memory\nBound', transform=ax.transAxes,
            fontsize=11, alpha=0.6, style='italic', ha='left')
    ax.text(0.85, 0.85, 'Compute\nBound', transform=ax.transAxes,
            fontsize=11, alpha=0.6, style='italic', ha='center')
    
    plt.tight_layout()
    
    # Save figure
    output_file = 'roofline_model.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✓ Saved: {output_file}")
    
    # Only show if not in automated/batch mode
    # plt.show() can hang in some environments, so we'll make it optional
    try:
        if '--no-display' not in sys.argv:
            print("✓ Displaying plot (close window to continue)...")
            plt.show()
        else:
            print("✓ Skipping display (--no-display flag)")
    except:
        print("✓ Display skipped (non-interactive environment)")
    
    plt.close()

def print_optimization_guide():
    """Print optimization recommendations"""
    print("\n" + "="*70)
    print("OPTIMIZATION GUIDE")
    print("="*70)
    print("\nObservations from results:")
    print("  • All test cases are MEMORY-BOUND (AI < 6.25 ops/byte)")
    print("  • Unrolling actually DECREASED performance (likely cache issues)")
    print("  • Row-wise allocation has mixed results (cache locality matters)")
    print("\nWhy matrix-vector is memory-bound:")
    print("  • Low arithmetic intensity (~0.25 ops/byte)")
    print("  • Each matrix element used only once")
    print("  • Memory bandwidth is the bottleneck")
    print("\nWhy unrolling hurt performance:")
    print("  • Increased register pressure")
    print("  • Compiler may already auto-vectorize with -O3")
    print("  • Manual unrolling can interfere with auto-optimization")
    print("="*70 + "\n")

if __name__ == "__main__":
    print("Roofline Model Analysis")
    print("="*70)
    print(f"CPU Specifications:")
    print(f"  Peak Memory Bandwidth: {PEAK_MEMORY_BW} GB/s")
    print(f"  Peak FLOP Rate: {PEAK_FLOP_RATE} TFLOP/s")
    print(f"  Ridge Point: {RIDGE_POINT:.3f} ops/byte")
    print("="*70 + "\n")
    
    # Check for command line arguments
    label_mode = 'selective'  # default
    if '--label-all' in sys.argv:
        label_mode = 'all'
    elif '--no-labels' in sys.argv:
        label_mode = 'none'
    
    print(f"Label mode: {label_mode}")
    print("  (Use --label-all to label all points, --no-labels to hide labels)")
    print("  (Use --no-display to skip plt.show())\n")
    
    create_roofline_plot(show_labels=label_mode)
    print_optimization_guide()
    
    print("✓ Script completed successfully!")