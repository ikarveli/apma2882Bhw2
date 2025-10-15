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
    Create roofline plot for matrix-matrix multiplication performance
    
    Args:
        show_labels: 'all', 'selective', or 'none'
    """
    fig, ax = plt.subplots(figsize=(16, 10))
    
    # Create theoretical roofline
    ai_range = np.logspace(-2, 2, 1000)
    memory_bound = ai_range * PEAK_MEMORY_BW / 1000.0  # Convert GB/s to TFLOP/s
    compute_bound = np.full_like(ai_range, PEAK_FLOP_RATE)
    roofline = np.minimum(memory_bound, compute_bound)
    
    ax.loglog(ai_range, roofline, 'k-', linewidth=3, label='Theoretical Roofline', zorder=5)
    
    # Mark ridge point
    ax.loglog(RIDGE_POINT, PEAK_FLOP_RATE, 'r*', markersize=20,
              label=f'Ridge Point ({RIDGE_POINT:.2f} ops/byte)', zorder=6)
    
    # Load and plot performance data
    try:
        df = pd.read_csv('performance_data.csv')
        print(f"✓ Loaded {len(df)} data points")
        
        # Convert GFLOPS to TFLOPS
        df['TFLOPS'] = df['GFLOPS'] / 1000.0
        
        if 'Strategy' in df.columns:
            strategies = df['Strategy'].unique()
            
            # Custom colors and markers for different strategies
            strategy_styles = {
                'ijk': {'color': '#d62728', 'marker': 'o', 'label': 'Basic (ijk)'},
                'ikj': {'color': '#2ca02c', 'marker': 's', 'label': 'Reordered (ikj)'},
                'jik': {'color': '#ff7f0e', 'marker': '^', 'label': 'Reordered (jik)'},
                'Blocked-32': {'color': '#9467bd', 'marker': 'D', 'label': 'Blocked (32)'},
                'Blocked-64': {'color': '#8c564b', 'marker': 'D', 'label': 'Blocked (64)'},
                'OpenMP': {'color': '#1f77b4', 'marker': 'v', 'label': 'OpenMP'},
                'OpenMP+Blocked': {'color': '#e377c2', 'marker': 'p', 'label': 'OpenMP+Blocked'},
            }
            
            print(f"✓ Strategies found: {', '.join(strategies)}")
            
            for strategy in strategies:
                subset = df[df['Strategy'] == strategy]
                
                # Get style or use default
                if strategy in strategy_styles:
                    style = strategy_styles[strategy]
                else:
                    # Handle dynamic blocked sizes
                    if 'Blocked' in strategy:
                        style = {'color': '#9467bd', 'marker': 'D', 'label': strategy}
                    else:
                        style = {'color': '#7f7f7f', 'marker': 'o', 'label': strategy}
                
                ax.loglog(subset['AI'], subset['TFLOPS'], 
                         style['marker'],
                         color=style['color'],
                         markersize=10, 
                         alpha=0.8,
                         label=style['label'],
                         markeredgecolor='black',
                         markeredgewidth=0.8,
                         zorder=4)
                
                # Add labels for large matrices
                if show_labels == 'all' or (show_labels == 'selective' and strategy in ['OpenMP+Blocked', 'OpenMP', 'Blocked-64']):
                    for _, row in subset.iterrows():
                        if row['N'] * row['M'] >= 100000:
                            label = f"{int(row['N'])}×{int(row['M'])}"
                            ax.annotate(label, 
                                       xy=(row['AI'], row['TFLOPS']),
                                       xytext=(5, 5), textcoords='offset points',
                                       fontsize=7, alpha=0.7,
                                       bbox=dict(boxstyle='round,pad=0.3', 
                                               facecolor=style['color'], 
                                               alpha=0.2, edgecolor='none'))
        
        # Print summary statistics
        print(f"\n{'='*80}")
        print("PERFORMANCE SUMMARY")
        print(f"{'='*80}")
        print(f"Test cases: {len(df)}")
        print(f"Peak achieved: {df['GFLOPS'].max():.3f} GFLOP/s ({df['GFLOPS'].max()/(PEAK_FLOP_RATE*1000)*100:.2f}% of peak)")
        print(f"Average: {df['GFLOPS'].mean():.3f} GFLOP/s")
        print(f"Memory bandwidth: {df['MemBW'].mean():.2f} GB/s avg ({df['MemBW'].mean()/PEAK_MEMORY_BW*100:.1f}% of peak)")
        print(f"Arithmetic Intensity range: {df['AI'].min():.3f} - {df['AI'].max():.3f} ops/byte")
        
        memory_bound = df[df['AI'] < RIDGE_POINT]
        compute_bound = df[df['AI'] >= RIDGE_POINT]
        print(f"\nMemory-bound cases: {len(memory_bound)}/{len(df)} ({len(memory_bound)/len(df)*100:.1f}%)")
        print(f"Compute-bound cases: {len(compute_bound)}/{len(df)} ({len(compute_bound)/len(df)*100:.1f}%)")
        
        if 'Strategy' in df.columns:
            print(f"\n{'Strategy':<20} {'Count':<8} {'Avg (GFLOP/s)':<15} {'Max (GFLOP/s)':<15} {'Speedup':<10}")
            print(f"{'-'*80}")
            basic_avg = df[df['Strategy'] == 'ijk']['GFLOPS'].mean() if 'ijk' in strategies else 1.0
            for strategy in strategies:
                subset = df[df['Strategy'] == strategy]
                speedup = subset['GFLOPS'].mean() / basic_avg if basic_avg > 0 else 1.0
                print(f"{strategy:<20} {len(subset):<8} {subset['GFLOPS'].mean():<15.3f} {subset['GFLOPS'].max():<15.3f} {speedup:<10.2f}x")
        
        print(f"{'='*80}\n")
        
    except FileNotFoundError as e:
        print(f"Warning: Could not find performance_data.csv")
    except Exception as e:
        print(f"Error loading data: {e}")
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
    ax.set_title('Roofline Model: Matrix-Matrix Multiplication Performance', 
                 fontsize=16, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, which='both', linestyle='--', linewidth=0.5)
    
    # Improve legend
    ax.legend(fontsize=9, loc='lower right', framealpha=0.95, 
              edgecolor='black', fancybox=True, shadow=True, ncol=2)
    
    ax.set_xlim(0.01, 100)
    ax.set_ylim(0.001, 2.0)
    
    # Add text annotations
    ax.text(0.03, 0.5, 'Memory\nBound', transform=ax.transAxes,
            fontsize=11, alpha=0.6, style='italic', ha='left')
    ax.text(0.85, 0.85, 'Compute\nBound', transform=ax.transAxes,
            fontsize=11, alpha=0.6, style='italic', ha='center')
    
    plt.tight_layout()
    
    # Save figure
    output_file = 'roofline_model_matmul.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✓ Saved: {output_file}")
    
    try:
        if '--no-display' not in sys.argv:
            print("Displaying plot (close window to continue)...")
            plt.show()
    except:
        print("Display skipped")
    
    plt.close()

if __name__ == "__main__":
    print("Roofline Model Analysis: Matrix-Matrix Multiplication")
    print("="*80)
    print(f"CPU Specifications:")
    print(f"  Peak Memory Bandwidth: {PEAK_MEMORY_BW} GB/s")
    print(f"  Peak FLOP Rate: {PEAK_FLOP_RATE} TFLOP/s")
    print(f"  Ridge Point: {RIDGE_POINT:.3f} ops/byte")
    print("="*80 + "\n")
    
    label_mode = 'selective'
    if '--label-all' in sys.argv:
        label_mode = 'all'
    elif '--no-labels' in sys.argv:
        label_mode = 'none'
    
    print(f"Label mode: {label_mode}\n")
    
    create_roofline_plot(show_labels=label_mode)
    
    print("Script completed successfully!")