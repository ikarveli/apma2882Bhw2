# Makefile with FORCED OpenMP for macOS
UNAME_S := $(shell uname -s)

# Base flags
BASE_CFLAGS = -O3 -march=native -ffast-math -Wall -Wextra

# Compiler and OpenMP settings
ifeq ($(UNAME_S),Darwin)
    # macOS - FORCE Homebrew GCC
    # Try to find any installed gcc version
    GCC_VERSIONS = 15 14 13 12 11
    GCC_FOUND = 
    
    $(foreach ver,$(GCC_VERSIONS),\
        $(if $(GCC_FOUND),,\
            $(if $(shell which gcc-$(ver) 2>/dev/null),\
                $(eval GCC_FOUND = gcc-$(ver)))))
    
    ifneq ($(GCC_FOUND),)
        CC = $(GCC_FOUND)
        $(info Found and using: $(CC))
    else
        $(error No Homebrew GCC found! Install with: brew install gcc)
    endif
    
    # OpenMP flags for Homebrew GCC
    OPENMP_FLAGS = -fopenmp
    
    # Find libomp path (Homebrew installs it here)
    HOMEBREW_PREFIX := $(shell brew --prefix 2>/dev/null || echo /usr/local)
    LIBOMP_PATH = $(HOMEBREW_PREFIX)/opt/libomp/lib
    
    # Add library paths
    OPENMP_LIBS = -L$(LIBOMP_PATH) -lomp
    OPENMP_INCLUDES = -I$(HOMEBREW_PREFIX)/opt/libomp/include
    
    $(info Homebrew prefix: $(HOMEBREW_PREFIX))
    $(info libomp path: $(LIBOMP_PATH))
else
    # Linux
    CC = gcc
    OPENMP_FLAGS = -fopenmp
    OPENMP_LIBS = -lgomp
    OPENMP_INCLUDES = 
    $(info Detected Linux)
endif

CFLAGS = $(BASE_CFLAGS)
CFLAGS_OPENMP = $(BASE_CFLAGS) $(OPENMP_FLAGS) $(OPENMP_INCLUDES)

TARGET = matmul_perf
TARGET_NO_OMP = matmul_perf_no_omp
SOURCE = matmul_performance.c

.PHONY: all clean run run-no-omp plot test help force-omp check-omp

# Default: try OpenMP, fallback to no-omp
all:
	@if $(CC) $(CFLAGS_OPENMP) -o $(TARGET) $(SOURCE) -lm $(OPENMP_LIBS) 2>&1 | tee /tmp/compile.log; then \
		echo "✓ SUCCESS: Compiled with OpenMP!"; \
		$(CC) --version | head -1; \
	else \
		echo ""; \
		echo "❌ OpenMP compilation failed. Log:"; \
		cat /tmp/compile.log; \
		echo ""; \
		echo "Falling back to no-OpenMP version..."; \
		$(MAKE) no-omp; \
	fi

# FORCE OpenMP compilation (will fail loudly if it doesn't work)
force-omp:
	@echo "=== FORCING OpenMP compilation ==="
	$(CC) $(CFLAGS_OPENMP) -o $(TARGET) $(SOURCE) -lm $(OPENMP_LIBS) -v
	@echo ""
	@echo "✓ OpenMP compilation successful!"
	@./$(TARGET) --version 2>/dev/null || echo "Executable created: $(TARGET)"

# Check OpenMP availability
check-omp:
	@echo "=== Checking OpenMP Support ==="
	@echo "Compiler: $(CC)"
	@$(CC) --version | head -3
	@echo ""
	@echo "Testing OpenMP compilation..."
	@echo '#include <omp.h>' > /tmp/test_omp.c
	@echo 'int main() { return omp_get_num_threads(); }' >> /tmp/test_omp.c
	@if $(CC) -fopenmp /tmp/test_omp.c -o /tmp/test_omp $(OPENMP_LIBS) 2>&1; then \
		echo "✓ OpenMP is working!"; \
		/tmp/test_omp && echo "✓ Test executable runs!"; \
	else \
		echo "❌ OpenMP is NOT working"; \
	fi
	@rm -f /tmp/test_omp.c /tmp/test_omp

# Compile without OpenMP
no-omp:
	$(CC) $(CFLAGS) -o $(TARGET_NO_OMP) $(SOURCE) -lm
	@echo "✓ Compiled: $(TARGET_NO_OMP) (WITHOUT OpenMP)"

# Run with OpenMP if available
run:
	@if [ -f $(TARGET) ]; then \
		echo "Running with OpenMP..."; \
		echo "OMP_NUM_THREADS=$$OMP_NUM_THREADS"; \
		./$(TARGET); \
	elif [ -f $(TARGET_NO_OMP) ]; then \
		echo "Running without OpenMP..."; \
		./$(TARGET_NO_OMP); \
	else \
		echo "Error: No executable found. Run 'make' first."; \
		exit 1; \
	fi

plot: performance_data.csv
	python3 roofline_plot_matmul.py

test: check-omp

clean:
	rm -f $(TARGET) $(TARGET_NO_OMP) performance_data.csv roofline_model_matmul.png /tmp/compile.log