CC = gcc
CFLAGS = -O3 -march=native -ffast-math -Wall -Wextra
TARGET = matvec_perf
SOURCE = src/matvec_performance.c

.PHONY: all clean run plot test

all: $(TARGET)

$(TARGET): $(SOURCE)
	$(CC) $(CFLAGS) -o $(TARGET) $(SOURCE) -lm

run: $(TARGET)
	./$(TARGET)

plot: performance_data.csv
	python3 roofline_plot.py

test: $(TARGET)
	./$(TARGET) | head -20

clean:
	rm -f $(TARGET) performance_data.csv roofline_model.png