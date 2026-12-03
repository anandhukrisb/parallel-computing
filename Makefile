
CXX = g++
CXXFLAGS = -O3 -std=c++17 -fopenmp -Wall -Wextra -Iinclude

SRCS = src/main.cpp src/image_io.cpp src/stages_stub.cpp
BATCH_SRCS = src/batch_runner.cpp src/image_io.cpp src/stages_stub.cpp

TARGET = medpipe
BATCH_TARGET = batch_runner

all: $(TARGET) $(BATCH_TARGET)

$(TARGET): $(SRCS) include/image.h include/pipeline.h include/timer.h
	mkdir -p data
	$(CXX) $(CXXFLAGS) $(SRCS) -o $(TARGET)

$(BATCH_TARGET): $(BATCH_SRCS) include/image.h include/pipeline.h
	$(CXX) $(CXXFLAGS) $(BATCH_SRCS) -o $(BATCH_TARGET)

run: $(TARGET)
	./$(TARGET) --phantom --threads 8 --verify

clean:
	rm -f $(TARGET) $(BATCH_TARGET) data/phantom_input.pgm data/out_mask.pgm

.PHONY: all run clean
