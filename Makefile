CXX = g++
CXXFLAGS = -O3 -std=c++17 -fopenmp -Wall -Wextra -Iinclude

SRCS = src/main.cpp src/image_io.cpp src/stages_stub.cpp
TARGET = medpipe

all: $(TARGET)

$(TARGET): $(SRCS) include/image.h include/pipeline.h include/timer.h
	mkdir -p data
	$(CXX) $(CXXFLAGS) $(SRCS) -o $(TARGET)

run: $(TARGET)
	./$(TARGET) --phantom --threads 8 --verify

clean:
	rm -f $(TARGET) data/phantom_input.pgm data/out_mask.pgm
