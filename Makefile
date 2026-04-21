OPENCV_FLAGS = $(shell pkg-config --cflags --libs opencv4)
FFMPEG_FLAGS = $(shell pkg-config --cflags --libs libavcodec libavformat libavutil)
NVCC_FLAGS   = -ccbin g++-10 $(OPENCV_FLAGS) -O2 -std=c++17
CXX_FLAGS    = $(OPENCV_FLAGS) -O2 -std=c++17

all: cpu gpu_base  gpu_optimized bad

cpu: cpu.cpp
	g++ cpu.cpp -o cpu $(CXX_FLAGS)

gpu_base: gpu_base.cu
	nvcc gpu_base.cu -o gpu_base $(NVCC_FLAGS)

gpu_optimized: gpu_optimized.cu
	nvcc gpu_optimized.cu -o gpu_optimized $(NVCC_FLAGS) $(FFMPEG_FLAGS) -lcuda

bad: bad.cu
	nvcc bad.cu -o bad $(NVCC_FLAGS)

clean:
	rm -f cpu gpu_base gpu_optimized bad
