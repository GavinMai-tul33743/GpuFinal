#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <ctime>
#include <vector>

#include <cuda_runtime.h>
#include <opencv2/opencv.hpp>

static void cudaCheck(cudaError_t err)
{
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        exit(1);
    }
}

//Apply Sobel
__global__ void sobelKernel(const float* __restrict__ d_gray,
                             unsigned char* __restrict__ d_edge,
                             int width, int height,
                             float edge_low, float edge_range_inv)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= width || row >= height) return;

    int r0 = max(row - 1, 0), r2 = min(row + 1, height - 1);
    int c0 = max(col - 1, 0), c2 = min(col + 1, width - 1);
    int r1 = row, c1 = col;

    float p00 = d_gray[r0 * width + c0];
    float p01 = d_gray[r0 * width + c1];
    float p02 = d_gray[r0 * width + c2];
    float p10 = d_gray[r1 * width + c0];
    float p12 = d_gray[r1 * width + c2];
    float p20 = d_gray[r2 * width + c0];
    float p21 = d_gray[r2 * width + c1];
    float p22 = d_gray[r2 * width + c2];

    //Sobel X: [[-1,0,1],[-2,0,2],[-1,0,1]]
    float gx = -p00 + p02
               - 2.0f * p10 + 2.0f * p12
               - p20 + p22;

    //Sobel Y: [[-1,-2,-1],[0,0,0],[1,2,1]]
    float gy = -p00 - 2.0f * p01 - p02
               + p20 + 2.0f * p21 + p22;

    float mag = sqrtf(gx * gx + gy * gy);

    float e = (mag - edge_low) * edge_range_inv;
    e = fmaxf(0.0f, fminf(1.0f, e));

    d_edge[row * width + col] = (unsigned char)(e * 255.0f);
}

int main(int argc, char** argv)
{
    struct timespec t_start, t_end, t_proc_start, t_proc_end;
    clock_gettime(CLOCK_MONOTONIC, &t_start);

    const char* input_path = "mario.mp4";
    const char* output_path = "output_base.mp4";
    float edge_low = 30.0f;
    float edge_high = 120.0f;
    int line_thickness = 1;

    //open video
    cv::VideoCapture cap(input_path);
    if (!cap.isOpened()) {
        fprintf(stderr, "Error: cannot open '%s'\n", input_path);
        return 1;
    }

    double fps = cap.get(cv::CAP_PROP_FPS);
    int width = (int)cap.get(cv::CAP_PROP_FRAME_WIDTH);
    int height = (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT);
    int total = (int)cap.get(cv::CAP_PROP_FRAME_COUNT);
    if (fps <= 0.0) fps = 24.0;

    printf("Input : %s (%dx%d @ %.2f fps, ~%d frames)\n",
           input_path, width, height, fps, total);
    printf("Params: edge_low=%.1f  edge_high=%.1f  line_thickness=%d\n",
           edge_low, edge_high, line_thickness);

    const char* tmp_video = "/tmp/base_raw.mp4";
    cv::VideoWriter writer(tmp_video,
                           cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                           fps, cv::Size(width, height));
    if (!writer.isOpened()) {
        fprintf(stderr, "Error: cannot open VideoWriter for '%s'\n", tmp_video);
        return 1;
    }

    //GPU allocation
    int npix = width * height;
    float* d_gray = nullptr;
    unsigned char* d_edge = nullptr;
    cudaCheck(cudaMalloc(&d_gray, npix * sizeof(float)));
    cudaCheck(cudaMalloc(&d_edge, npix * sizeof(unsigned char)));

    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x,
              (height + block.y - 1) / block.y);

    float edge_range_inv = 1.0f / fmaxf(edge_high - edge_low, 1.0f);

    cv::Mat dilate_kernel;
    if (line_thickness > 1) {
        int k = line_thickness * 2 + 1;
        dilate_kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(k, k));
    }

    std::vector<unsigned char> h_edge(npix);

    cv::Mat frame, gray8, gray32;
    int frame_idx = 0;

    clock_gettime(CLOCK_MONOTONIC, &t_proc_start);
    while (cap.read(frame)) {

        //RGB -> Greyscale
        cv::cvtColor(frame, gray8, cv::COLOR_BGR2GRAY);
        gray8.convertTo(gray32, CV_32F);

        // Greyscale -> GPU
        cudaCheck(cudaMemcpy(d_gray, (const float*)gray32.data,
                              npix * sizeof(float), cudaMemcpyHostToDevice));

        //Run Sobel kernel
        sobelKernel<<<grid, block>>>(d_gray, d_edge, width, height,
                                     edge_low, edge_range_inv);
        cudaCheck(cudaGetLastError());
        cudaCheck(cudaDeviceSynchronize());

        //Edge -> CPU
        cudaCheck(cudaMemcpy(h_edge.data(), d_edge,
                              npix * sizeof(unsigned char),
                              cudaMemcpyDeviceToHost));
        cv::Mat edge_mat(height, width, CV_8UC1, h_edge.data());
        cv::Mat out;
        cv::merge(std::vector<cv::Mat>{edge_mat, edge_mat, edge_mat}, out);
        writer.write(out);

    }

    clock_gettime(CLOCK_MONOTONIC, &t_proc_end);

    cap.release();
    writer.release();
    cudaFree(d_gray);
    cudaFree(d_edge);

    double proc_elapsed = (t_proc_end.tv_sec - t_proc_start.tv_sec)
                        + (t_proc_end.tv_nsec - t_proc_start.tv_nsec) * 1e-9;
    printf("Processing done: %d frames in %.3fs\n", frame_idx, proc_elapsed);

    printf("Muxing with audio...\n");
    char cmd[2048];
    snprintf(cmd, sizeof(cmd),
             "ffmpeg -y -i %s -i %s "
             "-map 0:v:0 -map 1:a:0? "
             "-c:v libx264 -preset medium -crf 18 "
             "-c:a aac -b:a 192k "
             "-movflags +faststart -pix_fmt yuv420p "
             "%s",
             tmp_video, input_path, output_path);

    int ret = system(cmd);
    remove(tmp_video);

    if (ret != 0) {
        fprintf(stderr, "ffmpeg mux failed\n");
        return 1;
    }

    printf("Output written to: %s\n", output_path);

    clock_gettime(CLOCK_MONOTONIC, &t_end);
    double elapsed = (t_end.tv_sec - t_start.tv_sec)
                   + (t_end.tv_nsec - t_start.tv_nsec) * 1e-9;
    printf("Total time: %.2fs\n", elapsed);

    return 0;
}
