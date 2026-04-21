#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <vector>

#include <opencv2/opencv.hpp>

using namespace std;

//Apply Sobel
static inline unsigned char sobelPixel(const float* gray,
                                       int row, int col,
                                       int width, int height,
                                       float edge_low,
                                       float edge_range_inv)
{
    int r0 = max(row - 1, 0), r2 = min(row + 1, height - 1);
    int c0 = max(col - 1, 0), c2 = min(col + 1, width - 1);
    int r1 = row, c1 = col;

    float p00 = gray[r0 * width + c0];
    float p01 = gray[r0 * width + c1];
    float p02 = gray[r0 * width + c2];
    float p10 = gray[r1 * width + c0];
    float p12 = gray[r1 * width + c2];
    float p20 = gray[r2 * width + c0];
    float p21 = gray[r2 * width + c1];
    float p22 = gray[r2 * width + c2];

    float gx = -p00 + p02
               - 2.0f * p10 + 2.0f * p12
               - p20 + p22;

    float gy = -p00 - 2.0f * p01 - p02
               + p20 + 2.0f * p21 + p22;

    float mag = sqrt(gx * gx + gy * gy);

    float e = (mag - edge_low) * edge_range_inv;
    if (e < 0.0f) e = 0.0f;
    if (e > 1.0f) e = 1.0f;

    return static_cast<unsigned char>(e * 255.0f);
}

int main(int argc, char** argv)
{
    struct timespec t_start, t_end, t_proc_start, t_proc_end;
    clock_gettime(CLOCK_MONOTONIC, &t_start);

    const char* input_path = "mario.mp4";
    const char* output_path = "output_cpu.mp4";
    float edge_low = 30.0f;
    float edge_high = 120.0f;

    //Open video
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
    printf("Params: edge_low=%.1f  edge_high=%.1f\n",
           edge_low, edge_high);

    //Output Video
    const char* tmp_video = "/tmp/cpu_raw.mp4";
    cv::VideoWriter writer(tmp_video,
                           cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                           fps, cv::Size(width, height));
    if (!writer.isOpened()) {
        fprintf(stderr, "Error: cannot open VideoWriter for '%s'\n", tmp_video);
        return 1;
    }

    float edge_range_inv = 1.0f / max(edge_high - edge_low, 1.0f);

    cv::Mat frame, gray8, gray32;
    cv::Mat edge_mat(height, width, CV_8UC1);
    int frame_idx = 0;

    clock_gettime(CLOCK_MONOTONIC, &t_proc_start);


    while (cap.read(frame)) {
        //Convert to greyscale
        cv::cvtColor(frame, gray8, cv::COLOR_BGR2GRAY);
        gray8.convertTo(gray32, CV_32F);

        const float* gray_ptr = (const float*)gray32.data;

        //Apply Sobel
        for (int row = 0; row < height; row++) {
            unsigned char* out_row = edge_mat.ptr<unsigned char>(row);
            for (int col = 0; col < width; col++) {
                out_row[col] = sobelPixel(gray_ptr, row, col,
                                          width, height,
                                          edge_low, edge_range_inv);
            }
        }

        cv::Mat out;
        cv::merge(vector<cv::Mat>{edge_mat, edge_mat, edge_mat}, out);
        writer.write(out);
        frame_idx++;
    }

    clock_gettime(CLOCK_MONOTONIC, &t_proc_end);

    cap.release();
    writer.release();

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