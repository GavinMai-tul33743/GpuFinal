#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <ctime>

#include <cuda_runtime.h>
#include <cuda.h>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_cuda.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
}

static void cudaCheck(cudaError_t err)
{
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        exit(1);
    }
}

static void avCheck(int ret)
{
    if (ret < 0) {
        char eb[AV_ERROR_MAX_STRING_SIZE] = {0};
        av_strerror(ret, eb, sizeof(eb));
        fprintf(stderr, "FFmpeg error: %s\n", eb);
        exit(1);
    }
}

__global__ void sobelKernel(const unsigned char* __restrict__ d_y_in,
                                int in_pitch,
                                unsigned char* __restrict__ d_y_out,
                                int out_pitch,
                                int width, int height,
                                float edge_low, float edge_range_inv)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= width || row >= height) return;

    int r0 = max(row - 1, 0), r2 = min(row + 1, height - 1);
    int c0 = max(col - 1, 0), c2 = min(col + 1, width - 1);
    int r1 = row, c1 = col;

    float p00 = (float)d_y_in[r0 * in_pitch + c0];
    float p01 = (float)d_y_in[r0 * in_pitch + c1];
    float p02 = (float)d_y_in[r0 * in_pitch + c2];
    float p10 = (float)d_y_in[r1 * in_pitch + c0];
    float p12 = (float)d_y_in[r1 * in_pitch + c2];
    float p20 = (float)d_y_in[r2 * in_pitch + c0];
    float p21 = (float)d_y_in[r2 * in_pitch + c1];
    float p22 = (float)d_y_in[r2 * in_pitch + c2];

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

    d_y_out[row * out_pitch + col] = (unsigned char)(e * 255.0f);
}

static void process_frame(AVFrame* dec_frame,
                          AVCodecContext* enc_ctx,
                          AVFormatContext* ofmt,
                          AVStream* out_stream,
                          AVPacket* out_pkt,
                          int width, int height,
                          float edge_low, float edge_range_inv,
                          int64_t* pts_counter)
{
    AVFrame* enc_frame = av_frame_alloc();
    if (!enc_frame) { fprintf(stderr, "av_frame_alloc failed\n"); exit(1); }

    avCheck(av_hwframe_get_buffer(enc_ctx->hw_frames_ctx, enc_frame, 0));
    enc_frame->width  = width;
    enc_frame->height = height;
    enc_frame->format = AV_PIX_FMT_CUDA;
    enc_frame->pts    = (*pts_counter)++;

    const unsigned char* d_y_in  = dec_frame->data[0];
    int in_pitch                 = dec_frame->linesize[0];
    unsigned char* d_y_out       = enc_frame->data[0];
    int out_pitch                = enc_frame->linesize[0];
    unsigned char* d_uv_out      = enc_frame->data[1];
    int uv_pitch                 = enc_frame->linesize[1];

    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x,
              (height + block.y - 1) / block.y);

    //Run Sobel kernel
    sobelKernel<<<grid, block>>>(d_y_in, in_pitch,
                                     d_y_out, out_pitch,
                                     width, height,
                                     edge_low, edge_range_inv);
    cudaCheck(cudaGetLastError());

    cudaCheck(cudaMemset2D(d_uv_out, uv_pitch, 128, width, height / 2));
    cudaCheck(cudaDeviceSynchronize());

    avCheck(avcodec_send_frame(enc_ctx, enc_frame));
    av_frame_free(&enc_frame);

    for (;;) {
        int ret = avcodec_receive_packet(enc_ctx, out_pkt);
        if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) return;
        avCheck(ret);
        out_pkt->stream_index = out_stream->index;
        av_packet_rescale_ts(out_pkt, enc_ctx->time_base, out_stream->time_base);
        avCheck(av_interleaved_write_frame(ofmt, out_pkt));
        av_packet_unref(out_pkt);
    }
}

int main(int argc, char** argv)
{
    struct timespec t_start, t_end, t_proc_start, t_proc_end;
    clock_gettime(CLOCK_MONOTONIC, &t_start);

    const char* input_path  = "mario.mp4";
    const char* output_path = "output_opt2.mp4";
    float edge_low  = 30.0f;
    float edge_high = 120.0f;

    //Open input container and locate the video stream
    AVFormatContext* ifmt = NULL;
    avCheck(avformat_open_input(&ifmt, input_path, NULL, NULL));
    avCheck(avformat_find_stream_info(ifmt, NULL));

    int vid_idx = av_find_best_stream(ifmt, AVMEDIA_TYPE_VIDEO, -1, -1, NULL, 0);
    if (vid_idx < 0) { fprintf(stderr, "No video stream\n"); return 1; }

    AVCodecParameters* par = ifmt->streams[vid_idx]->codecpar;
    if (par->codec_id != AV_CODEC_ID_H264) {
        fprintf(stderr, "opt2 expects H.264 input (mario.mp4 is H.264)\n");
        return 1;
    }
    int width  = par->width;
    int height = par->height;
    AVRational fps_r = av_guess_frame_rate(ifmt, ifmt->streams[vid_idx], NULL);

    printf("Input : %s (%dx%d @ %d/%d fps)\n",
           input_path, width, height, fps_r.num, fps_r.den);
    printf("Params: edge_low=%.1f  edge_high=%.1f\n", edge_low, edge_high);

    //Create a CUDA hw device context shared by NVDEC and NVENC
    AVBufferRef* hw_dev = NULL;
    avCheck(av_hwdevice_ctx_create(&hw_dev, AV_HWDEVICE_TYPE_CUDA, NULL, NULL, 0));

    AVHWDeviceContext*    hwdev_ctx_data = (AVHWDeviceContext*)hw_dev->data;
    AVCUDADeviceContext*  cuda_dev_hwctx = (AVCUDADeviceContext*)hwdev_ctx_data->hwctx;
    CUcontext             ff_cuda_ctx    = cuda_dev_hwctx->cuda_ctx;
    if (cuCtxPushCurrent(ff_cuda_ctx) != CUDA_SUCCESS) {
        fprintf(stderr, "cuCtxPushCurrent failed\n");
        return 1;
    }

    //NVDEC setup
    const AVCodec* dec = avcodec_find_decoder_by_name("h264_cuvid");
    if (!dec) { fprintf(stderr, "h264_cuvid not available in this ffmpeg\n"); return 1; }
    AVCodecContext* dec_ctx = avcodec_alloc_context3(dec);
    avCheck(avcodec_parameters_to_context(dec_ctx, par));
    dec_ctx->hw_device_ctx = av_buffer_ref(hw_dev);
    dec_ctx->pkt_timebase  = ifmt->streams[vid_idx]->time_base;
    avCheck(avcodec_open2(dec_ctx, dec, NULL));

    const char* tmp_video = "/tmp/opt2_video.mp4";
    AVFormatContext* ofmt = NULL;
    avCheck(avformat_alloc_output_context2(&ofmt, NULL, NULL, tmp_video));

    //NVENC setup
    const AVCodec* enc = avcodec_find_encoder_by_name("h264_nvenc");
    if (!enc) { fprintf(stderr, "h264_nvenc not available in this ffmpeg\n"); return 1; }
    AVCodecContext* enc_ctx = avcodec_alloc_context3(enc);
    enc_ctx->width               = width;
    enc_ctx->height              = height;
    enc_ctx->pix_fmt             = AV_PIX_FMT_CUDA;
    enc_ctx->time_base           = av_inv_q(fps_r);
    enc_ctx->framerate           = fps_r;
    enc_ctx->sample_aspect_ratio = par->sample_aspect_ratio;
    if (ofmt->oformat->flags & AVFMT_GLOBALHEADER)
        enc_ctx->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;

    AVBufferRef* hw_frames_ref = av_hwframe_ctx_alloc(hw_dev);
    if (!hw_frames_ref) { fprintf(stderr, "hwframe_ctx_alloc failed\n"); return 1; }
    AVHWFramesContext* frames_ctx = (AVHWFramesContext*)hw_frames_ref->data;
    frames_ctx->format            = AV_PIX_FMT_CUDA;
    frames_ctx->sw_format         = AV_PIX_FMT_NV12;
    frames_ctx->width             = width;
    frames_ctx->height            = height;
    frames_ctx->initial_pool_size = 8;
    avCheck(av_hwframe_ctx_init(hw_frames_ref));
    enc_ctx->hw_frames_ctx = av_buffer_ref(hw_frames_ref);
    av_buffer_unref(&hw_frames_ref);

    av_opt_set(enc_ctx->priv_data, "preset", "p4",  0);
    av_opt_set(enc_ctx->priv_data, "rc",     "vbr", 0);
    av_opt_set(enc_ctx->priv_data, "cq",     "19",  0);

    avCheck(avcodec_open2(enc_ctx, enc, NULL));

    //Register output video stream and write header
    AVStream* out_stream = avformat_new_stream(ofmt, NULL);
    avCheck(avcodec_parameters_from_context(out_stream->codecpar, enc_ctx));
    out_stream->time_base = enc_ctx->time_base;

    avCheck(avio_open(&ofmt->pb, tmp_video, AVIO_FLAG_WRITE));
    avCheck(avformat_write_header(ofmt, NULL));

    float edge_range_inv = 1.0f / fmaxf(edge_high - edge_low, 1.0f);

    AVPacket* in_pkt  = av_packet_alloc();
    AVPacket* out_pkt = av_packet_alloc();
    AVFrame*  dec_frame = av_frame_alloc();
    int frame_idx = 0;
    int64_t pts_counter = 0;

    clock_gettime(CLOCK_MONOTONIC, &t_proc_start);

    while (av_read_frame(ifmt, in_pkt) >= 0) {
        if (in_pkt->stream_index == vid_idx) {
            avCheck(avcodec_send_packet(dec_ctx, in_pkt));
            for (;;) {
                int ret = avcodec_receive_frame(dec_ctx, dec_frame);
                if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) break;
                avCheck(ret);
                process_frame(dec_frame, enc_ctx, ofmt, out_stream, out_pkt,
                              width, height, edge_low, edge_range_inv,
                              &pts_counter);
                av_frame_unref(dec_frame);
                frame_idx++;
            }
        }
        av_packet_unref(in_pkt);
    }

    //Flush decoder
    avcodec_send_packet(dec_ctx, NULL);
    for (;;) {
        int ret = avcodec_receive_frame(dec_ctx, dec_frame);
        if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) break;
        avCheck(ret);
        process_frame(dec_frame, enc_ctx, ofmt, out_stream, out_pkt,
                      width, height, edge_low, edge_range_inv,
                      &pts_counter);
        av_frame_unref(dec_frame);
        frame_idx++;
    }

    //Flush encoder
    avcodec_send_frame(enc_ctx, NULL);
    for (;;) {
        int ret = avcodec_receive_packet(enc_ctx, out_pkt);
        if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) break;
        avCheck(ret);
        out_pkt->stream_index = out_stream->index;
        av_packet_rescale_ts(out_pkt, enc_ctx->time_base, out_stream->time_base);
        avCheck(av_interleaved_write_frame(ofmt, out_pkt));
        av_packet_unref(out_pkt);
    }

    avCheck(av_write_trailer(ofmt));

    clock_gettime(CLOCK_MONOTONIC, &t_proc_end);

    //Cleanup
    av_packet_free(&in_pkt);
    av_packet_free(&out_pkt);
    av_frame_free(&dec_frame);
    avio_closep(&ofmt->pb);
    avformat_free_context(ofmt);
    avcodec_free_context(&enc_ctx);
    avcodec_free_context(&dec_ctx);
    av_buffer_unref(&hw_dev);
    avformat_close_input(&ifmt);

    double proc_elapsed = (t_proc_end.tv_sec - t_proc_start.tv_sec)
                        + (t_proc_end.tv_nsec - t_proc_start.tv_nsec) * 1e-9;
    printf("Processing done: %d frames in %.3fs\n", frame_idx, proc_elapsed);

    printf("Muxing with audio...\n");
    char cmd[2048];
    snprintf(cmd, sizeof(cmd),
             "ffmpeg -y -loglevel warning -i %s -i %s "
             "-map 0:v:0 -map 1:a:0? "
             "-c:v copy -c:a aac -b:a 192k "
             "-movflags +faststart %s",
             tmp_video, input_path, output_path);
    int ret = system(cmd);
    remove(tmp_video);
    if (ret != 0) { fprintf(stderr, "audio mux failed\n"); return 1; }

    printf("Output written to: %s\n", output_path);

    clock_gettime(CLOCK_MONOTONIC, &t_end);
    double elapsed = (t_end.tv_sec - t_start.tv_sec)
                   + (t_end.tv_nsec - t_start.tv_nsec) * 1e-9;
    printf("Total time: %.2fs\n", elapsed);

    return 0;
}
