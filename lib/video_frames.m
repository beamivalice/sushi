#import <AVFoundation/AVFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreMedia/CoreMedia.h>
#import <Foundation/Foundation.h>
#include <errno.h>
#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum {
    SUSHI_VIDEO_OK = 0,
    SUSHI_VIDEO_ERR_INVALID = -1,
    SUSHI_VIDEO_ERR_TOO_MANY_FRAMES = -2,
    SUSHI_VIDEO_ERR_FRAME_TOO_LARGE = -3,
    SUSHI_VIDEO_ERR_PIXEL_BUDGET = -4,
    SUSHI_VIDEO_ERR_DECODE = -5,
    SUSHI_VIDEO_ERR_OOM = -6,
};

typedef struct {
    uint8_t *rgb;
    uint32_t width;
    uint32_t height;
    uint32_t count;
    double duration_sec;
    int32_t status;
} SushiVideoFrames;

static int write_all_fd(int fd, const uint8_t *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, buf + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        off += (size_t)n;
    }
    return 0;
}

static int64_t monotonic_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (int64_t)ts.tv_sec * 1000LL + (int64_t)(ts.tv_nsec / 1000000LL);
}

int64_t sushi_video_clamp_timeout_ms(int64_t deadline_ms, int64_t now_ms, int64_t cap_ms) {
    if (cap_ms <= 0 || now_ms >= deadline_ms) return 0;
    int64_t rem = deadline_ms - now_ms;
    return rem < cap_ms ? rem : cap_ms;
}

static CGImageRef copy_frame_sync(AVAssetImageGenerator *gen, CMTime t, int64_t timeout_ms) {
    if (timeout_ms <= 0) return NULL;
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    __block atomic_bool claimed = false;
    __block CGImageRef result = NULL;
    [gen generateCGImageAsynchronouslyForTime:t
                            completionHandler:^(CGImageRef _Nullable image, CMTime actualTime, NSError *_Nullable error) {
                                (void)actualTime;
                                (void)error;
                                if (!atomic_exchange(&claimed, true)) {
                                    if (image) result = CGImageRetain(image);
                                    dispatch_semaphore_signal(sem);
                                }
                            }];
    long timed_out = dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, timeout_ms * NSEC_PER_MSEC));
    if (timed_out != 0) {
        [gen cancelAllCGImageGeneration];
        if (!atomic_exchange(&claimed, true)) {
            // Caller won cancellation; any late completion handler will see claimed == true and skip retaining.
            return NULL;
        }
        // Handler won the claim and is about to signal `sem`; wait for handoff and release cleanly.
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        if (result) {
            CGImageRelease(result);
            result = NULL;
        }
        return NULL;
    }
    return result;
}

int32_t sushi_extract_video_frames(
    const uint8_t *data,
    size_t data_len,
    const char *ext,
    double requested_fps,
    uint32_t max_frames,
    uint32_t default_max_frames,
    uint32_t max_target_side,
    uint32_t max_edge,
    uint64_t max_frame_pixels,
    uint64_t max_total_pixels,
    uint64_t max_working_set_bytes,
    uint64_t max_extract_ms,
    SushiVideoFrames *out
) {
    if (!out) return SUSHI_VIDEO_ERR_INVALID;
    memset(out, 0, sizeof(*out));
    if (!data || data_len == 0 || !ext || max_frames == 0 || max_edge == 0 ||
        max_frame_pixels == 0 || max_total_pixels == 0 ||
        max_working_set_bytes == 0 || max_extract_ms == 0) {
        out->status = SUSHI_VIDEO_ERR_INVALID;
        return SUSHI_VIDEO_ERR_INVALID;
    }

    // Strict extension allowlist (matches accepted data:video/* MIME types).
    if (strcmp(ext, ".mp4") != 0 && strcmp(ext, ".mov") != 0 && strcmp(ext, ".mkv") != 0) {
        out->status = SUSHI_VIDEO_ERR_INVALID;
        return SUSHI_VIDEO_ERR_INVALID;
    }

    @autoreleasepool {
        NSString *tmpDir = NSTemporaryDirectory();
        if (!tmpDir || tmpDir.length == 0) tmpDir = @"/tmp";
        NSString *tmpl = [tmpDir stringByAppendingPathComponent:
            [NSString stringWithFormat:@"sushi-vid-XXXXXX%s", ext]];
        const char *tmpl_c = [tmpl fileSystemRepresentation];
        if (!tmpl_c) {
            out->status = SUSHI_VIDEO_ERR_DECODE;
            return SUSHI_VIDEO_ERR_DECODE;
        }

        size_t tmpl_len = strlen(tmpl_c);
        char *tmp_path = (char *)malloc(tmpl_len + 1);
        if (!tmp_path) {
            out->status = SUSHI_VIDEO_ERR_OOM;
            return SUSHI_VIDEO_ERR_OOM;
        }
        memcpy(tmp_path, tmpl_c, tmpl_len + 1);

        int fd = mkstemps(tmp_path, (int)strlen(ext));
        if (fd < 0) {
            free(tmp_path);
            out->status = SUSHI_VIDEO_ERR_DECODE;
            return SUSHI_VIDEO_ERR_DECODE;
        }

        int write_ok = write_all_fd(fd, data, data_len);
        close(fd);
        if (write_ok != 0) {
            unlink(tmp_path);
            free(tmp_path);
            out->status = SUSHI_VIDEO_ERR_DECODE;
            return SUSHI_VIDEO_ERR_DECODE;
        }

        int32_t rc = SUSHI_VIDEO_ERR_DECODE;
        @try {
            NSString *pathStr = [[NSFileManager defaultManager] stringWithFileSystemRepresentation:tmp_path length:strlen(tmp_path)];
            if (!pathStr) {
                rc = SUSHI_VIDEO_ERR_DECODE;
                return rc;
            }
            NSURL *fileURL = [NSURL fileURLWithPath:pathStr];
            AVURLAsset *asset = [AVURLAsset URLAssetWithURL:fileURL
                                                    options:@{AVURLAssetPreferPreciseDurationAndTimingKey : @YES}];
            if (!asset) {
                rc = SUSHI_VIDEO_ERR_DECODE;
                return rc;
            }

            // Overall monotonic deadline across track loading and all frame extraction retries (H3-03).
            int64_t start_ms = monotonic_ms();
            int64_t capped_extract_ms = max_extract_ms > (uint64_t)INT64_MAX ? INT64_MAX : (int64_t)max_extract_ms;
            int64_t deadline_ms = (capped_extract_ms > INT64_MAX - start_ms) ? INT64_MAX : (start_ms + capped_extract_ms);

            // Load video tracks with a bounded timeout and atomic handoff so corrupt containers never hang or race.
            int64_t track_timeout_ms = sushi_video_clamp_timeout_ms(deadline_ms, monotonic_ms(), 15000LL);
            if (track_timeout_ms <= 0) {
                rc = SUSHI_VIDEO_ERR_DECODE;
                return rc;
            }
            dispatch_semaphore_t track_sem = dispatch_semaphore_create(0);
            __block atomic_bool track_claimed = false;
            __block NSArray<AVAssetTrack *> *video_tracks = nil;
            [asset loadTracksWithMediaType:AVMediaTypeVideo
                         completionHandler:^(NSArray<AVAssetTrack *> *_Nullable tracks, NSError *_Nullable error) {
                             (void)error;
                             if (!atomic_exchange(&track_claimed, true)) {
                                 video_tracks = tracks;
                                 dispatch_semaphore_signal(track_sem);
                             }
                         }];
            if (dispatch_semaphore_wait(track_sem, dispatch_time(DISPATCH_TIME_NOW, track_timeout_ms * NSEC_PER_MSEC)) != 0) {
                [asset cancelLoading];
                if (!atomic_exchange(&track_claimed, true)) {
                    rc = SUSHI_VIDEO_ERR_DECODE;
                    return rc;
                }
                dispatch_semaphore_wait(track_sem, DISPATCH_TIME_FOREVER);
                video_tracks = nil;
                rc = SUSHI_VIDEO_ERR_DECODE;
                return rc;
            }
            if (!video_tracks || video_tracks.count == 0) {
                rc = SUSHI_VIDEO_ERR_DECODE;
                return rc;
            }

            AVAssetTrack *track = video_tracks[0];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            CMTime dur = asset.duration;
            CGSize nat = track.naturalSize;
            CGAffineTransform xform = track.preferredTransform;
#pragma clang diagnostic pop

            CGRect oriented = CGRectApplyAffineTransform(CGRectMake(0.0, 0.0, nat.width, nat.height), xform);
            double rw = fabs(oriented.size.width);
            double rh = fabs(oriented.size.height);
            if (!isfinite(rw) || !isfinite(rh) || rw < 1.0 || rh < 1.0) {
                rc = SUSHI_VIDEO_ERR_DECODE;
                return rc;
            }
            if (rw > (double)max_edge || rh > (double)max_edge) {
                rc = SUSHI_VIDEO_ERR_FRAME_TOO_LARGE;
                return rc;
            }
            uint32_t track_w = (uint32_t)llround(rw);
            uint32_t track_h = (uint32_t)llround(rh);
            if (track_w == 0 || track_h == 0 || track_w > max_edge || track_h > max_edge ||
                (uint64_t)track_w * (uint64_t)track_h > max_frame_pixels) {
                rc = SUSHI_VIDEO_ERR_FRAME_TOO_LARGE;
                return rc;
            }

            double duration_sec = (CMTIME_IS_NUMERIC(dur) && dur.timescale > 0) ? CMTimeGetSeconds(dur) : 0.0;
            if (!isfinite(duration_sec) || duration_sec < 0.0) duration_sec = 0.0;

            uint32_t target = 1;
            if (requested_fps > 0.0 && isfinite(requested_fps)) {
                if (duration_sec > 0.0) {
                    double desired = ceil(duration_sec * requested_fps);
                    if (desired < 1.0) desired = 1.0;
                    target = (desired >= (double)max_frames) ? max_frames : (uint32_t)desired;
                }
            } else {
                uint32_t def_cap = (default_max_frames > 0 && default_max_frames < max_frames) ? default_max_frames : max_frames;
                if (duration_sec > 0.0) {
                    double desired = ceil(duration_sec * 1.0);
                    if (desired < 1.0) desired = 1.0;
                    target = (desired >= (double)def_cap) ? def_cap : (uint32_t)desired;
                }
            }

            bool will_downscale = false;
            uint64_t est_frame_px = (uint64_t)track_w * (uint64_t)track_h;
            if (max_target_side > 0) {
                uint32_t min_s = track_w < track_h ? track_w : track_h;
                uint32_t max_s = track_w > track_h ? track_w : track_h;
                bool extreme_aspect = (min_s < 32 && (uint64_t)max_s > 4ULL * (uint64_t)min_s);
                if (!extreme_aspect && max_s > max_target_side) {
                    will_downscale = true;
                    double scale = (double)max_target_side / (double)max_s;
                    uint64_t sw = (uint64_t)llround((double)track_w * scale);
                    uint64_t sh = (uint64_t)llround((double)track_h * scale);
                    if (sw == 0) sw = 1;
                    if (sh == 0) sh = 1;
                    est_frame_px = sw * sh;
                }
            }

            if (est_frame_px > max_total_pixels || est_frame_px > max_working_set_bytes / 7ULL) {
                rc = SUSHI_VIDEO_ERR_PIXEL_BUDGET;
                return rc;
            }
            uint64_t max_by_pixels = max_total_pixels / est_frame_px;
            uint64_t max_by_ws = (max_working_set_bytes - est_frame_px * 4ULL) / (est_frame_px * 3ULL);
            uint64_t max_by_budget = max_by_pixels < max_by_ws ? max_by_pixels : max_by_ws;
            if ((uint64_t)target > max_by_budget) target = (uint32_t)max_by_budget;
            if (target == 0) {
                rc = SUSHI_VIDEO_ERR_PIXEL_BUDGET;
                return rc;
            }

            AVAssetImageGenerator *gen = [AVAssetImageGenerator assetImageGeneratorWithAsset:asset];
            gen.appliesPreferredTrackTransform = YES;
            gen.requestedTimeToleranceBefore = kCMTimeZero;
            gen.requestedTimeToleranceAfter = kCMTimeZero;
            if (will_downscale) {
                gen.maximumSize = CGSizeMake((CGFloat)max_target_side, (CGFloat)max_target_side);
            }

            CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
            if (!cs) cs = CGColorSpaceCreateDeviceRGB();
            if (!cs) {
                rc = SUSHI_VIDEO_ERR_OOM;
                return rc;
            }

            uint8_t *rgb_all = NULL;
            uint8_t *rgba_scratch = NULL;
            uint32_t out_w = 0;
            uint32_t out_h = 0;
            uint32_t extracted = 0;
            size_t frame_rgb_bytes = 0;
            bool deadline_exceeded = false;

            for (uint32_t i = 0; i < target; i++) {
                int64_t per_frame_ms = sushi_video_clamp_timeout_ms(deadline_ms, monotonic_ms(), 10000LL);
                if (per_frame_ms <= 0) {
                    deadline_exceeded = true;
                    break;
                }
                double t_sec = (duration_sec > 0.0) ? (duration_sec * ((double)i + 0.5) / (double)target) : 0.0;
                CMTime req_time = CMTimeMakeWithSeconds(t_sec, 600);
                CGImageRef cg = copy_frame_sync(gen, req_time, per_frame_ms);
                if (!cg) {
                    int64_t retry_ms = sushi_video_clamp_timeout_ms(deadline_ms, monotonic_ms(), 10000LL);
                    if (retry_ms <= 0) {
                        deadline_exceeded = true;
                        break;
                    }
                    // Sparse keyframes or edge timestamp: retry once with relaxed tolerance.
                    gen.requestedTimeToleranceBefore = kCMTimePositiveInfinity;
                    gen.requestedTimeToleranceAfter = kCMTimePositiveInfinity;
                    cg = copy_frame_sync(gen, req_time, retry_ms);
                    gen.requestedTimeToleranceBefore = kCMTimeZero;
                    gen.requestedTimeToleranceAfter = kCMTimeZero;
                    if (!cg && sushi_video_clamp_timeout_ms(deadline_ms, monotonic_ms(), 10000LL) <= 0) {
                        deadline_exceeded = true;
                        break;
                    }
                }
                if (!cg) continue;

                size_t cw = CGImageGetWidth(cg);
                size_t ch = CGImageGetHeight(cg);
                if (cw == 0 || ch == 0 || cw > max_edge || ch > max_edge ||
                    (uint64_t)cw * (uint64_t)ch > max_frame_pixels) {
                    CGImageRelease(cg);
                    if (extracted == 0) {
                        CGColorSpaceRelease(cs);
                        free(rgb_all);
                        free(rgba_scratch);
                        rc = SUSHI_VIDEO_ERR_FRAME_TOO_LARGE;
                        return rc;
                    }
                    continue;
                }

                if (rgb_all == NULL) {
                    out_w = (uint32_t)cw;
                    out_h = (uint32_t)ch;
                    uint64_t actual_px = (uint64_t)out_w * (uint64_t)out_h;
                    if (actual_px > max_total_pixels || actual_px > max_working_set_bytes / 7ULL) {
                        CGImageRelease(cg);
                        CGColorSpaceRelease(cs);
                        rc = SUSHI_VIDEO_ERR_PIXEL_BUDGET;
                        return rc;
                    }
                    uint64_t cap_by_pixels = max_total_pixels / actual_px;
                    uint64_t cap_by_ws = (max_working_set_bytes - actual_px * 4ULL) / (actual_px * 3ULL);
                    uint64_t cap_n = cap_by_pixels < cap_by_ws ? cap_by_pixels : cap_by_ws;
                    if (cap_n == 0) {
                        CGImageRelease(cg);
                        CGColorSpaceRelease(cs);
                        rc = SUSHI_VIDEO_ERR_PIXEL_BUDGET;
                        return rc;
                    }
                    if ((uint64_t)target > cap_n) target = (uint32_t)cap_n;
                    uint64_t total_rgb = actual_px * 3ULL * (uint64_t)target;
                    uint64_t scratch_rgba = actual_px * 4ULL;
                    if (total_rgb > max_working_set_bytes || scratch_rgba > max_working_set_bytes - total_rgb ||
                        total_rgb > SIZE_MAX || scratch_rgba > SIZE_MAX) {
                        CGImageRelease(cg);
                        CGColorSpaceRelease(cs);
                        rc = SUSHI_VIDEO_ERR_PIXEL_BUDGET;
                        return rc;
                    }
                    frame_rgb_bytes = (size_t)(actual_px * 3ULL);
                    rgb_all = (uint8_t *)malloc((size_t)total_rgb);
                    rgba_scratch = (uint8_t *)malloc((size_t)scratch_rgba);
                    if (!rgb_all || !rgba_scratch) {
                        CGImageRelease(cg);
                        CGColorSpaceRelease(cs);
                        free(rgb_all);
                        free(rgba_scratch);
                        rc = SUSHI_VIDEO_ERR_OOM;
                        return rc;
                    }
                }

                // Clear scratch to opaque white (matches stb alpha compositing onto white).
                memset(rgba_scratch, 255, (size_t)out_w * (size_t)out_h * 4U);
                CGContextRef ctx = CGBitmapContextCreate(
                    rgba_scratch,
                    out_w,
                    out_h,
                    8,
                    (size_t)out_w * 4U,
                    cs,
                    kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big
                );
                if (!ctx) {
                    CGImageRelease(cg);
                    if (extracted == 0) {
                        free(rgb_all);
                        free(rgba_scratch);
                        rgb_all = NULL;
                        rgba_scratch = NULL;
                        out_w = 0;
                        out_h = 0;
                        frame_rgb_bytes = 0;
                    }
                    continue;
                }
                CGContextSetInterpolationQuality(ctx, kCGInterpolationMedium);
                CGContextDrawImage(ctx, CGRectMake(0.0, 0.0, (CGFloat)out_w, (CGFloat)out_h), cg);
                CGContextRelease(ctx);
                CGImageRelease(cg);

                uint8_t *dst = rgb_all + (size_t)extracted * frame_rgb_bytes;
                size_t n_px = (size_t)out_w * (size_t)out_h;
                for (size_t p = 0; p < n_px; p++) {
                    dst[p * 3 + 0] = rgba_scratch[p * 4 + 0];
                    dst[p * 3 + 1] = rgba_scratch[p * 4 + 1];
                    dst[p * 3 + 2] = rgba_scratch[p * 4 + 2];
                }
                extracted += 1;
            }

            CGColorSpaceRelease(cs);
            free(rgba_scratch);

            if (deadline_exceeded || extracted == 0) {
                free(rgb_all);
                rc = SUSHI_VIDEO_ERR_DECODE;
                return rc;
            }

            out->rgb = rgb_all;
            out->width = out_w;
            out->height = out_h;
            out->count = extracted;
            out->duration_sec = duration_sec;
            out->status = SUSHI_VIDEO_OK;
            rc = SUSHI_VIDEO_OK;
            return rc;
        } @finally {
            unlink(tmp_path);
            free(tmp_path);
            if (rc != SUSHI_VIDEO_OK) {
                out->status = rc;
            }
        }
    }
}

void sushi_free_video_frames(SushiVideoFrames *frames) {
    if (!frames) return;
    free(frames->rgb);
    frames->rgb = NULL;
    frames->width = 0;
    frames->height = 0;
    frames->count = 0;
}
