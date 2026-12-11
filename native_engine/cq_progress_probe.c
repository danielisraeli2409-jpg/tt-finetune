#define _POSIX_C_SOURCE 200809L
#include <dlfcn.h>
#include <errno.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>
#include <unistd.h>

typedef uint32_t (*progress_function)(int, uint8_t);
typedef void (*launch_function)(void);
static progress_function read_progress;
static launch_function publish_ready;
static pthread_once_t resolve_once = PTHREAD_ONCE_INIT;
static pthread_once_t resolve_launch_once = PTHREAD_ONCE_INIT;
static _Atomic uint64_t last_report_ns;
static _Atomic uint64_t observed_queue;

static void missing_symbol(void) {
    fputs("CQ_PROGRESS_PROBE_OWNERS_QUARANTINED;NO_FURTHER_HARDWARE\n", stderr);
    fflush(stderr);
    _exit(70);
}

static void resolve_progress(void) {
    read_progress = (progress_function)dlsym(RTLD_NEXT, "_ZN2tt8tt_metal24get_cq_dispatch_progressEih");
    if (read_progress == NULL) missing_symbol();
}

static void resolve_launch(void) {
    publish_ready = (launch_function)dlsym(RTLD_NEXT, "tt_prefetch_batch_launch");
    if (publish_ready == NULL) missing_symbol();
}

static void remember_queue(int device, uint8_t queue) {
    const uint64_t identity = ((uint64_t)(uint32_t)device << 9) | ((uint64_t)queue << 1) | 1;
    uint64_t previous = 0;
    if (!atomic_compare_exchange_strong_explicit(&observed_queue, &previous, identity,
                                                memory_order_relaxed, memory_order_relaxed)
            && previous != identity) {
        atomic_store_explicit(&observed_queue, UINT64_MAX, memory_order_relaxed);
    }
}

uint32_t sample_existing_progress(int device, uint8_t queue)
    __asm__("_ZN2tt8tt_metal24get_cq_dispatch_progressEih");

uint32_t sample_existing_progress(int device, uint8_t queue) {
    pthread_once(&resolve_once, resolve_progress);
    /* The SDK watchdog owns this call and all of its device access. */
    const uint32_t progress = read_progress(device, queue);
    const int saved_errno = errno;
    remember_queue(device, queue);
    struct timespec tick;
    if (clock_gettime(CLOCK_MONOTONIC, &tick) == 0) {
        const uint64_t now = (uint64_t)tick.tv_sec * UINT64_C(1000000000) + (uint64_t)tick.tv_nsec;
        uint64_t previous = atomic_load_explicit(&last_report_ns, memory_order_relaxed);
        if ((previous == 0 || now >= previous + UINT64_C(5000000000))
                && atomic_compare_exchange_strong_explicit(&last_report_ns, &previous, now,
                                                          memory_order_relaxed, memory_order_relaxed)) {
            fprintf(stderr, "NATIVE_CQ_PROGRESS monotonic_ns=%" PRIu64 " chip=%d cq=%u commands=%" PRIu32 "\n",
                    now, device, (unsigned)queue, progress);
        }
    }
    errno = saved_errno;
    return progress;
}

void tt_prefetch_batch_launch(void) {
    const int saved_errno = errno;
    pthread_once(&resolve_launch_once, resolve_launch);
    const uint64_t identity = atomic_load_explicit(&observed_queue, memory_order_relaxed);
    if (identity != 0 && identity != UINT64_MAX) {
        const int device = (int)(uint32_t)(identity >> 9);
        const uint8_t queue = (uint8_t)(identity >> 1);
        /* The Native ready gate is still closed at this point. */
        pthread_once(&resolve_once, resolve_progress);
        const uint32_t progress = read_progress(device, queue);
        struct timespec tick;
        if (clock_gettime(CLOCK_MONOTONIC, &tick) == 0) {
            const uint64_t now = (uint64_t)tick.tv_sec * UINT64_C(1000000000) + (uint64_t)tick.tv_nsec;
            fprintf(stderr, "NATIVE_CQ_READY_BASELINE monotonic_ns=%" PRIu64 " chip=%d cq=%u commands=%" PRIu32 "\n",
                    now, device, (unsigned)queue, progress);
        }
    } else {
        fputs("NATIVE_CQ_READY_BASELINE unavailable: no unique SDK queue was observed\n", stderr);
    }
    errno = saved_errno;
    publish_ready();
}
