/* A worker's view of the lease: ../../engine/lease/guard.c as it is, without a card. Prints what its first look says, and then each
 * change: the errno, and how long ago the lease was still good. Ends with its input. */
#include "drm_worker.h"
#include "guard.h"

#include <poll.h>
#include <stdio.h>
#include <time.h>

/* A session without a device makes no call. */
const struct k80_drm_ops k80_linux_calls;
int32_t k80_drm_quarantined(void) { return 0; }

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

int main(void) {
    int32_t before = k80_guard_begin(0);
    double good = now();
    printf("begin %d\n", before);
    fflush(stdout);
    struct pollfd input = {.fd = 0, .events = POLLIN};
    while (poll(&input, 1, 1) == 0) {
        int32_t why = k80_drm_guard_check();
        double at = now();
        if (why != before) {
            printf("%d %.6f\n", why, at - good);
            fflush(stdout);
        }
        if (why == 0) good = at;
        before = why;
    }
    return 0;
}
