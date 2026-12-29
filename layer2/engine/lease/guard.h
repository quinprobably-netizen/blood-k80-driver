/* The supervisor's lease, for drm_worker.c built with K80_SERVE_LEASE. README.md has the rules and the numbers.
 *
 * Blood calls two functions, both 0 or a positive errno:
 *   k80_drm_guard_start   once, before the first device call. After a refusal no device call is made in this process
 *   k80_drm_guard_check   whether the lease is good now. Not 0 without a start, and never 0 again after a bad one
 *
 * The rest is for the thread in drm_worker.c that makes the device calls. No other thread calls it. Without a start all of it
 * lets everything pass.
 *
 * A start needs two variables. NANO_GUARD_FD is the page. NANO_GUARD_BOARD has the PCI addresses of the two dies that are watched,
 * in the order in which they will be opened: 0000:03:00.0,0000:04:00.0. Only a build with -DFITQ_TEST_DEVICE does without a
 * board. It takes none either, and links with fake_drm.c but not with linux_ops.c. */
#ifndef K80_GUARD_H
#define K80_GUARD_H

#include <stdint.h>
#include <sys/types.h>

int32_t k80_drm_guard_start(void); /* in drm_worker.c, which knows whether a call was made */
int32_t k80_drm_guard_check(void);
int32_t k80_drm_quarantined(void);

/* Takes the page and the board that the environment names. `late` if a device call was made already. */
int k80_guard_begin(int late);
/* Before every device call and after every job: 0, or errno says why there must be no other call. */
int k80_guard_stops(void);
/* A render node was opened, or is about to be closed. Files count from 1 in the order they were opened. `device` is the number that
 * fstat gave for the open file. If that isn't the next die of the board, no other call is made. */
int k80_guard_opened(int fd, dev_t device);
void k80_guard_closing(uint64_t file);
/* In place of ioctl(2), with the checks. An EXEC first waits until its die has rested, but refuses if that would be later than
 * `rest_until`, in nanoseconds of CLOCK_MONOTONIC. */
int k80_guard_ioctl(uint64_t file, int fd, uint32_t request, void *record, uint64_t rest_until);

#endif
