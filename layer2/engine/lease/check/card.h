/* Two dies whose launches take real time, for guard_check.c. See card.c. */
#ifndef CARD_H
#define CARD_H

#include <stdint.h>

struct card_launch { int die; uint64_t from, to; };

/* How long the next launches of a die take, and whether the channel dies with them. */
extern uint64_t card_work_ns[2];
extern int card_kills[2];
/* Called inside every device call, with its number from 0. */
extern void (*card_inside)(uint64_t call);
/* This call never comes back until card_release. -1 for none. */
extern int64_t card_hangs_at;
/* Only a call of this ioctl number (DRM_COMMAND_BASE and up), counted from card_hangs_at. 0 for any call. */
extern uint32_t card_hangs_request;

/* Where sysfs says that the node of each die belongs, as readlink(2) gives it. NULL if it knows no such node. */
extern const char *card_belongs[3];
/* The dies that sysfs was asked about, one digit each in the order of the questions. */
extern char card_asked[8];

uint64_t card_now(void);
uint64_t card_calls(void);
/* EXEC while another ran on the same die. */
uint64_t card_overlaps(void);
uint64_t card_hung(void);
void card_release(void);
int card_launches(const struct card_launch **log);

#endif
