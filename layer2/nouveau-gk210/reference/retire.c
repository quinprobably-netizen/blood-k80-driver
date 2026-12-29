// When does a fence of a channel that failed signal? Part 4 of gk210-bringup.patch, and the wait in EXEC from part 2.
// check.sh cuts the functions out of the kernel tree, stock and patched (-DPATCHED), and they run here one after the other:
//   nouveau_channel_kill() to _del(), the fences, the EXEC job and ioctl, nvkm's channels, runlists and recovery, GK104's
//   engine status, gf100_gr_intr(), and from the DRM scheduler the parts that run, time out, stop, start and finish a job.
// Below them is a model of a card with one engine. It knows whether a channel's work can still reach memory. That is what every
// signal is held against. The model is an assumption about the card. One thread, so interleavings are only those named here,
// and nothing is said about barriers.
#include <errno.h>
#include <setjmp.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#undef errno	// a parameter in the scheduler

typedef uint8_t u8;
typedef uint32_t u32;
typedef long long s64;
typedef unsigned long long u64;
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "retire.c:%d: %s\n", __LINE__, #x); exit(1); } } while (0)
#define BUG_ON(x) CHECK(!(x))
#define container_of(p, type, member) ((type *)((char *)(p) - offsetof(type, member)))
#define __rcu
#define __user
#define likely(x) (x)
#define unlikely(x) (x)
#define BIT(n) (1u << (n))
#define ARRAY_SIZE(a) (sizeof(a) / sizeof *(a))
#define HZ 1000
static void *ERR_PTR(long e) { return (void *)e; }
static long PTR_ERR(const void *p) { return (long)p; }
static bool IS_ERR(const void *p) { return (uintptr_t)p >= (uintptr_t)-4095; }
static bool IS_ERR_OR_NULL(const void *p) { return !p || IS_ERR(p); }
static int warnings;
#define WARN_ON(x) ({ bool _w = (x); warnings += _w; _w; })
#define quiet(...) do { if (0) printf(__VA_ARGS__); } while (0)

// ---- lists, counters, locks

struct list_head { struct list_head *next, *prev; };
static void INIT_LIST_HEAD(struct list_head *h) { h->next = h->prev = h; }
static bool list_empty(const struct list_head *h) { return h->next == h; }
static void list_add(struct list_head *n, struct list_head *h) { n->next = h->next; n->prev = h; h->next->prev = n; h->next = n; }
static void list_add_tail(struct list_head *n, struct list_head *h) { list_add(n, h->prev); }
static void list_del(struct list_head *n) { n->next->prev = n->prev; n->prev->next = n->next; n->next = n->prev = NULL; }
static void list_del_init(struct list_head *n) { list_del(n); INIT_LIST_HEAD(n); }
#define list_entry(p, type, m) container_of(p, type, m)
#define list_first_entry_or_null(h, type, m) (list_empty(h) ? NULL : list_entry((h)->next, type, m))
#define list_for_each_entry(p, h, m) for (p = list_entry((h)->next, typeof(*p), m); &p->m != (h); p = list_entry(p->m.next, typeof(*p), m))
#define list_for_each_entry_continue(p, h, m) for (p = list_entry(p->m.next, typeof(*p), m); &p->m != (h); p = list_entry(p->m.next, typeof(*p), m))
#define list_for_each_entry_safe(p, t, h, m) for (p = list_entry((h)->next, typeof(*p), m), t = list_entry(p->m.next, typeof(*p), m); \
	&p->m != (h); p = t, t = list_entry(t->m.next, typeof(*t), m))
#define list_for_each_entry_safe_reverse(p, t, h, m) for (p = list_entry((h)->prev, typeof(*p), m), t = list_entry(p->m.prev, typeof(*p), m); \
	&p->m != (h); p = t, t = list_entry(t->m.prev, typeof(*t), m))

typedef struct { int v; } atomic_t;
static int atomic_read(const atomic_t *a) { return a->v; }
static void atomic_set(atomic_t *a, int v) { a->v = v; }
static int atomic_inc_return(atomic_t *a) { return ++a->v; }
static void atomic_inc(atomic_t *a) { a->v++; }
static void atomic_dec(atomic_t *a) { a->v--; }
static void atomic_add(int n, atomic_t *a) { a->v += n; }
static void atomic_sub(int n, atomic_t *a) { a->v -= n; }
static int atomic_xchg(atomic_t *a, int v) { int old = a->v; a->v = v; return old; }
static int atomic_cmpxchg(atomic_t *a, int old, int v) { int was = a->v; if (was == old) a->v = v; return was; }

typedef struct { bool held; } spinlock_t;
struct mutex { bool held; };
// Another CPU that runs into a lock which is held here would wait. It goes back to where it was let loose.
static jmp_buf waits;
static bool other_cpu;
static void lock(bool *held) { if (*held && other_cpu) longjmp(waits, 1); CHECK(!*held); *held = true; }
static void unlock(bool *held) { CHECK(*held); *held = false; }
#define spin_lock(l) lock(&(l)->held)
#define spin_unlock(l) unlock(&(l)->held)
#define spin_lock_irq spin_lock
#define spin_unlock_irq spin_unlock
#define spin_lock_irqsave(l, f) ((f) = 0, spin_lock(l))
#define spin_unlock_irqrestore(l, f) ((void)(f), spin_unlock(l))
#define mutex_lock(l) lock(&(l)->held)
#define mutex_unlock(l) unlock(&(l)->held)
#define mutex_is_locked(l) ((l)->held)
#define lockdep_is_held(l) ((l)->held)
#define lockdep_assert_held(l) CHECK((l)->held)
#define READ_ONCE(x) (x)
#define WRITE_ONCE(x, v) ((x) = (v))
#define rmb() do { } while (0)
#define rcu_read_lock() do { } while (0)
#define rcu_read_unlock() do { } while (0)
#define synchronize_rcu() do { } while (0)
#define rcu_dereference(p) (p)
#define rcu_dereference_protected(p, c) (CHECK_HELD(c), (p))
#define CHECK_HELD(c) ({ CHECK(c); })
#define rcu_assign_pointer(p, v) ((p) = (v))
#define unrcu_pointer(p) (p)
#define kfree free
#define kzalloc_obj(x) calloc(1, sizeof(x))

// ---- work and time, in milliseconds

struct work_struct { void (*func)(struct work_struct *); bool queued, off; long due; };
struct delayed_work { struct work_struct work; };
struct workqueue_struct { int unused; };
static struct workqueue_struct wq;
#define system_dfl_long_wq (&wq)
static struct work_struct *works[32];
static long now;
static int sleeps;
static void (*on_sleep)(void);
static bool queue_at(struct work_struct *w, long due)
{
	CHECK(w->func);
	if (w->queued || w->off) return false;
	for (unsigned i = 0; i < ARRAY_SIZE(works); i++) if (!works[i]) { works[i] = w; w->queued = true; w->due = due; return true; }
	CHECK(!"room for work");
	return false;
}
static bool cancel(struct work_struct *w)
{
	for (unsigned i = 0; i < ARRAY_SIZE(works); i++) if (works[i] == w) { works[i] = NULL; w->queued = false; return true; }
	return false;
}
// Everything that is due up to then, in order.
static void until(long end)
{
	for (int n = 0;; n++) {
		CHECK(n < 10000);
		struct work_struct *next = NULL;
		for (unsigned i = 0; i < ARRAY_SIZE(works); i++) if (works[i] && works[i]->due <= end && (!next || works[i]->due < next->due)) next = works[i];
		if (!next) break;
		if (next->due > now) now = next->due;
		cancel(next);
		next->func(next);
	}
	if (end > now) now = end;
}
#define INIT_WORK(w, f) (*(w) = (struct work_struct){ .func = (f) })
#define INIT_DELAYED_WORK(w, f) INIT_WORK(&(w)->work, f)
#define queue_work(q, w) ((void)(q), queue_at(w, now))
#define schedule_work(w) queue_at(w, now)
__attribute__((unused)) static bool queue_delayed_work(struct workqueue_struct *q, struct delayed_work *w, long delay) { CHECK(q); return queue_at(&w->work, now + delay); }
static void mod_delayed_work(struct workqueue_struct *q, struct delayed_work *w, long delay) { CHECK(q); cancel(&w->work); queue_at(&w->work, now + delay); }
#define cancel_work_sync cancel
#define cancel_delayed_work(w) cancel(&(w)->work)
#define disable_delayed_work_sync(w) disable_work_sync(&(w)->work)
#define disable_work_sync(w) (cancel(w), (w)->off = true)
__attribute__((unused)) static void msleep(long ms) { now += ms; CHECK(++sleeps < 1000); if (on_sleep) on_sleep(); }
static void (*on_usleep)(void);
#define usleep_range(a, b) do { if (on_usleep) on_usleep(); } while (0)
// Real time runs out after the given time. Here after twenty looks.
#define nvkm_msec(d, ms, cond...) ({ int _n = 0; s64 _t = 0; (void)(d); \
	do { cond } while ((_t = ++_n < 20 ? _n : -ETIMEDOUT) >= 0); if (_t < 0) { now += (ms); warnings++; } _t; })

// ---- the card

enum { A = 3, B = 5, GROUP = 9, CHANNELS = 16 };
static struct {
	bool enabled[CHANNELS];		// may be put on the engine
	bool working[CHANNELS];		// has work there that can still reach memory
	int on;				// the channel on the engine, or -1
	bool group;			// the engine goes by groups
	bool preempting, wedged, dead;	// wedged: cannot be switched away. dead: every register reads as ones
	int target, looks;
	bool says; u32 status;		// what the engine's status register says instead
	u32 trap;			// 0x400100
	u32 slot[CHANNELS];		// the number that the card writes behind each job
	u32 done[CHANNELS];		// what is really done
	u32 sent[CHANNELS];
	int pushes, resets;
} card;
static bool reset_fails;
static void (*on_pending)(void), (*on_read)(void), (*on_emit)(void), (*on_ack)(void);
static void once(void (**hook)(void)) { void (*f)(void) = *hook; *hook = NULL; if (f) f(); }

static void card_leaves(int chid)
{
	if (chid < 0 || card.on != chid) return;
	card.on = -1;
	card.working[chid] = false;
	// Host picks what is enabled, so a channel that nobody stopped is back at once.
	if (card.enabled[chid]) { card.on = chid; card.working[chid] = true; }
}
static void card_runs(int chid, u32 seq) { card.enabled[chid] = card.working[chid] = true; card.on = chid; card.sent[chid] = seq; }
// The work is over, and well.
static void card_finishes(int chid, u32 seq) { card.slot[chid] = card.done[chid] = seq; if (seq == card.sent[chid]) card.working[chid] = false; }

struct nvkm_inth { int unused; };
struct nvkm_device { int card_type; struct { spinlock_t lock; } intr; };
static struct nvkm_device device = { .card_type = 0xe0 };
static int interrupted;			// the channel whose trap is pending

static u32 nvkm_rd32(struct nvkm_device *d, u32 at)
{
	(void)d;
	if (card.dead) return ~0u;
	switch (at) {
	case 0x002634:
		once(&on_pending);
		if (card.preempting && (card.on < 0 || card.on != card.target || (!card.wedged && --card.looks <= 0))) { card.preempting = false; card_leaves(card.target); }
		return card.preempting ? 0x00100000 : 0;
	case 0x002640:
		if (card.says) return card.status;
		return card.on < 0 ? 0 : 0x80002000 | (card.group ? 0x1000 | GROUP : (u32)card.on);
	case 0x400100: return card.trap;
	case 0x409b00: return (u32)interrupted;
	}
	return 0;
}
static void nvkm_wr32(struct nvkm_device *d, u32 at, u32 v)
{
	(void)d;
	if (at == 0x002634) {
		// One register. The last one who asks is the one who is served.
		int id = v & 0x01000000 ? card.on : (int)v;
		card.preempting = true; card.target = id; card.looks = 3;
	}
	if (at == 0x400100) { card.trap &= ~v; once(&on_ack); }
	// PGRAPH goes on past the trap. The number is written as if all were well, while other threads of the launch still run.
	if (at == 0x400500 && card.on >= 0) card.slot[card.on] = card.sent[card.on];
}
static void nvkm_mask(struct nvkm_device *d, u32 at, u32 mask, u32 v)
{
	int id = (int)(at - 0x800004) / 8;
	(void)d; (void)mask;
	if (at == 0x002630) return;
	CHECK(id >= 0 && id < CHANNELS);
	if (v & 0x800) card.enabled[id] = false;
	if (v & 0x400) card.enabled[id] = true;
}

// ---- nvkm

struct nvkm_subdev { struct nvkm_device *device; struct nvkm_inth inth; };
struct nvkm_engine { struct nvkm_subdev subdev; };
struct nvkm_object { int unused; };
struct nvkm_event { int unused; };
struct nvkm_chid { struct nvkm_event event; };
struct nvkm_fifo { struct nvkm_engine engine; struct { u32 chan_msec; } timeout; spinlock_t lock; };
struct nvkm_runl;
struct nvkm_cgrp;
struct nvkm_chan;
struct nvkm_runq { const struct { bool (*idle)(struct nvkm_runq *); } *func; };
struct nvkm_engn { const struct nvkm_engn_func { bool (*chsw)(struct nvkm_engn *); int (*cxid)(struct nvkm_engn *, bool *), (*left)(struct nvkm_engn *, struct nvkm_chan *); } *func; struct nvkm_runl *runl; int id; struct nvkm_engine *engine; struct list_head head; };
struct nvkm_runl {
	const struct nvkm_runl_func {
		void (*preempt)(struct nvkm_runl *); bool (*preempt_pending)(struct nvkm_runl *); int (*update)(struct nvkm_runl *); int (*wait)(struct nvkm_runl *);
		void (*block)(struct nvkm_runl *, u32); void (*allow)(struct nvkm_runl *, u32); void (*fault_clear)(struct nvkm_runl *);
	} *func;
	struct nvkm_fifo *fifo; int id; struct nvkm_chid *chid; struct list_head engns, cgrps; struct nvkm_runq *runq[2]; int runq_nr;
	int cgrp_nr, chan_nr; atomic_t changed; struct mutex mutex; int blocked; struct work_struct work; atomic_t rc_pending;
};
#define NVKM_CGRP_RC_NONE 0
#define NVKM_CGRP_RC_PENDING 1
#define NVKM_CGRP_RC_RUNNING 2
struct nvkm_cgrp { const struct nvkm_cgrp_func { void (*preempt)(struct nvkm_cgrp *); } *func; struct nvkm_runl *runl; bool hw; int id; struct list_head chans; int chan_nr; spinlock_t lock; atomic_t rc; struct list_head head; };
struct nvkm_chan { const struct nvkm_chan_func { void (*start)(struct nvkm_chan *), (*stop)(struct nvkm_chan *), (*preempt)(struct nvkm_chan *); } *func;
	const char *name; struct nvkm_cgrp *cgrp; int id; spinlock_t lock; atomic_t blocked, errored; struct list_head head; };
struct nvkm_uchan { struct nvkm_object object; struct nvkm_chan *chan; };
#define nvkm_uchan(p) container_of((p), struct nvkm_uchan, object)
#define NVKM_CHAN_EVENT_ERRORED BIT(0)
#define NVIF_CHAN_V0_QUIESCE 0x00
#include "list.inc"
#define nvkm_runl_foreach_engn_cond(engn, runl, cond) nvkm_list_foreach(engn, &(runl)->engns, head, (cond))
#define nvkm_runl_foreach_cgrp_safe(cgrp, gtmp, runl) list_for_each_entry_safe((cgrp), (gtmp), &(runl)->cgrps, head)
#define nvkm_cgrp_foreach_chan_safe(chan, ctmp, cgrp) list_for_each_entry_safe((chan), (ctmp), &(cgrp)->chans, head)
static int errors_logged;
#define CHAN_TRACE(c, ...) quiet(__VA_ARGS__)
#define CHAN_ERROR(c, ...) do { errors_logged++; quiet(__VA_ARGS__); } while (0)
#define CGRP_ERROR(c, ...) quiet(__VA_ARGS__)
#define RUNL_ERROR(c, ...) quiet(__VA_ARGS__)
#define RUNL_TRACE(c, ...) quiet(__VA_ARGS__)
#define ENGN_DEBUG(c, ...) quiet(__VA_ARGS__)
#define nvkm_error(s, ...) do { (void)(s); quiet(__VA_ARGS__); } while (0)

static struct nvkm_chan *chans[CHANNELS];
static void nvkm_event_ntfy(struct nvkm_event *e, int id, u32 bits);
static bool nvkm_engine_chsw_load(struct nvkm_engine *e) { (void)e; return false; }
static int nvkm_engine_reset(struct nvkm_engine *e)
{
	(void)e;
	if (reset_fails) return -EIO;
	card.resets++; card.preempting = card.wedged = false;
	if (card.on >= 0) { card.working[card.on] = false; card.on = -1; }
	return 0;
}
static struct nvkm_chan *nvkm_runl_chan_get_chid(struct nvkm_runl *r, int id, unsigned long *f) { (void)r; *f = 0; spin_lock(&chans[id]->cgrp->lock); return chans[id]; }
static struct nvkm_cgrp *nvkm_runl_cgrp_get_cgid(struct nvkm_runl *r, int id, unsigned long *f) { (void)r; CHECK(id == GROUP); *f = 0; spin_lock(&chans[card.on]->cgrp->lock); return chans[card.on]->cgrp; }
static void nvkm_cgrp_put(struct nvkm_cgrp **g, unsigned long f) { (void)f; spin_unlock(&(*g)->lock); *g = NULL; }
static struct nvkm_chan *nvkm_chan_get_inst(struct nvkm_engine *e, u64 inst, unsigned long *f) { (void)e; *f = 0; spin_lock(&chans[inst >> 12]->cgrp->lock); return chans[inst >> 12]; }
static void nvkm_chan_put(struct nvkm_chan **c, unsigned long f) { (void)f; spin_unlock(&(*c)->cgrp->lock); *c = NULL; }

int nvkm_chan_preempt_locked(struct nvkm_chan *chan, bool wait);
int nvkm_runl_preempt_wait(struct nvkm_runl *runl);
#include "engine.inc"
#include "nvkm.inc"

// ---- PGRAPH's interrupt

typedef int irqreturn_t;
enum { IRQ_HANDLED = 1, NV_E0 = 0xe0 };
struct nvkm_gr { struct nvkm_engine engine; };
struct gf100_gr { struct nvkm_gr base; bool trap_kill; };
#define gf100_gr(p) container_of((p), struct gf100_gr, base)
struct nvkm_enum { const char *name; };
static const struct nvkm_enum nv50_data_error_names[1];
static struct gf100_gr gr = { .base.engine.subdev.device = &device, .trap_kill = true };
static bool gf100_gr_mthd_sw(struct nvkm_device *d, u32 c, u32 m, u32 v) { (void)d; (void)c; (void)m; (void)v; return false; }
static const struct nvkm_enum *nvkm_enum_find(const struct nvkm_enum *e, u32 v) { (void)e; (void)v; return NULL; }
static void gf100_gr_trap_intr(struct gf100_gr *g) { (void)g; }
static void gf100_gr_ctxctl_isr(struct gf100_gr *g) { (void)g; }
#include "gr.inc"
__attribute__((unused)) static int nvkm_gr_settle(struct nvkm_gr *g)
{
#ifdef PATCHED
	return gf100_gr_settle(g);
#else
	(void)g; return 0;
#endif
}
static void interrupt(void)
{
	bool was = other_cpu;
	other_cpu = false;
	spin_lock(&device.intr.lock);
	gf100_gr_intr(&gr.base.engine.subdev.inth);
	spin_unlock(&device.intr.lock);
	other_cpu = was;
}
static void trap(int chid) { interrupted = chid; card.trap = 0x00200000; interrupt(); }

// ---- fences

struct kref { int n; };
static void kref_init(struct kref *k) { k->n = 1; }
static void kref_get(struct kref *k) { CHECK(k->n > 0); k->n++; }
static int kref_read(struct kref *k) { return k->n; }
static void kref_put(struct kref *k, void (*f)(struct kref *)) { CHECK(k->n > 0); if (!--k->n) f(k); }
struct dma_fence;
struct dma_fence_cb;
typedef void (*dma_fence_func_t)(struct dma_fence *, struct dma_fence_cb *);
struct dma_fence_cb { struct list_head node; dma_fence_func_t func; };
struct dma_fence_ops {
	const char *(*get_driver_name)(struct dma_fence *), *(*get_timeline_name)(struct dma_fence *);
	bool (*enable_signaling)(struct dma_fence *), (*signaled)(struct dma_fence *);
	long (*wait)(struct dma_fence *, bool, long); void (*release)(struct dma_fence *);
};
enum { DMA_FENCE_FLAG_SIGNALED_BIT, DMA_FENCE_FLAG_ENABLE_SIGNAL_BIT, DMA_FENCE_FLAG_TIMESTAMP_BIT, DMA_FENCE_FLAG_USER_BITS };
struct dma_fence { spinlock_t *extern_lock; const struct dma_fence_ops *ops; u64 context, seqno; unsigned long flags; struct kref refcount; int error; struct list_head cbs; s64 timestamp; };
#define test_bit(n, f) (!!(*(f) & 1ul << (n)))
#define test_bit_acquire test_bit
#define set_bit(n, f) (*(f) |= 1ul << (n))
#define dma_fence_test_signaled_flag(f) test_bit(DMA_FENCE_FLAG_SIGNALED_BIT, &(f)->flags)
static void dma_fence_init(struct dma_fence *f, const struct dma_fence_ops *ops, spinlock_t *l, u64 context, u64 seqno)
{
	*f = (struct dma_fence){ .extern_lock = l, .ops = ops, .context = context, .seqno = seqno };
	kref_init(&f->refcount); INIT_LIST_HEAD(&f->cbs);
}
static struct dma_fence *dma_fence_get(struct dma_fence *f) { if (f) kref_get(&f->refcount); return f; }
static void dma_fence_put(struct dma_fence *f) { if (!f) return; CHECK(f->refcount.n > 0); if (!--f->refcount.n) f->ops->release(f); }
static int early, ended[8], ends;
static void dma_fence_signal_locked(struct dma_fence *f)
{
	struct dma_fence_cb *cb, *t;
	int chid = (int)(f->context & 0xff);
	CHECK(f->extern_lock->held);
	if (dma_fence_test_signaled_flag(f)) return;
	set_bit(DMA_FENCE_FLAG_SIGNALED_BIT, &f->flags);
	// Whoever waits for this takes the job's memory now. Bit 8 is for the scheduler's own first fence, which says nothing.
	if (!(f->context & 0x100) && card.working[chid] && f->seqno > card.done[chid]) early++;
	if (f->context & 0x200) { CHECK(ends < 8); ended[ends++] = (int)f->seqno; }
	list_for_each_entry_safe(cb, t, &f->cbs, node) { INIT_LIST_HEAD(&cb->node); cb->func(f, cb); }
	INIT_LIST_HEAD(&f->cbs);
}
static void dma_fence_signal(struct dma_fence *f) { unsigned long x; spin_lock_irqsave(f->extern_lock, x); dma_fence_signal_locked(f); spin_unlock_irqrestore(f->extern_lock, x); }
static void dma_fence_set_error(struct dma_fence *f, int e) { CHECK(e < 0 && !dma_fence_test_signaled_flag(f)); f->error = e; }
#include "is_signaled.inc"
static int dma_fence_add_callback(struct dma_fence *f, struct dma_fence_cb *cb, dma_fence_func_t func)
{
	int ret = 0;
	INIT_LIST_HEAD(&cb->node);
	if (dma_fence_test_signaled_flag(f)) return -ENOENT;
	spin_lock(f->extern_lock);
	if (!test_bit(DMA_FENCE_FLAG_ENABLE_SIGNAL_BIT, &f->flags)) {
		set_bit(DMA_FENCE_FLAG_ENABLE_SIGNAL_BIT, &f->flags);
		if (f->ops->enable_signaling && !f->ops->enable_signaling(f)) { dma_fence_signal_locked(f); ret = -ENOENT; }
	}
	if (!ret) { cb->func = func; list_add_tail(&cb->node, &f->cbs); }
	spin_unlock(f->extern_lock);
	return ret;
}
static bool dma_fence_remove_callback(struct dma_fence *f, struct dma_fence_cb *cb) { (void)f; if (list_empty(&cb->node)) return false; list_del_init(&cb->node); return true; }
static void dma_fence_free(struct dma_fence *f) { free(f); }
static int cpu_waits;
static long dma_fence_wait(struct dma_fence *f, bool intr) { (void)f; (void)intr; cpu_waits++; return 0; }
static s64 dma_fence_timestamp(struct dma_fence *f) { return f->timestamp; }

// ---- nouveau

struct nvif_object { void *client; struct nvkm_object *nvkm; int oclass; };
struct nvif_event { struct nvif_object object; bool allowed; };
struct nvif_mem { int unused; };
struct nvif_chan { struct { int max; } gpfifo; };
struct nouveau_vma { int unused; };
struct nouveau_bo { int unused; };
struct nouveau_channel;
struct nouveau_fence_priv { void (*context_del)(struct nouveau_channel *); bool uevent; };
struct nouveau_drm { void *fence; struct nvkm_gr *gr; };
struct nouveau_abi16 { struct nouveau_cli *cli; struct list_head channels; };
struct nouveau_cli { struct nouveau_drm *drm; const char *name; struct mutex mutex; struct nouveau_abi16 *abi16; };
struct nouveau_vmm { void *svmm; };
struct nouveau_channel {
	struct nvif_chan chan; struct nouveau_cli *cli; struct nouveau_vmm *vmm; struct nvif_mem mem_userd; int chid; u64 inst;
	struct nvif_object vram, gart, nvsw, user, blit; struct { struct nouveau_bo *buffer; struct nouveau_vma *vma; struct nvif_object ctxdma; } push;
	void *fence; struct { struct nouveau_bo *bo; struct nouveau_vma *vma; } sema; struct nvif_event kill; atomic_t killed;
	struct delayed_work retire;
};
struct nouveau_fence { struct dma_fence base; struct list_head head; struct nouveau_channel __rcu *channel; unsigned long timeout; };
struct nouveau_fence_chan {
	spinlock_t lock; struct kref fence_ref; struct list_head pending; int (*emit)(struct nouveau_fence *);
	int (*sync)(struct nouveau_fence *, struct nouveau_channel *, struct nouveau_channel *); u32 (*read)(struct nouveau_channel *);
	u32 sequence, context; char name[32]; struct work_struct uevent_work; struct nvif_event event; int notify_ref, dead, killed;
};
#define NVIF_EVENT_DROP 1
#define jiffies ((unsigned long)now)
#define nouveau_fence(drm) ((struct nouveau_fence_priv *)(drm)->fence)
#define nvxx_gr(drm) ((drm)->gr)
#define to_nouveau_fence(f) container_of(f, struct nouveau_fence, base)
#define NV_PRINTK(l, c, ...) do { (void)(c); quiet(__VA_ARGS__); } while (0)
#define WIND_RING(c) (void)(c)
static struct nouveau_channel *clients[CHANNELS];
static bool nvif_object_constructed(struct nvif_object *o) { return o->client; }
// Memory, or what keeps it alive, goes away.
static void take(int chid) { CHECK(chid >= 0); if (card.working[chid]) early++; }
static int closing = -1;
static void nvif_object_dtor(struct nvif_object *o) { take(closing); o->client = NULL; }
static void nvif_mem_dtor(struct nvif_mem *m) { (void)m; take(closing); }
static void nouveau_vma_del(struct nouveau_vma **v) { (void)v; take(closing); }
static void nouveau_bo_unpin_del(struct nouveau_bo **b) { (void)b; take(closing); }
static void nouveau_svmm_part(void *s, u64 inst) { (void)s; (void)inst; }
static void nvif_event_block(struct nvif_event *e) { e->allowed = false; }
static void nvif_event_allow(struct nvif_event *e) { e->allowed = true; }
static void nvif_event_dtor(struct nvif_event *e) { e->object.client = NULL; e->allowed = false; }
__attribute__((unused)) static int nvif_object_mthd(struct nvif_object *o, u32 mthd, void *data, u32 size)
{
	CHECK(o->client);
#ifdef PATCHED
	return nvkm_uchan_mthd(o->nvkm, mthd, data, size);
#else
	(void)mthd; (void)data; (void)size; return -ENOSYS;
#endif
}
static const struct dma_fence_ops nouveau_fence_ops_uevent, nouveau_fence_ops_legacy;
__attribute__((unused)) static void nouveau_channel_kill(struct nouveau_channel *);
#include "fence.inc"
#include "chan.inc"
static const struct dma_fence_ops nouveau_fence_ops_uevent = { .enable_signaling = nouveau_fence_enable_signaling, .signaled = nouveau_fence_is_signaled, .release = nouveau_fence_release };
static const struct dma_fence_ops nouveau_fence_ops_legacy;
static void nvkm_event_ntfy(struct nvkm_event *e, int id, u32 bits)
{
	(void)e; CHECK(bits == NVKM_CHAN_EVENT_ERRORED);
	if (clients[id] && clients[id]->kill.allowed && nouveau_channel_killed(&clients[id]->kill, NULL, 0) == NVIF_EVENT_DROP) clients[id]->kill.allowed = false;
}

// ---- the DRM scheduler, and nouveau's jobs in it

typedef s64 ktime_t;
struct device { int unused; };
struct drm_gpu_scheduler;
struct drm_sched_job;
enum drm_gpu_sched_stat { DRM_GPU_SCHED_STAT_NONE, DRM_GPU_SCHED_STAT_RESET, DRM_GPU_SCHED_STAT_ENODEV, DRM_GPU_SCHED_STAT_NO_HANG };
struct drm_sched_fence { struct dma_fence scheduled, finished; struct dma_fence *parent; struct drm_gpu_scheduler *sched; spinlock_t lock; };
struct drm_sched_backend_ops { struct dma_fence *(*run_job)(struct drm_sched_job *); enum drm_gpu_sched_stat (*timedout_job)(struct drm_sched_job *); void (*free_job)(struct drm_sched_job *); };
struct drm_sched_entity { struct drm_sched_job *queue[8]; int n, entity_idle; };
struct drm_gpu_scheduler {
	const struct drm_sched_backend_ops *ops; atomic_t credit_count, _score, *score; long timeout; struct list_head pending_list; spinlock_t job_list_lock;
	struct delayed_work work_tdr; struct work_struct work_run_job, work_free_job; struct workqueue_struct *submit_wq, *timeout_wq;
	bool pause_submit, free_guilty; int job_scheduled, avg_job_us; struct device *dev; struct drm_sched_entity entity;
};
struct drm_sched_job { struct drm_gpu_scheduler *sched; struct drm_sched_fence *s_fence; struct list_head list; struct dma_fence_cb cb; u32 credits; };
struct nouveau_job { struct drm_sched_job base; int state; struct nouveau_cli *cli; const struct nouveau_job_ops { struct dma_fence *(*run)(struct nouveau_job *); enum drm_gpu_sched_stat (*timeout)(struct nouveau_job *); } *ops; };
struct drm_nouveau_exec_push { u64 va; u32 va_len, flags; };
struct nouveau_exec_job { struct nouveau_job base; struct nouveau_fence *fence; struct nouveau_channel *chan; struct { struct drm_nouveau_exec_push *s; u32 count; } push; };
enum { NOUVEAU_JOB_RUN_SUCCESS = 1, NOUVEAU_JOB_RUN_FAILED, MAX_SCHEDULE_TIMEOUT = 0x7fffffff, DRM_NOUVEAU_EXEC_PUSH_NO_PREFETCH = 1, NV50_CHANNEL_GPFIFO = 0x506f };
#define to_nouveau_job(j) container_of(j, struct nouveau_job, base)
#define to_nouveau_exec_job(j) container_of(j, struct nouveau_exec_job, base)
#define trace_drm_sched_job_done(f) (void)(f)
#define trace_drm_sched_job_run(j, e) (void)(j)
#define complete_all(c) (void)(c)
#define wake_up(q) (void)(q)
#define DRM_DEV_ERROR(d, ...) CHECK(!"DRM_DEV_ERROR")
#define drm_sched_entity_stats_job_add_gpu_time(j) (0)
#define ktime_to_us(t) (t)
#define ewma_drm_sched_avgtime_add(a, t) (void)(t)
static struct drm_sched_entity *drm_sched_select_entity(struct drm_gpu_scheduler *s) { return s->entity.n ? &s->entity : NULL; }
static struct drm_sched_job *drm_sched_entity_pop_job(struct drm_sched_entity *e) { struct drm_sched_job *j = e->queue[0]; e->n--; memmove(e->queue, e->queue + 1, sizeof *e->queue * (size_t)e->n); return j; }
static void drm_sched_fence_finished(struct drm_sched_fence *f, int result) { if (result) dma_fence_set_error(&f->finished, result); dma_fence_signal(&f->finished); }
static void drm_sched_fence_scheduled(struct drm_sched_fence *f, struct dma_fence *parent) { if (!IS_ERR_OR_NULL(parent)) f->parent = dma_fence_get(parent); dma_fence_signal(&f->scheduled); }
static bool wait_fails, emit_fails;
static int nvif_chan_gpfifo_wait(struct nvif_chan *c, u32 n, u32 m) { (void)c; (void)n; (void)m; return wait_fails ? -ETIMEDOUT : 0; }
static void nvif_chan_gpfifo_push(struct nvif_chan *c, u64 at, u32 n, bool x) { (void)c; (void)at; (void)n; (void)x; card.pushes++; }
static void nvif_chan_gpfifo_post(struct nvif_chan *c) { (void)c; }
#include "sched_main.inc"
#include "jobs.inc"

struct drm_device { int unused; };
struct drm_file { struct nouveau_cli *cli; };
struct drm_nouveau_exec { int channel; u32 push_count; };
struct nouveau_abi16_chan { struct nouveau_channel *chan; void *sched; struct list_head head; };
struct nouveau_exec_job_args { void *sched; struct drm_file *file_priv; struct nouveau_channel *chan; };
#define nouveau_cli(f) ((f)->cli)
#define nouveau_cli_uvmm(c) (c)
#define nouveau_exec_push_max_from_ib_max(n) ((int)(n))
#define nouveau_exec_ufree(a) (void)(a)
static struct nouveau_abi16 *nouveau_abi16_get(struct drm_file *f) { mutex_lock(&f->cli->mutex); return f->cli->abi16; }
static int nouveau_abi16_put(struct nouveau_abi16 *a, int ret) { mutex_unlock(&a->cli->mutex); return ret; }
static int nouveau_exec_ucopy(struct nouveau_exec_job_args *a, struct drm_nouveau_exec *r) { (void)a; (void)r; return 0; }
static int nouveau_exec(struct nouveau_exec_job_args *a) { CHECK(a->chan); return 0; }
#include "ioctl.inc"

// ---- fence sync between channels

struct dma_resv { struct dma_fence *fence; };
struct ttm_like { struct { struct dma_resv *resv; } base; };
struct dma_resv_iter { int unused; };
enum dma_resv_usage { DMA_RESV_USAGE_WRITE = 1, DMA_RESV_USAGE_READ };
struct sync_bo { struct ttm_like bo; };
#define dma_resv_reserve_fences(r, n) (0)
#define dma_resv_usage_rw(w) (w)
#define dma_resv_iter_usage(c) DMA_RESV_USAGE_WRITE
#define dma_resv_for_each_fence(c, r, u, f) for ((void)(c), (f) = (r)->fence; (f); (f) = NULL)
#define nouveau_bo sync_bo
#include "sync.inc"
#undef nouveau_bo

// ---- a world of two channels, each with its scheduler

static const struct nvkm_chan_func chan_func = { .start = gk104_chan_start, .stop = gk104_chan_stop, .preempt = gk110_chan_preempt };
static const struct nvkm_cgrp_func cgrp_func = { .preempt = gk110_cgrp_preempt };
static const struct nvkm_engn_func engn_sw, engn_func = { .chsw = gk104_engn_chsw, .cxid = gk104_engn_cxid,
#ifdef PATCHED
	.left = gk104_engn_left,
#endif
};
static const struct nvkm_engn_func *engines = &engn_func;
static int nothing(struct nvkm_runl *r) { (void)r; return 0; }
static void nothing2(struct nvkm_runl *r, u32 m) { (void)r; (void)m; }
static const struct nvkm_runl_func runl_func = { .preempt_pending = gf100_runl_preempt_pending, .update = nothing, .wait = nothing, .block = nothing2, .allow = nothing2 };
static struct nvkm_fifo fifo = { .engine.subdev.device = &device, .timeout.chan_msec = 10000 };
static struct nvkm_engine engine = { .subdev.device = &device };
static struct nvkm_chid chid_;
static struct nvkm_engn on_gr = { .func = &engn_func, .engine = &engine }, on_sw = { .func = &engn_sw, .id = 15, .engine = &engine };
static struct nvkm_runl runl;
static struct nouveau_abi16 abi16;
static struct nouveau_drm drm;
static struct nouveau_cli cli = { .drm = &drm, .name = "test", .abi16 = &abi16 };
static struct world { struct nvkm_chan chan; struct nvkm_cgrp cgrp; struct nvkm_uchan uchan; struct nouveau_channel *c; struct nouveau_abi16_chan listed; struct drm_gpu_scheduler sched; int jobs; struct drm_sched_fence *f[8]; } a, b;

static int emit(struct nouveau_fence *f)
{
	struct nouveau_channel *c = f->channel;
	once(&on_emit);
	if (emit_fails) return -EBUSY;
	if (card.enabled[c->chid]) card_runs(c->chid, (u32)f->base.seqno);
	return 0;
}
static u32 read_slot(struct nouveau_channel *c) { once(&on_read); return card.slot[c->chid]; }
static int sync_by_card(struct nouveau_fence *f, struct nouveau_channel *p, struct nouveau_channel *c) { (void)f; (void)p; (void)c; return 0; }
// As nv84_fence_context_del(): first the number, as if everything were done.
static void context_del(struct nouveau_channel *c)
{
	struct nouveau_fence_chan *f = c->fence;
	card.slot[c->chid] = f->sequence;
	take(c->chid);
	nouveau_fence_context_del(f);
	c->fence = NULL;
	kref_put(&f->fence_ref, nouveau_fence_context_put);
}
static struct nouveau_fence_priv fence_priv = { .context_del = context_del, .uevent = true };
static struct nouveau_fence_chan *fctx(struct world *w) { return w->c->fence; }

static void nothing_released(struct dma_fence *f) { (void)f; }
static const struct dma_fence_ops sched_fence_ops = { .release = nothing_released };
static void free_job(struct drm_sched_job *j)
{
	struct nouveau_exec_job *e = to_nouveau_exec_job(to_nouveau_job(j));
	CHECK(dma_fence_test_signaled_flag(&j->s_fence->finished));
	dma_fence_put(j->s_fence->parent); j->s_fence->parent = NULL;
	free(e->fence); free(e->push.s); free(e);
}
static const struct drm_sched_backend_ops sched_ops = { .run_job = nouveau_sched_run_job, .timedout_job = nouveau_sched_timedout_job, .free_job = free_job };
static const struct nouveau_job_ops exec_ops = { .run = nouveau_exec_job_run, .timeout = nouveau_exec_job_timeout };

static void open_channel(struct world *w, int id)
{
	*w = (struct world){ 0 };
	w->cgrp = (struct nvkm_cgrp){ .func = &cgrp_func, .runl = &runl, .id = GROUP };
	INIT_LIST_HEAD(&w->cgrp.chans);
	w->chan = (struct nvkm_chan){ .func = &chan_func, .name = "test", .cgrp = &w->cgrp, .id = id };
	list_add_tail(&w->cgrp.head, &runl.cgrps); list_add_tail(&w->chan.head, &w->cgrp.chans);
	w->cgrp.chan_nr = 1; runl.cgrp_nr++; runl.chan_nr++;
	w->uchan.chan = chans[id] = &w->chan;
	struct nouveau_channel *c = w->c = clients[id] = calloc(1, sizeof *c);
	static struct nouveau_vmm vmm;
	c->cli = &cli; c->vmm = &vmm; c->chid = id; c->chan.gpfifo.max = 64;
	c->user = (struct nvif_object){ &cli, &w->uchan.object, 0xa16f };
	c->kill = (struct nvif_event){ { .client = &cli }, true };
#ifdef PATCHED
	INIT_DELAYED_WORK(&c->retire, nouveau_channel_retire_work);
#endif
	struct nouveau_fence_chan *f = c->fence = calloc(1, sizeof *f);
	f->emit = emit; f->read = read_slot; f->sync = sync_by_card; f->context = (u32)id;
	kref_init(&f->fence_ref); INIT_LIST_HEAD(&f->pending); INIT_WORK(&f->uevent_work, nouveau_fence_uevent_work);
	card.enabled[id] = true;
	w->listed.chan = c; list_add_tail(&w->listed.head, &abi16.channels);
	struct drm_gpu_scheduler *s = &w->sched;
	s->ops = &sched_ops; s->score = &s->_score; s->timeout = 10 * HZ; s->submit_wq = s->timeout_wq = &wq;
	INIT_LIST_HEAD(&s->pending_list);
	INIT_DELAYED_WORK(&s->work_tdr, drm_sched_job_timedout); INIT_WORK(&s->work_run_job, drm_sched_run_job_work); INIT_WORK(&s->work_free_job, drm_sched_free_job_work);
}

static void begin(void)
{
	memset(&card, 0, sizeof card); memset(works, 0, sizeof works);
	card.on = -1; now = 0; sleeps = warnings = early = ends = errors_logged = cpu_waits = 0; reset_fails = wait_fails = emit_fails = false; closing = -1;
	on_pending = on_read = on_emit = on_ack = on_sleep = on_usleep = NULL; gr.trap_kill = true; device.intr.lock.held = false;
	runl = (struct nvkm_runl){ .func = &runl_func, .fifo = &fifo, .chid = &chid_ };
	INIT_LIST_HEAD(&runl.engns); INIT_LIST_HEAD(&runl.cgrps); INIT_WORK(&runl.work, nvkm_runl_work);
	on_gr.func = engines; on_sw.runl = on_gr.runl = &runl; list_add_tail(&on_sw.head, &runl.engns); list_add_tail(&on_gr.head, &runl.engns);
	drm.fence = &fence_priv; drm.gr = &gr.base; abi16.cli = &cli; INIT_LIST_HEAD(&abi16.channels);
	open_channel(&a, A); open_channel(&b, B);
}

static struct drm_sched_fence *submit(struct world *w)
{
	struct nouveau_exec_job *j = calloc(1, sizeof *j);
	struct drm_sched_fence *f = w->f[w->jobs++] = calloc(1, sizeof *f);
	f->sched = &w->sched;
	dma_fence_init(&f->scheduled, &sched_fence_ops, &f->lock, 0x100u | (u32)w->c->chid, (u64)w->jobs);
	dma_fence_init(&f->finished, &sched_fence_ops, &f->lock, 0x200u | (u32)w->c->chid, (u64)w->jobs);
	*j = (struct nouveau_exec_job){ .base = { .base = { .sched = &w->sched, .s_fence = f, .credits = 2 }, .cli = &cli, .ops = &exec_ops }, .chan = w->c };
	INIT_LIST_HEAD(&j->base.base.list);
	j->push.count = 1; j->push.s = calloc(1, sizeof *j->push.s);
	CHECK(nouveau_fence_create(&j->fence, w->c) == 0);
	w->sched.entity.queue[w->sched.entity.n++] = &j->base.base;
	queue_work(w->sched.submit_wq, &w->sched.work_run_job);
	return f;
}
static bool over(struct drm_sched_fence *f) { return dma_fence_test_signaled_flag(&f->finished); }
static void uevent(struct world *w) { schedule_work(&fctx(w)->uevent_work); until(now); }
static int exec_ioctl(struct world *w) { struct drm_device d; struct drm_file f = { &cli }; struct drm_nouveau_exec r = { w->c->chid, 1 }; return nouveau_exec_ioctl_exec(&d, &r, &f); }
static void close_channel(struct world *w)
{
	int id = w->c->chid;
	closing = id;
	cancel(&w->sched.work_tdr.work);
	nouveau_channel_del(&w->c);
	CHECK(!w->c);
	clients[id] = NULL;
	card.enabled[id] = card.working[id] = false; if (card.on == id) card.on = -1;
	closing = -1;
	until(now + 60 * HZ);	// nothing may be left that knows the channel
}
static void end(void)
{
	card.wedged = card.dead = false;
	until(now + 60 * HZ);
	if (a.c) close_channel(&a);
	if (b.c) close_channel(&b);
	CHECK(list_empty(&a.sched.pending_list) && list_empty(&b.sched.pending_list));
	for (int i = 0; i < 8; i++) { free(a.f[i]); free(b.f[i]); }
}

// ---- what happens to it

static void normal(void)
{
	begin();
	struct drm_sched_fence *one = submit(&a), *two = submit(&a);
	until(0);
	CHECK(card.pushes == 2 && !over(one) && exec_ioctl(&a) == 0);
	card_finishes(A, 1); uevent(&a);
	CHECK(over(one) && one->finished.error == 0 && !over(two));
	card_finishes(A, 2); uevent(&a);
	CHECK(over(two) && two->finished.error == 0 && early == 0);
	// Closing a healthy channel is no error, and takes no second look.
	close_channel(&a);
	CHECK(early == 0 && errors_logged == 0 && sleeps == 0 && warnings == 0);
	end();
}

static int trapped(void)
{
	begin();
	struct drm_sched_fence *one = submit(&a);
	until(0);
	trap(A);
	if (!atomic_read(&a.c->killed)) nvkm_chan_error(&a.chan, true);	// stock lets a trap pass. This is what any other error does there
	CHECK(exec_ioctl(&a) == -ENODEV && card.slot[A] == 1 && card.pushes == 1);
#ifdef PATCHED
	// The number is there and may be asked for, by the interrupt's work, by a waiter, by anybody. It does not count.
	CHECK(!over(one) && early == 0);
	schedule_work(&fctx(&a)->uevent_work); cancel(&a.c->retire.work); until(now);
	struct nouveau_fence *f = to_nouveau_fence(one->parent);
	CHECK(!nouveau_fence_done(f) && !dma_fence_is_signaled(&f->base) && !over(one));
	// Jobs that come now are not sent, and end after the first.
	struct drm_sched_fence *two = submit(&a), *three = submit(&a);
	until(now);
	CHECK(!over(two) && !over(three) && card.pushes == 1);
	nouveau_channel_retire_work(&a.c->retire.work); until(now);
	CHECK(over(one) && over(two) && over(three) && !card.working[A] && card.on == -1 && warnings == 0);
	CHECK(one->finished.error == -ENODEV && two->finished.error == -ENODEV && three->finished.error == -ENODEV);
	CHECK(ends == 3 && ended[0] == 1 && ended[1] == 2 && ended[2] == 3);
	// After that a job may fail at once.
	struct drm_sched_fence *four = submit(&a);
	until(now);
	CHECK(over(four) && four->finished.error == -ENODEV && card.pushes == 1 && early == 0);
#else
	(void)one;
#endif
	int n = early;
	end();
	return n;
}

static int timed_out(void)
{
	begin();
	struct drm_sched_fence *one = submit(&a), *two = submit(&a);
	until(10 * HZ);		// nobody but the scheduler notices
	CHECK(over(one) && over(two) && exec_ioctl(&a) == -ENODEV);
#ifdef PATCHED
	CHECK(early == 0 && !card.enabled[A] && card.on == -1 && one->finished.error == -ENODEV && two->finished.error == -ENODEV);
	CHECK(ended[0] == 1 && ended[1] == 2);
#endif
	int n = early;
	end();
	return n;
}

static int page_fault(bool group)
{
	begin();
	a.cgrp.hw = card.group = group;
	struct drm_sched_fence *one = submit(&a);
	until(0);
	card.wedged = true;	// until the engine is reset
	nvkm_runl_rc_cgrp(&a.cgrp);
	until(now);
	CHECK(over(one) && card.resets == 1 && exec_ioctl(&a) == -ENODEV);
#ifdef PATCHED
	CHECK(early == 0 && one->finished.error == -ENODEV && warnings == 0);
#endif
	int n = early;
	end();
	return n;
}

static void unwedge(void) { if (sleeps == 3) card.wedged = false; }
static int closed_while_running(void)
{
	begin();
	struct drm_sched_fence *one = submit(&a);
	until(0);
	card.wedged = true; on_sleep = unwedge;
	close_channel(&a);
	int n = early;
#ifdef PATCHED
	CHECK(early == 0 && sleeps == 3 && one->finished.error == -ENODEV);
#endif
	CHECK(over(one));
	end();
	return n;
}

#ifdef PATCHED
static void closed_after_trap(void)
{
	// The work item that would take the channel off is waiting when the channel goes away, and must not find it later.
	begin();
	struct drm_sched_fence *one = submit(&a);
	until(0);
	card.wedged = true; on_sleep = unwedge;
	trap(A);
	CHECK(a.c->retire.work.queued);
	close_channel(&a);
	CHECK(early == 0 && sleeps == 3 && over(one) && one->finished.error == -ENODEV);
	end();
}

static const struct nvkm_chan_func chan_func_blind = { .start = gk104_chan_start, .stop = gk104_chan_stop };
static void stuck(void)
{
	// The card does not let go for a minute, while the scheduler's clock and further traps keep coming.
	begin();
	struct drm_sched_fence *one = submit(&a);
	until(0);
	card.wedged = true;
	trap(A); trap(A);
	struct drm_sched_fence *two = submit(&a);
	until(60 * HZ);
	CHECK(!over(one) && !over(two) && early == 0 && warnings >= 4 && errors_logged == 1 && !list_empty(&a.sched.pending_list));
	CHECK(exec_ioctl(&a) == -ENODEV && list_first_entry_or_null(&a.sched.pending_list, struct drm_sched_job, list)->s_fence == one);
	card.wedged = false;
	until(now + 20 * HZ);
	CHECK(over(one) && over(two) && ended[0] == 1 && early == 0 && one->finished.error == -ENODEV);
	end();

	// It fell off the bus: everything reads as ones, which must not look like an engine without this channel.
	begin();
	one = submit(&a);
	until(0);
	trap(A); card.dead = true;
	until(30 * HZ);
	CHECK(!over(one) && early == 0);
	end();

	// A reset that failed is no proof either.
	begin();
	one = submit(&a);
	until(0);
	card.wedged = reset_fails = true;
	nvkm_runl_rc_cgrp(&a.cgrp);
	until(30 * HZ);
	CHECK(!over(one) && early == 0 && exec_ioctl(&a) == -ENODEV);
	end();
}

static void other_preempt(void) { gf100_chan_preempt(&b.chan); }
static void two_channels(void)
{
	// The other channel's preempt takes the register while ours is waited for. What completes is not ours.
	for (int group = 0; group < 2; group++) {
		begin();
		a.cgrp.hw = card.group = group;
		struct drm_sched_fence *one = submit(&a);
		until(0);
		trap(A); on_pending = other_preempt;
		until(now);
		CHECK(!over(one) && card.working[A] && early == 0 && a.c->retire.work.queued && warnings == 0);
		until(now + HZ);
		CHECK(over(one) && early == 0 && !card.working[A]);
		end();
	}

	// Both fail. The first off the card gives nothing away of the other.
	begin();
	struct drm_sched_fence *one = submit(&a);
	until(0);
	struct drm_sched_fence *two = submit(&b);
	until(0);
	CHECK(card.on == B);
	card.working[A] = false;	// switched away by the card, and saved
	trap(B); nvkm_chan_error(&a.chan, true); card.wedged = true;
	until(now);
	CHECK(over(one) && !over(two) && early == 0);
	card.wedged = false; until(now + 20 * HZ);
	CHECK(over(two) && early == 0 && two->finished.error == -ENODEV);
	end();

	// The recovery of a fault was announced and has not run: the engine may still hold on to its last access.
	begin();
	one = submit(&a);
	until(0);
	atomic_set(&a.cgrp.rc, NVKM_CGRP_RC_PENDING);
	trap(A); until(now);
	CHECK(!over(one));
	atomic_set(&runl.rc_pending, 1); runl.blocked = 1;
	until(now + HZ);
	CHECK(over(one) && early == 0 && atomic_read(&a.cgrp.rc) == NVKM_CGRP_RC_RUNNING);
	end();
}

// The preempt has completed. What the engine's own status then says, for a channel A in group GROUP that may still be there.
static void ends_switch(void) { if (card.status & 0x8000) card.status = 0x80002000 | B; }
static void engine_status(void)
{
	enum { BUSY = 1u << 31, FAULTED = 1 << 30, SWITCH = 1 << 15, SAVE = 1 << 14, LOAD = 1 << 13, TSG = 1 << 12, NEXT = 1 << 16 };
	static const u32 still[] = {
		0xffffffff, BUSY | SWITCH | SAVE | TSG | GROUP,
		BUSY | SWITCH | SAVE | A | B * NEXT, BUSY | SWITCH | LOAD | A | B * NEXT, BUSY | SWITCH | SAVE | LOAD | A | B * NEXT,
		BUSY | SWITCH | SAVE | B | A * NEXT, BUSY | SWITCH | LOAD | B | A * NEXT, BUSY | SWITCH | SAVE | LOAD | B | A * NEXT,
		BUSY | LOAD | A, LOAD | A, BUSY | LOAD | TSG | GROUP,
		// From here on only .left knows.
		0xbadf1100, 0xbad0da00, 0xbad00200, SWITCH | SAVE | A, SWITCH | LOAD | A * NEXT, SWITCH | A, BUSY | A, FAULTED | A, SAVE | A,
	}, gone[] = {
		0, A, TSG | GROUP, A * NEXT, BUSY | LOAD | B, BUSY | LOAD | B | A * NEXT, BUSY | LOAD | TSG | A, BUSY | LOAD | GROUP,
	};
	for (unsigned i = 0; i < ARRAY_SIZE(still) + ARRAY_SIZE(gone); i++) {
		bool off = i >= ARRAY_SIZE(still);
		if (engines != &engn_func && still[i] == 0xbadf1100) return;
		u32 status = off ? gone[i - ARRAY_SIZE(still)] : still[i];
		begin();
		struct drm_sched_fence *one = submit(&a);
		until(0);
		card.says = true; card.status = status;
		trap(A);
		until(30 * HZ);
		if (over(one) != off) { fprintf(stderr, "retire.c:%d: engine status %08x\n", __LINE__, status); exit(1); }
		card.says = false;
		until(now + 20 * HZ);
		CHECK(over(one) && early == 0 && one->finished.error == -ENODEV);
		end();
	}

	// A switch between others passes, and is no reason to complain or to come back a second later.
	begin();
	card.says = true; card.status = BUSY | SWITCH | SAVE | LOAD | GROUP | B * NEXT; on_usleep = ends_switch;
	close_channel(&a);
	CHECK(sleeps == 0 && warnings == 0 && errors_logged == 0);
	on_usleep = NULL; card.says = false;
	end();
}

static void trap_a(void) { trap(A); }
static void trap_and_retire(void) { trap(A); nouveau_channel_retire_work(&a.c->retire.work); cancel(&a.c->retire.work); }
static void races(void)
{
	// Between two looks at the channel the trap is handled and the card goes on. The number then read is the new one.
	for (int way = 0; way < 3; way++) {
		begin();
		struct drm_sched_fence *one = submit(&a);
		until(0);
		struct nouveau_fence *f = to_nouveau_fence(one->parent);
		on_read = trap_a;
		if (way == 0) CHECK(!dma_fence_is_signaled(&f->base));
		if (way == 1) CHECK(!nouveau_fence_done(f));
		if (way == 2) { spin_lock(&fctx(&a)->lock); nouveau_fence_update(a.c, fctx(&a)); spin_unlock(&fctx(&a)->lock); }
		CHECK(!on_read && !over(one) && early == 0);
		until(now);
		CHECK(over(one) && one->finished.error == -ENODEV && early == 0);
		end();
	}

	// A second job is on its way to the ring when the channel dies, and when it has even been cleared away.
	for (int gone = 0; gone < 2; gone++) {
		begin();
		struct drm_sched_fence *one = submit(&a);
		until(0);
		struct drm_sched_fence *two = submit(&a);
		on_emit = gone ? trap_and_retire : trap_a;
		until(now);
		CHECK(!on_emit && over(one) && over(two) && ended[0] == 1 && ended[1] == 2 && early == 0);
		CHECK(one->finished.error == -ENODEV && two->finished.error == -ENODEV);
		end();
	}

	// It does not get there at all, although nothing is known to be wrong. The first one still runs.
	for (int way = 0; way < 2; way++) {
		begin();
		struct drm_sched_fence *one = submit(&a);
		until(0);
		wait_fails = way == 0; emit_fails = way == 1; card.wedged = true;
		struct drm_sched_fence *two = submit(&a);
		until(now);
		CHECK(!over(one) && !over(two) && early == 0 && exec_ioctl(&a) == -ENODEV);
		card.wedged = false; until(now + 20 * HZ);
		CHECK(over(one) && over(two) && ended[0] == 1 && early == 0 && two->finished.error == -ENODEV);
		end();
	}

	// Others than EXEC may fall back to the CPU, so they are told at once, and the fence of theirs is not kept.
	begin();
	struct nouveau_fence *f;
	CHECK(nouveau_fence_create(&f, a.c) == 0);
	trap(A);
	CHECK(nouveau_fence_emit(f) == -ENODEV && list_empty(&fctx(&a)->pending) && f->base.refcount.n == 1);
	dma_fence_put(&f->base);
	end();
}

static int answer;
static void exec_beside(void) { other_cpu = true; if (!setjmp(waits)) answer = exec_ioctl(&a); else { answer = 1; cli.mutex.held = false; } other_cpu = false; }
static void exec_after_trap(void)
{
	// The work looks finished, the trap in it is still waiting for its interrupt. The answer waits for that.
	begin();
	submit(&a); until(0);
	interrupted = A; card.trap = 0x00200000; card.slot[A] = 1; on_usleep = interrupt;
	CHECK(exec_ioctl(&a) == -ENODEV);
	on_usleep = NULL;
	end();

	// The handler has cleared the trap and not yet ended the channel. Whoever asks now has to wait for it.
	begin();
	submit(&a); until(0);
	answer = 0; on_ack = exec_beside;
	trap(A);
	CHECK(answer == 1 && exec_ioctl(&a) == -ENODEV);
	end();

	// Nobody handles it. That is no clean bill either.
	begin();
	submit(&a); until(0);
	card.trap = 0x00200000;
	CHECK(exec_ioctl(&a) == -EBUSY && warnings == 1);
	// Without the option this is stock.
	gr.trap_kill = false;
	CHECK(exec_ioctl(&a) == 0);
	card.trap = 0;
	end();
}

static void others(void)
{
	// Another channel must not leave it to the card to wait for a number that a killed one never writes.
	begin();
	struct drm_sched_fence *one = submit(&a);
	until(0);
	struct dma_resv resv = { one->parent };
	struct sync_bo bo = { { { &resv } } };
	CHECK(nouveau_fence_sync(&bo, b.c, true, false) == 0 && cpu_waits == 0);
	trap(A);
	CHECK(nouveau_fence_sync(&bo, b.c, true, false) == 0 && cpu_waits == 1);
	end();

	// Chips whose channels nvkm cannot preempt are taken at their word, as before.
	begin();
	a.chan.func = &chan_func_blind;
	one = submit(&a);
	until(10 * HZ);
	CHECK(over(one) && one->finished.error == -ENODEV && card.enabled[A]);
	end();
	CHECK(nvkm_uchan_mthd(&a.uchan.object, 1, NULL, 0) == -ENOSYS && nvkm_uchan_mthd(&a.uchan.object, NVIF_CHAN_V0_QUIESCE, NULL, 4) == -ENOSYS);
}
#endif

int main(void)
{
	normal();
	int n[] = { trapped(), timed_out(), page_fault(false), page_fault(true), closed_while_running() };
#ifdef PATCHED
	for (unsigned i = 0; i < ARRAY_SIZE(n); i++) CHECK(n[i] == 0);
	closed_after_trap();
	static const struct nvkm_engn_func plain = { .chsw = gk104_engn_chsw, .cxid = gk104_engn_cxid };	// as on chips without .left
	for (int i = 0; i < 2; i++) {
		engines = i ? &plain : &engn_func;
		engine_status();
		stuck();
		two_channels();
	}
	engines = &engn_func;
	races();
	exec_after_trap();
	others();
	printf("fences: trap, timeout, page fault, close and failed preempts, none signals while the card has the channel\n");
#else
	for (unsigned i = 0; i < ARRAY_SIZE(n); i++) CHECK(n[i] > 0);
	printf("fences: trap, timeout, page fault and close all signal or free while the card still has the channel\n");
#endif
	return 0;
}
