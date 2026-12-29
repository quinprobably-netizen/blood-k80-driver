// The functions that gk210-bringup.patch changes, cut out of nouveau by check.sh and compiled here against stand-ins:
//   gf100_gr_intr(), nouveau_uvmm_sm() and what it calls, nouveau_uvmm_bind_job_run(), nouveau_uvmm_vm_bind(), nouveau_job_submit()
// Built twice, from the stock files and from the patched ones (-DPATCHED). It shows what the C does with the answers it gets. It
// says nothing about a GK210, the scheduler's threads or interrupts.
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef uint32_t u32;
typedef unsigned long long u64;
#define container_of(p, type, member) ((type *)((char *)(p) - offsetof(type, member)))
#define unlikely(x) (x)
#define min(a, b) ((a) < (b) ? (a) : (b))
#define fallthrough __attribute__((__fallthrough__))
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "behaviour.c:%d: %s\n", __LINE__, #x); exit(1); } } while (0)
static void *ERR_PTR(long e) { return (void *)e; }
static bool IS_ERR(const void *p) { return (uintptr_t)p >= (uintptr_t)-4095; }

// ---- PGRAPH's interrupt

typedef int irqreturn_t;
enum { IRQ_HANDLED = 1, NV_E0 = 0xe0 };
struct nvkm_inth { int unused; };
struct nvkm_device { int card_type; };
struct nvkm_subdev { struct nvkm_inth inth; struct nvkm_device *device; };
struct nvkm_engine { struct nvkm_subdev subdev; };
struct nvkm_gr { struct nvkm_engine engine; };
struct gf100_gr { struct nvkm_gr base; bool trap_kill; };
struct nvkm_chan { const char *name; int id; };
struct nvkm_enum { const char *name; };
static const struct nvkm_enum nv50_data_error_names[1];

static struct nvkm_chan the_chan = { "test", 7 };
static u32 raised, acked;
static bool known, handled, locked;
static int kills, resumes;

static u32 nvkm_rd32(struct nvkm_device *d, u32 at) { (void)d; return at == 0x400100 ? raised : 0; }
static void nvkm_wr32(struct nvkm_device *d, u32 at, u32 v)
{
	(void)d;
	if (at == 0x400100) acked |= v;
	if (at == 0x400500) { CHECK(v == 0x00010001 && acked == raised); resumes++; }
}
static struct nvkm_chan *nvkm_chan_get_inst(struct nvkm_engine *e, u64 inst, unsigned long *flags)
{
	(void)e; (void)inst; *flags = 1;
	locked = known;
	return known ? &the_chan : NULL;
}
static void nvkm_chan_put(struct nvkm_chan **c, unsigned long flags) { (void)flags; *c = NULL; locked = false; }
__attribute__((unused)) static void nvkm_chan_error(struct nvkm_chan *c, bool preempt)
{
	// Under the lock, and before the card goes on.
	CHECK(c == &the_chan && preempt && locked && resumes == 0);
	kills++;
}
static bool gf100_gr_mthd_sw(struct nvkm_device *d, u32 c, u32 m, u32 v) { (void)d; (void)c; (void)m; (void)v; return handled; }
static const struct nvkm_enum *nvkm_enum_find(const struct nvkm_enum *e, u32 v) { (void)e; (void)v; return NULL; }
static void gf100_gr_trap_intr(struct gf100_gr *gr) { (void)gr; }
static void gf100_gr_ctxctl_isr(struct gf100_gr *gr) { (void)gr; }
#define nvkm_error(s, ...) do { (void)(s); if (0) printf(__VA_ARGS__); } while (0)
#include "gr_intr.inc"

static void interrupts(void)
{
	static const u32 bits[] = { 0x1, 0x10, 0x20, 0x80000, 0x100000, 0x200000, 0x40000000 };
	int killed = 0;
	for (int i = 0; i < 128 * 8; i++) {
		struct nvkm_device device = { NV_E0 };
		struct gf100_gr gr = { .base.engine.subdev.device = &device, .trap_kill = i & 0x200 };
		raised = acked = 0; kills = resumes = 0;
		for (int b = 0; b < 7; b++) if (i & 1 << b) raised |= bits[b];
		known = i & 0x80; handled = i & 0x100;
		CHECK(gf100_gr_intr(&gr.base.engine.subdev.inth) == IRQ_HANDLED);
		CHECK(resumes == 1 && acked == raised && !locked);
		// A notifier, the context switch's own and a method that the kernel plays are no errors of the channel.
		bool bad = raised & ~(0x1u | 0x80000u | (handled ? 0x10u : 0));
#ifdef PATCHED
		CHECK(kills == (bad && known && gr.trap_kill));
#else
		(void)bad;
		CHECK(kills == 0);
#endif
		killed += kills;
	}
	printf("interrupts: 1024 cases, %d end the channel before PGRAPH goes on\n", killed);
}

// ---- VM_BIND

enum { OP_MAP = 1, OP_UNMAP, OP_MAP_SPARSE, OP_UNMAP_SPARSE };
enum { DRM_GPUVA_OP_MAP = 1, DRM_GPUVA_OP_REMAP, DRM_GPUVA_OP_UNMAP };
struct drm_gem_object { int unused; };
struct drm_gpuva { struct { u64 addr, range; } va; struct { struct drm_gem_object *obj; } gem; };
struct nouveau_uvma { struct drm_gpuva va; void *region; u8 page_shift; int fails, mapped; };
struct nouveau_uvma_prealloc { struct nouveau_uvma *map; };
struct drm_gpuva_op_map { struct { u64 addr, range; } va; };
struct drm_gpuva_op_unmap { struct drm_gpuva *va; bool keep; };
struct drm_gpuva_op_remap { struct drm_gpuva_op_map *prev, *next; struct drm_gpuva_op_unmap *unmap; };
struct drm_gpuva_op { int op; struct drm_gpuva_op_remap remap; struct drm_gpuva_op_unmap unmap; };
struct drm_gpuva_ops { int n; struct drm_gpuva_op at[2]; };
struct drm_gpuvm { int unused; };
struct nouveau_uvmm { struct drm_gpuvm base; };
struct nouveau_bo { struct { void *resource; } bo; };
struct nouveau_mem { int unused; };
struct nouveau_cli { struct nouveau_uvmm uvmm; };
struct drm_gpuvm_exec { struct drm_gpuvm *vm; u32 flags; u32 num_fences; };
struct dma_fence { int refs, error; bool signaled; };
struct list_head { int unused; };
struct drm_sched_fence { struct dma_fence finished; };
struct drm_sched_job { struct drm_sched_fence *s_fence; };
struct nouveau_sched { int mutex; struct { struct { struct list_head head; int lock; } list; } job; };
struct nouveau_job;
struct nouveau_job_ops {
	int (*submit)(struct nouveau_job *, struct drm_gpuvm_exec *);
	void (*armed_submit)(struct nouveau_job *, struct drm_gpuvm_exec *);
};
struct nouveau_job {
	struct drm_sched_job base; int state; struct nouveau_sched *sched; struct list_head entry; struct nouveau_cli *cli;
	struct dma_fence *done_fence; bool sync; const struct nouveau_job_ops *ops;
};
struct bind_job_op { int op; struct nouveau_uvma_prealloc new; struct drm_gpuva_ops *ops; };
struct nouveau_uvmm_bind_job { struct nouveau_job base; struct { int n; struct bind_job_op at[3]; } ops; };
struct nouveau_uvmm_bind_job_args { struct nouveau_uvmm_bind_job *job; };
enum { NOUVEAU_JOB_SUBMIT_SUCCESS = 1, NOUVEAU_JOB_SUBMIT_FAILED, DRM_EXEC_IGNORE_DUPLICATES };

#define drm_gpuva_for_each_op(op, ops) for (op = (ops)->at; op < (ops)->at + (ops)->n; op++)
#define list_for_each_op(op, ops) for (op = (ops)->at; op < (ops)->at + (ops)->n; op++)
#define uvma_from_va(p) container_of(p, struct nouveau_uvma, va)
#define to_uvmm_bind_job(p) container_of(p, struct nouveau_uvmm_bind_job, base)
#define NV_PRINTK(l, c, ...) do { (void)(c); if (0) printf(__VA_ARGS__); } while (0)

static struct nouveau_bo the_bo;
static struct nouveau_uvmm the_uvmm;
static int submit_error, unmapped, finis, remap_unmap_fail;

static struct nouveau_uvmm *to_uvmm(struct nouveau_uvma *v) { (void)v; return &the_uvmm; }
static struct nouveau_uvmm *nouveau_cli_uvmm(struct nouveau_cli *c) { return &c->uvmm; }
static struct nouveau_bo *nouveau_gem_object(struct drm_gem_object *o) { (void)o; return &the_bo; }
static struct nouveau_mem *nouveau_mem(void *r) { return r; }
static bool drm_gpuva_invalidated(struct drm_gpuva *v) { (void)v; return false; }
static int nouveau_uvma_map(struct nouveau_uvma *v, struct nouveau_mem *m) { (void)m; v->mapped = !v->fails; return v->fails; }
static int nouveau_uvma_unmap(struct nouveau_uvma *v) { unmapped++; return v->fails; }
static int nouveau_uvmm_vmm_unmap(struct nouveau_uvmm *u, u64 at, u64 n, u8 s, bool sp)
{ (void)u; (void)at; (void)n; (void)s; (void)sp; unmapped++; return remap_unmap_fail; }

static struct nouveau_job *queued;
static int nouveau_job_add_deps(struct nouveau_job *j) { (void)j; return 0; }
static int nouveau_job_fence_attach_prepare(struct nouveau_job *j) { (void)j; return 0; }
static void nouveau_job_fence_attach_cleanup(struct nouveau_job *j) { (void)j; }
static void nouveau_job_fence_attach(struct nouveau_job *j) { (void)j; }
static void mutex_lock(int *m) { CHECK(!*m); *m = 1; }
static void mutex_unlock(int *m) { CHECK(*m); *m = 0; }
static void spin_lock(int *m) { mutex_lock(m); }
static void spin_unlock(int *m) { mutex_unlock(m); }
static void list_add(struct list_head *a, struct list_head *b) { (void)a; (void)b; }
static void drm_sched_job_arm(struct drm_sched_job *j) { (void)j; }
static struct dma_fence *dma_fence_get(struct dma_fence *f) { f->refs++; return f; }
static void dma_fence_put(struct dma_fence *f) { CHECK(f->refs > 0); if (--f->refs == 0) free(f); }
static void drm_sched_entity_push_job(struct drm_sched_job *j) { queued = container_of(j, struct nouveau_job, base); }
__attribute__((unused)) static int dma_fence_get_status(struct dma_fence *f) { return f->signaled ? (f->error ? f->error : 1) : 0; }
static struct dma_fence *nouveau_uvmm_bind_job_run(struct nouveau_job *job);
// The scheduler runs the job and throws it away before the waiter goes on. So nothing may look at the job after this.
static void scheduler(void)
{
	struct nouveau_job *j = queued;
	struct dma_fence *f = j->done_fence, *got = nouveau_uvmm_bind_job_run(j);
	queued = NULL;
	f->error = IS_ERR(got) ? (int)(intptr_t)got : 0;
	f->signaled = true;
	free(to_uvmm_bind_job(j));
	dma_fence_put(f);
	dma_fence_put(f);
}
static long dma_fence_wait(struct dma_fence *f, bool intr) { CHECK(!intr); scheduler(); CHECK(f->signaled); return 0; }
static void nouveau_job_fini(struct nouveau_job *j) { finis++; free(j->base.s_fence); free(to_uvmm_bind_job(j)); }
static int nouveau_uvmm_bind_job_init(struct nouveau_uvmm_bind_job **j, struct nouveau_uvmm_bind_job_args *a) { *j = a->job; return 0; }
static int submit(struct nouveau_job *j, struct drm_gpuvm_exec *e) { (void)j; (void)e; return submit_error; }
#include "job_submit.inc"
#include "uvmm.inc"

static const struct nouveau_job_ops job_ops = { .submit = submit };

// A mapping that takes away part of an old one, a second mapping, and an unmap.
static int bind_all(int first, int second, int remap_fail, int unmap_fail, bool sync, int refused, int *mapped)
{
	static struct nouveau_cli cli;
	static struct nouveau_sched sched;
	struct nouveau_uvma old = { .va.va = { 0, 0x4000 } }, a = { .fails = first }, b = { .fails = second }, gone = { .fails = unmap_fail };
	struct drm_gpuva_op_unmap taken = { &old.va, false };
	struct drm_gpuva_op_map rest = { { 0x2000, 0x2000 } };
	struct drm_gpuva_ops one = { 2, { { .op = DRM_GPUVA_OP_REMAP, .remap = { NULL, &rest, &taken } }, { .op = DRM_GPUVA_OP_MAP } } };
	struct drm_gpuva_ops two = { 1, { { .op = DRM_GPUVA_OP_MAP } } }, three = { 1, { { .op = DRM_GPUVA_OP_UNMAP, .unmap = { &gone.va, false } } } };
	struct nouveau_uvmm_bind_job *j = calloc(1, sizeof *j);
	CHECK(j != NULL);
	j->base.base.s_fence = calloc(1, sizeof *j->base.base.s_fence);
	CHECK(j->base.base.s_fence != NULL);
	j->base.base.s_fence->finished.refs = 1;
	j->base.sched = &sched; j->base.cli = &cli; j->base.sync = sync; j->base.ops = &job_ops;
	j->ops.n = 3;
	j->ops.at[0] = (struct bind_job_op){ OP_MAP, { &a }, &one };
	j->ops.at[1] = (struct bind_job_op){ OP_MAP, { &b }, &two };
	j->ops.at[2] = (struct bind_job_op){ OP_UNMAP, { NULL }, &three };
	submit_error = refused; remap_unmap_fail = remap_fail; unmapped = finis = 0;
	int ret = nouveau_uvmm_vm_bind(&(struct nouveau_uvmm_bind_job_args){ j });
	if (queued) scheduler();
	CHECK(finis == (refused != 0));
	*mapped = a.mapped + 2 * b.mapped;
	return ret;
}

static int bind(int first, int second, bool sync, int refused, int *mapped)
{
	return bind_all(first, second, 0, 0, sync, refused, mapped);
}

static void binds(void)
{
	int m;
	CHECK(bind(0, 0, true, 0, &m) == 0 && m == 3 && unmapped == 2);
	CHECK(bind(-EINVAL, 0, true, -ENOENT, &m) == -ENOENT && m == 0 && unmapped == 0);
	int first = bind(-EINVAL, 0, true, 0, &m);
	// Whatever is reported, the memory behind the last unmap is given away, so its translation has to be gone.
	CHECK(m == 2 && unmapped == 2);
	int second = bind(0, -ENOMEM, true, 0, &m);
	CHECK(m == 1 && unmapped == 2);
	int both = bind(-EINVAL, -ENOMEM, true, 0, &m);
	CHECK(m == 0 && unmapped == 2);
	int remap_err = bind_all(0, 0, -EIO, 0, true, 0, &m);
	CHECK(m == 3 && unmapped == 2);
	int unmap_err = bind_all(0, 0, 0, -EBUSY, true, 0, &m);
	CHECK(m == 3 && unmapped == 2);
	CHECK(bind(-EINVAL, 0, false, 0, &m) == 0 && unmapped == 2);
#ifdef PATCHED
	CHECK(first == -EINVAL && second == -ENOMEM && both == -EINVAL);
	CHECK(remap_err == -EIO && unmap_err == -EBUSY);
	// Async submit still zeroes *result even though done_fence is not waited on.
	{
		static struct nouveau_cli cli;
		static struct nouveau_sched sched;
		struct nouveau_uvmm_bind_job *j = calloc(1, sizeof *j);
		CHECK(j != NULL);
		j->base.base.s_fence = calloc(1, sizeof *j->base.base.s_fence);
		CHECK(j->base.base.s_fence != NULL);
		j->base.base.s_fence->finished.refs = 1;
		j->base.sched = &sched; j->base.cli = &cli; j->base.sync = false; j->base.ops = &job_ops;
		submit_error = 0;
		int async_res = -12345;
		CHECK(nouveau_job_submit(&j->base, &async_res) == 0 && async_res == 0);
		if (queued) scheduler();
	}
#else
	CHECK(first == 0 && second == 0 && both == 0 && remap_err == 0 && unmap_err == 0);
#endif
	printf("VM_BIND: map/remap/unmap errors answered with %d, %d, %d, %d, %d\n", first, second, both, remap_err, unmap_err);
}

int main(void)
{
	interrupts();
	binds();
	return 0;
}
