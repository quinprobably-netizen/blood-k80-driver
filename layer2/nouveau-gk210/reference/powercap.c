// Extracted-function behavioral tests for l23-powercap.patch (offline only; no K80 hardware).
// Compiled against the real patched functions cut out of nvkm/subdev/clk/base.c and nouveau_hwmon.c
// by l23_check.sh, under ASan + UBSan.
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef unsigned long long u64;
typedef unsigned short umode_t;

#define container_of(p, type, member) ((type *)((char *)(p) - offsetof(type, member)))
#define min(a, b) ((a) < (b) ? (a) : (b))
#define max(a, b) ((a) > (b) ? (a) : (b))
#define max_t(type, a, b) ((type)(a) > (type)(b) ? (type)(a) : (type)(b))
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "powercap.c:%d: %s\n", __LINE__, #x); exit(1); } } while (0)

#define NVKM_CLK_PCAP_MIN_UW    10000000U
#define NVKM_CLK_PCAP_MAX_UW   300000000U
#define NVKM_CLK_PCAP_POLL_MS        100U
#define NVKM_CLK_PCAP_HOLD             5U

struct list_head { struct list_head *next, *prev; };
static inline void INIT_LIST_HEAD(struct list_head *h) { h->next = h; h->prev = h; }
static inline bool list_empty(const struct list_head *h) { return h->next == h; }
static inline void list_add_tail(struct list_head *n, struct list_head *h)
{
	n->next = h;
	n->prev = h->prev;
	h->prev->next = n;
	h->prev = n;
}
#define list_for_each_entry(pos, head, member) \
	for (pos = container_of((head)->next, typeof(*pos), member); \
	     &pos->member != (head); \
	     pos = container_of(pos->member.next, typeof(*pos), member))

typedef struct { int v; } atomic_t;
static inline void atomic_set(atomic_t *a, int v) { a->v = v; }
static inline int atomic_read(const atomic_t *a) { return a->v; }
static inline int atomic_xchg(atomic_t *a, int v) { int old = a->v; a->v = v; return old; }

struct mutex { int held; };
static inline void mutex_init(struct mutex *m) { m->held = 0; }
static inline void mutex_lock(struct mutex *m) { CHECK(m->held == 0); m->held = 1; }
static inline void mutex_unlock(struct mutex *m) { CHECK(m->held == 1); m->held = 0; }

struct work_struct { void (*fn)(struct work_struct *); bool queued; };
struct delayed_work { struct work_struct work; bool queued; unsigned long delay; };
struct workqueue_struct { int dummy; };
static struct workqueue_struct system_percpu_wq_obj;
static struct workqueue_struct *system_percpu_wq = &system_percpu_wq_obj;

struct wait_queue_head { int dummy; };
static inline void wake_up_all(struct wait_queue_head *q) { (void)q; }

enum nvkm_suspend_state { NVKM_SUSPEND = 0 };
enum nv_clk_src {
	nv_clk_src_core = 0,
	nv_clk_src_gpc = 1,
	nv_clk_src_mem = 2,
	nv_clk_src_rop = 3,
	nv_clk_src_max = 4,
};

struct nvkm_domain { enum nv_clk_src name; };
struct nvkm_cstate { struct list_head head; u32 domain[nv_clk_src_max]; };
struct nvkm_pstate { struct list_head head; struct list_head list; struct nvkm_cstate base; u8 pstate; int pcie_speed; int pcie_width; };

struct nvkm_device;
struct nvkm_clk;
struct nvkm_pci { int dummy; };
struct nvkm_ram;
struct nvkm_ram_func {
	int (*calc)(struct nvkm_ram *, u32);
	int (*prog)(struct nvkm_ram *);
	void (*tidy)(struct nvkm_ram *);
};
struct nvkm_ram { const struct nvkm_ram_func *func; };
struct nvkm_fb { struct nvkm_ram *ram; };
struct nvkm_subdev { struct nvkm_device *device; };
struct nvkm_iccsense {
	struct nvkm_subdev subdev;
	bool data_valid;
	struct list_head sensors;
	struct list_head rails;
	u32 power_w_max;
	u32 power_w_crit;
};

struct nvkm_clk_func {
	int (*read)(struct nvkm_clk *, enum nv_clk_src);
	int (*init)(struct nvkm_clk *);
	void (*fini)(struct nvkm_clk *);
	bool (*within_boot)(struct nvkm_clk *, struct nvkm_cstate *);
};

struct nvkm_clk {
	const struct nvkm_clk_func *func;
	struct nvkm_subdev subdev;
	const struct nvkm_domain *domains;
	struct nvkm_pstate bstate;
	struct list_head states;
	int state_nr;
	struct work_struct work;
	struct wait_queue_head wait;
	atomic_t waiting;
	int pwrsrc;
	int pstate;
	int ustate_ac;
	int ustate_dc;
	int astate;
	int dstate;
	u8 temp;
	bool allow_reclock;
	struct mutex pcap_lock;
	struct delayed_work pcap_work;
	u32 pcap_uw;
	int pcap_boot_state;
	int pcap_max_state;
	int pcap_state;
	int pcap_applied;
	int pcap_prog_err;
	u8 pcap_below;
	bool pcap_accept;
	bool pcap_enforcing;
	bool pcap_fault;
};

struct nvkm_device {
	struct nvkm_iccsense *iccsense;
	struct nvkm_clk *clk;
	struct nvkm_fb *fb;
	struct nvkm_pci *pci;
};

#define nvkm_clk(p) container_of((p), struct nvkm_clk, subdev)

enum { DRM_SWITCH_POWER_ON = 0, DRM_SWITCH_POWER_OFF = 1 };
enum hwmon_power_attributes {
	hwmon_power_input = 1,
	hwmon_power_cap,
	hwmon_power_max,
	hwmon_power_crit,
};

struct drm_device { int switch_power_state; struct nvkm_device *nvkm; };
struct device { void *drvdata; };
static inline void *dev_get_drvdata(struct device *d) { return d->drvdata; }
struct nouveau_drm { struct nvkm_device *nvkm; };
static struct nouveau_drm g_drm;
static inline struct nouveau_drm *nouveau_drm(struct drm_device *d) { g_drm.nvkm = d->nvkm; return &g_drm; }
static inline struct nvkm_iccsense *nvxx_iccsense(struct nouveau_drm *d) { return d->nvkm->iccsense; }
static inline struct nvkm_clk *nvxx_clk(struct nouveau_drm *d) { return d->nvkm->clk; }

// ---- Test observables & kernel stand-ins

static int g_power_uw = 0;
static int g_iccsense_reads = 0;
static int g_prog_calls = 0;
static int g_prog_fail_err = 0;
static int g_ram_calc_err = 0;
static int g_ram_prog_err = 0;
static int g_ram_tidy_calls = 0;
static int g_calc_round_extra_khz = 0;
static int g_within_boot_calls = 0;
static int g_last_prog_pstate = -99;
static int g_boot_gpc_khz = 562000;
static int g_boot_mem_khz = 2505000;
static int g_boot_rop_khz = 562000;
static int g_cancel_sync_calls = 0;
static int g_flush_work_calls = 0;
static int g_order_step = 0;
static int g_cancel_order = 0;
static int g_flush_order = 0;
static int g_pwrsrc = 1;
static struct nvkm_clk *g_active_clk = NULL;

static int nvkm_iccsense_read_all(struct nvkm_iccsense *iccsense)
{
	CHECK(iccsense != NULL);
	g_iccsense_reads++;
	return g_power_uw;
}

static int power_supply_is_system_supplied(void) { return g_pwrsrc; }
static unsigned long msecs_to_jiffies(unsigned int ms) { return (unsigned long)ms; }
static int nvkm_clk_read(struct nvkm_clk *clk, enum nv_clk_src s)
{
	(void)clk;
	switch (s) {
	case nv_clk_src_gpc: return g_boot_gpc_khz;
	case nv_clk_src_mem: return g_boot_mem_khz;
	case nv_clk_src_rop: return g_boot_rop_khz;
	default: return 0;
	}
}
static void nvkm_pstate_info(struct nvkm_clk *clk, struct nvkm_pstate *p) { (void)clk; (void)p; }

#define NVKM_CLK_CSTATE_HIGHEST -2
#define nvkm_debug(s, fmt, ...) do { if (0) printf(fmt, ##__VA_ARGS__); (void)(s); } while (0)
#define nvkm_trace(s, fmt, ...) do { if (0) printf(fmt, ##__VA_ARGS__); (void)(s); } while (0)
#define nvkm_error(s, fmt, ...) do { if (0) printf(fmt, ##__VA_ARGS__); (void)(s); } while (0)

static void nvkm_pcie_set_link(struct nvkm_pci *pci, int s, int w) { (void)pci; (void)s; (void)w; }

static int test_ram_calc(struct nvkm_ram *ram, u32 khz)
{
	(void)ram; (void)khz;
	return g_ram_calc_err;
}
static int test_ram_prog(struct nvkm_ram *ram)
{
	(void)ram;
	return g_ram_prog_err;
}
static void test_ram_tidy(struct nvkm_ram *ram)
{
	(void)ram;
	g_ram_tidy_calls++;
}
static const struct nvkm_ram_func test_ram_func = {
	.calc = test_ram_calc,
	.prog = test_ram_prog,
	.tidy = test_ram_tidy,
};

static int nvkm_cstate_prog(struct nvkm_clk *clk, struct nvkm_pstate *pstate, int cstatei)
{
	CHECK(clk->pcap_lock.held == 0);
	CHECK(cstatei == NVKM_CLK_CSTATE_HIGHEST);
	g_prog_calls++;
	g_last_prog_pstate = pstate->pstate;
	return g_prog_fail_err;
}

static bool test_within_boot(struct nvkm_clk *clk, struct nvkm_cstate *cs)
{
	g_within_boot_calls++;
	u32 gpc = cs->domain[nv_clk_src_gpc];
	u32 boot = clk->bstate.base.domain[nv_clk_src_gpc];
	if (gpc && (!boot || gpc + (u32)g_calc_round_extra_khz > boot))
		return false;
	return true;
}

static bool schedule_work(struct work_struct *w)
{
	if (g_active_clk)
		CHECK(g_active_clk->pcap_lock.held == 0);
	bool was = w->queued;
	w->queued = true;
	return !was;
}

static void nvkm_pstate_work(struct work_struct *work);

static void wait_event_impl(struct nvkm_clk *clk)
{
	if (clk->work.queued) {
		clk->work.queued = false;
		nvkm_pstate_work(&clk->work);
	}
	CHECK(!atomic_read(&clk->waiting));
}
#define wait_event(q, cond) do { (void)(q); if (!(cond)) wait_event_impl(g_active_clk); } while (0)

static bool schedule_delayed_work(struct delayed_work *dw, unsigned long delay)
{
	if (dw->queued)
		return false;
	dw->queued = true;
	dw->delay = delay;
	return true;
}

static bool mod_delayed_work(struct workqueue_struct *wq, struct delayed_work *dw, unsigned long delay)
{
	CHECK(wq == system_percpu_wq);
	dw->queued = true;
	dw->delay = delay;
	return true;
}

static bool cancel_delayed_work_sync(struct delayed_work *dw)
{
	CHECK(g_active_clk && g_active_clk->pcap_lock.held == 0);
	g_cancel_sync_calls++;
	g_cancel_order = ++g_order_step;
	bool was = dw->queued;
	dw->queued = false;
	return was;
}

static bool flush_work(struct work_struct *w)
{
	CHECK(g_active_clk && g_active_clk->pcap_lock.held == 0);
	g_flush_work_calls++;
	g_flush_order = ++g_order_step;
	bool was = w->queued;
	if (w->queued) {
		w->queued = false;
		nvkm_pstate_work(w);
	}
	return was;
}

// Include the real patched functions extracted from nvkm/subdev/clk/base.c and nouveau_hwmon.c.
static bool nvkm_clk_pcap_sync_ceiling_locked(struct nvkm_clk *clk, int ustate);
#include "clk_pcap.inc"
#include "hwmon_pcap.inc"

static void run_pending_pstate(struct nvkm_clk *clk)
{
	if (clk->work.queued) {
		clk->work.queued = false;
		nvkm_pstate_work(&clk->work);
	}
}

static void tick_pcap(struct nvkm_clk *clk, int power_uw)
{
	CHECK(clk->pcap_work.queued);
	clk->pcap_work.queued = false;
	g_power_uw = power_uw;
	nvkm_clk_pcap_work(&clk->pcap_work.work);
	run_pending_pstate(clk);
}

static const struct nvkm_domain test_domains[] = {
	{ nv_clk_src_gpc },
	{ nv_clk_src_mem },
	{ nv_clk_src_rop },
	{ nv_clk_src_max },
};
static const struct nvkm_clk_func test_clk_func = {
	.read = NULL, .init = NULL, .fini = NULL, .within_boot = test_within_boot,
};
static const struct nvkm_clk_func test_clk_func_no_within = {
	.read = NULL, .init = NULL, .fini = NULL, .within_boot = NULL,
};

struct rig {
	struct nvkm_device dev;
	struct nvkm_iccsense icc;
	struct nvkm_fb fb;
	struct nvkm_ram ram;
	struct list_head fake_rail;
	struct nvkm_clk clk;
	struct nvkm_pstate states[3];
	struct nvkm_cstate cstates[3];
	struct drm_device drm;
	struct device sysdev;
};

static void rig_init(struct rig *r, int state_nr, bool allow_reclock, bool valid_icc,
                     bool has_rail, u32 pcap_uw, int ustate_ac, int boot_khz)
{
	static const u32 freqs[3] = { 324000, 562000, 875000 };
	static const u32 mem_freqs[3] = { 810000, 2505000, 2505000 };
	memset(r, 0, sizeof(*r));
	g_power_uw = 0;
	g_iccsense_reads = 0;
	g_prog_calls = 0;
	g_prog_fail_err = 0;
	g_ram_calc_err = 0;
	g_ram_prog_err = 0;
	g_ram_tidy_calls = 0;
	g_calc_round_extra_khz = 0;
	g_within_boot_calls = 0;
	g_last_prog_pstate = -99;
	g_boot_gpc_khz = boot_khz;
	g_boot_mem_khz = 2505000;
	g_boot_rop_khz = boot_khz;
	g_cancel_sync_calls = 0;
	g_flush_work_calls = 0;
	g_order_step = 0;
	g_cancel_order = 0;
	g_flush_order = 0;
	g_pwrsrc = 1;

	INIT_LIST_HEAD(&r->icc.rails);
	INIT_LIST_HEAD(&r->icc.sensors);
	r->icc.data_valid = valid_icc;
	if (has_rail) {
		r->fake_rail.next = &r->icc.rails;
		r->fake_rail.prev = &r->icc.rails;
		r->icc.rails.next = &r->fake_rail;
		r->icc.rails.prev = &r->fake_rail;
	}
	r->ram.func = &test_ram_func;
	r->fb.ram = &r->ram;
	r->dev.iccsense = &r->icc;
	r->dev.clk = &r->clk;
	r->dev.fb = &r->fb;

	r->clk.func = &test_clk_func;
	r->clk.subdev.device = &r->dev;
	r->clk.domains = test_domains;
	INIT_LIST_HEAD(&r->clk.states);
	for (int i = 0; i < state_nr && i < 3; i++) {
		INIT_LIST_HEAD(&r->states[i].list);
		r->states[i].pstate = (u8)i;
		r->states[i].base.domain[nv_clk_src_gpc] = freqs[i];
		r->states[i].base.domain[nv_clk_src_mem] = mem_freqs[i];
		r->states[i].base.domain[nv_clk_src_rop] = freqs[i];
		r->cstates[i] = r->states[i].base;
		list_add_tail(&r->cstates[i].head, &r->states[i].list);
		list_add_tail(&r->states[i].head, &r->clk.states);
	}
	r->clk.state_nr = state_nr;
	r->clk.allow_reclock = allow_reclock;
	r->clk.ustate_ac = ustate_ac;
	r->clk.ustate_dc = ustate_ac;
	r->clk.pstate = -1;
	r->clk.pcap_uw = pcap_uw;
	r->clk.pcap_boot_state = -1;
	r->clk.pcap_max_state = -1;
	r->clk.pcap_applied = -1;
	mutex_init(&r->clk.pcap_lock);

	r->drm.switch_power_state = DRM_SWITCH_POWER_ON;
	r->drm.nvkm = &r->dev;
	r->sysdev.drvdata = &r->drm;
	g_active_clk = &r->clk;
}

int main(void)
{
	struct rig r;
	long val = 0;

	// 1. Disabled by default (NvPowerCap=0): file hidden, get/set EOPNOTSUPP, work not queued.
	rig_init(&r, 3, true, true, true, 0, -1, 562000);
	CHECK(nvkm_clk_init(&r.clk.subdev) == 0);
	CHECK(!r.clk.pcap_work.queued);
	CHECK(nouveau_power_is_visible(&r.drm, hwmon_power_cap, 0) == 0);
	CHECK(nouveau_power_read(&r.sysdev, hwmon_power_cap, 0, &val) == -EOPNOTSUPP);
	CHECK(nouveau_power_write(&r.sysdev, hwmon_power_cap, 0, 149000000L) == -EOPNOTSUPP);
	CHECK(nvkm_clk_fini(&r.clk.subdev, NVKM_SUSPEND) == 0);

	// 2. Missing rails, invalid iccsense, non-reclockable, or <2 pstates: hidden even with pcap_uw set.
	rig_init(&r, 3, true, true, false, 149000000U, 2, 562000);
	CHECK(nvkm_clk_init(&r.clk.subdev) == 0);
	CHECK(!r.clk.pcap_work.queued && nouveau_power_is_visible(&r.drm, hwmon_power_cap, 0) == 0);

	rig_init(&r, 3, true, false, true, 149000000U, 2, 562000);
	CHECK(nvkm_clk_init(&r.clk.subdev) == 0);
	CHECK(!r.clk.pcap_work.queued && nouveau_power_is_visible(&r.drm, hwmon_power_cap, 0) == 0);

	rig_init(&r, 1, true, true, true, 149000000U, 0, 324000);
	CHECK(nvkm_clk_init(&r.clk.subdev) == 0);
	CHECK(!r.clk.pcap_work.queued && nouveau_power_is_visible(&r.drm, hwmon_power_cap, 0) == 0);

	rig_init(&r, 3, false, true, true, 149000000U, 2, 562000);
	CHECK(nvkm_clk_init(&r.clk.subdev) == 0);
	CHECK(!r.clk.pcap_work.queued && nouveau_power_is_visible(&r.drm, hwmon_power_cap, 0) == 0);

	// 3. Armed cap (149 W) with ustate_ac=2: visible 0644, reads back 149000000, steps down on over-cap,
	//    holds inside deadband, requires HOLD consecutive below-hysteresis samples to step up.
	rig_init(&r, 3, true, true, true, 149000000U, 2, 562000);
	CHECK(nvkm_clk_init(&r.clk.subdev) == 0);
	CHECK(r.clk.pstate == 2 && r.clk.pcap_max_state == 2);
	CHECK(r.clk.pcap_work.queued && r.clk.pcap_work.delay == 0);
	CHECK(nouveau_power_is_visible(&r.drm, hwmon_power_cap, 0) == 0644);
	CHECK(nouveau_power_read(&r.sysdev, hwmon_power_cap, 0, &val) == 0 && val == 149000000L);

	tick_pcap(&r.clk, 140000000);
	CHECK(g_iccsense_reads == 1 && r.clk.pcap_state == 2 && r.clk.pstate == 2);
	CHECK(r.clk.pcap_work.queued && r.clk.pcap_work.delay == NVKM_CLK_PCAP_POLL_MS);

	tick_pcap(&r.clk, 155000000);
	CHECK(r.clk.pcap_state == 1 && r.clk.pstate == 1);

	for (int i = 0; i < 10; i++) {
		tick_pcap(&r.clk, 145000000);
		CHECK(r.clk.pcap_state == 1 && r.clk.pstate == 1);
	}

	tick_pcap(&r.clk, 150000000);
	CHECK(r.clk.pcap_state == 0 && r.clk.pstate == 0);
	tick_pcap(&r.clk, 160000000);
	CHECK(r.clk.pcap_state == 0 && r.clk.pstate == 0);

	for (unsigned i = 0; i < NVKM_CLK_PCAP_HOLD - 1; i++) {
		tick_pcap(&r.clk, 130000000);
		CHECK(r.clk.pcap_state == 0 && r.clk.pstate == 0);
	}
	tick_pcap(&r.clk, 130000000);
	CHECK(r.clk.pcap_state == 1 && r.clk.pstate == 1 && g_last_prog_pstate == 1);

	// 4. Sensor fault / negative reading: fail safe to pstate 0 immediately.
	tick_pcap(&r.clk, -EINVAL);
	CHECK(r.clk.pcap_fault == true && r.clk.pcap_state == 0 && r.clk.pstate == 0);
	tick_pcap(&r.clk, -19);
	CHECK(r.clk.pcap_fault == true && r.clk.pcap_state == 0 && r.clk.pstate == 0);
	for (unsigned i = 0; i < NVKM_CLK_PCAP_HOLD - 1; i++) {
		tick_pcap(&r.clk, 100000000);
		CHECK(r.clk.pcap_fault == false && r.clk.pcap_state == 0);
	}
	tick_pcap(&r.clk, 100000000);
	CHECK(r.clk.pcap_state == 1 && r.clk.pstate == 1);

	// 5. Dynamic power1_cap write validation (including 64-bit truncation check).
	CHECK(nouveau_power_write(&r.sysdev, hwmon_power_cap, 0, 0) == -EINVAL);
	CHECK(nouveau_power_write(&r.sysdev, hwmon_power_cap, 0, -50000000L) == -EINVAL);
	CHECK(nouveau_power_write(&r.sysdev, hwmon_power_cap, 0, NVKM_CLK_PCAP_MIN_UW - 1) == -EINVAL);
	CHECK(nouveau_power_write(&r.sysdev, hwmon_power_cap, 0, NVKM_CLK_PCAP_MAX_UW + 1) == -EINVAL);
	CHECK(nouveau_power_write(&r.sysdev, hwmon_power_cap, 0, (1LL << 32) + 120000000L) == -EINVAL);
	CHECK(nvkm_clk_power_cap_set(&r.clk, NVKM_CLK_PCAP_MIN_UW - 1) == -EINVAL);
	CHECK(nvkm_clk_power_cap_set(&r.clk, NVKM_CLK_PCAP_MAX_UW + 1) == -EINVAL);
	CHECK(nouveau_power_write(&r.sysdev, hwmon_power_cap, 0, 120000000L) == 0);
	CHECK(r.clk.pcap_work.queued && r.clk.pcap_work.delay == 0);
	CHECK(nouveau_power_read(&r.sysdev, hwmon_power_cap, 0, &val) == 0 && val == 120000000L);
	tick_pcap(&r.clk, 125000000);
	CHECK(r.clk.pcap_state == 0 && r.clk.pstate == 0);

	// 6. Teardown ordering WITH pending pstate_work while ustate_ac=2 and pcap_state=0:
	//    flush_work MUST still enforce pcap_state=0 (never raise to 2 during teardown!),
	//    cancel_delayed_work_sync precedes flush_work, and post-fini writes return -ENODEV.
	atomic_set(&r.clk.waiting, 1);
	r.clk.work.queued = true;
	CHECK(nvkm_clk_fini(&r.clk.subdev, NVKM_SUSPEND) == 0);
	CHECK(g_cancel_sync_calls == 1 && g_flush_work_calls == 1);
	CHECK(g_cancel_order < g_flush_order);
	CHECK(r.clk.pstate == 0 && g_last_prog_pstate == 0);
	CHECK(!r.clk.pcap_work.queued && !r.clk.pcap_accept && !r.clk.pcap_enforcing);
	CHECK(nouveau_power_write(&r.sysdev, hwmon_power_cap, 0, 130000000L) == -ENODEV);
	CHECK(!r.clk.pcap_work.queued);
	CHECK(nouveau_power_is_visible(&r.drm, hwmon_power_cap, 0) == 0);

	// 7. Failed downclock programming (nvkm_pstate_prog returns -EIO):
	//    restores clk->pstate, latches pcap_prog_err so power1_cap readback returns -EIO
	//    instead of falsely reporting enforcement, and retries until programming succeeds.
	rig_init(&r, 3, true, true, true, 149000000U, 2, 562000);
	CHECK(nvkm_clk_init(&r.clk.subdev) == 0);
	CHECK(r.clk.pstate == 2);
	g_prog_fail_err = -EIO;
	tick_pcap(&r.clk, 155000000);
	CHECK(r.clk.pcap_state == 1);
	CHECK(r.clk.pstate == 2); // restored after nvkm_pstate_prog failed!
	CHECK(r.clk.pcap_prog_err == -EIO);
	CHECK(nouveau_power_read(&r.sysdev, hwmon_power_cap, 0, &val) == -EIO);
	// Next negative reading drops pcap_state -> 0, still fails programming -> still -EIO.
	tick_pcap(&r.clk, -EINVAL);
	CHECK(r.clk.pcap_state == 0 && r.clk.pstate == 2 && r.clk.pcap_prog_err == -EIO);
	CHECK(nouveau_power_read(&r.sysdev, hwmon_power_cap, 0, &val) == -EIO);
	// Hardware recovers: next tick MUST retry programming pstate 0 even though pcap_state is already 0!
	int before_retry = g_prog_calls;
	g_prog_fail_err = 0;
	tick_pcap(&r.clk, -EINVAL);
	CHECK(g_prog_calls == before_retry + 1);
	CHECK(r.clk.pstate == 0 && r.clk.pcap_prog_err == 0 && r.clk.pcap_applied == 0);
	CHECK(nouveau_power_read(&r.sysdev, hwmon_power_cap, 0, &val) == 0 && val == 149000000L);
	CHECK(nvkm_clk_fini(&r.clk.subdev, NVKM_SUSPEND) == 0);

	// 8. Boot-default ustate=-1 with boot clock matching pstate 1 (562 MHz of {324, 562, 875}):
	//    pcap_max_state MUST be 1, over-cap steps 1 -> 0 (NEVER up to 2!), and recovery
	//    stops at 1 (NEVER raises above original boot clock!).
	rig_init(&r, 3, true, true, true, 149000000U, -1, 562000);
	CHECK(nvkm_clk_init(&r.clk.subdev) == 0);
	CHECK(r.clk.pcap_max_state == 1 && r.clk.pcap_state == 1 && r.clk.pstate == -1);
	tick_pcap(&r.clk, 140000000);
	CHECK(r.clk.pstate == -1);
	tick_pcap(&r.clk, 155000000);
	CHECK(r.clk.pcap_state == 0 && r.clk.pstate == 0);
	for (unsigned i = 0; i < NVKM_CLK_PCAP_HOLD * 3; i++)
		tick_pcap(&r.clk, 100000000);
	CHECK(r.clk.pcap_state == 1 && r.clk.pstate == 1); // capped at boot ceiling 1, never 2!
	CHECK(nvkm_clk_fini(&r.clk.subdev, NVKM_SUSPEND) == 0);

	// 9. Boot-default ustate=-1 when boot clock is already at pstate 0 (324 MHz) or unknown (0):
	//    cannot lower clocks without raising them -> refuse activation and hide power1_cap.
	rig_init(&r, 3, true, true, true, 149000000U, -1, 324000);
	CHECK(nvkm_clk_init(&r.clk.subdev) == 0);
	CHECK(!r.clk.pcap_work.queued && !r.clk.pcap_enforcing);
	CHECK(nouveau_power_is_visible(&r.drm, hwmon_power_cap, 0) == 0);
	CHECK(nouveau_power_read(&r.sysdev, hwmon_power_cap, 0, &val) == -EOPNOTSUPP);

	rig_init(&r, 3, true, true, true, 149000000U, -1, 0);
	CHECK(nvkm_clk_init(&r.clk.subdev) == 0);
	CHECK(!r.clk.pcap_work.queued && !r.clk.pcap_enforcing);
	CHECK(nouveau_power_is_visible(&r.drm, hwmon_power_cap, 0) == 0);

	// 10. Boot-ceiling verification against C-states, memory clocks, non-core domains,
	//     and intermediate lower pstates: ANY reachable clock above boot MUST refuse activation.
	// 10a. pstate 1 base matches boot (562 MHz) but its C-state boosts to 700 MHz -> REFUSED.
	rig_init(&r, 3, true, true, true, 149000000U, -1, 562000);
	r.cstates[1].domain[nv_clk_src_gpc] = 700000;
	CHECK(nvkm_clk_init(&r.clk.subdev) == 0);
	CHECK(!r.clk.pcap_work.queued && !r.clk.pcap_enforcing && r.clk.pcap_max_state == -1);
	CHECK(nouveau_power_is_visible(&r.drm, hwmon_power_cap, 0) == 0);

	// 10b. pstate 1 core matches boot but its memory clock exceeds boot_mem -> REFUSED.
	rig_init(&r, 3, true, true, true, 149000000U, -1, 562000);
	g_boot_mem_khz = 1200000;
	CHECK(nvkm_clk_init(&r.clk.subdev) == 0);
	CHECK(!r.clk.pcap_work.queued && !r.clk.pcap_enforcing && r.clk.pcap_max_state == -1);

	// 10c. pstate 1 C-state raises another clock domain (rop) above boot_rop -> REFUSED.
	rig_init(&r, 3, true, true, true, 149000000U, -1, 562000);
	r.cstates[1].domain[nv_clk_src_rop] = 650000;
	CHECK(nvkm_clk_init(&r.clk.subdev) == 0);
	CHECK(!r.clk.pcap_work.queued && !r.clk.pcap_enforcing && r.clk.pcap_max_state == -1);

	// 10d. Intermediate lower state (pstate 0) exceeds boot_core even though pstate 1 matches -> REFUSED.
	rig_init(&r, 3, true, true, true, 149000000U, -1, 562000);
	r.states[0].base.domain[nv_clk_src_gpc] = 600000;
	r.cstates[0].domain[nv_clk_src_gpc] = 600000;
	CHECK(nvkm_clk_init(&r.clk.subdev) == 0);
	CHECK(!r.clk.pcap_work.queued && !r.clk.pcap_enforcing && r.clk.pcap_max_state == -1);

	// 11. Boot-default (ustate=-1, ceiling=1, initial pstate=-1) failed downclock across
	//     5+ low-power ticks: pcap_state MUST NOT climb back to 1 while pcap_prog_err != 0,
	//     must keep retrying pstate 0, and must recover + clear error once programming succeeds.
	rig_init(&r, 3, true, true, true, 149000000U, -1, 562000);
	CHECK(nvkm_clk_init(&r.clk.subdev) == 0);
	CHECK(r.clk.pcap_max_state == 1 && r.clk.pcap_state == 1 && r.clk.pstate == -1);
	g_prog_fail_err = -EIO;
	tick_pcap(&r.clk, 155000000);
	CHECK(r.clk.pcap_state == 0 && r.clk.pstate == -1 && r.clk.pcap_prog_err == -EIO);
	CHECK(nouveau_power_read(&r.sysdev, hwmon_power_cap, 0, &val) == -EIO);
	for (unsigned i = 0; i < NVKM_CLK_PCAP_HOLD + 3; i++) {
		int calls_before = g_prog_calls;
		tick_pcap(&r.clk, 100000000);
		CHECK(g_prog_calls == calls_before + 1);
		CHECK(r.clk.pcap_state == 0 && r.clk.pstate == -1 && r.clk.pcap_prog_err == -EIO);
		CHECK(nouveau_power_read(&r.sysdev, hwmon_power_cap, 0, &val) == -EIO);
	}
	// Hardware recovers while power remains low: next tick succeeds on 0 and clears error!
	g_prog_fail_err = 0;
	tick_pcap(&r.clk, 100000000);
	CHECK(r.clk.pstate == 0 && r.clk.pcap_prog_err == 0 && r.clk.pcap_applied == 0);
	CHECK(nouveau_power_read(&r.sysdev, hwmon_power_cap, 0, &val) == 0 && val == 149000000L);
	for (unsigned i = 0; i < NVKM_CLK_PCAP_HOLD; i++)
		tick_pcap(&r.clk, 100000000);
	CHECK(r.clk.pcap_state == 1 && r.clk.pstate == 1);
	CHECK(nvkm_clk_fini(&r.clk.subdev, NVKM_SUSPEND) == 0);

	// 12. Calculated-clock ceiling verification (func->within_boot):
	//     12a. Requested pstate 1 matches boot (562000), but divider rounding yields +5000 kHz -> REFUSED.
	rig_init(&r, 3, true, true, true, 149000000U, -1, 562000);
	g_calc_round_extra_khz = 5000;
	CHECK(nvkm_clk_init(&r.clk.subdev) == 0);
	CHECK(g_within_boot_calls > 0);
	CHECK(!r.clk.pcap_work.queued && !r.clk.pcap_enforcing && r.clk.pcap_max_state == -1);
	CHECK(nouveau_power_is_visible(&r.drm, hwmon_power_cap, 0) == 0);

	//     12b. Chipset without func->within_boot callback -> REFUSED on ustate=-1.
	rig_init(&r, 3, true, true, true, 149000000U, -1, 562000);
	r.clk.func = &test_clk_func_no_within;
	CHECK(nvkm_clk_init(&r.clk.subdev) == 0);
	CHECK(!r.clk.pcap_work.queued && !r.clk.pcap_enforcing && r.clk.pcap_max_state == -1);

	// 13. RAM programming error inside real nvkm_pstate_prog() MUST propagate (never discarded),
	//     tidy RAM, latch pcap_prog_err, hide enforcement on readback, and retry until RAM succeeds.
	rig_init(&r, 3, true, true, true, 149000000U, 2, 562000);
	CHECK(nvkm_clk_init(&r.clk.subdev) == 0);
	CHECK(r.clk.pstate == 2);
	g_ram_prog_err = -EIO;
	int tidy_before = g_ram_tidy_calls;
	tick_pcap(&r.clk, 155000000);
	CHECK(g_ram_tidy_calls == tidy_before + 1);
	CHECK(r.clk.pcap_state == 1 && r.clk.pstate == 2 && r.clk.pcap_prog_err == -EIO);
	CHECK(nouveau_power_read(&r.sysdev, hwmon_power_cap, 0, &val) == -EIO);
	g_ram_prog_err = 0;
	tick_pcap(&r.clk, 100000000);
	CHECK(r.clk.pstate == 1 && r.clk.pcap_prog_err == 0 && r.clk.pcap_applied == 1);
	CHECK(nouveau_power_read(&r.sysdev, hwmon_power_cap, 0, &val) == 0 && val == 149000000L);
	CHECK(nvkm_clk_fini(&r.clk.subdev, NVKM_SUSPEND) == 0);

	// 14. Runtime policy changes (nvkm_clk_ustate & nvkm_clk_pwrsrc) refresh ceiling immediately:
	//     14a. Explicit ustate=2 -> boot-default ustate=-1 with verified boot=1 drops ceiling 2 -> 1.
	rig_init(&r, 3, true, true, true, 149000000U, 2, 562000);
	CHECK(nvkm_clk_init(&r.clk.subdev) == 0);
	CHECK(r.clk.pcap_max_state == 2 && r.clk.pcap_state == 2 && r.clk.pstate == 2);
	CHECK(nvkm_clk_ustate(&r.clk, -1, 1) == 0);
	CHECK(r.clk.pcap_max_state == 1 && r.clk.pcap_state == 1 && r.clk.pstate == 1);
	for (unsigned i = 0; i < NVKM_CLK_PCAP_HOLD * 2; i++)
		tick_pcap(&r.clk, 100000000);
	CHECK(r.clk.pcap_state == 1 && r.clk.pstate == 1); // never climbs back to 2!
	CHECK(nvkm_clk_fini(&r.clk.subdev, NVKM_SUSPEND) == 0);

	//     14b. Explicit ustate=2 -> boot-default ustate=-1 when boot is unverified (324 MHz = pstate 0):
	//          MUST disable enforcement and hide power1_cap rather than keeping stale ceiling 2.
	rig_init(&r, 3, true, true, true, 149000000U, 2, 324000);
	CHECK(nvkm_clk_init(&r.clk.subdev) == 0);
	CHECK(r.clk.pcap_max_state == 2 && r.clk.pcap_enforcing);
	CHECK(nvkm_clk_ustate(&r.clk, -1, 1) == 0);
	CHECK(!r.clk.pcap_enforcing && r.clk.pcap_max_state == -1 && r.clk.pstate == -1);
	CHECK(nouveau_power_is_visible(&r.drm, hwmon_power_cap, 0) == 0);
	CHECK(nouveau_power_read(&r.sysdev, hwmon_power_cap, 0, &val) == -EOPNOTSUPP);
	CHECK(nvkm_clk_fini(&r.clk.subdev, NVKM_SUSPEND) == 0);

	//     14c. Power-source switch (AC ustate=2 -> DC ustate=-1 with boot=1) tightens ceiling via pwrsrc.
	rig_init(&r, 3, true, true, true, 149000000U, 2, 562000);
	r.clk.ustate_dc = -1;
	CHECK(nvkm_clk_init(&r.clk.subdev) == 0);
	CHECK(r.clk.pcap_max_state == 2 && r.clk.pstate == 2);
	g_pwrsrc = 0;
	CHECK(nvkm_clk_pwrsrc(&r.dev) == 0);
	run_pending_pstate(&r.clk);
	CHECK(r.clk.pcap_max_state == 1 && r.clk.pcap_state == 1 && r.clk.pstate == 1);
	CHECK(nvkm_clk_fini(&r.clk.subdev, NVKM_SUSPEND) == 0);

	//     14d. Poll-only power-source switch (g_pwrsrc flips WITHOUT nvkm_clk_pwrsrc) during a
	//          deadband poll MUST still schedule hardware reprogramming from pstate 2 -> 1!
	rig_init(&r, 3, true, true, true, 149000000U, 2, 562000);
	r.clk.ustate_dc = -1;
	CHECK(nvkm_clk_init(&r.clk.subdev) == 0);
	CHECK(r.clk.pcap_max_state == 2 && r.clk.pcap_state == 2 && r.clk.pstate == 2);
	g_pwrsrc = 0;
	tick_pcap(&r.clk, 145000000); // inside deadband; ONLY the ceiling clamp triggers recalc!
	CHECK(r.clk.pcap_max_state == 1 && r.clk.pcap_state == 1 && r.clk.pstate == 1);
	CHECK(nvkm_clk_fini(&r.clk.subdev, NVKM_SUSPEND) == 0);

	//     14e. Poll-only ceiling clamp combined with a negative sensor fault on the SAME poll
	//          MUST NOT short-circuit nvkm_clk_pcap_step(): must immediately fail safe to pstate 0!
	rig_init(&r, 3, true, true, true, 149000000U, 2, 562000);
	r.clk.ustate_dc = -1;
	CHECK(nvkm_clk_init(&r.clk.subdev) == 0);
	CHECK(r.clk.pcap_max_state == 2 && r.clk.pcap_state == 2 && r.clk.pstate == 2);
	g_pwrsrc = 0;
	tick_pcap(&r.clk, -EINVAL);
	CHECK(r.clk.pcap_fault == true && r.clk.pcap_state == 0 && r.clk.pstate == 0);
	CHECK(nvkm_clk_fini(&r.clk.subdev, NVKM_SUSPEND) == 0);

	printf("powercap.c: all 14 test groups passed (%d iccsense reads, %d pstate progs)\n",
	       g_iccsense_reads, g_prog_calls);
	return 0;
}
