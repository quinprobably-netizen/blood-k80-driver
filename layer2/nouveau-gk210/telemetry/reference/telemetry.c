// nouveau's sensor, error and memory code, run against a stand-in card. harness.sh takes it out of the patched tree:
//   nouveau_hwmon.c, nvkm/subdev/iccsense/base.c, nvkm/core/mm.c and nvkm/core/enum.c as whole files, and single functions of
//   the hwmon core, therm, i2c, ltc, fb and gr.
// The registers, the I2C bus and the VBIOS are invented here. So this shows which files appear, whether a read asks the card, and
// what is kept of an error. It says nothing about what a GK210 answers.
#include <errno.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef long long s64;
typedef unsigned long long u64;
typedef unsigned short umode_t;
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "telemetry.c:%d: %s\n", __LINE__, #x); exit(1); } } while (0)
#define BUG_ON(x) CHECK(!(x))
#define WARN_ON(x) (x)
#define unlikely(x) (x)
#define BIT(n) (1UL << (n))
#define ARRAY_SIZE(a) (sizeof(a) / sizeof *(a))
#define min(a, b) ((a) < (b) ? (a) : (b))
#define roundup(x, y) (((x) + (y) - 1) / (y) * (y))
#define rounddown(x, y) ((x) - (x) % (y))
#define __ffs(x) __builtin_ctzl(x)
#define hweight32(x) __builtin_popcount(x)
#define container_of(p, type, member) ((type *)((char *)(p) - offsetof(type, member)))
#define container_of_const container_of
#define kmalloc_obj(p) ((typeof(p) *)malloc(sizeof(p)))
#define kzalloc_obj(p) ((typeof(p) *)calloc(1, sizeof(p)))
#define kzalloc_objs(p, n) ((typeof(p) *)calloc(n, sizeof(p)))
#define kfree(p) free((void *)(p))
static void *ERR_PTR(long e) { return (void *)e; }
static long PTR_ERR(const void *p) { return (long)p; }
static bool IS_ERR(const void *p) { return (uintptr_t)p >= (uintptr_t)-4095; }

struct list_head { struct list_head *next, *prev; };
static void INIT_LIST_HEAD(struct list_head *h) { h->next = h->prev = h; }
static bool list_empty(const struct list_head *h) { return h->next == h; }
static void list_add(struct list_head *n, struct list_head *h) { n->next = h->next; n->prev = h; h->next->prev = n; h->next = n; }
static void list_add_tail(struct list_head *n, struct list_head *h) { list_add(n, h->prev); }
static void list_del(struct list_head *n) { n->next->prev = n->prev; n->prev->next = n->next; }
#define list_entry(p, type, m) container_of(p, type, m)
#define list_last_entry(h, type, m) list_entry((h)->prev, type, m)
#define list_for_each_entry(p, h, m) for (p = list_entry((h)->next, typeof(*p), m); &p->m != (h); p = list_entry(p->m.next, typeof(*p), m))
#define list_for_each_entry_reverse(p, h, m) for (p = list_entry((h)->prev, typeof(*p), m); &p->m != (h); p = list_entry(p->m.prev, typeof(*p), m))
#define list_for_each_entry_safe(p, t, h, m) for (p = list_entry((h)->next, typeof(*p), m), t = list_entry(p->m.next, typeof(*p), m); \
	&p->m != (h); p = t, t = list_entry(t->m.next, typeof(*t), m))

struct lock_class_key { int unused; };
struct mutex { int unused; };
#define mutex_init(m) ((void)(m))
#define guard(kind) (void)

// ---- the log

static char said[256];
static int lines, debug_lines;
__attribute__((format(printf, 2, 3))) static void say(bool shown, const char *format, ...)
{
	va_list a;
	va_start(a, format);
	if (shown) { vsnprintf(said, sizeof said, format, a); lines++; } else debug_lines++;
	va_end(a);
}
#define nvkm_error(s, ...) ((void)(s), say(true, __VA_ARGS__))
#define nvkm_warn nvkm_error
#define nvkm_info nvkm_error
#define nvkm_debug(s, ...) ((void)(s), say(false, __VA_ARGS__))
#define nvkm_trace nvkm_debug
#define NV_ERROR nvkm_error
#define NV_DEBUG nvkm_debug
#define pr_err(...) say(true, __VA_ARGS__)
__attribute__((format(printf, 3, 4))) static int scnprintf(char *buf, size_t size, const char *format, ...)
{
	va_list a;
	va_start(a, format);
	int n = vsnprintf(buf, size, format, a);
	va_end(a);
	return size == 0 ? 0 : min(n, (int)size - 1);
}
#define sysfs_emit(buf, ...) scnprintf(buf, 4096, __VA_ARGS__)

// ---- the card: registers, one I2C bus with two INA219, and what the VBIOS says about them

struct nvkm_bios { int unused; };
struct nvkm_fuse { int unused; };
struct i2c_adapter { int unused; };
struct i2c_msg { u16 addr, flags, len; u8 *buf; };
enum { I2C_M_RD = 1, NVKM_I2C_BUS_PRI = 1, NVKM_I2C_BUS_SEC = 2 };
struct nvkm_i2c_bus { struct i2c_adapter i2c; };
struct nvkm_i2c { struct nvkm_i2c_bus bus; };
struct nvkm_device { struct nvkm_bios *bios; struct nvkm_i2c *i2c; struct nvkm_fuse *fuse; };
struct nvkm_subdev { const struct nvkm_subdev_func *func; struct nvkm_device *device; };
struct nvkm_subdev_func { int (*oneinit)(struct nvkm_subdev *); int (*init)(struct nvkm_subdev *); void *(*dtor)(struct nvkm_subdev *); };
enum nvkm_subdev_type { NVKM_SUBDEV_ICCSENSE };
static void nvkm_subdev_ctor(const struct nvkm_subdev_func *f, struct nvkm_device *d, enum nvkm_subdev_type t, int inst, struct nvkm_subdev *s)
{
	(void)t; (void)inst;
	s->func = f; s->device = d;
}

static struct { u32 at, value; } registers[16];
static int known, reads, writes, transfers;
static u32 wrote_at, wrote;
static bool gone;	// off the PCIe bus: every read is all ones
static void set(u32 at, u32 value)
{
	int i = 0;
	while (i < known && registers[i].at != at) i++;
	CHECK(i < (int)ARRAY_SIZE(registers));
	registers[i].at = at; registers[i].value = value;
	if (i == known) known++;
}
static u32 nvkm_rd32(struct nvkm_device *d, u32 at)
{
	(void)d;
	reads++;
	for (int i = 0; i < known && !gone; i++) if (registers[i].at == at) return registers[i].value;
	return gone ? 0xffffffff : 0;
}
static void nvkm_wr32(struct nvkm_device *d, u32 at, u32 value) { (void)d; writes++; wrote_at = at; wrote = value; }
static u32 nvkm_fuse_read(struct nvkm_fuse *f, u32 at) { (void)f; return nvkm_rd32(NULL, 0x21000 + at); }

static struct { bool answers; u16 bus, shunt; } ina[2];	// registers 2 and 1. 4 mV above 3 other bits, and 10 uV
static int i2c_transfer(struct i2c_adapter *a, struct i2c_msg *m, int n)
{
	(void)a;
	int i = m[0].addr - 0x40;
	CHECK(i == 0 || i == 1);
	transfers++;
	if (!ina[i].answers) return -ENXIO;
	if (n == 2) {
		u16 v = m[0].buf[0] == 1 ? ina[i].shunt : m[0].buf[0] == 2 ? ina[i].bus : 0;
		m[1].buf[0] = v >> 8; m[1].buf[1] = v;
	}
	return n;
}
static struct nvkm_i2c_bus *nvkm_i2c_bus_find(struct nvkm_i2c *i, int id) { (void)id; return &i->bus; }
#include "i2c.inc"	// nv_rd16i2cr(), nv_wr16i2cr()

#include <subdev/bios/extdev.h>
#include <subdev/bios/iccsense.h>
#include <subdev/bios/power_budget.h>
static bool rails, budget;
static u8 mohm[2];
int nvbios_iccsense_parse(struct nvkm_bios *b, struct nvbios_iccsense *t)
{
	static struct pwr_rail_t rail[2];
	(void)b;
	for (int i = 0; i < 2; i++)
		rail[i] = (struct pwr_rail_t){ .mode = 1, .extdev_id = i, .resistor_count = 1, .resistors = { { mohm[i], true } }, .config = 0x399f };
	*t = (struct nvbios_iccsense){ 2, rail };
	return rails ? 0 : -ENOENT;
}
int nvbios_extdev_parse(struct nvkm_bios *b, int i, struct nvbios_extdev_func *f)
{
	(void)b;
	*f = (struct nvbios_extdev_func){ NVBIOS_EXTDEV_INA219, (0x40 + i) << 1, 0 };
	return 0;
}
int nvbios_power_budget_header(struct nvkm_bios *b, struct nvbios_power_budget *p) { (void)b; p->cap_entry = 0; return budget ? 0 : -ENODEV; }
int nvbios_power_budget_entry(struct nvkm_bios *b, struct nvbios_power_budget *p, u8 i, struct nvbios_power_budget_entry *e)
{
	(void)b; (void)p; (void)i;
	*e = (struct nvbios_power_budget_entry){ 100000, 150000, 175000 };
	return 0;
}
#include "nvkm/subdev/iccsense/base.c"

// ---- therm, voltage, and nouveau's own structures as far as nouveau_hwmon.c looks into them

#include "attr.inc"	// enum nvkm_therm_attr_type
struct nvkm_therm {
	const struct nvkm_therm_func *func;
	struct nvkm_subdev subdev;
	int (*fan_get)(struct nvkm_therm *);
	int (*fan_set)(struct nvkm_therm *, int);
	int (*attr_get)(struct nvkm_therm *, enum nvkm_therm_attr_type);
	int (*attr_set)(struct nvkm_therm *, enum nvkm_therm_attr_type, int);
};
struct nvkm_therm_func { int (*temp_get)(struct nvkm_therm *); };
#include "therm.inc"	// g84_temp_get(), nvkm_therm_temp_get()
struct nvkm_volt { u32 min_uv, max_uv; };
static bool fan;
static int nvkm_volt_get(struct nvkm_volt *v) { (void)v; return 900000; }
static int nvkm_therm_fan_sense(struct nvkm_therm *t) { (void)t; return fan ? 1200 : -ENODEV; }
static int fan_get(struct nvkm_therm *t) { (void)t; return fan ? 40 : -ENODEV; }
static int fan_set(struct nvkm_therm *t, int percent) { (void)t; (void)percent; return 0; }
static int attr_get(struct nvkm_therm *t, enum nvkm_therm_attr_type a) { (void)t; return a; }
static int attr_set(struct nvkm_therm *t, enum nvkm_therm_attr_type a, int v) { (void)t; (void)a; (void)v; return 0; }

enum { DRM_SWITCH_POWER_ON };
struct nouveau_drm { struct nouveau_hwmon *hwmon; struct nvkm_therm *therm; struct nvkm_iccsense *iccsense; struct nvkm_volt *volt; };
struct drm_device { struct device *dev; int switch_power_state; struct nouveau_drm *drm; };
#define nouveau_drm(d) ((d)->drm)
#define nvxx_therm(d) ((d)->therm)
#define nvxx_iccsense(d) ((d)->iccsense)
#define nvxx_volt(d) ((d)->volt)

// ---- the hwmon core. A device keeps the attributes that the core makes for it, sysfs is left out

struct attribute { const char *name; umode_t mode; };
struct attribute_group { struct attribute **attrs; const struct attribute *const *attrs_const; };
struct device { void *drvdata; };
struct device_attribute {
	struct attribute attr;
	ssize_t (*show)(struct device *, struct device_attribute *, char *);
	ssize_t (*store)(struct device *, struct device_attribute *, const char *, size_t);
	ssize_t (*show_const)(struct device *, const struct device_attribute *, char *);
	ssize_t (*store_const)(struct device *, const struct device_attribute *, const char *, size_t);
};
#define __DEVICE_ATTR(n, m, s, t) { .attr = { .name = #n, .mode = m }, .show = s, .store = t }
#define sysfs_attr_init(a) ((void)(a))
static void *dev_get_drvdata(const struct device *d) { return d->drvdata; }
static int kstrtol(const char *s, int base, long *v) { char *end; *v = strtol(s, &end, base); return *s && !*end ? 0 : -EINVAL; }
#define DEFINE_GUARD(...)
#include <linux/hwmon.h>
#include <linux/hwmon-sysfs.h>
static void trace_hwmon_attr_show(int i, const char *name, s64 v) { (void)i; (void)name; (void)v; }
static void trace_hwmon_attr_show_string(int i, const char *name, const char *s) { (void)i; (void)name; (void)s; }
static void trace_hwmon_attr_store(int i, const char *name, s64 v) { (void)i; (void)name; (void)v; }
#include "core.inc"

static struct hwmon_device *chip;
static const struct attribute *all[64];
static int files;
struct device *hwmon_device_register_with_info(struct device *dev, const char *name, void *data, const struct hwmon_chip_info *info,
	const struct attribute_group **groups)
{
	(void)dev;
	CHECK(!chip && !strcmp(name, "nouveau"));
	chip = calloc(1, sizeof *chip);
	chip->dev.drvdata = data;
	chip->group.attrs_const = __hwmon_create_attrs(data, info);
	CHECK(!IS_ERR(chip->group.attrs_const));
	files = 0;
	for (int i = 0; chip->group.attrs_const[i]; i++) all[files++] = chip->group.attrs_const[i];
	for (int g = 0; groups[g]; g++) for (int i = 0; groups[g]->attrs[i]; i++) all[files++] = groups[g]->attrs[i];
	return &chip->dev;
}
void hwmon_device_unregister(struct device *dev)
{
	CHECK(dev == &chip->dev);
	hwmon_free_attrs(chip->group.attrs_const);
	free(chip);
	chip = NULL;
}
#include "nouveau_hwmon.c"

// ---- which files there are, and what a read of one does

static struct nvkm_bios bios;
static struct nvkm_i2c i2c;
static struct nvkm_fuse fuse;
static struct nvkm_device card = { &bios, &i2c, &fuse };
static struct nvkm_iccsense *sense;
static struct nouveau_drm drm;
static struct device pci;
static struct drm_device drm_dev = { &pci, DRM_SWITCH_POWER_ON, &drm };

struct state { bool therm, calibrated, fan, rails, sensors, budget; };
static const struct state best = { true, true, true, true, true, true };

static void load(struct state s)
{
	static const struct nvkm_therm_func func = { .temp_get = g84_temp_get };
	static struct nvkm_therm therm = { &func, { NULL, &card }, fan_get, fan_set, attr_get, attr_set };
	static struct nvkm_volt volt = { 800000, 1000000 };
	known = 0; gone = false;
	set(0x21000 + 0x1a8, s.calibrated);
	set(0x20400, 41);
	fan = s.fan; rails = s.rails; budget = s.budget;
	ina[0].answers = ina[1].answers = s.sensors;
	CHECK(nvkm_iccsense_new_(&card, NVKM_SUBDEV_ICCSENSE, 0, &sense) == 0);
	CHECK(sense->subdev.func->oneinit(&sense->subdev) == 0 && sense->subdev.func->init(&sense->subdev) == 0);
	drm = (struct nouveau_drm){ .therm = s.therm ? &therm : NULL, .iccsense = sense, .volt = &volt };
	CHECK(nouveau_hwmon_init(&drm_dev) == 0 && chip);
}
static void unload(void)
{
	nouveau_hwmon_fini(&drm_dev);
	free(sense->subdev.func->dtor(&sense->subdev));
}
static const struct device_attribute *file(const char *name)
{
	for (int i = 0; i < files; i++) if (!strcmp(all[i]->name, name)) return container_of(all[i], struct device_attribute, attr);
	return NULL;
}
// What `cat` on that file prints, or "error N".
static const char *cat(const char *name)
{
	static char text[4096];
	const struct device_attribute *a = file(name);
	CHECK(a && a->attr.mode & 0444);
	ssize_t n = a->show_const ? a->show_const(&chip->dev, a, text) : a->show(&chip->dev, (struct device_attribute *)a, text);
	if (n < 0) snprintf(text, sizeof text, "error %zd", -n);
	return text;
}
#define PRINTS(name, text) CHECK(!strcmp(cat(name), text))

static void every_file(void)
{
	static const char expected[] = " update_interval temp1_input temp1_max temp1_max_hyst temp1_crit temp1_crit_hyst temp1_emergency"
		" temp1_emergency_hyst fan1_input in0_input in0_min in0_max in0_label pwm1 pwm1_enable power1_input power1_crit"
		" temp1_auto_point1_pwm temp1_auto_point1_temp temp1_auto_point1_temp_hyst pwm1_min pwm1_max ";
	char listed[1024] = " ", word[64];
	mohm[0] = mohm[1] = 5;
	load(best);
	for (int i = 0; i < files; i++) { strcat(listed, all[i]->name); strcat(listed, " "); }
	CHECK(!strcmp(listed, expected));
	unload();
	for (int i = 0; i < 64; i++) {
		struct state s = { i & 1, i & 2, i & 4, i & 8, i & 16, i & 32 };
		load(s);
		for (int f = 0; f < files; f++) {
			snprintf(word, sizeof word, " %s ", all[f]->name);
			CHECK(strstr(expected, word));
		}
		CHECK(!!file("temp1_input") == (s.therm && s.calibrated));
		CHECK(!!file("power1_input") == (s.rails && s.sensors));
		CHECK(!!file("power1_crit") == (s.rails && s.sensors && s.budget));
		unload();
	}
	printf("files: 64 states of card and VBIOS, at most%.*s\n", (int)sizeof expected - 2, expected);
}

static void fresh(void)
{
	load(best);
	for (int i = 0; i < 1000; i++) {
		// 12 V on both rails and 5 milliohm: 2 A and 5 A are 84 W, 0 A and 10 A are 120 W.
		bool hot = i & 1;
		ina[0].bus = ina[1].bus = 3000 << 3;
		ina[0].shunt = hot ? 0 : 1000;
		ina[1].shunt = hot ? 5000 : 2500;
		set(0x20400, hot ? 67 : 41);
		reads = transfers = writes = 0;
		PRINTS("temp1_input", hot ? "67000\n" : "41000\n");
		CHECK(reads == 2 && transfers == 0);	// the fuse and the sensor
		PRINTS("power1_input", hot ? "120000000\n" : "84000000\n");
		CHECK(reads == 2 && transfers == 4 && writes == 0);	// voltage and current of each rail
	}
	// The limit from the VBIOS is a number to look at. 120 W is far above it, and nobody did anything.
	PRINTS("power1_crit", "175000\n");
	const struct device_attribute *crit = file("power1_crit");
	CHECK(crit->attr.mode == 0444 && crit->store_const(&chip->dev, crit, "1", 1) == -EOPNOTSUPP);
	unload();
	printf("temp1_input: 1000 reads, each asks the sensor's register\n"
	       "power1_input: 1000 reads, each asks both sensors over I2C. Power above power1_crit changes nothing\n");
}

static void failed(void)
{
	load(best);
	ina[1].answers = false;
	PRINTS("power1_input", "-22\n");
	gone = true;
	PRINTS("temp1_input", "-19\n");
	unload();

	// 12 V over 20 milliohm. From 178.96 mV on, power times resistance does not fit into an int.
	mohm[0] = mohm[1] = 20;
	load(best);
	ina[0].bus = ina[1].bus = 3000 << 3;
	ina[0].shunt = 17895; ina[1].shunt = 0;
	PRINTS("power1_input", "107370000\n");
	ina[0].shunt = 17896;
	CHECK(cat("power1_input")[0] == '-');
	unload();
	// One step below zero on an idle rail is taken for 65535 steps.
	mohm[0] = mohm[1] = 5;
	load(best);
	ina[0].shunt = 0xffff;
	CHECK(cat("power1_input")[0] == '-');
	unload();
	printf("a read that failed prints a negative number and is no error: -22 without an answer on I2C, -19 without a card.\n"
	       "    The same happens to a 12 V rail from 179 mV over its shunt on, and to an idle rail that reads just below zero\n");

	// 24 W and 60 W, but the VBIOS has no resistor for the second rail.
	mohm[1] = 0;
	lines = 0;
	load(best);
	ina[0].bus = ina[1].bus = 3000 << 3;
	ina[0].shunt = 1000; ina[1].shunt = 2500;
	PRINTS("power1_input", "24000000\n");
	CHECK(lines == 0);
	unload();
	mohm[1] = 5;
	printf("power1_input: a rail without a resistor in the VBIOS is left out of the sum, and nothing says so\n");
}

// ---- errors

#include <core/enum.h>
#include "nvkm/core/enum.c"
#include <subdev/ltc.h>
#include "ltc.inc"	// gf100_ltc_lts_intr_name, gf100_ltc_lts_intr(), gf100_ltc_intr()

struct nvkm_fb { struct nvkm_subdev subdev; };
struct gf100_fb { struct nvkm_fb base; };
#define gf100_fb(p) container_of((p), struct gf100_fb, base)
#include "fb.inc"	// gf100_fb_intr()

struct nvkm_engine { struct nvkm_subdev subdev; };
struct nvkm_gr { struct nvkm_engine engine; };
struct gf100_gr { struct nvkm_gr base; };
#include "gr.inc"	// TPC_UNIT, gf100_mp_warp_error, gf100_mp_global_error, gf100_gr_trap_mp(), gf100_gr_init_shader_exceptions()

static void errors(void)
{
	known = 0; gone = false;
	for (int i = 0; i < 2; i++) {
		struct nvkm_ltc ltc = { .subdev = { NULL, &card }, .ltc_nr = 1, .lts_nr = 1 }, before = ltc;
		set(0x17c, 1);
		set(0x141020, i ? 0x200 : 0x100);
		lines = writes = 0;
		gf100_ltc_intr(&ltc);
		CHECK(lines == 1 && strstr(said, i ? "[ECC_DED_ERROR]" : "[ECC_SEC_ERROR]"));
		CHECK(writes == 1 && wrote_at == 0x141020 && wrote == (i ? 0x200 : 0x100));
		CHECK(!memcmp(&ltc, &before, sizeof ltc));
	}
	printf("L2: a corrected and an uncorrected error each give a log line, are cleared, and are not counted\n");

	struct gf100_gr gr = { .base.engine.subdev = { NULL, &card } }, before = gr;
	u32 ecc = 0;
	for (const struct nvkm_bitfield *b = gf100_mp_global_error; b->name; b++) if (!strncmp(b->name, "ECC_", 4)) ecc |= b->mask;
	gf100_gr_init_shader_exceptions(&gr, 0, 0);
	CHECK(ecc == 0x60000000 && wrote_at == TPC_UNIT(0, 0, 0x64c) && wrote == 0x0000000f && !(wrote & ecc));
	set(TPC_UNIT(0, 0, 0x650), 0x20000000);
	lines = 0;
	gf100_gr_trap_mp(&gr, 0, 0);
	CHECK(lines == 1 && strstr(said, "[ECC_SEC_ERROR]") && !memcmp(&gr, &before, sizeof gr));
	printf("shader units: both ECC bits are left switched off. If one came anyway, it would be logged and not counted\n");

	struct gf100_fb fb = { { { NULL, &card } } };
	set(0x100, 0x08002000);
	lines = debug_lines = writes = 0;
	gf100_fb_intr(&fb.base);
	CHECK(lines == 0 && debug_lines == 2 && writes == 0);
	printf("video memory: an interrupt gives a debug line. It is not decoded, not counted and not cleared\n");
}

// ---- pages

#include "nvkm/core/mm.c"
#include "ram_type.inc"	// enum nvkm_ram_type, NVKM_RAM_MM_*, struct nvkm_ram_func
struct nvkm_ram { const struct nvkm_ram_func *func; struct nvkm_fb *fb; enum nvkm_ram_type type; u64 size; struct nvkm_mm vram; struct mutex mutex; };
static enum nvkm_ram_type nvkm_fb_bios_memtype(struct nvkm_bios *b) { (void)b; return NVKM_RAM_TYPE_GDDR5; }
#include "ram.inc"	// nvkm_ram_ctor(), the probes, gf100_ram_ctor()

static void pages(void)
{
	// As gk104_ram has them. Six partitions of 2 GiB, as one die of a K80.
	static const struct nvkm_ram_func func = { .upper = 0x0200000000ULL, .probe_fbp = gf100_ram_probe_fbp,
		.probe_fbp_amount = gf108_ram_probe_fbp_amount, .probe_fbpa_amount = gf100_ram_probe_fbpa_amount };
	struct nvkm_fb fb = { { NULL, &card } };
	struct nvkm_ram ram = { 0 };
	struct nvkm_mm_node *n, *got;
	int ranges = 0;
	known = 0;
	set(0x22438, 6); set(0x2243c, 6); set(0x22554, 0);
	for (int i = 0; i < 6; i++) set(0x11020c + i * 0x1000, 2048);
	CHECK(gf100_ram_ctor(&func, &fb, &ram) == 0);
	CHECK(ram.size == 12288ull << 20);
	list_for_each_entry(n, &ram.vram.free, fl_entry) ranges++;
	CHECK(ranges == 1);
	// 3145728 pages of 4 KiB. 64 at the start and 256 at the end stay out.
	CHECK(nvkm_mm_head(&ram.vram, NVKM_RAM_MM_ANY, 1, 3145728, 1, 1, &got) == 0);
	CHECK(got->offset == 64 && got->length == 3145408);
	nvkm_mm_free(&ram.vram, &got);
	CHECK(nvkm_mm_fini(&ram.vram) == 0);
	printf("pages: all but the first 256 KiB and the last 1 MiB may be handed out. None is set aside for being retired\n");
}

int main(void)
{
	every_file();
	fresh();
	failed();
	errors();
	pages();
	return 0;
}
