// Extracted-function behavioral tests for gk104_clk_prog(), gk104_clk_shared_pll(),
// and gk104_clk_within_boot() from l23-powercap.patch (offline only; no K80 hardware).
// Compiled under ASan + UBSan.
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
typedef int64_t s64;

#define container_of(p, type, member) ((type *)((char *)(p) - offsetof(type, member)))
#define ARRAY_SIZE(a) ((int)(sizeof(a) / sizeof((a)[0])))
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "gk104_pcap.c:%d: %s\n", __LINE__, #x); exit(1); } } while (0)

enum nv_clk_src {
	nv_clk_src_gpc = 0,
	nv_clk_src_rop = 1,
	nv_clk_src_hubk07 = 2,
	nv_clk_src_hubk06 = 3,
	nv_clk_src_hubk01 = 4,
	nv_clk_src_pmu = 5,
	nv_clk_src_vdec = 6,
	nv_clk_src_max = 7,
};

struct nvkm_cstate { u32 domain[nv_clk_src_max]; };
struct nvkm_pstate { struct nvkm_cstate base; };
struct nvkm_device { int dummy; };
struct nvkm_subdev { struct nvkm_device *device; };
struct nvkm_clk {
	struct nvkm_subdev subdev;
	struct nvkm_pstate bstate;
};

struct gk104_clk_info {
	u32 freq;
	u32 pll_freq;
	u32 ssel;
	u32 mdiv;
	u32 dsrc;
	u32 ddiv;
	u32 coef;
};

struct gk104_clk {
	struct nvkm_clk base;
	struct gk104_clk_info eng[16];
};

#define gk104_clk(p) container_of((p), struct gk104_clk, base)

// ---- Hardware stand-ins for register reads/writes and nvkm_msec() timeouts

static int g_timeout_at = 0;  // 0 = never, 1 = 1st nvkm_msec, 2 = 2nd, 3 = 3rd
static int g_msec_calls = 0;
static int g_calc_rc = 0;
static u32 g_cur_pll_0e0 = 540000;
static u32 g_ssrc_reg[16];
static struct gk104_clk_info g_calc_eng[16];

static void nvkm_mask(struct nvkm_device *d, u32 addr, u32 mask, u32 val)
{
	(void)d; (void)addr; (void)mask; (void)val;
}
static void nvkm_wr32(struct nvkm_device *d, u32 addr, u32 val)
{
	(void)d; (void)addr; (void)val;
}
static u32 nvkm_rd32(struct nvkm_device *d, u32 addr)
{
	(void)d;
	if (addr >= 0x137160 && addr < 0x137160 + 16 * 4)
		return g_ssrc_reg[(addr - 0x137160) / 4];
	return 0;
}
static u32 read_pll(struct gk104_clk *clk, u32 addr)
{
	(void)clk;
	CHECK(addr == 0x1370e0);
	return g_cur_pll_0e0;
}

// Simulate nvkm_msec: returns >= 0 when condition breaks, or -ETIMEDOUT when g_timeout_at matches.
#define nvkm_msec(dev, ms, cond...) ({ \
	(void)(dev); (void)(ms); \
	int _call = ++g_msec_calls; \
	s64 _ret = (_call == g_timeout_at) ? -ETIMEDOUT : 10; \
	if (_ret >= 0) { do { cond } while (0); } \
	_ret; \
})

static int gk104_clk_calc(struct nvkm_clk *base, struct nvkm_cstate *cstate)
{
	struct gk104_clk *clk = gk104_clk(base);
	(void)cstate;
	if (g_calc_rc)
		return g_calc_rc;
	memcpy(clk->eng, g_calc_eng, sizeof(clk->eng));
	return 0;
}

#include "gk104_pcap.inc"

static void reset_case(struct gk104_clk *g, struct nvkm_device *dev, struct nvkm_cstate *cs)
{
	memset(g, 0, sizeof(*g));
	memset(cs, 0, sizeof(*cs));
	memset(g_calc_eng, 0, sizeof(g_calc_eng));
	memset(g_ssrc_reg, 0, sizeof(g_ssrc_reg));
	g_calc_rc = 0;
	g_cur_pll_0e0 = 540000;
	g->base.subdev.device = dev;
	g->base.bstate.base.domain[nv_clk_src_gpc] = 562000;
	g->base.bstate.base.domain[nv_clk_src_rop] = 562000;
	g->base.bstate.base.domain[nv_clk_src_hubk07] = 562000;
	g->base.bstate.base.domain[nv_clk_src_hubk06] = 540000;
	g->base.bstate.base.domain[nv_clk_src_hubk01] = 270000;
	cs->domain[nv_clk_src_gpc] = 562000;
	g_calc_eng[0x00].freq = 562000;
	g_calc_eng[0x01].freq = 562000;
	g_calc_eng[0x02].freq = 562000;
	g_calc_eng[0x07].freq = 540000;
	g_calc_eng[0x07].coef = 0x00010203;
	g_calc_eng[0x07].pll_freq = 540000;
}

int main(void)
{
	struct nvkm_device dev = { 0 };
	struct gk104_clk g;
	struct nvkm_cstate cs;

	// 1. gk104_clk_within_boot accepts calculated clocks <= boot and tidies eng[].
	reset_case(&g, &dev, &cs);
	CHECK(gk104_clk_within_boot(&g.base, &cs) == true);
	CHECK(g.eng[0x00].freq == 0);

	// 2. Divider/PLL rounding upward (requested 562000, calculated 567000 > boot 562000): MUST reject!
	reset_case(&g, &dev, &cs);
	g_calc_eng[0x00].freq = 567000;
	CHECK(gk104_clk_within_boot(&g.base, &cs) == false);
	CHECK(g.eng[0x00].freq == 0);

	// 3. Secondary domain (hubk06) rounding above boot or unknown boot (0): MUST reject!
	reset_case(&g, &dev, &cs);
	g_calc_eng[0x07].freq = 540500;
	CHECK(gk104_clk_within_boot(&g.base, &cs) == false);
	reset_case(&g, &dev, &cs);
	g_calc_eng[0x0c].freq = 200000; // pmu boot is 0 (unknown)
	CHECK(gk104_clk_within_boot(&g.base, &cs) == false);

	// 4. gk104_clk_calc error: MUST reject!
	reset_case(&g, &dev, &cs);
	g_calc_rc = -EINVAL;
	CHECK(gk104_clk_within_boot(&g.base, &cs) == false);

	// 5. Dependent domain (idx > 7: hubk01 = 0x08) sourced from shared PLL 0x1370e0:
	//    hubk06 PLL actually locks at 550000 kHz (divided to 540000? no, e.g. 550000 -> /4 => 275000 > boot 270000).
	//    Even if eng[0x08].freq claimed 270000, actual hw = (550000 * 2) / 4 = 275000 > 270000 -> MUST reject!
	reset_case(&g, &dev, &cs);
	g_calc_eng[0x07].freq = 275000;      // hubk06 itself stays <= 540000
	g_calc_eng[0x07].coef = 0x00010203;
	g_calc_eng[0x07].pll_freq = 550000;  // shared PLL 0x1370e0 locks at 550000
	g_calc_eng[0x08].freq = 270000;      // stale requested-based estimate
	g_calc_eng[0x08].ssel = (1U << 8);
	g_calc_eng[0x08].mdiv = 0x80000000U | (2U << 8); // div = 2 + 2 = 4 -> (550000*2)/4 = 275000 > 270000
	CHECK(gk104_clk_within_boot(&g.base, &cs) == false);

	//    And if shared PLL 0x1370e0 is powered down (coef == 0) while hubk01 requests ssel -> MUST reject!
	reset_case(&g, &dev, &cs);
	g_calc_eng[0x07].coef = 0;
	g_calc_eng[0x07].pll_freq = 0;
	g_calc_eng[0x08].freq = 270000;
	g_calc_eng[0x08].ssel = (1U << 8);
	CHECK(gk104_clk_within_boot(&g.base, &cs) == false);

	// 6. Unreprogrammed dependent domain (eng[0x08].freq == 0) currently clocked from shared PLL 0x1370e0
	//    (ssrc & 0x40000103 == 0x40000103):
	//    6a. hubk06 raises PLL 0x1370e0 above cur_pll -> MUST reject!
	reset_case(&g, &dev, &cs);
	g_cur_pll_0e0 = 540000;
	g_calc_eng[0x07].freq = 540000;
	g_calc_eng[0x07].coef = 0x00010203;
	g_calc_eng[0x07].pll_freq = 600000; // raised above cur_pll 540000!
	g_ssrc_reg[0x08] = 0x40000103U;
	CHECK(gk104_clk_within_boot(&g.base, &cs) == false);

	//    6b. hubk06 switches to divider path and powers down PLL 0x1370e0 (new_pll == 0)
	//        while unreprogrammed hubk01 is still sourced from 0x1370e0 -> MUST reject!
	reset_case(&g, &dev, &cs);
	g_cur_pll_0e0 = 540000;
	g_calc_eng[0x07].freq = 540000;
	g_calc_eng[0x07].coef = 0;          // gk104_clk_prog_2 powers down PLL 0x1370e0!
	g_calc_eng[0x07].pll_freq = 0;
	g_ssrc_reg[0x08] = 0x40000103U;
	CHECK(gk104_clk_within_boot(&g.base, &cs) == false);

	// 7. gk104_clk_prog: succeeds when all nvkm_msec polls succeed, and propagates -ETIMEDOUT
	//    from stage 1_0 (call 1), stage 2 PLL lock (call 2), and stage 4_0 PLL select (call 3)!
	for (int fail_stage = 0; fail_stage <= 3; fail_stage++) {
		memset(&g, 0, sizeof(g));
		g.base.subdev.device = &dev;
		g.eng[0].freq = 562000;
		g.eng[0].coef = 0x00010203;
		g.eng[0].ssel = 1;
		g_msec_calls = 0;
		g_timeout_at = fail_stage;
		int rc = gk104_clk_prog(&g.base);
		if (fail_stage == 0) {
			CHECK(rc == 0 && g_msec_calls == 3);
		} else {
			CHECK(rc == -ETIMEDOUT && g_msec_calls == fail_stage);
		}
	}

	printf("gk104_pcap.c: all 7 test groups passed\n");
	return 0;
}
