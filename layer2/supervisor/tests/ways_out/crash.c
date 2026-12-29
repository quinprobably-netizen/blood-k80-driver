/* A mistake as C has them. */
void k80_test_crash(void);
void k80_test_crash(void) { *(volatile int *)16 = 1; }
