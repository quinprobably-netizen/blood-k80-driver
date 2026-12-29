/* PID 1 of a virtual machine without a disk, a network or a K80. Runs each line of /steps with a new lease page and says how it ended.
 * A line that begins with "nobody" runs without any rights, and one with "granted" as well, but its program's file has the two
 * capabilities that README.md names. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <grp.h>
#include <linux/capability.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/mount.h>
#include <sys/reboot.h>
#include <sys/wait.h>
#include <sys/xattr.h>
#include <unistd.h>

static _Noreturn void finish(const char *how) {
    printf("GUEST %s\n", how);
    fflush(stdout);
    reboot(RB_POWER_OFF);
    for (;;) pause();
}

static void need(int ok, const char *what) {
    if (!ok) {
        printf("%s: %s\n", what, strerror(errno));
        finish("FAILED");
    }
}

/* What `setcap cap_syslog,cap_sys_admin=ep` writes. */
static void grant(const char *program, int on) {
    struct vfs_cap_data two = {.magic_etc = VFS_CAP_REVISION_2 | VFS_CAP_FLAGS_EFFECTIVE,
                               .data = {{.permitted = 1U << CAP_SYS_ADMIN}, {.permitted = 1U << (CAP_SYSLOG - 32)}}};
    need((on ? setxattr(program, "security.capability", &two, sizeof two, 0) : removexattr(program, "security.capability")) == 0, "its capabilities");
}

static void step(char *line) {
    char *argv[16];
    int argc = 0, input[2], status, granted, nobody;
    printf("STEP %s\n", line);
    fflush(stdout);
    for (char *word = strtok(line, " "); word != NULL && argc < 15; word = strtok(NULL, " ")) argv[argc++] = word;
    argv[argc] = NULL;
    granted = argc > 1 && strcmp(argv[0], "granted") == 0;
    nobody = granted || (argc > 1 && strcmp(argv[0], "nobody") == 0);
    if (granted) grant(argv[1], 1);
    int page = memfd_create("k80-lease", MFD_ALLOW_SEALING);
    need(page >= 0 && ftruncate(page, 4096) == 0 && fcntl(page, F_ADD_SEALS, F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL) == 0, "the page");
    const unsigned char *seen = mmap(NULL, 4096, PROT_READ, MAP_SHARED, page, 0);
    need(seen != MAP_FAILED && pipe2(input, O_CLOEXEC) == 0, "the page and a pipe");
    pid_t pid = fork();
    need(pid >= 0, "fork");
    if (pid == 0) {
        char number[32];
        snprintf(number, sizeof number, "NANO_GUARD_FD=%d", page);
        char *environment[] = {number, "LC_ALL=C", NULL};
        if (dup2(input[0], 0) != 0 || (nobody && (setgroups(0, NULL) != 0 || setresgid(65534, 65534, 65534) != 0 || setresuid(65534, 65534, 65534) != 0))) _exit(126);
        execve(argv[nobody], argv + nobody, environment);
        perror(argv[nobody]);
        _exit(127);
    }
    need(waitpid(pid, &status, 0) == pid, "wait");
    if (granted) grant(argv[1], 0);
    int used = 0;
    for (int i = 0; i < 4; i++) used |= seen[i];
    printf("EXIT %d, %s\n", WIFEXITED(status) ? WEXITSTATUS(status) : -WTERMSIG(status), used ? "THERE IS A LEASE" : "no lease");
    close(input[0]);
    close(input[1]);
    close(page);
}

int main(void) {
    int made = mount("devtmpfs", "/dev", "devtmpfs", 0, NULL) == 0 && mount("proc", "/proc", "proc", 0, NULL) == 0 && mount("sysfs", "/sys", "sysfs", 0, NULL) == 0;
    int console = open("/dev/console", O_RDWR);
    if (console < 0 || dup2(console, 0) < 0 || dup2(console, 1) < 0 || dup2(console, 2) < 0) return 1;
    need(made, "/dev, /proc and /sys");
    FILE *steps = fopen("/steps", "r");
    need(steps != NULL, "/steps");
    char line[512];
    while (fgets(line, sizeof line, steps) != NULL) {
        line[strcspn(line, "\n")] = 0;
        step(line);
    }
    finish("DONE");
}
