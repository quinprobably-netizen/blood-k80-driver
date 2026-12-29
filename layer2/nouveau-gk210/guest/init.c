/* PID 1 inside the disposable guest. No hotplug daemon and no GPU devices. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mount.h>
#include <sys/reboot.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#include <sys/wait.h>
#include <unistd.h>
#include <drm/drm.h>

#define NODE "/dev/dri/renderD128"

static void finish(int success) {
    puts(success ? "K80-GUEST PASS" : "K80-GUEST FAIL");
    reboot(RB_POWER_OFF);
    reboot(RB_AUTOBOOT);
    for (;;) pause();
}

static void need(int ok, const char *what) {
    if (!ok) {
        fprintf(stderr, "failed %s (errno %d)\n", what, errno);
        finish(0);
    }
}

static void absent(const char *path) {
    need(access(path, F_OK) == -1 && errno == ENOENT, path);
}

/* This is the empty q35 root port. Exercise Linux's actual sysfs formatter. */
static void counters(const char *name) {
    char path[160], buf[4096];
    snprintf(path, sizeof path, "/sys/bus/pci/devices/0000:00:02.0/%s", name);
    int fd = open(path, O_RDONLY);
    need(fd >= 0, path);
    ssize_t n = read(fd, buf, sizeof buf);
    need(n > 0 && n < (ssize_t)sizeof buf && buf[n-1] == '\n', name);
    buf[n] = 0;
    close(fd);
    printf("BEGIN %s\n%sEND %s\n", name, buf, name);
}

static void refused(const char *verify_device) {
    int output[2];
    need(pipe2(output, O_CLOEXEC) == 0, "stdout pipe");
    pid_t pid = fork();
    need(pid >= 0, "fork");
    if (!pid) {
        if (dup2(output[1], STDOUT_FILENO) < 0) _exit(126);
        if (verify_device)
            execl("/drm_ffi", "drm_ffi", "verify", verify_device, "dequant",
                  "--on-the-spare-k80", (char *)NULL);
        else
            execl("/drm_ffi", "drm_ffi", "ask", NODE, (char *)NULL);
        perror("drm_ffi");
        _exit(127);
    }
    close(output[1]);
    char byte;
    need(read(output[0], &byte, 1) == 0, "unexpected stdout");
    close(output[0]);
    int status;
    need(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 1,
         "Blood must refuse an invalid render node");
}

static void software_render_node(void) {
    FILE *f = fopen("/sys/class/drm/renderD128/dev", "r");
    unsigned int major_id, minor_id;
    need(f && fscanf(f, "%u:%u", &major_id, &minor_id) == 2 &&
         major_id == 226 && minor_id == 128, "render device number");
    fclose(f);
    need(!mknod(NODE, S_IFCHR | 0600, makedev(major_id, minor_id)), NODE);
    int fd = open(NODE, O_RDWR | O_CLOEXEC);
    need(fd >= 0, "open vgem");
    char name[32] = {0};
    struct drm_version ver = {.name = name, .name_len = sizeof name - 1};
    need(!ioctl(fd, DRM_IOCTL_VERSION, &ver) && !strcmp(name, "vgem"), "vgem driver name");
    printf("DRM_IOCTL_VERSION: %s\n", name);
    close(fd);
    refused(NODE);
}

int main(void) {
    if (getpid() != 1) return 2;
    setbuf(stdout, NULL);
    need(!mount("proc", "/proc", "proc", 0, NULL), "proc");
    char line[512];
    FILE *f = fopen("/proc/cmdline", "r");
    need(f && fgets(line, sizeof line, f) && strstr(line, "k80_guest=1"), "guest cmdline");
    fclose(f);
    need(!mount("sysfs", "/sys", "sysfs", 0, NULL), "sysfs");
    absent("/sys/bus/pci/drivers/nouveau");
    counters("aer_dev_correctable");
    counters("aer_dev_nonfatal");
    counters("aer_dev_fatal");
    counters("aer_rootport_total_err_cor");
    counters("aer_rootport_total_err_nonfatal");
    counters("aer_rootport_total_err_fatal");
    f = fopen("/modules", "r");
    need(f != NULL, "module list");
    while (fgets(line, sizeof line, f)) {
        line[strcspn(line, "\n")] = 0;
        if (!strcmp(line, "/vgem.ko")) {
            absent("/sys/class/drm/renderD128");
            need(!access("/sys/bus/pci/drivers/nouveau", F_OK), "PCI registration");
            puts("nouveau PCI driver registered, no hardware render node");
            refused(NULL);
            refused("/dev/null");
        }
        int fd = open(line, O_RDONLY | O_CLOEXEC);
        need(fd >= 0, line);
        const char *opts = !strcmp(line, "/nouveau.ko") ? "modeset=2 runpm=0 config=NvGrTrapKill=1" : "";
        need(syscall(SYS_finit_module, fd, opts, 0) == 0, line);
        close(fd);
        printf("loaded %s\n", line);
    }
    need(feof(f), "reading modules");
    fclose(f);
    need(!access("/sys/module/nouveau", F_OK), "module registration");
    need(!access("/sys/bus/pci/drivers/nouveau", F_OK), "PCI registration");
    f = fopen("/sys/module/nouveau/parameters/config", "r");
    need(f && fgets(line, sizeof line, f) && !strcmp(line, "NvGrTrapKill=1\n"), "trap option");
    fclose(f);
    puts("nouveau PCI driver option NvGrTrapKill=1");
    software_render_node();
    finish(1);
}
