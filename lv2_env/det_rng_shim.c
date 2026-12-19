
#define _GNU_SOURCE
#include <stdarg.h>
#include <stdint.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static uint64_t g_state = 0x9E3779B97F4A7C15ULL;
static uint64_t det_next(void) {
    uint64_t x = g_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    g_state = x;
    return x;
}
static void fill_det(void *buf, size_t n) {
    uint8_t *p = (uint8_t*)buf;
    size_t i = 0;
    while (i < n) {
        uint64_t v = det_next();
        for (int b = 0; b < 8 && i < n; b++) p[i++] = (uint8_t)((v >> (b * 8)) & 0xFF);
    }
}
ssize_t getrandom(void *buf, size_t buflen, unsigned int flags) {
    (void)flags;
    fill_det(buf, buflen);
    return (ssize_t)buflen;
}
long syscall(long number, ...) {
    if (number == SYS_getrandom) {
        va_list ap;
        va_start(ap, number);
        void *buf = va_arg(ap, void*);
        size_t len = va_arg(ap, size_t);
        (void)va_arg(ap, unsigned int);
        va_end(ap);
        fill_det(buf, len);
        return (long)len;
    }
    return -1;
}
int clock_gettime(clockid_t clk_id, struct timespec *tp) {
    (void)clk_id;
    if (tp) { tp->tv_sec = 1700000000; tp->tv_nsec = 123456789; }
    return 0;
}
