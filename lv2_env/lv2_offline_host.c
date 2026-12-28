#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <spawn.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

#ifdef LV2_ISOLATED_MAIN
/* Deterministic getrandom() override for Rust plugins (e.g. dm-GrainDelay / dm-Reverb)
   when running inside the isolated single-call helper binary! */
static uint64_t g_det_rng_state = 0x9E3779B97F4A7C15ULL;
static uint64_t det_xorshift64(void) {
    uint64_t x = g_det_rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    g_det_rng_state = x;
    return x;
}
ssize_t getrandom(void *buf, size_t buflen, unsigned int flags) {
    (void)flags;
    uint8_t *p = (uint8_t*)buf;
    size_t i = 0;
    while (i < buflen) {
        uint64_t v = det_xorshift64();
        for (int b = 0; b < 8 && i < buflen; b++) {
            p[i++] = (uint8_t)((v >> (b * 8)) & 0xFF);
        }
    }
    return (ssize_t)buflen;
}
#endif

typedef void* LV2_Handle;
typedef uint32_t LV2_URID;

typedef struct _LV2_Feature {
    const char* URI;
    void* data;
} LV2_Feature;

typedef struct _LV2_Descriptor {
    const char* URI;
    LV2_Handle (*instantiate)(const struct _LV2_Descriptor* descriptor,
                              double sample_rate,
                              const char* bundle_path,
                              const LV2_Feature* const* features);
    void (*connect_port)(LV2_Handle instance, uint32_t port, void* data_location);
    void (*activate)(LV2_Handle instance);
    void (*run)(LV2_Handle instance, uint32_t sample_count);
    void (*deactivate)(LV2_Handle instance);
    void (*cleanup)(LV2_Handle instance);
    const void* (*extension_data)(const char* uri);
} LV2_Descriptor;

typedef const LV2_Descriptor* (*LV2_Descriptor_Function)(uint32_t index);

typedef struct {
    void* handle;
    LV2_URID (*map)(void* handle, const char* uri);
} LV2_URID_Map;

typedef struct {
    void* handle;
    const char* (*unmap)(void* handle, LV2_URID urid);
} LV2_URID_Unmap;

typedef struct {
    uint32_t context;
    uint32_t subject;
    LV2_URID key;
    uint32_t size;
    LV2_URID type;
    const void* value;
} LV2_Options_Option;

typedef int (*LV2_Worker_Respond_Function)(void* handle, uint32_t size, const void* data);

typedef struct {
    void* handle;
    int (*schedule_work)(void* handle, uint32_t size, const void* data);
} LV2_Worker_Schedule;

typedef struct {
    int (*work)(LV2_Handle instance,
                LV2_Worker_Respond_Function respond,
                void* handle,
                uint32_t size,
                const void* data);
    int (*work_response)(LV2_Handle instance, uint32_t size, const void* data);
    int (*end_run)(LV2_Handle instance);
} LV2_Worker_Interface;

typedef struct {
    void* handle;
    int (*printf_fn)(void* handle, LV2_URID type, const char* fmt, ...);
    int (*vprintf_fn)(void* handle, LV2_URID type, const char* fmt, va_list ap);
} LV2_Log_Log;

typedef struct {
    void* handle;
    char* (*abstract_path)(void* handle, const char* absolute_path);
    char* (*absolute_path)(void* handle, const char* abstract_path);
} LV2_State_Map_Path;

typedef struct {
    void* handle;
    void (*free_path)(void* handle, char* path);
} LV2_State_Free_Path;

typedef struct {
    uint32_t size;
    uint32_t type;
} LV2_Atom;

typedef struct {
    uint32_t unit;
    uint32_t pad;
} LV2_Atom_Sequence_Body;

typedef struct {
    LV2_Atom atom;
    LV2_Atom_Sequence_Body body;
} LV2_Atom_Sequence;

typedef struct {
    int64_t time_frames;
    LV2_Atom body;
} LV2_Atom_Event;

typedef struct {
    uint32_t id;
    uint32_t otype;
} LV2_Atom_Object_Body;

typedef struct {
    uint32_t key;
    uint32_t context;
    LV2_Atom value;
} LV2_Atom_Property_Body;

static inline uint32_t lv2_atom_pad_size(uint32_t size) {
    return (size + 7u) & (~7u);
}

static char* state_map_identity_path(void* handle, const char* path) {
    (void)handle;
    return path ? strdup(path) : NULL;
}

static void state_free_path_fn(void* handle, char* path) {
    (void)handle;
    if (path) free(path);
}

#define MAX_DL_CACHE 512
typedef struct {
    char* path;
    void* handle;
} DlEntry;
static DlEntry g_dl_cache[MAX_DL_CACHE];
static int g_dl_count = 0;
static pthread_mutex_t g_dl_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_rng_mu = PTHREAD_MUTEX_INITIALIZER;

static void* cached_dlopen(const char* so_path) {
    pthread_mutex_lock(&g_dl_mu);
    for (int i = 0; i < g_dl_count; i++) {
        if (strcmp(g_dl_cache[i].path, so_path) == 0) {
            void* h = g_dl_cache[i].handle;
            pthread_mutex_unlock(&g_dl_mu);
            return h;
        }
    }
    void* h = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
    if (h && g_dl_count < MAX_DL_CACHE) {
        g_dl_cache[g_dl_count].path = strdup(so_path);
        g_dl_cache[g_dl_count].handle = h;
        g_dl_count++;
    }
    pthread_mutex_unlock(&g_dl_mu);
    return h;
}

#define MAX_URIDS 4096
typedef struct {
    char* uris[MAX_URIDS];
    uint32_t count;
} UridTable;

static LV2_URID urid_map_fn(void* handle, const char* uri) {
    UridTable* t = (UridTable*)handle;
    if (!uri) return 0;
    for (uint32_t i = 0; i < t->count; i++) {
        if (strcmp(t->uris[i], uri) == 0) return i + 1;
    }
    if (t->count >= MAX_URIDS) return 0;
    t->uris[t->count] = strdup(uri);
    t->count++;
    return t->count;
}

static const char* urid_unmap_fn(void* handle, LV2_URID urid) {
    UridTable* t = (UridTable*)handle;
    if (urid == 0 || urid > t->count) return NULL;
    return t->uris[urid - 1];
}

static int log_printf_fn(void* handle, LV2_URID type, const char* fmt, ...) {
    (void)handle; (void)type; (void)fmt;
    return 0;
}

static int log_vprintf_fn(void* handle, LV2_URID type, const char* fmt, va_list ap) {
    (void)handle; (void)type; (void)fmt; (void)ap;
    return 0;
}

#define MAX_PENDING_WORK 32

typedef struct {
    void* data;
    uint32_t size;
} WorkItem;

typedef struct {
    LV2_Handle instance;
    const LV2_Worker_Interface* iface;
    WorkItem pending_work[MAX_PENDING_WORK];
    int n_pending_work;
    WorkItem pending_resp[MAX_PENDING_WORK];
    int n_pending_resp;
    int deferred_mode; /* 1 = LV2 spec-compliant post-run dispatch (required for patch:Set loaders) */
} SyncWorkerCtx;

static int worker_respond_fn(void* handle, uint32_t size, const void* data) {
    SyncWorkerCtx* ctx = (SyncWorkerCtx*)handle;
    if (!ctx || ctx->n_pending_resp >= MAX_PENDING_WORK) return 0;
    WorkItem* it = &ctx->pending_resp[ctx->n_pending_resp++];
    it->data = malloc(size > 0 ? size : 1);
    if (size > 0 && data) memcpy(it->data, data, size);
    it->size = size;
    return 0;
}

static int worker_schedule_fn(void* handle, uint32_t size, const void* data) {
    SyncWorkerCtx* ctx = (SyncWorkerCtx*)handle;
    if (!ctx || !ctx->iface || !ctx->iface->work || !ctx->instance) return 0;
    if (ctx->deferred_mode) {
        if (ctx->n_pending_work < MAX_PENDING_WORK) {
            WorkItem* it = &ctx->pending_work[ctx->n_pending_work++];
            it->data = malloc(size > 0 ? size : 1);
            if (size > 0 && data) memcpy(it->data, data, size);
            it->size = size;
        }
        return 0;
    }
    ctx->n_pending_resp = 0;
    ctx->iface->work(ctx->instance, worker_respond_fn, ctx, size, data);
    for (int i = 0; i < ctx->n_pending_resp; i++) {
        if (ctx->iface->work_response) {
            ctx->iface->work_response(ctx->instance, ctx->pending_resp[i].size, ctx->pending_resp[i].data);
        }
        free(ctx->pending_resp[i].data);
    }
    ctx->n_pending_resp = 0;
    return 0;
}

static void worker_drain_after_run(SyncWorkerCtx* ctx) {
    if (!ctx || !ctx->iface || !ctx->instance) return;
    while (ctx->n_pending_work > 0) {
        int n_work = ctx->n_pending_work;
        WorkItem local_work[MAX_PENDING_WORK];
        memcpy(local_work, ctx->pending_work, (size_t)n_work * sizeof(WorkItem));
        ctx->n_pending_work = 0;
        for (int i = 0; i < n_work; i++) {
            if (ctx->iface->work) {
                ctx->iface->work(ctx->instance, worker_respond_fn, ctx, local_work[i].size, local_work[i].data);
            }
            free(local_work[i].data);
        }
        int n_resp = ctx->n_pending_resp;
        WorkItem local_resp[MAX_PENDING_WORK];
        memcpy(local_resp, ctx->pending_resp, (size_t)n_resp * sizeof(WorkItem));
        ctx->n_pending_resp = 0;
        for (int i = 0; i < n_resp; i++) {
            if (ctx->iface->work_response) {
                ctx->iface->work_response(ctx->instance, local_resp[i].size, local_resp[i].data);
            }
            free(local_resp[i].data);
        }
    }
    if (ctx->iface->end_run) {
        ctx->iface->end_run(ctx->instance);
    }
}

static void worker_ctx_cleanup(SyncWorkerCtx* ctx) {
    if (!ctx) return;
    for (int i = 0; i < ctx->n_pending_work; i++) free(ctx->pending_work[i].data);
    for (int i = 0; i < ctx->n_pending_resp; i++) free(ctx->pending_resp[i].data);
    ctx->n_pending_work = 0;
    ctx->n_pending_resp = 0;
}

static void append_patch_set_path_events(
    uint8_t* atom_buf,
    uint32_t buf_cap,
    UridTable* urids,
    uint32_t n_patch_paths,
    const char* const* patch_prop_uris,
    const char* const* patch_file_paths
) {
    LV2_Atom_Sequence* seq = (LV2_Atom_Sequence*)atom_buf;
    LV2_URID atom_seq = urid_map_fn(urids, "http://lv2plug.in/ns/ext/atom#Sequence");
    LV2_URID atom_obj = urid_map_fn(urids, "http://lv2plug.in/ns/ext/atom#Object");
    LV2_URID atom_urid = urid_map_fn(urids, "http://lv2plug.in/ns/ext/atom#URID");
    LV2_URID atom_path = urid_map_fn(urids, "http://lv2plug.in/ns/ext/atom#Path");
    LV2_URID patch_set = urid_map_fn(urids, "http://lv2plug.in/ns/ext/patch#Set");
    LV2_URID patch_prop = urid_map_fn(urids, "http://lv2plug.in/ns/ext/patch#property");
    LV2_URID patch_val = urid_map_fn(urids, "http://lv2plug.in/ns/ext/patch#value");

    seq->atom.type = atom_seq;
    seq->atom.size = sizeof(LV2_Atom_Sequence_Body);
    seq->body.unit = 0;
    seq->body.pad = 0;

    uint32_t write_off = sizeof(LV2_Atom_Sequence);
    for (uint32_t i = 0; i < n_patch_paths; i++) {
        if (!patch_prop_uris || !patch_file_paths || !patch_prop_uris[i] || !patch_file_paths[i]) continue;
        LV2_URID target_prop_urid = urid_map_fn(urids, patch_prop_uris[i]);
        uint32_t path_len = (uint32_t)strlen(patch_file_paths[i]) + 1u;

        uint32_t p1_size = sizeof(LV2_Atom_Property_Body) + sizeof(LV2_URID);
        uint32_t p1_padded = lv2_atom_pad_size(p1_size);
        uint32_t p2_size = sizeof(LV2_Atom_Property_Body) + path_len;

        uint32_t obj_body_size = sizeof(LV2_Atom_Object_Body) + p1_padded + p2_size;
        uint32_t ev_total = sizeof(LV2_Atom_Event) + obj_body_size;
        uint32_t ev_padded = lv2_atom_pad_size(ev_total);

        if (write_off + ev_padded > buf_cap) break;
        memset(atom_buf + write_off, 0, ev_padded);

        LV2_Atom_Event* ev = (LV2_Atom_Event*)(atom_buf + write_off);
        ev->time_frames = 0;
        ev->body.size = obj_body_size;
        ev->body.type = atom_obj;

        uint8_t* ptr = atom_buf + write_off + sizeof(LV2_Atom_Event);
        LV2_Atom_Object_Body* ob = (LV2_Atom_Object_Body*)ptr;
        ob->id = 0;
        ob->otype = patch_set;
        ptr += sizeof(LV2_Atom_Object_Body);

        LV2_Atom_Property_Body* p1 = (LV2_Atom_Property_Body*)ptr;
        p1->key = patch_prop;
        p1->context = 0;
        p1->value.size = sizeof(LV2_URID);
        p1->value.type = atom_urid;
        memcpy(ptr + sizeof(LV2_Atom_Property_Body), &target_prop_urid, sizeof(LV2_URID));
        ptr += p1_padded;

        LV2_Atom_Property_Body* p2 = (LV2_Atom_Property_Body*)ptr;
        p2->key = patch_val;
        p2->context = 0;
        p2->value.size = path_len;
        p2->value.type = atom_path;
        memcpy(ptr + sizeof(LV2_Atom_Property_Body), patch_file_paths[i], path_len);

        write_off += ev_padded;
        seq->atom.size = write_off - sizeof(LV2_Atom);
    }
}

#define PORT_AUDIO_IN    1
#define PORT_AUDIO_OUT   2
#define PORT_CTRL_IN     3
#define PORT_CTRL_OUT    4
#define PORT_ATOM_IN     5
#define PORT_ATOM_OUT    6
#define PORT_CV_IN       7
#define PORT_CV_OUT      8

#define BLOCK_SIZE 256
#define ATOM_BUF_SIZE 8192

static int write_all(int fd, const void* buf, size_t n) {
    const uint8_t* p = (const uint8_t*)buf;
    while (n > 0) {
        ssize_t w = write(fd, p, n);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        p += w;
        n -= (size_t)w;
    }
    return 0;
}

static int read_all(int fd, void* buf, size_t n) {
    uint8_t* p = (uint8_t*)buf;
    while (n > 0) {
        ssize_t r = read(fd, p, n);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        p += r;
        n -= (size_t)r;
    }
    return 0;
}

static int needs_isolated_process(const char* so_path) {
    if (!so_path) return 0;
    return (
        strstr(so_path, "Shiroverb") != NULL ||
        strstr(so_path, "gx_vmk2d") != NULL ||
        strstr(so_path, "dm_graindelay") != NULL ||
        strstr(so_path, "dm_reverb") != NULL ||
        strstr(so_path, "fomp.lv2/reverbs") != NULL
    );
}

static int needs_glibc_rng_seed(const char* so_path) {
    if (!so_path) return 0;
    return (
        strstr(so_path, "avocado") != NULL ||
        strstr(so_path, "tap_doubler") != NULL ||
        strstr(so_path, "Scape") != NULL ||
        strstr(so_path, "DragonflyRoomReverb") != NULL
    );
}

static int lv2_process_plugin_inproc(
    const char* so_path,
    const char* bundle_path,
    const char* plugin_uri,
    double sample_rate,
    uint32_t n_frames,
    uint32_t n_ports,
    const int32_t* port_kinds,
    const float* ctrl_values,
    uint32_t n_audio_in,
    const float* audio_in,
    uint32_t n_audio_out,
    float* audio_out,
    uint32_t n_patch_paths,
    const char* const* patch_prop_uris,
    const char* const* patch_file_paths,
    char* err_buf,
    int err_buf_size
) {
    if (err_buf && err_buf_size > 0) err_buf[0] = '\0';

    int lock_rng = needs_glibc_rng_seed(so_path);
    if (lock_rng) {
        pthread_mutex_lock(&g_rng_mu);
        srand(42);
        srandom(42);
    }

    void* hmod = cached_dlopen(so_path);
    if (!hmod) {
        if (lock_rng) pthread_mutex_unlock(&g_rng_mu);
        if (err_buf) snprintf(err_buf, err_buf_size, "dlopen failed: %s (%s)", so_path, dlerror() ? dlerror() : "unknown");
        return -1;
    }

    LV2_Descriptor_Function desc_fn = (LV2_Descriptor_Function)dlsym(hmod, "lv2_descriptor");
    if (!desc_fn) {
        if (lock_rng) pthread_mutex_unlock(&g_rng_mu);
        if (err_buf) snprintf(err_buf, err_buf_size, "No lv2_descriptor export in %s", so_path);
        return -2;
    }

    const LV2_Descriptor* desc = NULL;
    for (uint32_t i = 0; ; i++) {
        const LV2_Descriptor* d = desc_fn(i);
        if (!d) break;
        if (d->URI && strcmp(d->URI, plugin_uri) == 0) {
            desc = d;
            break;
        }
    }
    if (!desc) {
        if (lock_rng) pthread_mutex_unlock(&g_rng_mu);
        if (err_buf) snprintf(err_buf, err_buf_size, "URI not found in .so: %s", plugin_uri);
        return -3;
    }

    UridTable urids;
    memset(&urids, 0, sizeof(urids));

    LV2_URID_Map urid_map = { &urids, urid_map_fn };
    LV2_URID_Unmap urid_unmap = { &urids, urid_unmap_fn };
    LV2_Log_Log lv2_log = { NULL, log_printf_fn, log_vprintf_fn };

    SyncWorkerCtx worker_ctx;
    memset(&worker_ctx, 0, sizeof(worker_ctx));
    worker_ctx.deferred_mode = (n_patch_paths > 0) ? 1 : 0;
    LV2_Worker_Schedule worker_sched = { &worker_ctx, worker_schedule_fn };
    LV2_State_Map_Path state_map_path = { NULL, state_map_identity_path, state_map_identity_path };
    LV2_State_Free_Path state_free_path = { NULL, state_free_path_fn };

    int32_t block_len = BLOCK_SIZE;
    float sr_f = (float)sample_rate;
    LV2_URID atom_int = urid_map_fn(&urids, "http://lv2plug.in/ns/ext/atom#Int");
    LV2_URID atom_float = urid_map_fn(&urids, "http://lv2plug.in/ns/ext/atom#Float");
    LV2_URID atom_seq = urid_map_fn(&urids, "http://lv2plug.in/ns/ext/atom#Sequence");
    LV2_URID atom_chunk = urid_map_fn(&urids, "http://lv2plug.in/ns/ext/atom#Chunk");

    LV2_Options_Option options[5];
    options[0] = (LV2_Options_Option){ 0, 0, urid_map_fn(&urids, "http://lv2plug.in/ns/ext/buf-size#minBlockLength"), sizeof(int32_t), atom_int, &block_len };
    options[1] = (LV2_Options_Option){ 0, 0, urid_map_fn(&urids, "http://lv2plug.in/ns/ext/buf-size#maxBlockLength"), sizeof(int32_t), atom_int, &block_len };
    options[2] = (LV2_Options_Option){ 0, 0, urid_map_fn(&urids, "http://lv2plug.in/ns/ext/buf-size#nominalBlockLength"), sizeof(int32_t), atom_int, &block_len };
    options[3] = (LV2_Options_Option){ 0, 0, urid_map_fn(&urids, "http://lv2plug.in/ns/ext/parameters#sampleRate"), sizeof(float), atom_float, &sr_f };
    options[4] = (LV2_Options_Option){ 0, 0, 0, 0, 0, NULL };

    LV2_Feature feat_map = { "http://lv2plug.in/ns/ext/urid#map", &urid_map };
    LV2_Feature feat_unmap = { "http://lv2plug.in/ns/ext/urid#unmap", &urid_unmap };
    LV2_Feature feat_opts = { "http://lv2plug.in/ns/ext/options#options", options };
    LV2_Feature feat_worker = { "http://lv2plug.in/ns/ext/worker#schedule", &worker_sched };
    LV2_Feature feat_log = { "http://lv2plug.in/ns/ext/log#log", &lv2_log };
    LV2_Feature feat_map_path = { "http://lv2plug.in/ns/ext/state#mapPath", &state_map_path };
    LV2_Feature feat_free_path = { "http://lv2plug.in/ns/ext/state#freePath", &state_free_path };
    LV2_Feature feat_bounded = { "http://lv2plug.in/ns/ext/buf-size#boundedBlockLength", NULL };
    LV2_Feature feat_pow2 = { "http://lv2plug.in/ns/ext/buf-size#powerOf2BlockLength", NULL };
    LV2_Feature feat_fixed = { "http://lv2plug.in/ns/ext/buf-size#fixedBlockLength", NULL };
    LV2_Feature feat_islive = { "http://lv2plug.in/ns/lv2core#isLive", NULL };

    const LV2_Feature* features[] = {
        &feat_map, &feat_unmap, &feat_opts, &feat_worker, &feat_log,
        &feat_map_path, &feat_free_path,
        &feat_bounded, &feat_pow2, &feat_fixed, &feat_islive, NULL
    };

    LV2_Handle inst = desc->instantiate(desc, sample_rate, bundle_path, features);
    if (!inst) {
        if (lock_rng) pthread_mutex_unlock(&g_rng_mu);
        if (err_buf) snprintf(err_buf, err_buf_size, "instantiate() returned NULL for %s", plugin_uri);
        for (uint32_t i = 0; i < urids.count; i++) free(urids.uris[i]);
        return -4;
    }

    worker_ctx.instance = inst;
    if (desc->extension_data) {
        worker_ctx.iface = (const LV2_Worker_Interface*)desc->extension_data("http://lv2plug.in/ns/ext/worker#interface");
    }

    float* ctrl_storage = (float*)calloc(n_ports + 1, sizeof(float));
    float** audio_in_bufs = (float**)calloc(n_ports + 1, sizeof(float*));
    float** audio_out_bufs = (float**)calloc(n_ports + 1, sizeof(float*));
    uint8_t** atom_bufs = (uint8_t**)calloc(n_ports + 1, sizeof(uint8_t*));
    uint32_t* audio_in_map = (uint32_t*)calloc(n_ports + 1, sizeof(uint32_t));
    uint32_t* audio_out_map = (uint32_t*)calloc(n_ports + 1, sizeof(uint32_t));

    uint32_t ain_idx = 0, aout_idx = 0;
    for (uint32_t p = 0; p < n_ports; p++) {
        int32_t k = port_kinds[p];
        if (k == PORT_CTRL_IN || k == PORT_CTRL_OUT) {
            ctrl_storage[p] = (k == PORT_CTRL_IN) ? ctrl_values[p] : 0.0f;
            desc->connect_port(inst, p, &ctrl_storage[p]);
        } else if (k == PORT_AUDIO_IN || k == PORT_CV_IN) {
            audio_in_bufs[p] = (float*)calloc(BLOCK_SIZE, sizeof(float));
            audio_in_map[p] = (k == PORT_AUDIO_IN) ? ain_idx++ : 0xFFFFFFFFu;
            desc->connect_port(inst, p, audio_in_bufs[p]);
        } else if (k == PORT_AUDIO_OUT || k == PORT_CV_OUT) {
            audio_out_bufs[p] = (float*)calloc(BLOCK_SIZE, sizeof(float));
            audio_out_map[p] = (k == PORT_AUDIO_OUT) ? aout_idx++ : 0xFFFFFFFFu;
            desc->connect_port(inst, p, audio_out_bufs[p]);
        } else if (k == PORT_ATOM_IN || k == PORT_ATOM_OUT) {
            atom_bufs[p] = (uint8_t*)calloc(ATOM_BUF_SIZE, 1);
            desc->connect_port(inst, p, atom_bufs[p]);
        } else {
            audio_out_bufs[p] = (float*)calloc(BLOCK_SIZE, sizeof(float));
            audio_out_map[p] = 0xFFFFFFFFu;
            desc->connect_port(inst, p, audio_out_bufs[p]);
        }
    }

    if (desc->activate) desc->activate(inst);

    int n_warmup = (n_patch_paths > 0) ? 8 : 4;
    for (int w = 0; w < n_warmup; w++) {
        for (uint32_t p = 0; p < n_ports; p++) {
            if (port_kinds[p] == PORT_ATOM_IN && atom_bufs[p]) {
                if (w == 0 && n_patch_paths > 0) {
                    append_patch_set_path_events(atom_bufs[p], ATOM_BUF_SIZE, &urids, n_patch_paths, patch_prop_uris, patch_file_paths);
                } else {
                    LV2_Atom_Sequence* seq = (LV2_Atom_Sequence*)atom_bufs[p];
                    seq->atom.size = sizeof(LV2_Atom_Sequence_Body);
                    seq->atom.type = atom_seq;
                    seq->body.unit = 0;
                    seq->body.pad = 0;
                }
            } else if (port_kinds[p] == PORT_ATOM_OUT && atom_bufs[p]) {
                LV2_Atom* a = (LV2_Atom*)atom_bufs[p];
                a->size = ATOM_BUF_SIZE - sizeof(LV2_Atom);
                a->type = atom_chunk;
            } else if (audio_in_bufs[p]) {
                memset(audio_in_bufs[p], 0, BLOCK_SIZE * sizeof(float));
            }
        }
        desc->run(inst, BLOCK_SIZE);
        worker_drain_after_run(&worker_ctx);
    }

    for (uint32_t offset = 0; offset < n_frames; offset += BLOCK_SIZE) {
        uint32_t chunk = (n_frames - offset >= BLOCK_SIZE) ? BLOCK_SIZE : (n_frames - offset);
        for (uint32_t p = 0; p < n_ports; p++) {
            int32_t k = port_kinds[p];
            if (k == PORT_AUDIO_IN && audio_in_bufs[p]) {
                uint32_t ch = audio_in_map[p];
                if (ch < n_audio_in) {
                    memcpy(audio_in_bufs[p], audio_in + (size_t)ch * n_frames + offset, chunk * sizeof(float));
                    if (chunk < BLOCK_SIZE) {
                        memset(audio_in_bufs[p] + chunk, 0, (BLOCK_SIZE - chunk) * sizeof(float));
                    }
                } else {
                    memset(audio_in_bufs[p], 0, BLOCK_SIZE * sizeof(float));
                }
            } else if (k == PORT_ATOM_IN && atom_bufs[p]) {
                LV2_Atom_Sequence* seq = (LV2_Atom_Sequence*)atom_bufs[p];
                seq->atom.size = sizeof(LV2_Atom_Sequence_Body);
                seq->atom.type = atom_seq;
                seq->body.unit = 0;
                seq->body.pad = 0;
            } else if (k == PORT_ATOM_OUT && atom_bufs[p]) {
                LV2_Atom* a = (LV2_Atom*)atom_bufs[p];
                a->size = ATOM_BUF_SIZE - sizeof(LV2_Atom);
                a->type = atom_chunk;
            }
        }

        desc->run(inst, BLOCK_SIZE);
        worker_drain_after_run(&worker_ctx);

        for (uint32_t p = 0; p < n_ports; p++) {
            if (port_kinds[p] == PORT_AUDIO_OUT && audio_out_bufs[p]) {
                uint32_t ch = audio_out_map[p];
                if (ch < n_audio_out) {
                    float* dst = audio_out + (size_t)ch * n_frames + offset;
                    for (uint32_t i = 0; i < chunk; i++) {
                        float v = audio_out_bufs[p][i];
                        if (!isfinite(v)) v = 0.0f;
                        dst[i] = v;
                    }
                }
            }
        }
    }

    if (desc->deactivate) desc->deactivate(inst);
    if (desc->cleanup) desc->cleanup(inst);

    if (lock_rng) pthread_mutex_unlock(&g_rng_mu);

    for (uint32_t p = 0; p < n_ports; p++) {
        if (audio_in_bufs[p]) free(audio_in_bufs[p]);
        if (audio_out_bufs[p]) free(audio_out_bufs[p]);
        if (atom_bufs[p]) free(atom_bufs[p]);
    }
    free(ctrl_storage);
    free(audio_in_bufs);
    free(audio_out_bufs);
    free(atom_bufs);
    free(audio_in_map);
    free(audio_out_map);
    worker_ctx_cleanup(&worker_ctx);
    for (uint32_t i = 0; i < urids.count; i++) free(urids.uris[i]);
    return 0;
}

#ifndef LV2_ISOLATED_MAIN
static int lv2_process_plugin_isolated(
    const char* so_path,
    const char* bundle_path,
    const char* plugin_uri,
    double sample_rate,
    uint32_t n_frames,
    uint32_t n_ports,
    const int32_t* port_kinds,
    const float* ctrl_values,
    uint32_t n_audio_in,
    const float* audio_in,
    uint32_t n_audio_out,
    float* audio_out,
    uint32_t n_patch_paths,
    const char* const* patch_prop_uris,
    const char* const* patch_file_paths,
    char* err_buf,
    int err_buf_size
) {
    char env_dir[1024] = {0};
    const char* env_override = getenv("PEDALM_LV2_ENV_DIR");
    if (env_override && env_override[0]) {
        snprintf(env_dir, sizeof(env_dir), "%s", env_override);
    } else {
        Dl_info dli;
        if (dladdr((void*)lv2_process_plugin_isolated, &dli) && dli.dli_fname) {
            snprintf(env_dir, sizeof(env_dir), "%s", dli.dli_fname);
            char* slash = strrchr(env_dir, '/');
            if (slash) *slash = '\0';
        }
    }
    if (!env_dir[0]) snprintf(env_dir, sizeof(env_dir), ".");

    char runner[1200];
    char preload_env[1280];
    snprintf(runner, sizeof(runner), "%s/lv2_isolated_runner", env_dir);
    snprintf(preload_env, sizeof(preload_env), "LD_PRELOAD=%s/libdet_rng.so", env_dir);

    int p_in[2], p_out[2];
    if (pipe(p_in) != 0) return -10;
    if (pipe(p_out) != 0) { close(p_in[0]); close(p_in[1]); return -10; }

    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, p_in[0], STDIN_FILENO);
    posix_spawn_file_actions_adddup2(&fa, p_out[1], STDOUT_FILENO);
    posix_spawn_file_actions_addclose(&fa, p_in[0]);
    posix_spawn_file_actions_addclose(&fa, p_in[1]);
    posix_spawn_file_actions_addclose(&fa, p_out[0]);
    posix_spawn_file_actions_addclose(&fa, p_out[1]);

    char* argv[] = { runner, NULL };
    pid_t pid = 0;
    char* iso_env[] = { preload_env, NULL };
    int sp = posix_spawn(&pid, runner, &fa, NULL, argv, iso_env);
    posix_spawn_file_actions_destroy(&fa);
    close(p_in[0]);
    close(p_out[1]);
    if (sp != 0) {
        close(p_in[1]);
        close(p_out[0]);
        if (err_buf) snprintf(err_buf, err_buf_size, "posix_spawn failed: %d", sp);
        return -11;
    }

    uint32_t l_so = (uint32_t)strlen(so_path);
    uint32_t l_bd = (uint32_t)strlen(bundle_path);
    uint32_t l_ur = (uint32_t)strlen(plugin_uri);
    int wr_err = 0;
    wr_err |= write_all(p_in[1], &l_so, 4);
    wr_err |= write_all(p_in[1], so_path, l_so);
    wr_err |= write_all(p_in[1], &l_bd, 4);
    wr_err |= write_all(p_in[1], bundle_path, l_bd);
    wr_err |= write_all(p_in[1], &l_ur, 4);
    wr_err |= write_all(p_in[1], plugin_uri, l_ur);
    wr_err |= write_all(p_in[1], &sample_rate, 8);
    wr_err |= write_all(p_in[1], &n_frames, 4);
    wr_err |= write_all(p_in[1], &n_ports, 4);
    wr_err |= write_all(p_in[1], &n_audio_in, 4);
    wr_err |= write_all(p_in[1], &n_audio_out, 4);
    wr_err |= write_all(p_in[1], &n_patch_paths, 4);
    for (uint32_t i = 0; i < n_patch_paths; i++) {
        uint32_t lk = (uint32_t)strlen(patch_prop_uris[i]);
        uint32_t lv = (uint32_t)strlen(patch_file_paths[i]);
        wr_err |= write_all(p_in[1], &lk, 4);
        wr_err |= write_all(p_in[1], patch_prop_uris[i], lk);
        wr_err |= write_all(p_in[1], &lv, 4);
        wr_err |= write_all(p_in[1], patch_file_paths[i], lv);
    }
    wr_err |= write_all(p_in[1], port_kinds, (size_t)n_ports * sizeof(int32_t));
    wr_err |= write_all(p_in[1], ctrl_values, (size_t)n_ports * sizeof(float));
    wr_err |= write_all(p_in[1], audio_in, (size_t)n_audio_in * n_frames * sizeof(float));
    close(p_in[1]);

    int32_t rc = -12;
    uint32_t err_len = 0;
    if (!wr_err && read_all(p_out[0], &rc, 4) == 0 && read_all(p_out[0], &err_len, 4) == 0) {
        if (err_len > 0) {
            char* tmp_e = (char*)calloc(err_len + 1, 1);
            if (read_all(p_out[0], tmp_e, err_len) == 0 && err_buf && err_buf_size > 0) {
                snprintf(err_buf, err_buf_size, "%s", tmp_e);
            }
            free(tmp_e);
        }
        if (rc == 0) {
            if (read_all(p_out[0], audio_out, (size_t)n_audio_out * n_frames * sizeof(float)) != 0) {
                rc = -13;
            }
        }
    }
    close(p_out[0]);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    return (int)rc;
}

__attribute__((visibility("default"))) int lv2_process_plugin_ex(
    const char* so_path,
    const char* bundle_path,
    const char* plugin_uri,
    double sample_rate,
    uint32_t n_frames,
    uint32_t n_ports,
    const int32_t* port_kinds,
    const float* ctrl_values,
    uint32_t n_audio_in,
    const float* audio_in,
    uint32_t n_audio_out,
    float* audio_out,
    uint32_t n_patch_paths,
    const char* const* patch_prop_uris,
    const char* const* patch_file_paths,
    char* err_buf,
    int err_buf_size
) {
    if (needs_isolated_process(so_path)) {
        return lv2_process_plugin_isolated(
            so_path, bundle_path, plugin_uri, sample_rate, n_frames, n_ports,
            port_kinds, ctrl_values, n_audio_in, audio_in, n_audio_out, audio_out,
            n_patch_paths, patch_prop_uris, patch_file_paths,
            err_buf, err_buf_size
        );
    }
    return lv2_process_plugin_inproc(
        so_path, bundle_path, plugin_uri, sample_rate, n_frames, n_ports,
        port_kinds, ctrl_values, n_audio_in, audio_in, n_audio_out, audio_out,
        n_patch_paths, patch_prop_uris, patch_file_paths,
        err_buf, err_buf_size
    );
}

__attribute__((visibility("default"))) int lv2_process_plugin(
    const char* so_path,
    const char* bundle_path,
    const char* plugin_uri,
    double sample_rate,
    uint32_t n_frames,
    uint32_t n_ports,
    const int32_t* port_kinds,
    const float* ctrl_values,
    uint32_t n_audio_in,
    const float* audio_in,
    uint32_t n_audio_out,
    float* audio_out,
    char* err_buf,
    int err_buf_size
) {
    return lv2_process_plugin_ex(
        so_path, bundle_path, plugin_uri, sample_rate, n_frames, n_ports,
        port_kinds, ctrl_values, n_audio_in, audio_in, n_audio_out, audio_out,
        0, NULL, NULL,
        err_buf, err_buf_size
    );
}
#else
int main(void) {
    srand(42);
    srandom(42);
    uint32_t l_so = 0, l_bd = 0, l_ur = 0, n_frames = 0, n_ports = 0, n_ain = 0, n_aout = 0, n_pp = 0;
    double sr = 48000.0;
    if (read_all(STDIN_FILENO, &l_so, 4) != 0) return 1;
    char* so_path = (char*)calloc(l_so + 1, 1);
    if (read_all(STDIN_FILENO, so_path, l_so) != 0) return 1;
    if (read_all(STDIN_FILENO, &l_bd, 4) != 0) return 1;
    char* bundle_path = (char*)calloc(l_bd + 1, 1);
    if (read_all(STDIN_FILENO, bundle_path, l_bd) != 0) return 1;
    if (read_all(STDIN_FILENO, &l_ur, 4) != 0) return 1;
    char* uri = (char*)calloc(l_ur + 1, 1);
    if (read_all(STDIN_FILENO, uri, l_ur) != 0) return 1;
    if (read_all(STDIN_FILENO, &sr, 8) != 0) return 1;
    if (read_all(STDIN_FILENO, &n_frames, 4) != 0) return 1;
    if (read_all(STDIN_FILENO, &n_ports, 4) != 0) return 1;
    if (read_all(STDIN_FILENO, &n_ain, 4) != 0) return 1;
    if (read_all(STDIN_FILENO, &n_aout, 4) != 0) return 1;
    if (read_all(STDIN_FILENO, &n_pp, 4) != 0) return 1;

    char** pp_keys = n_pp ? (char**)calloc(n_pp, sizeof(char*)) : NULL;
    char** pp_vals = n_pp ? (char**)calloc(n_pp, sizeof(char*)) : NULL;
    for (uint32_t i = 0; i < n_pp; i++) {
        uint32_t lk = 0, lv = 0;
        if (read_all(STDIN_FILENO, &lk, 4) != 0) return 1;
        pp_keys[i] = (char*)calloc(lk + 1, 1);
        if (read_all(STDIN_FILENO, pp_keys[i], lk) != 0) return 1;
        if (read_all(STDIN_FILENO, &lv, 4) != 0) return 1;
        pp_vals[i] = (char*)calloc(lv + 1, 1);
        if (read_all(STDIN_FILENO, pp_vals[i], lv) != 0) return 1;
    }

    int32_t* pk = (int32_t*)calloc(n_ports + 1, sizeof(int32_t));
    float* cv = (float*)calloc(n_ports + 1, sizeof(float));
    float* ain = (float*)calloc((size_t)n_ain * n_frames + 1, sizeof(float));
    float* aout = (float*)calloc((size_t)n_aout * n_frames + 1, sizeof(float));
    if (read_all(STDIN_FILENO, pk, (size_t)n_ports * sizeof(int32_t)) != 0) return 1;
    if (read_all(STDIN_FILENO, cv, (size_t)n_ports * sizeof(float)) != 0) return 1;
    if (read_all(STDIN_FILENO, ain, (size_t)n_ain * n_frames * sizeof(float)) != 0) return 1;

    char err_buf[512];
    int32_t rc = lv2_process_plugin_inproc(
        so_path, bundle_path, uri, sr, n_frames, n_ports, pk, cv, n_ain, ain, n_aout, aout,
        n_pp, (const char* const*)pp_keys, (const char* const*)pp_vals,
        err_buf, sizeof(err_buf)
    );
    uint32_t err_len = (rc == 0) ? 0 : (uint32_t)strlen(err_buf);
    write_all(STDOUT_FILENO, &rc, 4);
    write_all(STDOUT_FILENO, &err_len, 4);
    if (err_len > 0) write_all(STDOUT_FILENO, err_buf, err_len);
    if (rc == 0) write_all(STDOUT_FILENO, aout, (size_t)n_aout * n_frames * sizeof(float));
    return 0;
}
#endif
