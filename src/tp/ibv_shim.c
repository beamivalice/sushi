#include "ibv_shim.h"

#include <arm_neon.h>
#include <dlfcn.h>
#include <errno.h>
#include <infiniband/verbs.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include <sys/sysctl.h>

#ifdef ibv_query_port
#undef ibv_query_port
#endif
#ifdef ibv_reg_mr
#undef ibv_reg_mr
#endif

static struct {
    void* handle;
    int available;
    struct ibv_device** (*get_device_list)(int* num_devices);
    const char* (*get_device_name)(struct ibv_device* device);
    struct ibv_context* (*open_device)(struct ibv_device* device);
    void (*free_device_list)(struct ibv_device** list);
    int (*close_device)(struct ibv_context* context);

    struct ibv_pd* (*alloc_pd)(struct ibv_context* context);
    struct ibv_qp* (*create_qp)(struct ibv_pd* pd, struct ibv_qp_init_attr* qp_init_attr);
    struct ibv_cq* (*create_cq)(struct ibv_context* context, int cqe, void* cq_context, struct ibv_comp_channel* channel, int comp_vector);
    int (*destroy_cq)(struct ibv_cq* cq);
    int (*destroy_qp)(struct ibv_qp* qp);
    int (*dealloc_pd)(struct ibv_pd* pd);

    int (*query_port)(struct ibv_context* context, uint8_t port_num, struct _compat_ibv_port_attr* port_attr);
    int (*query_gid)(struct ibv_context* context, uint8_t port_num, int index, union ibv_gid* gid);
    int (*query_qp)(struct ibv_qp* qp, struct ibv_qp_attr* attr, int attr_mask, struct ibv_qp_init_attr* init_attr);
    int (*modify_qp)(struct ibv_qp* qp, struct ibv_qp_attr* attr, int attr_mask);
    struct ibv_mr* (*reg_mr)(struct ibv_pd* pd, void* addr, size_t length, int access);
    int (*dereg_mr)(struct ibv_mr* mr);
} g_ibv;

static pthread_once_t g_ibv_once = PTHREAD_ONCE_INIT;

#define LOAD_SYM(sym, field)                                      \
    do {                                                          \
        void* p = dlsym(g_ibv.handle, #sym);                      \
        if (!p) {                                                 \
            dlclose(g_ibv.handle);                                \
            g_ibv.handle = NULL;                                  \
            g_ibv.available = 0;                                  \
            return;                                               \
        }                                                         \
        memcpy(&g_ibv.field, &p, sizeof(p));                      \
    } while (0)

static void ibv_shim_init_once(void) {
    g_ibv.handle = dlopen("librdma.dylib", RTLD_NOW | RTLD_GLOBAL);
    if (!g_ibv.handle) {
        g_ibv.available = 0;
        return;
    }

    LOAD_SYM(ibv_get_device_list, get_device_list);
    LOAD_SYM(ibv_get_device_name, get_device_name);
    LOAD_SYM(ibv_open_device, open_device);
    LOAD_SYM(ibv_free_device_list, free_device_list);
    LOAD_SYM(ibv_close_device, close_device);

    LOAD_SYM(ibv_alloc_pd, alloc_pd);
    LOAD_SYM(ibv_create_qp, create_qp);
    LOAD_SYM(ibv_create_cq, create_cq);
    LOAD_SYM(ibv_destroy_cq, destroy_cq);
    LOAD_SYM(ibv_destroy_qp, destroy_qp);
    LOAD_SYM(ibv_dealloc_pd, dealloc_pd);

    LOAD_SYM(ibv_query_port, query_port);
    LOAD_SYM(ibv_query_gid, query_gid);
    LOAD_SYM(ibv_query_qp, query_qp);
    LOAD_SYM(ibv_modify_qp, modify_qp);
    LOAD_SYM(ibv_reg_mr, reg_mr);
    LOAD_SYM(ibv_dereg_mr, dereg_mr);

    g_ibv.available = 1;
}

int ibv_shim_init(void) {
    pthread_once(&g_ibv_once, ibv_shim_init_once);
    return g_ibv.available ? 0 : -1;
}

int ibv_shim_available(void) {
    pthread_once(&g_ibv_once, ibv_shim_init_once);
    return g_ibv.available;
}

ibv_shim_device** ibv_shim_get_device_list(int* num_devices) {
    if (ibv_shim_init() != 0) {
        if (num_devices) *num_devices = 0;
        return NULL;
    }
    return g_ibv.get_device_list(num_devices);
}

void ibv_shim_free_device_list(ibv_shim_device** list) {
    if (!list || !g_ibv.available) return;
    g_ibv.free_device_list(list);
}

const char* ibv_shim_get_device_name(ibv_shim_device* dev) {
    if (!dev || !g_ibv.available) return NULL;
    return g_ibv.get_device_name(dev);
}

ibv_shim_context* ibv_shim_open_device(ibv_shim_device* dev) {
    if (!dev || !g_ibv.available) return NULL;
    return g_ibv.open_device(dev);
}

int ibv_shim_close_device(ibv_shim_context* ctx) {
    if (!ctx || !g_ibv.available) return -1;
    return g_ibv.close_device(ctx);
}

ibv_shim_pd* ibv_shim_alloc_pd(ibv_shim_context* ctx) {
    if (!ctx || !g_ibv.available) return NULL;
    return g_ibv.alloc_pd(ctx);
}

int ibv_shim_dealloc_pd(ibv_shim_pd* pd) {
    if (!pd || !g_ibv.available) return -1;
    return g_ibv.dealloc_pd(pd);
}

ibv_shim_cq* ibv_shim_create_cq(ibv_shim_context* ctx, int cqe) {
    if (!ctx || !g_ibv.available) return NULL;
    return g_ibv.create_cq(ctx, cqe, NULL, NULL, 0);
}

int ibv_shim_destroy_cq(ibv_shim_cq* cq) {
    if (!cq || !g_ibv.available) return -1;
    return g_ibv.destroy_cq(cq);
}

ibv_shim_qp* ibv_shim_create_qp(ibv_shim_context* ctx, ibv_shim_pd* pd, ibv_shim_cq* cq, uint32_t max_send_wr, uint32_t max_recv_wr) {
    if (!ctx || !pd || !cq || !g_ibv.available) return NULL;
    struct ibv_qp_init_attr init_attr;
    memset(&init_attr, 0, sizeof(init_attr));
    init_attr.qp_context = ctx;
    init_attr.send_cq = cq;
    init_attr.recv_cq = cq;
    init_attr.srq = NULL;
    init_attr.cap.max_send_wr = max_send_wr;
    init_attr.cap.max_recv_wr = max_recv_wr;
    init_attr.cap.max_send_sge = 1;
    init_attr.cap.max_recv_sge = 1;
    init_attr.cap.max_inline_data = 0;
    init_attr.qp_type = IBV_QPT_UC;
    init_attr.sq_sig_all = 0;
    return g_ibv.create_qp(pd, &init_attr);
}

int ibv_shim_destroy_qp(ibv_shim_qp* qp) {
    if (!qp || !g_ibv.available) return -1;
    return g_ibv.destroy_qp(qp);
}

ibv_shim_mr* ibv_shim_reg_mr(ibv_shim_pd* pd, void* addr, size_t len, ibv_shim_mr_info* out_info) {
    if (!pd || !addr || !g_ibv.available) return NULL;
    const int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
    struct ibv_mr* mr = g_ibv.reg_mr(pd, addr, len, access);
    if (!mr) return NULL;
    if (out_info) {
        out_info->addr = mr->addr;
        out_info->len = mr->length;
        out_info->lkey = mr->lkey;
        out_info->rkey = mr->rkey;
    }
    return mr;
}

int ibv_shim_dereg_mr(ibv_shim_mr* mr) {
    if (!mr || !g_ibv.available) return -1;
    return g_ibv.dereg_mr(mr);
}

int ibv_shim_query_dest(ibv_shim_context* ctx, ibv_shim_qp* qp, uint8_t port_num, uint32_t psn, ibv_shim_dest* out) {
    if (!ctx || !qp || !out || !g_ibv.available) return -1;
    struct ibv_port_attr port_attr;
    memset(&port_attr, 0, sizeof(port_attr));
    if (g_ibv.query_port(ctx, port_num, (struct _compat_ibv_port_attr*)&port_attr) != 0) {
        int err = errno;
        fprintf(stderr, "[jaccl-ibv] query_port failed port=%u errno=%d (%s)\n",
                port_num, err, strerror(err));
        return -1;
    }
    union ibv_gid gid;
    memset(&gid, 0, sizeof(gid));
    int found = 0;
    uint8_t matched_gid_index = 0;
    for (int i = 0; i < port_attr.gid_tbl_len; i++) {
        union ibv_gid tmp;
        memset(&tmp, 0, sizeof(tmp));
        if (g_ibv.query_gid(ctx, port_num, i, &tmp) == 0) {
            int zeros = 1;
            for (int b = 0; b < 10; b++) {
                if (tmp.raw[b] != 0) {
                    zeros = 0;
                    break;
                }
            }
            if (zeros && tmp.raw[10] == 0xff && tmp.raw[11] == 0xff &&
                (tmp.raw[12] | tmp.raw[13] | tmp.raw[14] | tmp.raw[15]) != 0) {
                gid = tmp;
                matched_gid_index = (uint8_t)i;
                found = 1;
                break;
            }
        }
    }
    if (!found) {
        fprintf(stderr, "[jaccl-ibv] query_dest no IPv4-mapped GID on port=%u gid_tbl_len=%d state=%d mtu=%d\n",
                port_num, port_attr.gid_tbl_len, (int)port_attr.state, (int)port_attr.active_mtu);
        errno = ENODEV;
        return -1;
    }
    out->lid = (int32_t)port_attr.lid;
    out->qpn = qp->qp_num;
    out->psn = psn;
    memcpy(out->gid.raw, gid.raw, 16);
    out->sgid_index = matched_gid_index;
    memset(out->_pad, 0, sizeof(out->_pad));
    return 0;
}

int ibv_shim_qp_init(ibv_shim_qp* qp, uint8_t port_num) {
    if (!qp || !g_ibv.available) return -1;
    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_INIT;
    attr.pkey_index = 0;
    attr.port_num = port_num;
    attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
    int rc = g_ibv.modify_qp(
        qp,
        &attr,
        IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
    if (rc != 0) {
        int err = errno;
        fprintf(stderr, "[jaccl-ibv] modify_qp(INIT) failed rc=%d errno=%d (%s) port=%u qpn=%u\n",
                rc, err, strerror(err), port_num, qp->qp_num);
    }
    return rc;
}

int ibv_shim_qp_rtr(ibv_shim_qp* qp, const ibv_shim_dest* dst, uint8_t port_num, uint8_t sgid_index) {
    if (!qp || !dst || !g_ibv.available) return -1;
    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = IBV_MTU_1024;
    attr.rq_psn = dst->psn;
    attr.dest_qp_num = dst->qpn;
    attr.ah_attr.dlid = (uint16_t)dst->lid;
    attr.ah_attr.sl = 0;
    attr.ah_attr.src_path_bits = 0;
    attr.ah_attr.port_num = port_num;
    union ibv_gid dgid;
    memcpy(dgid.raw, dst->gid.raw, 16);
    if (dgid.global.interface_id != 0) {
        attr.ah_attr.is_global = 1;
        attr.ah_attr.grh.hop_limit = 1;
        attr.ah_attr.grh.dgid = dgid;
        attr.ah_attr.grh.sgid_index = sgid_index;
    } else {
        attr.ah_attr.is_global = 0;
    }
    int rc = g_ibv.modify_qp(
        qp,
        &attr,
        IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN);
    if (rc != 0) {
        int err = errno;
        fprintf(stderr,
                "[jaccl-ibv] modify_qp(RTR) failed rc=%d errno=%d (%s) port=%u sgid=%u peer_sgid=%u "
                "local_qpn=%u dst_qpn=%u dlid=%u psn=%u is_global=%u "
                "dgid=%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x\n",
                rc, err, strerror(err), port_num, sgid_index, dst->sgid_index,
                qp->qp_num, dst->qpn, (unsigned)attr.ah_attr.dlid, dst->psn, (unsigned)attr.ah_attr.is_global,
                dgid.raw[0], dgid.raw[1], dgid.raw[2], dgid.raw[3],
                dgid.raw[4], dgid.raw[5], dgid.raw[6], dgid.raw[7],
                dgid.raw[8], dgid.raw[9], dgid.raw[10], dgid.raw[11],
                dgid.raw[12], dgid.raw[13], dgid.raw[14], dgid.raw[15]);
    }
    return rc;
}

int ibv_shim_qp_rts(ibv_shim_qp* qp, uint32_t sq_psn) {
    if (!qp || !g_ibv.available) return -1;
    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTS;
    attr.sq_psn = sq_psn;
    int rc = g_ibv.modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_SQ_PSN);
    if (rc != 0) {
        int err = errno;
        fprintf(stderr, "[jaccl-ibv] modify_qp(RTS) failed rc=%d errno=%d (%s) qpn=%u sq_psn=%u\n",
                rc, err, strerror(err), qp->qp_num, sq_psn);
    }
    return rc;
}

int ibv_shim_qp_in_error(ibv_shim_qp* qp) {
    if (!qp || !g_ibv.available) return -1;
    struct ibv_qp_attr attr;
    struct ibv_qp_init_attr init_attr;
    memset(&attr, 0, sizeof(attr));
    memset(&init_attr, 0, sizeof(init_attr));
    if (g_ibv.query_qp(qp, &attr, IBV_QP_STATE, &init_attr) != 0) {
        return -1;
    }
    return (attr.qp_state == IBV_QPS_ERR || attr.qp_state == IBV_QPS_SQE) ? 1 : 0;
}

int ibv_shim_post_send(ibv_shim_qp* qp, uint64_t wr_id, uint64_t addr, uint32_t length, uint32_t lkey) {
    struct ibv_sge sge;
    sge.addr = addr;
    sge.length = length;
    sge.lkey = lkey;
    struct ibv_send_wr wr;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id = wr_id;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_SEND;
    wr.send_flags = IBV_SEND_SIGNALED;
    struct ibv_send_wr* bad = NULL;
    int rc = ibv_post_send(qp, &wr, &bad);
    if (rc != 0) {
        int err = errno;
        fprintf(stderr, "[jaccl-ibv] post_send failed rc=%d errno=%d (%s) qpn=%u wr_id=0x%llx len=%u lkey=0x%x\n",
                rc, err, strerror(err), qp ? qp->qp_num : 0, (unsigned long long)wr_id, length, lkey);
    }
    return rc;
}

int ibv_shim_post_recv(ibv_shim_qp* qp, uint64_t wr_id, uint64_t addr, uint32_t length, uint32_t lkey) {
    struct ibv_sge sge;
    sge.addr = addr;
    sge.length = length;
    sge.lkey = lkey;
    struct ibv_recv_wr wr;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id = wr_id;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    struct ibv_recv_wr* bad = NULL;
    int rc = ibv_post_recv(qp, &wr, &bad);
    if (rc != 0) {
        int err = errno;
        struct ibv_qp_attr qattr;
        struct ibv_qp_init_attr qinit;
        memset(&qattr, 0, sizeof(qattr));
        memset(&qinit, 0, sizeof(qinit));
        int qrc = (qp && g_ibv.query_qp) ? g_ibv.query_qp(qp, &qattr, IBV_QP_STATE, &qinit) : -1;
        fprintf(stderr, "[jaccl-ibv] post_recv failed rc=%d errno=%d (%s) qpn=%u state=%d(qrc=%d) wr_id=0x%llx len=%u lkey=0x%x\n",
                rc, err, strerror(err), qp ? qp->qp_num : 0, (int)qattr.qp_state, qrc, (unsigned long long)wr_id, length, lkey);
    }
    return rc;
}

int ibv_shim_poll_cq(ibv_shim_cq* cq, int num_entries, ibv_shim_wc* out_wcs) {
    if (!cq || !out_wcs || num_entries <= 0) return -1;
    struct ibv_wc wcs[64];
    int capped = num_entries > 64 ? 64 : num_entries;
    int n = ibv_poll_cq(cq, capped, wcs);
    for (int i = 0; i < n; i++) {
        out_wcs[i].wr_id = wcs[i].wr_id;
        out_wcs[i].status = (int32_t)wcs[i].status;
        out_wcs[i].opcode = (uint32_t)wcs[i].opcode;
        out_wcs[i].byte_len = wcs[i].byte_len;
        out_wcs[i].qp_num = wcs[i].qp_num;
    }
    return n;
}

static _Atomic int ibv_shim_bf16_state = 0; // 0 = unknown, 1 = yes, -1 = no

static __attribute__((noinline, cold))
int ibv_shim_probe_bf16(void) {
    int val = 0;
    size_t len = sizeof(val);
    int has = (sysctlbyname("hw.optional.arm.FEAT_BF16", &val, &len, NULL, 0) == 0 &&
               len == sizeof(val) && val != 0)
        ? 1
        : -1;
    atomic_store_explicit(&ibv_shim_bf16_state, has, memory_order_relaxed);
    return has > 0;
}

static inline int ibv_shim_has_bf16(void) {
    int state = atomic_load_explicit(&ibv_shim_bf16_state, memory_order_relaxed);
    if (__builtin_expect(state != 0, 1)) return state > 0;
    return ibv_shim_probe_bf16();
}

static inline float bf16_to_f32_sw(uint16_t v) {
    uint32_t u = (uint32_t)v << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16_sw(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t bias = 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)((u + bias) >> 16);
}

static __attribute__((target("arch=armv8.6-a"), noinline))
void bf16_sum_inplace_hw(const uint16_t* __restrict src, uint16_t* __restrict dst, size_t n) {
    const __bf16* __restrict ps = (const __bf16*)src;
    __bf16* __restrict pd = (__bf16*)dst;
    for (size_t i = 0; i < n; i++) {
        pd[i] = pd[i] + ps[i];
    }
}

static __attribute__((target("arch=armv8.6-a"), noinline))
void bf16_sum2_hw(const uint16_t* __restrict a, const uint16_t* __restrict b, uint16_t* __restrict out, size_t n) {
    const __bf16* __restrict pa = (const __bf16*)a;
    const __bf16* __restrict pb = (const __bf16*)b;
    __bf16* __restrict po = (__bf16*)out;
    for (size_t i = 0; i < n; i++) {
        po[i] = pa[i] + pb[i];
    }
}

// Rank order a+b, then +c, then +d, rounding to bf16 after each add, as the two-rank path does per step.
static __attribute__((target("arch=armv8.6-a"), noinline))
void bf16_sum4_hw(const uint16_t* a, const uint16_t* b, const uint16_t* c, const uint16_t* d, uint16_t* out, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t x = vcvt_f32_bf16(vreinterpret_bf16_u16(vld1_u16(a + i)));
        const float32x4_t y = vcvt_f32_bf16(vreinterpret_bf16_u16(vld1_u16(b + i)));
        const float32x4_t z = vcvt_f32_bf16(vreinterpret_bf16_u16(vld1_u16(c + i)));
        const float32x4_t t = vcvt_f32_bf16(vreinterpret_bf16_u16(vld1_u16(d + i)));
        const bfloat16x4_t xy = vcvt_bf16_f32(vaddq_f32(x, y));
        const bfloat16x4_t xyz = vcvt_bf16_f32(vaddq_f32(vcvt_f32_bf16(xy), z));
        vst1_u16(out + i, vreinterpret_u16_bf16(vcvt_bf16_f32(vaddq_f32(vcvt_f32_bf16(xyz), t))));
    }
    for (; i < n; i++) {
        const __bf16 xy = ((const __bf16*)a)[i] + ((const __bf16*)b)[i];
        const __bf16 xyz = xy + ((const __bf16*)c)[i];
        ((__bf16*)out)[i] = xyz + ((const __bf16*)d)[i];
    }
}

__attribute__((noinline))
void ibv_shim_bf16_sum4_sw(const uint16_t* a, const uint16_t* b, const uint16_t* c, const uint16_t* d, uint16_t* out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        const uint16_t xy = f32_to_bf16_sw(bf16_to_f32_sw(a[i]) + bf16_to_f32_sw(b[i]));
        const uint16_t xyz = f32_to_bf16_sw(bf16_to_f32_sw(xy) + bf16_to_f32_sw(c[i]));
        out[i] = f32_to_bf16_sw(bf16_to_f32_sw(xyz) + bf16_to_f32_sw(d[i]));
    }
}

void ibv_shim_bf16_sum4(const uint16_t* a, const uint16_t* b, const uint16_t* c, const uint16_t* d, uint16_t* out, size_t n) {
    if (ibv_shim_has_bf16()) {
        bf16_sum4_hw(a, b, c, d, out, n);
    } else {
        ibv_shim_bf16_sum4_sw(a, b, c, d, out, n);
    }
}

__attribute__((noinline))
void ibv_shim_bf16_sum_inplace_sw(const uint16_t* __restrict src, uint16_t* __restrict dst, size_t n) {
    for (size_t i = 0; i < n; i++) {
        dst[i] = f32_to_bf16_sw(bf16_to_f32_sw(dst[i]) + bf16_to_f32_sw(src[i]));
    }
}

__attribute__((noinline))
void ibv_shim_bf16_sum2_sw(const uint16_t* __restrict a, const uint16_t* __restrict b, uint16_t* __restrict out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = f32_to_bf16_sw(bf16_to_f32_sw(a[i]) + bf16_to_f32_sw(b[i]));
    }
}

void ibv_shim_bf16_sum_inplace(const uint16_t* __restrict src, uint16_t* __restrict dst, size_t n) {
    if (ibv_shim_has_bf16()) {
        bf16_sum_inplace_hw(src, dst, n);
    } else {
        ibv_shim_bf16_sum_inplace_sw(src, dst, n);
    }
}

void ibv_shim_bf16_sum2(const uint16_t* __restrict a, const uint16_t* __restrict b, uint16_t* __restrict out, size_t n) {
    if (ibv_shim_has_bf16()) {
        bf16_sum2_hw(a, b, out, n);
    } else {
        ibv_shim_bf16_sum2_sw(a, b, out, n);
    }
}
