#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ibv_device ibv_shim_device;
typedef struct ibv_context ibv_shim_context;
typedef struct ibv_pd ibv_shim_pd;
typedef struct ibv_cq ibv_shim_cq;
typedef struct ibv_qp ibv_shim_qp;
typedef struct ibv_mr ibv_shim_mr;

typedef struct {
    uint8_t raw[16];
} ibv_shim_gid;

typedef struct {
    int32_t lid;
    uint32_t qpn;
    uint32_t psn;
    ibv_shim_gid gid;
    uint8_t sgid_index;
    uint8_t _pad[3];
} ibv_shim_dest;

typedef struct {
    uint64_t wr_id;
    int32_t status;
    uint32_t opcode;
    uint32_t byte_len;
    uint32_t qp_num;
} ibv_shim_wc;

typedef struct {
    void* addr;
    size_t len;
    uint32_t lkey;
    uint32_t rkey;
} ibv_shim_mr_info;

// Init / availability (loads "librdma.dylib" + 17 symbols once via pthread_once).
int ibv_shim_init(void);
int ibv_shim_available(void);

// Device discovery & lifecycle.
ibv_shim_device** ibv_shim_get_device_list(int* num_devices);
void ibv_shim_free_device_list(ibv_shim_device** list);
const char* ibv_shim_get_device_name(ibv_shim_device* dev);
ibv_shim_context* ibv_shim_open_device(ibv_shim_device* dev);
int ibv_shim_close_device(ibv_shim_context* ctx);

// PD / CQ / QP / MR.
ibv_shim_pd* ibv_shim_alloc_pd(ibv_shim_context* ctx);
int ibv_shim_dealloc_pd(ibv_shim_pd* pd);
ibv_shim_cq* ibv_shim_create_cq(ibv_shim_context* ctx, int cqe);
int ibv_shim_destroy_cq(ibv_shim_cq* cq);
ibv_shim_qp* ibv_shim_create_qp(ibv_shim_context* ctx, ibv_shim_pd* pd, ibv_shim_cq* cq, uint32_t max_send_wr, uint32_t max_recv_wr);
int ibv_shim_destroy_qp(ibv_shim_qp* qp);

ibv_shim_mr* ibv_shim_reg_mr(ibv_shim_pd* pd, void* addr, size_t len, ibv_shim_mr_info* out_info);
int ibv_shim_dereg_mr(ibv_shim_mr* mr);

// Port/GID query + QP state transitions (INIT -> RTR -> RTS) + error check.
int ibv_shim_query_dest(ibv_shim_context* ctx, ibv_shim_qp* qp, uint8_t port_num, uint32_t psn, ibv_shim_dest* out);
int ibv_shim_qp_init(ibv_shim_qp* qp, uint8_t port_num);
int ibv_shim_qp_rtr(ibv_shim_qp* qp, const ibv_shim_dest* dst, uint8_t port_num, uint8_t sgid_index);
int ibv_shim_qp_rts(ibv_shim_qp* qp, uint32_t sq_psn);
int ibv_shim_qp_in_error(ibv_shim_qp* qp);

// Non-inline wrappers around verbs inline ops (ibv_post_send, ibv_post_recv, ibv_poll_cq).
int ibv_shim_post_send(ibv_shim_qp* qp, uint64_t wr_id, uint64_t addr, uint32_t length, uint32_t lkey);
int ibv_shim_post_recv(ibv_shim_qp* qp, uint64_t wr_id, uint64_t addr, uint32_t length, uint32_t lkey);
int ibv_shim_poll_cq(ibv_shim_cq* cq, int num_entries, ibv_shim_wc* out_wcs);

// Bfloat16 reductions: runtime-dispatched to ARMv8.6-A FEAT_BF16 when present, else software fallback.
void ibv_shim_bf16_sum_inplace(const uint16_t* __restrict src, uint16_t* __restrict dst, size_t n);
void ibv_shim_bf16_sum2(const uint16_t* __restrict a, const uint16_t* __restrict b, uint16_t* __restrict out, size_t n);
void ibv_shim_bf16_sum_inplace_sw(const uint16_t* __restrict src, uint16_t* __restrict dst, size_t n);
void ibv_shim_bf16_sum2_sw(const uint16_t* __restrict a, const uint16_t* __restrict b, uint16_t* __restrict out, size_t n);
// Four-rank sum in rank order, rounded to bf16 after each add.
void ibv_shim_bf16_sum4(const uint16_t* a, const uint16_t* b, const uint16_t* c, const uint16_t* d, uint16_t* out, size_t n);
void ibv_shim_bf16_sum4_sw(const uint16_t* a, const uint16_t* b, const uint16_t* c, const uint16_t* d, uint16_t* out, size_t n);

typedef struct MsvRdmaDev MsvRdmaDev;
typedef struct MsvRdmaQp MsvRdmaQp;

typedef struct {
    uint8_t gid[16];
    uint32_t qpn;
    uint32_t psn;
    uint16_t lid;
    uint8_t gid_index;
    uint8_t active_mtu;
} MsvRdmaEndpoint;

/* Returns 1 if librdma.dylib is loaded and at least one RDMA device exists. */
int msv_rdma_available(void);
size_t msv_rdma_ring_bytes(void);

/* Copies up to `cap` available RDMA device names (NUL-terminated, < 64 bytes each)
 * into `out` and returns the number of names written. */
int msv_rdma_list_devices(char out[][64], size_t cap);

/* Open RDMA device by name (e.g. "rdma_en2"), allocate PD, locate IPv4-mapped GID. */
MsvRdmaDev *msv_rdma_dev_open(const char *dev_name, char *err_buf, size_t err_cap);
void msv_rdma_dev_close(MsvRdmaDev *dev);

/* Allocate IBV_QPT_UC QP + CQ + pre-registered staging ring MR, and
 * transition RESET -> INIT.
 * is_sender: 0 = recv (dst/puller), 1 = send (src/offerer). */
MsvRdmaQp *msv_rdma_qp_create(
    MsvRdmaDev *dev,
    uint32_t psn,
    int is_sender,
    MsvRdmaEndpoint *local_out,
    char *err_buf,
    size_t err_cap
);

/* Transition IBV_QPT_UC QP from INIT -> RTR -> RTS targeting peer endpoint.
 * For sender QPs, also pre-posts control RECV buffers for incoming REQ/CREDIT doorbells.
 * Returns 0 on success. */
int msv_rdma_qp_connect(
    MsvRdmaQp *qp,
    const uint8_t peer_gid[16],
    uint32_t peer_qpn,
    uint32_t peer_psn,
    uint16_t peer_lid,
    char *err_buf,
    size_t err_cap
);

/* Destroy UC QP, its CQ, and its pre-registered staging ring MR. */
void msv_rdma_qp_destroy(MsvRdmaQp *qp);

/* Sender side (runs on src for a pinned offer):
 * Waits on the sender QP for a matching REQ(tid_16) doorbell from dst, then streams
 * `len` bytes from `src_buf` over credit-paced IBV_QPT_UC IBV_WR_SEND using the QP's
 * pre-registered staging ring (zero per-transfer ibv_reg_mr).
 * Polls `*stop_flag` while waiting and streaming so DELETE/quiesce can cancel cleanly.
 * `timeout_ms` is a relative timeout measured on CLOCK_MONOTONIC inside this call (0 = none).
 * Returns:
 *   0  on complete transfer,
 *   1  if cancelled/expired via *stop_flag or timeout before transfer started,
 *  -1  if cancelled/timed out mid-transfer (caller should reset QP),
 *  -2  on verbs/WC error (caller should reset QP). */
int msv_rdma_serve_offer(
    MsvRdmaQp *qp,
    const void *src_buf,
    uint64_t len,
    const uint8_t tid_16[16],
    volatile int *stop_flag,
    uint64_t timeout_ms,
    char *err_buf,
    size_t err_cap
);

/* Receiver side (runs on dst inside POST /v1/cache/rdma/pull):
 * Posts credit-bounded IBV_WR_RECV chunks (<= 2 MiB inflight, staying below macOS TB5's
 * 4 MiB posted-recv limit), sends REQ(tid_16) over the UC QP, refills RECVs + sends
 * CREDIT doorbells, and copies all `len` bytes into `dst_buf`.
 * Polls `*stop_flag` (optional) so quiesce/shutdown can abort cleanly without UAF.
 * `timeout_ms` is a relative timeout measured on CLOCK_MONOTONIC inside this call (0 = none).
 * Returns:
 *   0  on complete transfer,
 *  -1  on timeout or cancellation (caller should reset QP),
 *  -2  on verbs/WC/protocol error (caller should reset QP). */
int msv_rdma_pull_offer(
    MsvRdmaQp *qp,
    void *dst_buf,
    uint64_t len,
    const uint8_t tid_16[16],
    volatile int *stop_flag,
    uint64_t timeout_ms,
    char *err_buf,
    size_t err_cap
);

#ifdef __cplusplus
}
#endif
