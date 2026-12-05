#include "fake_rdma.h"

#include <assert.h>
#include <errno.h>
#include <infiniband/verbs.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#undef ibv_query_port
#undef ibv_reg_mr

enum { queue_depth = 4, chunk_bytes = 512 * 1024 };

typedef struct {
    struct ibv_cq cq;
    struct ibv_wc entries[32];
    unsigned head, count;
} CompletionQueue;

typedef struct {
    uint64_t id;
    struct ibv_sge sge;
} Receive;

typedef struct Peer {
    struct ibv_qp qp;
    uint32_t destination, max_send, max_recv;
    unsigned head, receives, sends;
    uint64_t posted_bytes;
    Receive queue[queue_depth];
    struct Peer *next;
} Peer;

typedef struct Region {
    struct ibv_mr mr;
    struct Region *next;
} Region;

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static Peer *peers;
static Region *regions;
static FakeStats stats;
static uint32_t next_qpn = 1, next_key = 1;
static uint32_t sender;
static uint8_t transfer_id[16];
static uint64_t transfer_bytes;
static int drop_data;
static int fail_next_dereg_mr;
static struct ibv_mr *retained_mr;
static uint64_t recvs_posted, credits_granted;

const FakeStats *fake_stats(void) { return &stats; }

void fake_fail_next_dereg_mr(void) { fail_next_dereg_mr = 1; }

void *fake_retained_mr_addr(size_t *len_out) {
    if (!retained_mr) return NULL;
    if (len_out) *len_out = retained_mr->length;
    return retained_mr->addr;
}

void fake_release_retained_mr(void) {
    if (!retained_mr) return;
    struct ibv_mr *mr = retained_mr;
    void *addr = mr->addr;
    retained_mr = NULL;
    assert(ibv_dereg_mr(mr) == 0);
    free(addr);
}

void fake_expect_transfer(uint32_t sender_qpn, const uint8_t tid[16], uint64_t bytes) {
    recvs_posted = credits_granted = 0;
    sender = sender_qpn;
    memcpy(transfer_id, tid, sizeof transfer_id);
    transfer_bytes = bytes;
}

void fake_assert_cqs_empty(void) {
    for (Peer *p = peers; p; p = p->next) {
        assert(((CompletionQueue *)p->qp.recv_cq)->count == 0);
        assert(((CompletionQueue *)p->qp.send_cq)->count == 0);
    }
}

void fake_drop_next_data(void) { drop_data = 1; }

static struct ibv_device device = {.name = "rdma_en2"};
static struct ibv_device *devices[] = {&device, NULL};

struct ibv_device **ibv_get_device_list(int *n) {
    if (n)
        *n = 1;
    return devices;
}
void ibv_free_device_list(struct ibv_device **list) { assert(list == devices); }
const char *ibv_get_device_name(struct ibv_device *dev) { return dev->name; }

static Peer *find_peer(uint32_t qpn) {
    for (Peer *peer = peers; peer; peer = peer->next)
        if (peer->qp.qp_num == qpn)
            return peer;
    return NULL;
}

static int registered(struct ibv_pd *pd, const struct ibv_sge *sge) {
    for (Region *region = regions; region; region = region->next) {
        struct ibv_mr *mr = &region->mr;
        if (pd != mr->pd || sge->lkey != mr->lkey || sge->addr < (uintptr_t)mr->addr)
            continue;
        uint64_t offset = sge->addr - (uintptr_t)mr->addr;
        return offset <= mr->length && sge->length <= mr->length - offset;
    }
    return 0;
}

static void complete(struct ibv_cq *cq, struct ibv_wc wc) {
    CompletionQueue *queue = (CompletionQueue *)cq;
    assert(queue->count < 32 && queue->count < (unsigned)cq->cqe);
    queue->entries[(queue->head + queue->count++) % 32] = wc;
}

static int poll(struct ibv_cq *cq, int max, struct ibv_wc *out) {
    CompletionQueue *queue = (CompletionQueue *)cq;
    pthread_mutex_lock(&lock);
    int n = 0;
    while (n < max && queue->count) {
        out[n] = queue->entries[queue->head];
        queue->head = (queue->head + 1) % 32;
        --queue->count;
        if (out[n].opcode == IBV_WC_SEND) {
            Peer *peer = find_peer(out[n].qp_num);
            assert(peer && peer->sends > 0);
            --peer->sends;
        }
        ++n;
    }
    pthread_mutex_unlock(&lock);
    return n;
}

static int post_receive(struct ibv_qp *qp, struct ibv_recv_wr *wr, struct ibv_recv_wr **bad) {
    (void)bad;
    Peer *peer = (Peer *)qp;
    pthread_mutex_lock(&lock);
    assert(qp->state == IBV_QPS_RTR || qp->state == IBV_QPS_RTS);
    assert(wr->num_sge == 1 && registered(qp->pd, wr->sg_list));
    assert(peer->receives < peer->max_recv && peer->receives < queue_depth);
    peer->queue[(peer->head + peer->receives++) % queue_depth] = (Receive){wr->wr_id, *wr->sg_list};
    if (qp->qp_num != sender)
        ++recvs_posted;
    peer->posted_bytes += wr->sg_list->length;
    if (peer->receives > (unsigned)stats.max_recv)
        stats.max_recv = peer->receives;
    if (peer->posted_bytes > stats.max_recv_bytes)
        stats.max_recv_bytes = peer->posted_bytes;
    pthread_mutex_unlock(&lock);
    return 0;
}

// Independent uc_ring_v1 field offsets and values from the serving-side wire contract.
static void check_control(const struct ibv_sge *sge, uint32_t posted) {
    if (sge->length != 64) {
        ++stats.wire_errors;
        return;
    }
    const uint8_t *p = (const uint8_t *)(uintptr_t)sge->addr;
    uint32_t magic, kind, chunk, credits;
    uint64_t total;
    memcpy(&magic, p, 4);
    memcpy(&kind, p + 4, 4);
    memcpy(&total, p + 24, 8);
    memcpy(&chunk, p + 32, 4);
    memcpy(&credits, p + 36, 4);
    credits_granted += credits;
    assert(credits_granted <= recvs_posted);
    int valid =
        magic == 0x4D535652 && memcmp(transfer_id, p + 8, 16) == 0 && credits > 0 && credits <= posted;
    if (kind == 1) {
        ++stats.requests;
        valid = valid && chunk == chunk_bytes && total == transfer_bytes;
    } else if (kind == 2) {
        ++stats.credits;
    } else
        valid = 0;
    if (!valid)
        ++stats.wire_errors;
}

static int post_send(struct ibv_qp *qp, struct ibv_send_wr *wr, struct ibv_send_wr **bad) {
    (void)bad;
    Peer *self = (Peer *)qp;
    pthread_mutex_lock(&lock);
    assert(qp->state == IBV_QPS_RTS && wr->opcode == IBV_WR_SEND);
    assert(self->sends < self->max_send && self->sends < queue_depth);
    assert(wr->num_sge == 1 && registered(qp->pd, wr->sg_list));
    Peer *peer = find_peer(self->destination);
    assert(peer && peer->destination == qp->qp_num && peer->qp.state == IBV_QPS_RTS);
    if (qp->qp_num != sender)
        check_control(wr->sg_list, self->receives);
    if (drop_data && qp->qp_num == sender) {
        ++stats.dropped;
        drop_data = 0;
    } else {
        assert(peer->receives > 0);
        Receive r = peer->queue[peer->head];
        peer->head = (peer->head + 1) % queue_depth;
        --peer->receives;
        peer->posted_bytes -= r.sge.length;
        struct ibv_wc wc = {.opcode = IBV_WC_RECV, .wr_id = r.id, .qp_num = peer->qp.qp_num};
        if (r.sge.length != wr->sg_list->length) {
            wc.status = IBV_WC_LOC_LEN_ERR;
            ++stats.length_errors;
        } else {
            memcpy((void *)(uintptr_t)r.sge.addr, (void *)(uintptr_t)wr->sg_list->addr, r.sge.length);
            wc.byte_len = r.sge.length;
        }
        complete(peer->qp.recv_cq, wc);
    }
    if (wr->send_flags & IBV_SEND_SIGNALED) {
        ++self->sends;
        if (self->sends > (unsigned)stats.max_send)
            stats.max_send = self->sends;
        complete(qp->send_cq,
                 (struct ibv_wc){.opcode = IBV_WC_SEND, .wr_id = wr->wr_id, .qp_num = qp->qp_num});
    } else
        ++stats.unsignaled;
    pthread_mutex_unlock(&lock);
    return 0;
}
struct ibv_context *ibv_open_device(struct ibv_device *d) {
    struct ibv_context *c = calloc(1, sizeof *c);
    c->device = d;
    c->ops.poll_cq = poll;
    c->ops.post_send = post_send;
    c->ops.post_recv = post_receive;
    stats.contexts++;
    return c;
}
int ibv_close_device(struct ibv_context *c) {
    stats.contexts--;
    free(c);
    return 0;
}
struct ibv_pd *ibv_alloc_pd(struct ibv_context *c) {
    struct ibv_pd *p = calloc(1, sizeof *p);
    p->context = c;
    stats.pds++;
    return p;
}
int ibv_dealloc_pd(struct ibv_pd *p) {
    stats.pds--;
    free(p);
    return 0;
}
struct ibv_cq *ibv_create_cq(struct ibv_context *c, int cqe, void *x, struct ibv_comp_channel *ch, int v) {
    (void)x;
    (void)ch;
    (void)v;
    CompletionQueue *cq = calloc(1, sizeof *cq);
    cq->cq.context = c;
    cq->cq.cqe = cqe;
    stats.cqs++;
    return &cq->cq;
}
int ibv_destroy_cq(struct ibv_cq *c) {
    stats.cqs--;
    free(c);
    return 0;
}

struct ibv_qp *ibv_create_qp(struct ibv_pd *pd, struct ibv_qp_init_attr *init) {
    assert(init->qp_type == IBV_QPT_UC && init->cap.max_send_sge == 1 && init->cap.max_recv_sge == 1);
    Peer *peer = calloc(1, sizeof *peer);
    peer->qp = (struct ibv_qp){.context = pd->context,
                               .pd = pd,
                               .send_cq = init->send_cq,
                               .recv_cq = init->recv_cq,
                               .qp_type = IBV_QPT_UC,
                               .state = IBV_QPS_RESET,
                               .qp_num = next_qpn++};
    peer->max_send = init->cap.max_send_wr;
    peer->max_recv = init->cap.max_recv_wr;
    peer->next = peers;
    peers = peer;
    ++stats.qps;
    return &peer->qp;
}

int ibv_destroy_qp(struct ibv_qp *qp) {
    Peer **p = &peers;
    while (*p && &(*p)->qp != qp)
        p = &(*p)->next;
    assert(*p);
    *p = (*p)->next;
    --stats.qps;
    free(qp);
    return 0;
}

int ibv_modify_qp(struct ibv_qp *qp, struct ibv_qp_attr *a, int mask) {
    assert(mask & IBV_QP_STATE);
    assert((qp->state == IBV_QPS_RESET && a->qp_state == IBV_QPS_INIT) ||
           (qp->state == IBV_QPS_INIT && a->qp_state == IBV_QPS_RTR) ||
           (qp->state == IBV_QPS_RTR && a->qp_state == IBV_QPS_RTS));
    if (a->qp_state == IBV_QPS_RTR) {
        assert((mask & IBV_QP_DEST_QPN) && a->ah_attr.grh.sgid_index == 1);
        ((Peer *)qp)->destination = a->dest_qp_num;
    }
    qp->state = a->qp_state;
    return 0;
}
int ibv_query_qp(struct ibv_qp *qp, struct ibv_qp_attr *a, int mask, struct ibv_qp_init_attr *ia) {
    (void)mask;
    (void)ia;
    a->qp_state = qp->state;
    return 0;
}
int ibv_query_port(struct ibv_context *c, uint8_t port, struct _compat_ibv_port_attr *pa) {
    (void)c;
    (void)port;
    struct ibv_port_attr *p = (struct ibv_port_attr *)pa;
    p->state = IBV_PORT_ACTIVE;
    p->gid_tbl_len = 4;
    p->lid = 0;
    p->active_mtu = IBV_MTU_4096;
    p->max_mtu = IBV_MTU_4096;
    return 0;
}
int ibv_query_gid(struct ibv_context *c, uint8_t port, int idx, union ibv_gid *gid) {
    (void)c;
    (void)port;
    memset(gid, 0, sizeof *gid);
    if (idx > 1)
        return -1;
    gid->raw[10] = 0xff;
    gid->raw[11] = 0xff; /* slot 0: ::ffff:0.0.0.0 (unconfigured) */
    if (idx == 1) {
        gid->raw[12] = 192;
        gid->raw[13] = 0;
        gid->raw[14] = 2;
        gid->raw[15] = 9;
    }
    return 0;
}
struct ibv_mr *ibv_reg_mr(struct ibv_pd *pd, void *addr, size_t len, int access) {
    assert(access == IBV_ACCESS_LOCAL_WRITE);
    Region *region = calloc(1, sizeof *region);
    region->mr =
        (struct ibv_mr){.context = pd->context, .pd = pd, .addr = addr, .length = len, .lkey = next_key++};
    region->next = regions;
    regions = region;
    ++stats.mrs;
    return &region->mr;
}

int ibv_dereg_mr(struct ibv_mr *mr) {
    if (fail_next_dereg_mr) {
        fail_next_dereg_mr = 0;
        retained_mr = mr;
        if (mr->addr && mr->length >= 16) {
            memcpy(mr->addr, "DMA_PINNED_ALIVE", 16);
        }
        return EBUSY;
    }
    Region **r = &regions;
    while (*r && &(*r)->mr != mr)
        r = &(*r)->next;
    assert(*r);
    *r = (*r)->next;
    --stats.mrs;
    free(mr);
    return 0;
}
