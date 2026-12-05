#include "fake_rdma.h"
#include "ibv_shim.h"
#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { chunk = 512 * 1024 };
typedef struct {
    MsvRdmaQp *sender, *receiver;
    uint32_t sender_qpn;
} Link;

static Link connect_pair(MsvRdmaDev *source, MsvRdmaDev *destination) {
    char err[256] = {0};
    MsvRdmaEndpoint s, r;
    Link link;
    link.sender = msv_rdma_qp_create(source, 0x111111, 1, &s, err, sizeof err);
    link.receiver = msv_rdma_qp_create(destination, 0x222222, 0, &r, err, sizeof err);
    assert(link.sender && link.receiver);
    assert(s.gid_index == 1 && s.gid[12] == 192 && s.gid[15] == 9);
    assert(msv_rdma_qp_connect(link.receiver, s.gid, s.qpn, s.psn, s.lid, err, sizeof err) == 0);
    assert(msv_rdma_qp_connect(link.sender, r.gid, r.qpn, r.psn, r.lid, err, sizeof err) == 0);
    link.sender_qpn = s.qpn;
    return link;
}

static void disconnect(Link pair) {
    msv_rdma_qp_destroy(pair.sender);
    msv_rdma_qp_destroy(pair.receiver);
}

typedef struct {
    MsvRdmaQp *qp;
    uint8_t *src;
    size_t bytes;
    uint8_t id[16];
    uint64_t timeout;
    int rc;
    char error[256];
} Send;

static void *serve(void *arg) {
    Send *s = arg;
    s->rc = msv_rdma_serve_offer(s->qp, s->src, s->bytes, s->id, NULL, s->timeout, s->error, sizeof s->error);
    return NULL;
}

typedef enum { clean, wrong_id, data_loss } Scenario;

static void transfer(Link link, size_t bytes, Scenario scenario) {
    Send s = {.qp = link.sender, .bytes = bytes, .timeout = scenario == wrong_id ? 50 : 1500};
    uint8_t *dst = malloc(bytes);
    s.src = malloc(bytes);
    assert(dst && s.src);
    for (size_t i = 0; i < bytes; ++i)
        s.src[i] = (uint8_t)((i * 13 + i / chunk) % 251);
    memset(dst, 0xfa, bytes);
    uint8_t id[16];
    for (size_t i = 0; i < sizeof id; i++)
        id[i] = s.id[i] = (uint8_t)(i + bytes);
    if (scenario == wrong_id)
        id[15] ^= 0x80;
    if (scenario == data_loss)
        fake_drop_next_data();
    fake_expect_transfer(link.sender_qpn, id, bytes);

    pthread_t worker;
    assert(pthread_create(&worker, NULL, serve, &s) == 0);
    char err[256] = {0};
    uint64_t timeout = scenario == clean ? 1500 : 50;
    int rc = msv_rdma_pull_offer(link.receiver, dst, bytes, id, NULL, timeout, err, sizeof err);
    assert(pthread_join(worker, NULL) == 0);
    if (scenario == clean && (rc || s.rc || memcmp(dst, s.src, bytes))) {
        fprintf(stderr, "transfer of %zu bytes failed: serve %d (%s), pull %d (%s)\n", bytes, s.rc, s.error,
                rc, err);
        abort();
    }
    if (scenario == clean)
        fake_assert_cqs_empty();
    if (scenario == wrong_id)
        assert(rc == -1 && s.rc == 1);
    if (scenario == data_loss)
        assert(rc < 0 && fake_stats()->dropped == 1);
    free(s.src);
    free(dst);
}

int main(void) {
    alarm(15);
    assert(msv_rdma_available());
    char names[2][64], err[256] = {0};
    assert(msv_rdma_list_devices(names, 2) == 1 && strcmp(names[0], "rdma_en2") == 0);
    MsvRdmaDev *source = msv_rdma_dev_open(names[0], err, sizeof err);
    MsvRdmaDev *destination = msv_rdma_dev_open(names[0], err, sizeof err);
    assert(source && destination);
    Link pair = connect_pair(source, destination);
    uint8_t byte = 0, id[16] = {0};
    volatile int cancelled = 1;
    assert(msv_rdma_serve_offer(pair.sender, &byte, 1, id, &cancelled, 0, err, sizeof err) == 1);
    assert(msv_rdma_serve_offer(pair.sender, &byte, 1, id, NULL, 10, err, sizeof err) == 1);

    size_t sizes[] = {1, chunk - 1, chunk, chunk + 1, 4 * chunk, 17 * chunk + 33};
    for (size_t i = 0; i < sizeof sizes / sizeof sizes[0]; ++i)
        transfer(pair, sizes[i], clean);
    const FakeStats *stats = fake_stats();
    assert(stats->requests >= sizeof sizes / sizeof sizes[0] && stats->credits > 0);
    assert(stats->max_recv == 4 && stats->max_recv_bytes == 4 * chunk && stats->max_send <= 4);
    assert(!stats->unsignaled && !stats->length_errors && !stats->wire_errors && !stats->dropped);

    transfer(pair, 32, wrong_id);
    disconnect(pair);
    pair = connect_pair(source, destination);
    transfer(pair, 2 * chunk + 17, data_loss);
    disconnect(pair);
    msv_rdma_dev_close(destination);
    msv_rdma_dev_close(source);
    assert(!stats->contexts && !stats->pds && !stats->cqs && !stats->qps && !stats->mrs);
    return 0;
}
