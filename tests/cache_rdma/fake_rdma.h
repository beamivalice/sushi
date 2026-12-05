#pragma once
#include <stdint.h>

typedef struct {
    int dropped, unsignaled, wire_errors, length_errors;
    int max_recv, max_send;
    uint64_t max_recv_bytes, requests, credits;
    int contexts, pds, cqs, qps, mrs;
} FakeStats;

const FakeStats *fake_stats(void);
void fake_expect_transfer(uint32_t sender_qpn, const uint8_t tid[16], uint64_t bytes);
void fake_assert_cqs_empty(void);
void fake_drop_next_data(void);
