// Local extension to NanoCockpit. No control/inference messages are generated.
// Request:  "CS01", uint64 host monotonic token (12 bytes, little endian).
// Response: magic, token, GAP RX us, GAP TX-queue us, integration us, period us.
// CPX TEST is unused by the standard NanoCockpit streamer application.
#include "clock_sync.h"
#include "config.h"
#include "coroutine.h"
#include "time.h"
#include <string.h>
#include <pmsis.h>

typedef struct __attribute__((packed)) {
    char magic[4];
    uint64_t token;
} clock_request_t;

typedef struct __attribute__((packed)) {
    char magic[4];
    uint64_t token;
    uint32_t receive_us;
    uint32_t send_us;
    uint32_t integration_us;
    uint32_t period_us;
} clock_reply_t;

static cpx_t *clock_cpx;
static cpx_send_req_t *clock_send;
static bool clock_busy;
static pi_task_t clock_completed;

static void clock_sync_sent(void *arg) {
    (void)arg;
    clock_busy = false;
}

CO_FN_BEGIN(clock_sync_received, cpx_receive_req_t *, req)
{
    static uint32_t received_us;
    static clock_reply_t *reply;
    received_us = time_get_us();
    if (clock_busy || req->header->source != CPX_T_WIFI_HOST || req->payload_length != sizeof(clock_request_t)
        || memcmp(req->payload,"CS01",4) != 0) break;
    reply = (clock_reply_t *)clock_send->payload;
    memcpy(reply->magic,"CS01",4);
    memcpy(&reply->token, req->payload+4, sizeof(reply->token));
    reply->receive_us = received_us;
    reply->integration_us = (uint32_t)(HIMAX_INTEGRATION_MS * 1000.0f);
    reply->period_us = (uint32_t)(1000000.0f / HIMAX_FRAME_RATE);
    cpx_send_req_set_head_length(clock_send,sizeof(clock_reply_t));
    reply->send_us = time_get_us();
    // SPI cannot transmit until the receive callback returns and rearms RX.
    // Keep the reply buffer owned until the asynchronous send completes.
    clock_busy = true;
    cpx_send_async(clock_cpx,clock_send,pi_task_callback(&clock_completed,clock_sync_sent,NULL));
}
CO_FN_END()

void clock_sync_init(cpx_t *cpx) {
    clock_cpx = cpx;
    clock_send = cpx_send_req_alloc(sizeof(clock_reply_t));
    clock_send->header = CPX_HEADER_INIT(CPX_T_WIFI_HOST,CPX_F_TEST);
    cpx_register_rx_callback(cpx,CPX_F_TEST,clock_sync_received,NULL);
}
