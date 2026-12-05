# rebase_short_kda_queries

## Description

Bailing KDA uses the last accepted recurrent state as the next verification's initial state. The accepted count describes the preceding step and can exceed the current query length. The AscendC recurrent operator in FLA 26.10 rejects that combination. Before its launch, one Triton program per request and payload tile copies the selected state into the first destination and supplies a local count of one. For example, when a previously accepted count of four precedes a one-token query, copy the fourth state into the first slot. The current step still writes its own destinations.

For row `r`, let `a = accepted[r]`, `L = starts[r+1] - starts[r]`, and `b[j] = slots[r,j]`. When `0 < L < a` and the slots are valid, set `state[b[0]] = state[b[a-1]]` and `adjusted[r] = 1`. Other rows keep their original state and count. Empty graph-padding rows perform no copy.

## Parameters

| Parameter | Role | Type and layout |
| --- | --- | --- |
| state | Input and in-place destination | FP32 or BF16, [pages, H, V, K], dense inner payload, possibly padded page stride |
| state_indices | Input | Integer [requests, slots], in previous verification order |
| query_start_loc | Input | Contiguous integer vector of cumulative current query lengths, including the final boundary |
| num_accepted_tokens | Input | Contiguous integer vector of one-based counts from the preceding step |
| adjusted | Returned | Integer vector with the same shape and dtype as the input counts |

## Constraints

All inputs reside on the same device. The scheduler owns and assigns disjoint writable slots per request. This adapter supports up to eight verification positions per request (one base token and up to seven speculative tokens). The cap applies to both layer initialization and the destination-check loop. Native recurrent kernel limits depend on the FLA version. With RC6 at TP8 each rank stores an 8 × 128 × 128 payload per recurrent state, 512 KiB in FP32. This operator allocates only the adjusted count vector. The caller's count vector and slot table remain intact. Graph replay reads all per-request decisions from device tensors. Only the maximum verification width and the copy tile size are compile-time constants.

## Origin and Differences

This adapter was written for Bailing's AscendC integration. It uses typed, strided page addresses and copies only affected rows. It can be removed when the supported FLA recurrent kernel independently indexes the prior acceptance and the current query length. The comparison below directly exercises that boundary. The kernel has no device-specific dispatch. The new-image run covered Atlas A3.

## Test Cases

The test compares output and updated recurrent payloads with an explicit reference that selects the prior state and runs the same recurrent operator. Both comparisons require bitwise-equivalent values. It covers shortened and equal-length queries on padded cache pages.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_bailing_kda.py
```
