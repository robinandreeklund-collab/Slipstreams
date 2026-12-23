#pragma once

#ifdef __CUDACC__
#define M5_STATE_HD __host__ __device__
#else
#define M5_STATE_HD
#endif

// Keep all positions through eight. For a sixteen-position verifier retain
// the checkpoint after twelve as well, so only 9..11 and 13..15 need up to
// three exact recurrence steps during rollback. The final state is already
// live and need not be stored as another checkpoint.
M5_STATE_HD constexpr int m5_state_snap_count(int capacity, bool compact) {
    return !compact || capacity <= 8 ? capacity : 8 + (capacity - 1 - 8) / 4;
}

M5_STATE_HD constexpr int m5_state_snap_index(int accepted, int capacity, bool compact) {
    if (!compact || capacity <= 8 || accepted <= 8) return accepted - 1;
    if (accepted < capacity && accepted % 4 == 0) return 8 + (accepted - 12) / 4;
    return -1;
}

M5_STATE_HD constexpr int m5_state_snap_base(int accepted, bool compact) {
    return !compact || accepted <= 8 ? accepted : accepted / 4 * 4;
}

static_assert(m5_state_snap_count(16, true) == 9, "nine compact checkpoints");
static_assert(m5_state_snap_index(12, 16, true) == 8, "the ninth checkpoint is after position twelve");
static_assert(m5_state_snap_base(15, true) == 12, "replay three positions");

#undef M5_STATE_HD
