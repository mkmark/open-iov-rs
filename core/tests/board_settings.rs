//! Settings of the whole board must not be reachable from a guest.

use vgpu_core::rpc_med::{CtrlLocalAction, classify_ctrl_local};

#[test]
fn board_settings_are_refused() {
    // Clock offsets, clock lock, fan speed, power limit
    for cmd in [0x2080_d031u32, 0x2080_a801, 0x2080_c531, 0x2080_e61e] {
        assert_eq!(classify_ctrl_local(cmd), CtrlLocalAction::BoardSettingNotSupported);
    }
    // Reading the clock offsets stays allowed
    assert_eq!(classify_ctrl_local(0x2080_9030), CtrlLocalAction::Forward);
}
