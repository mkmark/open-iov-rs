//! R620 guest codec: framing, GMCAPI static info, and payload translation.
#![allow(
    missing_docs,
    clippy::unwrap_used,
    clippy::panic,
    clippy::many_single_char_names,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation
)]

use vgpu_hw::r620::{
    ARGS_LEN, GMCAPI_GSP_INIT, MAX_PAYLOAD, RecordKind, RequestAction, decode_record, encode_gmcapi_reply,
    encode_rpc, encode_tx_header, is_r620_args, parse_args, request_len, translate_reply,
    translate_request,
};

const CONTROL: u32 = 76;
const ALLOC: u32 = 103;
const ALLOC_MEMORY: u32 = 4;

fn put32(b: &mut [u8], off: usize, v: u32) {
    b[off..off + 4].copy_from_slice(&v.to_le_bytes());
}
fn put64(b: &mut [u8], off: usize, v: u64) {
    b[off..off + 8].copy_from_slice(&v.to_le_bytes());
}
fn put16(b: &mut [u8], off: usize, v: u16) {
    b[off..off + 2].copy_from_slice(&v.to_le_bytes());
}
fn get16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes(b[off..off + 2].try_into().unwrap())
}
fn get32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}
fn get64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

fn args() -> Vec<u8> {
    let mut a = vec![0u8; ARGS_LEN];
    a[..4].copy_from_slice(b"GSP ");
    put64(&mut a, 24, 0x1234_5000);
    put64(&mut a, 32, 0x1000);
    put64(&mut a, 40, 0x41000);
    put32(&mut a, 48, 0x18);
    put32(&mut a, 52, 4096);
    put32(&mut a, 56, 65536);
    put32(&mut a, 68, 193);
    a
}

/// A control request of an R620 guest.
fn control(cmd: u32, params: usize) -> Vec<u8> {
    let mut g = vec![0u8; 40 + params];
    put32(&mut g, 0, 0xc1d0_0001);
    put32(&mut g, 4, 0xcaf0_0002);
    put32(&mut g, 8, cmd);
    put32(&mut g, 16, u32::try_from(params).unwrap());
    put32(&mut g, 24, 7);
    g
}

/// Sends a control through the translation; `fw` fills the 570 params.
fn round_trip(g: &mut [u8], fw_params: usize, fw: impl Fn(&mut [u8])) -> Vec<u8> {
    let mut legacy = vec![0xaau8; 65536];
    let action = translate_request(CONTROL, g, &mut legacy).unwrap();
    assert_eq!(action, RequestAction::Forward { len: 24 + fw_params });
    assert_eq!(get32(&legacy, 16) as usize, fw_params);
    legacy.truncate(24 + fw_params);
    fw(&mut legacy[24..]);
    let mut out = vec![0x55u8; 1 << 20];
    let n = translate_reply(CONTROL, g, &legacy, &mut out).unwrap();
    assert_eq!(n, g.len());
    out.truncate(n);
    assert_eq!(&out[..12], &g[..12]);
    assert_eq!(get32(&out, 16), get32(g, 16));
    assert_eq!(get32(&out, 24), 0);
    out
}

#[test]
fn args_block() {
    let a = args();
    let q = parse_args(&a).unwrap();
    assert_eq!((q.shared_mem_pa, q.cmd_queue_off), (0x1234_5000, 0x1000));
    assert_eq!((q.stat_queue_off, q.pte_count), (0x41000, 193));

    let mut old = a.clone();
    put32(&mut old, 0, 0);
    assert!(!is_r620_args(&old) && parse_args(&old).is_none());
    let mut enc = a.clone();
    enc[16] = 1;
    assert!(is_r620_args(&enc) && parse_args(&enc).is_none());
    assert!(parse_args(&a[..71]).is_none());
}

#[test]
fn tx_header() {
    let h = encode_tx_header(0x80000, 0x1000).unwrap();
    assert_eq!((get16(&h, 0), get16(&h, 2)), (2, 0));
    assert_eq!((get32(&h, 4), get32(&h, 8)), (0x80000, 4096));
    assert_eq!((get32(&h, 12), get32(&h, 16)), (127, 0x1000));
    assert!(encode_tx_header(0x1000, 0x1000).is_none());
    assert!(encode_tx_header(0, 0x1000).is_none());
}

#[test]
fn rpc_record_round_trip() {
    let mut b = vec![0xffu8; 65536];
    let n = encode_rpc(76, 0, 9, &[3; 5000], &mut b).unwrap();
    assert_eq!(n, 8192);
    assert!(b[0x38 + 5000..n].iter().all(|&x| x == 0));
    let r = decode_record(&b[..4096]).unwrap();
    assert_eq!((r.kind, r.elem_count, r.function), (RecordKind::Rpc, 2, 76));
    assert_eq!((r.rpc_seq, r.payload_off, r.payload_len), (9, 0x38, 5000));

    assert_eq!(encode_rpc(76, 0, 9, &vec![0; MAX_PAYLOAD], &mut b), Some(65536));
    assert_eq!(encode_rpc(76, 0, 9, &vec![0; MAX_PAYLOAD + 1], &mut b), None);
}

#[test]
fn bad_records_are_refused() {
    let mut b = vec![0u8; 65536];
    encode_rpc(76, 0, 9, &[0; 64], &mut b).unwrap();
    for (off, v) in [
        (0usize, 0u32),    // magic
        (4, 0x18),         // total shorter than the body
        (4, 65537),        // total too long
        (0xc, 0),          // message type
        (0x10, 31),        // body shorter than the VRPC header
        (0x1c, 0),         // signature
        (0x20, 97),        // RPC longer than the body
        (0x20, 31),        // RPC shorter than its header
    ] {
        let mut c = b.clone();
        put32(&mut c, off, v);
        assert!(decode_record(&c[..4096]).is_none(), "{off:#x}");
    }
    assert!(decode_record(&b[..0x20]).is_none());
}

/// The guest gives the length of the alloc header only.
#[test]
fn alloc_record_includes_params() {
    let mut b = vec![0u8; 4096];
    let mut p = [0u8; 32];
    put32(&mut p, 20, 376);
    encode_rpc(ALLOC, 0, 1, &p, &mut b).unwrap();
    assert_eq!(decode_record(&b).unwrap().payload_len, 408);
    // Params that cannot be in the record are not claimed.
    put32(&mut b, 0x38 + 20, 5000);
    assert_eq!(decode_record(&b).unwrap().payload_len, 32);
}

/// Decodes NVKV words the way the guest does.
fn nvkv(b: &[u8]) -> Vec<(u16, u16, Vec<u8>)> {
    let mut v = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let w = get64(b, i);
        i += 8;
        let n = (w >> 32) as usize;
        let len = match (w >> 28) & 0xf {
            0 => {
                v.push((w as u16, (w >> 16) as u16 & 0xfff, (n as u32).to_le_bytes().to_vec()));
                continue;
            }
            2 | 5 => n * 8,
            3 => n,
            op => panic!("op {op}"),
        };
        v.push((w as u16, (w >> 16) as u16 & 0xfff, b[i..i + len].to_vec()));
        i += len.next_multiple_of(8);
    }
    v
}

#[test]
fn init_reply_carries_static_info() {
    let mut sci = vec![0u8; 1656];
    sci[36..52].copy_from_slice(&[7; 16]);
    sci[1260..1284].copy_from_slice(b"NVIDIA GeForce RTX 3090\0");
    put32(&mut sci, 344, 1);
    put64(&mut sci, 360, 0x3fff_ffff);
    sci[381] = 1;
    // GR0, COPY0-4, NVDEC0, NVENC0, SW, SEC2, HOST
    put64(
        &mut sci,
        1204,
        1 << 1 | 0x1f << 9 | 1 << 29 | 1 << 37 | 1 << 45 | 1 << 49 | 1 << 50,
    );
    put64(&mut sci, 1224, 0x4000_0000);
    put64(&mut sci, 1536, 0x3fe0_0000);
    sci[1565] = 1;

    let mut req = vec![0u8; 40];
    put32(&mut req, 0, GMCAPI_GSP_INIT);
    put64(&mut req, 8, 0x1_0000_0005);
    let mut out = vec![0xffu8; 65536];
    let n = encode_gmcapi_reply(&req, 0, Some(&sci), &mut out).unwrap();
    assert_eq!(n % 4096, 0);
    assert_eq!(get32(&out, 0xc), 0x2610_de7e);
    assert_eq!(get32(&out, 0x18), 0x0101_0001);
    assert_eq!(get64(&out, 0x20), 0x1_0000_0005);
    assert!(out[0x28..0x40].iter().all(|&b| b == 0));
    let size = get32(&out, 0x1c) as usize;
    assert_eq!(get32(&out, 4) as usize, 0x18 + 40 + size);

    let kv = nvkv(&out[0x40..0x40 + size]);
    let get = |key: u16| &kv.iter().find(|e| e.0 == key).unwrap().2;
    assert_eq!(get(0x2000), b"NVIDIA GeForce RTX 3090\0");
    assert_eq!(get(0x2002), &[7; 16]);
    assert_eq!(get64(get(0x1010), 0), 0x4000_0000);
    assert_eq!(get64(get(0x1012), 0), 0x3fff_ffff);
    assert_eq!(get32(get(0x0012), 0), 2);
    assert_eq!(get64(get(0x1001), 0), 1 << 7);
    assert_eq!(get32(get(0x0210), 0), 0x300c_0000);
    let pos = |key: u16| kv.iter().position(|e| e.0 == key).unwrap();
    assert!(pos(0x0010) < pos(0x1011));
    let m = get(0x1100);
    let masks: Vec<u64> = (0..20).map(|i| get64(m, i * 8)).collect();
    let mut want = [0u64; 20];
    for (i, v) in [(1, 1), (2, 0x1f), (3, 1), (4, 1), (9, 1), (13, 1), (14, 1)] {
        want[i] = v;
    }
    assert_eq!(masks, want);

    assert!(encode_gmcapi_reply(&req, 0, Some(&sci[..1655]), &mut out).is_none());
    assert_eq!(encode_gmcapi_reply(&req, 0x1f, None, &mut out), Some(4096));
    assert_eq!((get32(&out, 0x1c), get32(&out, 0x28)), (0, 0x1f));
}

#[test]
fn unchanged_control_only_moves() {
    let mut g = control(0x2080_1803, 100);
    g[40..].fill(9);
    let out = round_trip(&mut g, 100, |f| {
        assert!(f.iter().all(|&b| b == 9));
        f.fill(4);
    });
    assert!(out[40..].iter().all(|&b| b == 4));
}

#[test]
fn failed_control_keeps_guest_params() {
    let mut g = control(0x2080_0a22, 81952);
    g[100] = 3;
    let mut legacy = vec![0u8; 24 + 23072];
    translate_request(CONTROL, &mut g, &mut legacy).unwrap();
    put32(&mut legacy, 12, 0x56);
    legacy[24..].fill(0xee);
    let mut out = vec![0u8; 1 << 20];
    assert_eq!(translate_reply(CONTROL, &g, &legacy, &mut out), Some(g.len()));
    assert_eq!(get32(&out, 12), 0x56);
    assert_eq!(out[40..g.len()], g[40..]);

    // A truncated success is an error, not a success with stale data.
    put32(&mut legacy, 12, 0);
    translate_reply(CONTROL, &g, &legacy[..500], &mut out).unwrap();
    assert_eq!(get32(&out, 12), 0x1f);
}

#[test]
fn sm_order_entries() {
    let mut g = control(0x2080_0a22, 81952);
    let out = round_trip(&mut g, 23072, |f| {
        for i in 0..6u16 {
            put16(f, 2884 + 12 + usize::from(i) * 2, 10 + i);
        }
        put16(f, 2884 + 2880, 2);
        put16(f, 2884 + 2882, 1);
    });
    let e = &out[40 + 10244..];
    let ent: Vec<u16> = (0..10).map(|i| get16(e, 20 + i * 2)).collect();
    // migratableTpcId is field 6; virtualDpcId (field 5) stays 0
    assert_eq!(ent, [10, 11, 12, 13, 14, 0, 15, 0, 0, 13]);
    assert_eq!((get16(e, 10240), get16(e, 10242)), (2, 1));
}

#[test]
fn floorsweeping_fields() {
    let mut g = control(0x2080_0a26, 11392);
    let out = round_trip(&mut g, 2368, |f| {
        for i in 0..74u32 {
            put32(f, i as usize * 4, i + 1);
        }
    });
    let w = |i: usize| get32(&out, 40 + i * 4);
    assert_eq!((w(0), w(1), w(12), w(13)), (1, 2, 13, 0)); // gpcMask, tpcMask
    assert_eq!(w(65), 14); // tpcCount
    assert_eq!(w(129), 26); // physGpcMask
    assert_eq!(w(130), 27); // mmuPerGpc
    assert_eq!((w(194), w(203), w(204)), (39, 48, 0)); // tpcToPesMap
    assert_eq!(w(226), 49); // numPesPerGpc
    assert_eq!(w(290), 61); // zcullMask
    assert_eq!((w(354), w(355)), (73, 74)); // physGfxGpcMask, numGfxTpc
}

#[test]
fn kernel_interrupt_table() {
    let mut g = control(0x2080_0a5c, 2128);
    let out = round_trip(&mut g, 2068, |f| {
        put32(f, 0, 5);
        put32(f, 2048, 77);
        f[2052..2066].fill(0xff);
        f[2052..2054].copy_from_slice(&[2, 4]);
        f[2054..2056].copy_from_slice(&[0, 63]);
    });
    let p = &out[40..];
    assert_eq!((get32(p, 0), get32(p, 2048)), (5, 77));
    assert_eq!((get64(p, 2056), get64(p, 2064), get64(p, 2072)), (0x1c, u64::MAX, 0));
    assert_eq!(get32(p, 2120), 511);
}

#[test]
fn device_info_table() {
    let mut g = control(0x2080_1112, 3468);
    put32(&mut g, 40, 32);
    let out = round_trip(&mut g, 3212, |f| {
        assert_eq!(get32(f, 0), 32);
        put32(f, 4, 2);
        put32(f, 12 + 100, 111); // entry 1, engineData[0]
        put32(f, 12 + 100 + 60, 222); // engineData[15]
        put32(f, 12 + 100 + 64, 333); // pbdmaIds[0]
        f[12 + 199] = 9; // end of the name
    });
    let p = &out[40..];
    assert_eq!((get32(p, 0), get32(p, 4)), (32, 2));
    let e = &p[12 + 108..];
    assert_eq!((get32(e, 0), get32(e, 60)), (111, 222));
    assert_eq!((get32(e, 64), get32(e, 68), get32(e, 72)), (0, 0, 333));
    assert_eq!(e[107], 9);
}

#[test]
fn info_list_hides_unknown_indices() {
    let mut g = control(0x2080_1303, 1028);
    put32(&mut g, 40, 3);
    for (i, idx) in [0x38u32, 0x44, 1].into_iter().enumerate() {
        put32(&mut g, 44 + i * 8, idx);
        put32(&mut g, 48 + i * 8, 0xdead);
    }
    let out = round_trip(&mut g, 460, |f| {
        assert_eq!(get32(f, 0), 3);
        assert_eq!((get32(f, 4), get32(f, 12), get32(f, 20)), (0x38, 0, 1));
        for i in 0..3 {
            put32(f, 8 + i * 8, 100 + u32::try_from(i).unwrap());
        }
    });
    assert_eq!((get32(&out, 44), get32(&out, 48)), (0x38, 100));
    assert_eq!((get32(&out, 52), get32(&out, 56)), (0x44, 0));
    assert_eq!((get32(&out, 60), get32(&out, 64)), (1, 102));

    // A hostile count is clamped on both sides.
    put32(&mut g, 40, u32::MAX);
    round_trip(&mut g, 460, |f| assert_eq!(get32(f, 0), 57));
}

#[test]
fn small_field_moves() {
    // Shared data page: {bInit, physAddr}
    let mut g = control(0x2080_0afe, 16);
    g[40] = 1;
    put64(&mut g, 48, 0xabcd_e000);
    round_trip(&mut g, 8, |f| assert_eq!(get64(f, 0), 0xabcd_e000));
    g[40] = 0;
    let mut legacy = [0u8; 64];
    assert_eq!(translate_request(CONTROL, &mut g, &mut legacy), Some(RequestAction::Reply));

    // Copy engine config: metadata inserted after the type
    let mut g = control(0x2080_2a0f, 32);
    put32(&mut g, 40, 3);
    put32(&mut g, 44, 99);
    let out = round_trip(&mut g, 24, |f| {
        assert_eq!((get32(f, 0), get32(f, 4)), (3, 0));
        put32(f, 4, 6);
        put32(f, 20, 7);
    });
    assert_eq!((get32(&out, 44), get32(&out, 48), get32(&out, 64)), (99, 6, 7));

    // DRAM encryption queries were renumbered
    let mut g = control(0x2080_1357, 4);
    let mut legacy = [0u8; 64];
    translate_request(CONTROL, &mut g, &mut legacy).unwrap();
    assert_eq!(get32(&legacy, 8), 0x2080_1358);
}

#[test]
fn every_resized_control_fits() {
    for (cmd, g, f) in [
        (0x0080_0292u32, 804usize, 404usize),
        (0x0080_1306, 88, 80),
        (0x0080_1b02, 12, 8),
        (0x2080_0a2a, 4032, 3712),
        (0x2080_0a30, 2048, 384),
        (0x2080_0a41, 20492, 8204),
        (0x2080_0ab8, 5, 3),
        (0x2080_121b, 10264, 6168),
        (0x2080_170e, 520, 516),
        (0xa06c_0101, 3, 2),
        (0xa06f_0103, 3, 2),
    ] {
        let mut req = control(cmd, g);
        let out = round_trip(&mut req, f, |p| p.fill(1));
        // The last byte the firmware wrote for a truncated prefix, or beyond.
        assert_ne!(out[40..], req[40..], "{cmd:#x}");
    }
}

#[test]
fn local_answers() {
    for (cmd, size, status) in [
        (0x2080_0a0fu32, 1usize, 0u32), // unknown to 570.144
        (0x2080_a619, 397_000, 0),      // sensor control over several records
        (0x2080_0a87, 2136, 0),         // NVLink
        (0x2080_0a01, 32, 0x56),        // display
        (0x2080_1360, 200, 0),
    ] {
        let mut g = control(cmd, size);
        put32(&mut g, 12, 0xffff);
        let mut legacy = vec![0u8; 65536];
        assert_eq!(translate_request(CONTROL, &mut g, &mut legacy), Some(RequestAction::Reply));
        assert_eq!(get32(&g, 12), status, "{cmd:#x}");
        assert!(legacy.iter().all(|&b| b == 0));
    }
}

#[test]
fn channel_alloc_params() {
    let mut g = vec![0u8; 32 + 376];
    put32(&mut g, 12, 0xc56f);
    put32(&mut g, 20, 376);
    for i in 0..94u32 {
        put32(&mut g, 32 + i as usize * 4, 0x100 + i);
    }
    let mut f = vec![0u8; 65536];
    let n = translate_request(ALLOC, &mut g, &mut f).unwrap();
    assert_eq!(n, RequestAction::Forward { len: 32 + 368 });
    assert_eq!(get32(&f, 20), 368);
    let w = |off: usize| get32(&f, 32 + off) - 0x100;
    assert_eq!((w(28), w(32), w(60)), (7, 9, 16)); // hVASpace, hUserdMemory
    assert_eq!((w(64), w(128), w(144), w(364)), (18, 34, 38, 93)); // offsets move by 8

    f.truncate(400);
    put32(&mut f, 32 + 132, 0xc1d); // cid
    let mut out = vec![0u8; 4096];
    assert_eq!(translate_reply(ALLOC, &g, &f, &mut out), Some(408));
    assert_eq!(get32(&out, 20), 376);
    assert_eq!(get32(&out, 32 + 140), 0xc1d);
    put32(&mut out, 32 + 140, 0x100 + 35);
    assert_eq!(out[..408], g[..]);
}

#[test]
fn prefix_alloc_params() {
    for (class, guest, fw) in [(0x9067u32, 16usize, 12usize), (0x90f1, 56, 48), (0xa06c, 32, 20)] {
        let mut g = vec![5u8; 32 + guest];
        put32(&mut g, 12, class);
        put32(&mut g, 20, u32::try_from(guest).unwrap());
        let mut f = vec![0u8; 65536];
        let n = translate_request(ALLOC, &mut g, &mut f).unwrap();
        assert_eq!(n, RequestAction::Forward { len: 32 + fw });
        f.truncate(32 + fw);
        let mut out = vec![0u8; 4096];
        translate_reply(ALLOC, &g, &f, &mut out).unwrap();
        assert_eq!(out[..g.len()], g[..]);
    }
}

#[test]
fn alloc_memory_descriptor() {
    let mut g = vec![0u8; 56 + 8 + 16];
    put32(&mut g, 40, 2);
    put32(&mut g, 44, 4096);
    put32(&mut g, 48, u32::MAX); // numaNode
    put32(&mut g, 56, 2 << 16);
    put64(&mut g, 64, 0xaaa);
    put64(&mut g, 72, 0xbbb);
    let mut f = vec![0u8; 65536];
    let n = translate_request(ALLOC_MEMORY, &mut g, &mut f).unwrap();
    assert_eq!(n, RequestAction::Forward { len: 72 });
    assert_eq!((get32(&f, 40), get32(&f, 44), get32(&f, 48)), (2, 0, 2 << 16));
    assert_eq!((get64(&f, 56), get64(&f, 64)), (0xaaa, 0xbbb));

    put32(&mut g, 44, 0x10000);
    assert!(translate_request(ALLOC_MEMORY, &mut g, &mut f).is_none());
}

#[test]
fn malformed_requests() {
    let mut f = vec![0u8; 65536];
    let mut g = control(0x2080_1803, 100);
    put32(&mut g, 16, 101);
    assert!(translate_request(CONTROL, &mut g, &mut f).is_none());
    for len in 0..56 {
        let mut short = vec![0xffu8; len];
        for function in [CONTROL, ALLOC, ALLOC_MEMORY] {
            assert!(translate_request(function, &mut short, &mut f).is_none());
        }
    }
    assert!(translate_request(10, &mut vec![0; 65081], &mut f).is_none());
}

#[test]
fn continuation_length() {
    let mut first = vec![0u8; MAX_PAYLOAD];
    put32(&mut first, 16, 81952);
    assert_eq!(request_len(CONTROL, &first), 40 + 81952);
    assert_eq!(request_len(CONTROL, &first[..200]), 200);
    assert_eq!(request_len(ALLOC, &first), MAX_PAYLOAD);
}

#[test]
fn events_unknown_to_570_are_accepted_locally() {
    let mut out = vec![0u8; 65536];
    let mut g = control(0x2080_0301, 20);
    put32(&mut g, 40, 202); // GPU_RESET_REQUIRED
    assert_eq!(translate_request(CONTROL, &mut g, &mut out), Some(RequestAction::Reply));
    assert_eq!(get32(&g, 12), 0);
    put32(&mut g, 40, 196);
    assert_eq!(
        translate_request(CONTROL, &mut g, &mut out),
        Some(RequestAction::Forward { len: 24 + 20 })
    );
}

#[test]
fn access_bit_buffer_is_accepted_locally() {
    let mut g = vec![0u8; 32 + 528];
    put32(&mut g, 0, 0xc1d0_0001);
    put32(&mut g, 12, 0xc763);
    put32(&mut g, 16, 0x56);
    put32(&mut g, 20, 528);
    let mut out = vec![0u8; 65536];
    assert_eq!(translate_request(ALLOC, &mut g, &mut out), Some(RequestAction::Reply));
    assert_eq!((get32(&g, 0), get32(&g, 12), get32(&g, 16)), (0xc1d0_0001, 0xc763, 0));
    assert!(out.iter().all(|&b| b == 0));
}

#[test]
fn zbc_reference_is_accepted_locally() {
    let mut out = vec![0u8; 65536];
    for exists in [1u8, 0] {
        let mut g = control(0x0080_200a, 1);
        g[40] = exists;
        put32(&mut g, 12, 0x56);
        assert_eq!(translate_request(CONTROL, &mut g, &mut out), Some(RequestAction::Reply));
        assert_eq!((get32(&g, 12), g[40]), (0, exists));
        assert!(out.iter().all(|&b| b == 0));
    }
}
