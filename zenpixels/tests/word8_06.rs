use zenpixels::storage::{Slab, Word8};
#[test]
fn word8_layout_and_native_slack_capacity_roundtrips() {
    assert_eq!(core::mem::size_of::<Word8>(), 8);
    assert_eq!(core::mem::align_of::<Word8>(), 8);
    for cap in 1..33 {
        for len in 0..=cap {
            let mut v = Vec::<f64>::with_capacity(cap);
            v.resize(len, -1.25);
            let ptr = v.as_ptr();
            let capacity = v.capacity();
            let slab = Slab::adopt_vec(v, 1).unwrap();
            assert_eq!(slab.allocation_alignment(), core::mem::align_of::<f64>());
            let v = slab.into_vec_zero_copy::<f64>().unwrap();
            assert_eq!(v.as_ptr(), ptr);
            assert_eq!(v.capacity(), capacity);
            assert_eq!(v.len(), len);
            assert!(v.iter().all(|v| *v == -1.25));
        }
        let mut v = Vec::<u64>::with_capacity(cap);
        v.resize(cap / 2, u64::MAX - 7);
        let ptr = v.as_ptr();
        let capacity = v.capacity();
        let slab = Slab::adopt_vec(v, 1).unwrap();
        assert_eq!(slab.allocation_alignment(), core::mem::align_of::<u64>());
        let v = slab.into_vec_zero_copy::<u64>().unwrap();
        assert_eq!(v.as_ptr(), ptr);
        assert_eq!(v.capacity(), capacity);
        assert!(v.iter().all(|v| *v == u64::MAX - 7));
    }
    assert!(matches!(Slab::zeroed_aligned(8, 9).unwrap(), Slab::W8(_)));
}
