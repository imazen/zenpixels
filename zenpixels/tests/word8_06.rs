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

#[test]
fn word_slabs_keep_exact_logical_lengths_and_refuse_partial_vec_casts() {
    assert_eq!(
        core::mem::size_of::<Slab>(),
        5 * core::mem::size_of::<usize>()
    );
    for (align, bytes) in [(2, 3), (4, 6), (8, 9), (64, 9)] {
        let mut slab = Slab::zeroed_aligned(align, bytes).unwrap();
        assert_eq!(slab.byte_len(), bytes);
        assert_eq!(slab.as_bytes(), vec![0; bytes]);
        assert_eq!(slab.try_cow_bytes_mut().unwrap().len(), bytes);
        slab.try_cow_bytes_mut().unwrap()[bytes - 1] = 17;
        assert_eq!(slab.try_clone().unwrap().as_bytes(), slab.as_bytes());
        let capacity = slab.byte_capacity();
        slab.truncate_bytes(5);
        assert_eq!(slab.byte_len(), bytes.min(5));
        assert_eq!(slab.as_bytes().len(), bytes.min(5));
        slab.truncate_bytes(usize::MAX); // truncation cannot grow a logical prefix
        assert_eq!(slab.byte_len(), bytes.min(5));
        slab.truncate_bytes(1);
        assert_eq!(slab.byte_len(), 1);
        assert_eq!(slab.try_cow_bytes_mut().unwrap().len(), 1);
        if align != 64 {
            assert_eq!(slab.byte_capacity(), capacity);
        }
    }
    let a = Slab::zeroed_aligned(2, 3).unwrap();
    assert!(!a.can_cast_into_vec::<u16>(2));
    let a = a.into_vec_zero_copy::<u16>().unwrap_err();
    assert_eq!(a.byte_len(), 3);
    let b = Slab::zeroed_aligned(4, 6)
        .unwrap()
        .into_vec_zero_copy::<u32>()
        .unwrap_err();
    assert_eq!(b.byte_len(), 6);
    let c = Slab::zeroed_aligned(8, 9)
        .unwrap()
        .into_vec_zero_copy::<Word8>()
        .unwrap_err();
    assert_eq!(c.byte_len(), 9);
    let mut full = Slab::zeroed_aligned(8, 17).unwrap();
    full.truncate_bytes(16);
    assert!(full.can_cast_into_vec::<Word8>(16));
    assert_eq!(full.into_vec_zero_copy::<Word8>().unwrap().len(), 2);
    assert_eq!(
        Slab::zeroed_aligned(2, 4)
            .unwrap()
            .into_vec_zero_copy::<u16>()
            .unwrap(),
        [0; 2]
    );
    assert_eq!(
        Slab::zeroed_aligned(4, 8)
            .unwrap()
            .into_vec_zero_copy::<u32>()
            .unwrap(),
        [0; 2]
    );
}
