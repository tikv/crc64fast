use crc64fast::Digest;

#[test]
fn resumes_from_a_previous_checksum() {
    for length in [0, 1, 15, 16, 127, 128, 129, 1024] {
        let prefix = b"hello world!";
        let suffix = vec![0x5a; length];
        let mut complete = Digest::new();
        complete.write(prefix);
        let checksum = complete.sum64();
        assert_eq!(checksum, 0x8483_c0fa_3260_7d61);
        complete.write(&suffix);

        let mut resumed = Digest::new_with_initial(checksum);
        assert_eq!(resumed.sum64(), checksum);
        resumed.write(&suffix);
        assert_eq!(resumed.sum64(), complete.sum64(), "suffix length {length}");
    }
    assert_eq!(Digest::new_with_initial(0).sum64(), Digest::new().sum64());
}
