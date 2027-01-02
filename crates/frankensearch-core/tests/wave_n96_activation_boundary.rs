use frankensearch_core::generation::{
    ActivationManifestV1, GENERATION_ACTIVATION_MANIFEST_MAX_BYTES_V1, GenerationAuthorityErrorV1,
};

#[test]
fn n96_fs_002_manifest_byte_budget_is_inclusive() {
    let limit = GENERATION_ACTIVATION_MANIFEST_MAX_BYTES_V1;
    // A blank envelope is malformed, but only oversized inputs should receive
    // the byte-budget diagnostic instead of the canonical decoder diagnostic.
    let bytes = vec![0; limit + 1];
    let invalid_domain = GenerationAuthorityErrorV1::InvalidField {
        field: "activation_manifest.domain",
    };
    assert_eq!(
        ActivationManifestV1::from_canonical_bytes(&bytes[..limit - 1]).unwrap_err(),
        invalid_domain
    );
    assert_eq!(
        ActivationManifestV1::from_canonical_bytes(&bytes[..limit]).unwrap_err(),
        invalid_domain,
        "an envelope at the documented byte limit must proceed to canonical decoding"
    );
    assert_eq!(
        ActivationManifestV1::from_canonical_bytes(&bytes).unwrap_err(),
        GenerationAuthorityErrorV1::InvalidField {
            field: "activation_manifest.canonical_bytes"
        }
    );
}
