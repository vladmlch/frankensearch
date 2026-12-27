#!/usr/bin/env bash
set -euo pipefail
PROFILE="${1:-fast}"
unset RUSTC_WRAPPER
case "$PROFILE" in
  fast)
    cargo test -p frankensearch-rerank --features native --lib softmax_row_fused
    cargo test -p frankensearch-index --test fsvi_v2_corruption_matrix --test wave_n6_regressions
    cargo test -p frankensearch-fusion --test wave_n7_a7_a8_oracle_statemachine
    ;;
  standard)
    cargo test -p frankensearch-rerank --features native --lib
    cargo test -p frankensearch-index --test fsvi_v2_corruption_matrix --test wave_n6_regressions --test wave_n7_a24_fsvi_wal_deep_properties
    cargo test -p frankensearch-fusion --test wave_n7_a7_a8_oracle_statemachine
    ;;
  extended)
    cargo test -p frankensearch-rerank --features native --release --lib softmax_row_fused
    cargo test -p frankensearch-index --test fsvi_v2_corruption_matrix --test wave_n6_regressions --test wave_n7_a5_fsvi_fuzz --test wave_n7_a24_fsvi_wal_deep_properties
    cargo test -p frankensearch-fusion --test wave_n7_a7_a8_oracle_statemachine
    ;;
  *)
    echo "Usage: $0 [fast|standard|extended]" >&2
    exit 2
    ;;
esac
