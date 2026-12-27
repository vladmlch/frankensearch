# Frankensearch Correctness Qualification Profiles

All portable qualification profiles run offline with zero network, GitHub, or private archive dependencies.

- **Fast**: `./scripts/qualification/run_profiles.sh fast` — critical regressions, negative-scale softmax oracle, FSVI corruption matrix, RRF/blend/PhaseGate state machine.
- **Standard**: `./scripts/qualification/run_profiles.sh standard` — adds 50,000-case deep-stage FSVI structural mutations and WAL CRUD/compaction/reopen oracle.
- **Extended**: `./scripts/qualification/run_profiles.sh extended` — release-mode 100,000-row numerical softmax oracle, 25,000-case FSVI binary fuzz, 50,000-case deep-stage FSVI mutations, and 60,000-case fusion/state-machine oracles.
