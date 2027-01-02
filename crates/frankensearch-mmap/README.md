# frankensearch-mmap

Read-only memory mapping for immutable Frankensearch index artifacts. The
mapping retains the backing file after the initial file handle is closed.

Map only fully written, synced files published by atomic rename. Do not
truncate or modify the inode while a reader may still hold its mapping.
