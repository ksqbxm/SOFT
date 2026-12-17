"""Process-local lifecycle evidence from DTK/RCCL and c10d. No PG references retained."""
import re

_COMM = re.compile(rb"\bcomm (0x[0-9a-fA-F]+) .*? - (Init START|Init COMPLETE|Abort COMPLETE|Destroy COMPLETE)")


class NativeLifetimes:
    """Consume only complete lines appended to this worker's redirected stdout/stderr."""

    def __init__(self, path, offset=0):
        self.path = path
        self.offset = offset
        self.live = set()
        self.pending = set()
        self.initialized = self.closed = 0
        self.created = self.destructors = 0
        self.unmatched = False

    def consume(self, line):
        if b"ProcessGroupNCCL initialization options:" in line:
            self.created += 1
        if b"ProcessGroupNCCL destructor entered" in line:
            self.destructors += 1
        if b"comm 0x" not in line:
            return
        for pointer, action in _COMM.findall(line):
            if action == b"Init START":
                self.pending.add(pointer)
            elif action == b"Init COMPLETE":
                self.unmatched |= pointer in self.live
                self.pending.discard(pointer)
                self.live.add(pointer)
                self.initialized += 1
            else:
                self.unmatched |= pointer not in self.live and pointer not in self.pending
                self.pending.discard(pointer)
                self.live.discard(pointer)
                self.closed += 1

    def sample(self):
        fields = dict(live_comm_count=None, live_pg_count=None, count_source="native_log")
        try:
            with self.path.open("rb") as stream:
                stream.seek(self.offset)
                for line in stream:
                    if not line.endswith(b"\n"):
                        break
                    self.consume(line)
                    self.offset += len(line)
        except OSError as error:
            return dict(fields, count_error=str(error))
        if self.initialized and not self.unmatched:
            fields["live_comm_count"] = len(self.live)
        if self.created and self.created >= self.destructors:
            fields["live_pg_count"] = self.created - self.destructors
        if None in fields.values():
            fields["count_error"] = "missing or unmatched native lifecycle markers"
        return dict(fields, pending_comm_count=len(self.pending),
                    comm_init_count=self.initialized, comm_close_count=self.closed,
                    pg_create_count=self.created, pg_destructor_count=self.destructors)
