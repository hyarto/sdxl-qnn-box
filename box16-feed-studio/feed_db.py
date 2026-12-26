#!/usr/bin/env python3
"""
Zero-dependency SQLite 3 (WAL mode) persistence layer for sdxl-feed via ctypes (/usr/lib/libsqlite3.so.0).
Handles hundreds of thousands of items with constant ~16 MiB memory and O(log N) indexed queries.
"""
import ctypes
import json
import os
import threading
import time

SQLITE_OK = 0
SQLITE_ROW = 100
SQLITE_DONE = 101

SQLITE_INTEGER = 1
SQLITE_FLOAT = 2
SQLITE_TEXT = 3
SQLITE_BLOB = 4
SQLITE_NULL = 5

SQLITE_OPEN_READWRITE = 0x00000002
SQLITE_OPEN_CREATE = 0x00000004
SQLITE_OPEN_FULLMUTEX = 0x00010000

SQLITE_TRANSIENT = ctypes.c_void_p(-1)


def _load_lib():
    for name in ("/usr/lib/libsqlite3.so.0", "libsqlite3.so.0", "libsqlite3.so"):
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError:
            continue
    else:
        raise RuntimeError("Could not load libsqlite3.so.0")

    vp = ctypes.c_void_p
    cp = ctypes.c_char_p
    ci = ctypes.c_int
    ci64 = ctypes.c_int64
    cd = ctypes.c_double

    lib.sqlite3_libversion.argtypes = []
    lib.sqlite3_libversion.restype = cp

    lib.sqlite3_open_v2.argtypes = [cp, ctypes.POINTER(vp), ci, cp]
    lib.sqlite3_open_v2.restype = ci

    lib.sqlite3_close_v2.argtypes = [vp]
    lib.sqlite3_close_v2.restype = ci

    lib.sqlite3_errmsg.argtypes = [vp]
    lib.sqlite3_errmsg.restype = cp

    lib.sqlite3_exec.argtypes = [vp, cp, vp, vp, ctypes.POINTER(cp)]
    lib.sqlite3_exec.restype = ci

    lib.sqlite3_free.argtypes = [vp]
    lib.sqlite3_free.restype = None

    lib.sqlite3_prepare_v2.argtypes = [vp, cp, ci, ctypes.POINTER(vp), ctypes.POINTER(cp)]
    lib.sqlite3_prepare_v2.restype = ci

    lib.sqlite3_step.argtypes = [vp]
    lib.sqlite3_step.restype = ci

    lib.sqlite3_finalize.argtypes = [vp]
    lib.sqlite3_finalize.restype = ci

    lib.sqlite3_reset.argtypes = [vp]
    lib.sqlite3_reset.restype = ci

    lib.sqlite3_clear_bindings.argtypes = [vp]
    lib.sqlite3_clear_bindings.restype = ci

    lib.sqlite3_bind_null.argtypes = [vp, ci]
    lib.sqlite3_bind_null.restype = ci

    lib.sqlite3_bind_int64.argtypes = [vp, ci, ci64]
    lib.sqlite3_bind_int64.restype = ci

    lib.sqlite3_bind_double.argtypes = [vp, ci, cd]
    lib.sqlite3_bind_double.restype = ci

    lib.sqlite3_bind_text.argtypes = [vp, ci, cp, ci, vp]
    lib.sqlite3_bind_text.restype = ci

    lib.sqlite3_column_count.argtypes = [vp]
    lib.sqlite3_column_count.restype = ci

    lib.sqlite3_column_type.argtypes = [vp, ci]
    lib.sqlite3_column_type.restype = ci

    lib.sqlite3_column_int64.argtypes = [vp, ci]
    lib.sqlite3_column_int64.restype = ci64

    lib.sqlite3_column_double.argtypes = [vp, ci]
    lib.sqlite3_column_double.restype = cd

    lib.sqlite3_column_text.argtypes = [vp, ci]
    lib.sqlite3_column_text.restype = ctypes.POINTER(ctypes.c_char)

    lib.sqlite3_column_bytes.argtypes = [vp, ci]
    lib.sqlite3_column_bytes.restype = ci

    lib.sqlite3_changes.argtypes = [vp]
    lib.sqlite3_changes.restype = ci

    return lib


_LIB = _load_lib()


class SqliteError(RuntimeError):
    pass


class SqliteConn:
    """Thin thread-safe SQLite connection wrapper over libsqlite3.so.0."""

    def __init__(self, path: str):
        self.path = path
        self.lock = threading.RLock()
        self._db = ctypes.c_void_p()
        flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX
        rc = _LIB.sqlite3_open_v2(path.encode("utf-8"), ctypes.byref(self._db), flags, None)
        if rc != SQLITE_OK:
            msg = self._errmsg()
            raise SqliteError(f"sqlite3_open_v2({path}) failed rc={rc}: {msg}")
        self.exec_script(
            "PRAGMA journal_mode=WAL;"
            "PRAGMA synchronous=NORMAL;"
            "PRAGMA temp_store=MEMORY;"
            "PRAGMA cache_size=-16000;"
            "PRAGMA busy_timeout=10000;"
        )

    def _errmsg(self) -> str:
        if not self._db:
            return "db closed"
        m = _LIB.sqlite3_errmsg(self._db)
        return m.decode("utf-8", "replace") if m else ""

    def close(self):
        with self.lock:
            if self._db:
                _LIB.sqlite3_close_v2(self._db)
                self._db = ctypes.c_void_p()

    def exec_script(self, sql: str):
        with self.lock:
            errp = ctypes.c_char_p()
            rc = _LIB.sqlite3_exec(self._db, sql.encode("utf-8"), None, None, ctypes.byref(errp))
            if rc != SQLITE_OK:
                msg = errp.value.decode("utf-8", "replace") if errp.value else self._errmsg()
                if errp.value:
                    _LIB.sqlite3_free(ctypes.cast(errp, ctypes.c_void_p))
                raise SqliteError(f"sqlite3_exec failed rc={rc}: {msg}")

    def _bind(self, stmt, params):
        for i, val in enumerate(params, start=1):
            if val is None:
                rc = _LIB.sqlite3_bind_null(stmt, i)
            elif isinstance(val, bool):
                rc = _LIB.sqlite3_bind_int64(stmt, i, 1 if val else 0)
            elif isinstance(val, int):
                rc = _LIB.sqlite3_bind_int64(stmt, i, val)
            elif isinstance(val, float):
                rc = _LIB.sqlite3_bind_double(stmt, i, val)
            elif isinstance(val, str):
                b = val.encode("utf-8")
                rc = _LIB.sqlite3_bind_text(stmt, i, b, len(b), SQLITE_TRANSIENT)
            else:
                b = str(val).encode("utf-8")
                rc = _LIB.sqlite3_bind_text(stmt, i, b, len(b), SQLITE_TRANSIENT)
            if rc != SQLITE_OK:
                raise SqliteError(f"bind param {i} failed rc={rc}: {self._errmsg()}")

    def _read_row(self, stmt, ncols: int) -> tuple:
        row = []
        for c in range(ncols):
            t = _LIB.sqlite3_column_type(stmt, c)
            if t == SQLITE_NULL:
                row.append(None)
            elif t == SQLITE_INTEGER:
                row.append(_LIB.sqlite3_column_int64(stmt, c))
            elif t == SQLITE_FLOAT:
                row.append(_LIB.sqlite3_column_double(stmt, c))
            else:
                n = _LIB.sqlite3_column_bytes(stmt, c)
                ptr = _LIB.sqlite3_column_text(stmt, c)
                if not ptr or n <= 0:
                    row.append("")
                else:
                    row.append(ctypes.string_at(ptr, n).decode("utf-8", "replace"))
        return tuple(row)

    def query(self, sql: str, params=()) -> list[tuple]:
        with self.lock:
            stmt = ctypes.c_void_p()
            b = sql.encode("utf-8")
            rc = _LIB.sqlite3_prepare_v2(self._db, b, len(b), ctypes.byref(stmt), None)
            if rc != SQLITE_OK:
                raise SqliteError(f"prepare failed rc={rc}: {self._errmsg()} | SQL={sql}")
            try:
                if params:
                    self._bind(stmt, params)
                ncols = _LIB.sqlite3_column_count(stmt)
                rows = []
                while True:
                    step_rc = _LIB.sqlite3_step(stmt)
                    if step_rc == SQLITE_ROW:
                        rows.append(self._read_row(stmt, ncols))
                    elif step_rc == SQLITE_DONE:
                        break
                    else:
                        raise SqliteError(f"step failed rc={step_rc}: {self._errmsg()} | SQL={sql}")
                return rows
            finally:
                _LIB.sqlite3_finalize(stmt)

    def query_one(self, sql: str, params=()):
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def execute(self, sql: str, params=()) -> int:
        with self.lock:
            stmt = ctypes.c_void_p()
            b = sql.encode("utf-8")
            rc = _LIB.sqlite3_prepare_v2(self._db, b, len(b), ctypes.byref(stmt), None)
            if rc != SQLITE_OK:
                raise SqliteError(f"prepare failed rc={rc}: {self._errmsg()} | SQL={sql}")
            try:
                if params:
                    self._bind(stmt, params)
                step_rc = _LIB.sqlite3_step(stmt)
                if step_rc not in (SQLITE_DONE, SQLITE_ROW):
                    raise SqliteError(f"execute failed rc={step_rc}: {self._errmsg()} | SQL={sql}")
                return _LIB.sqlite3_changes(self._db)
            finally:
                _LIB.sqlite3_finalize(stmt)

    def executemany(self, sql: str, param_list: list[tuple]) -> int:
        if not param_list:
            return 0
        with self.lock:
            self.exec_script("BEGIN IMMEDIATE;")
            stmt = ctypes.c_void_p()
            b = sql.encode("utf-8")
            rc = _LIB.sqlite3_prepare_v2(self._db, b, len(b), ctypes.byref(stmt), None)
            if rc != SQLITE_OK:
                self.exec_script("ROLLBACK;")
                raise SqliteError(f"prepare failed rc={rc}: {self._errmsg()}")
            total = 0
            try:
                for params in param_list:
                    _LIB.sqlite3_reset(stmt)
                    _LIB.sqlite3_clear_bindings(stmt)
                    self._bind(stmt, params)
                    step_rc = _LIB.sqlite3_step(stmt)
                    if step_rc not in (SQLITE_DONE, SQLITE_ROW):
                        raise SqliteError(f"executemany step failed rc={step_rc}: {self._errmsg()}")
                    total += _LIB.sqlite3_changes(self._db)
                self.exec_script("COMMIT;")
                return total
            except Exception:
                try:
                    self.exec_script("ROLLBACK;")
                except Exception:
                    pass
                raise
            finally:
                _LIB.sqlite3_finalize(stmt)


ITEM_COLUMNS = (
    "id, seq, task_id, created_at, prompt, attrs_json, aspect_ratio, width, height, seed, model, "
    "webp_relpath, webp_bytes, png_relpath, png_bytes, archive_state, "
    "critic_status, critic_rejected, critic_grade, keep_score, scored_at, critic_json, "
    "hf_repo, hf_shard, hf_member, marked, marked_at"
)


def _row_to_item(r: tuple) -> dict:
    attrs = {}
    if r[5]:
        try:
            attrs = json.loads(r[5])
        except Exception:
            attrs = {}
    critic = None
    if r[21]:
        try:
            critic = json.loads(r[21])
        except Exception:
            critic = None
    return {
        "id": r[0],
        "seq": int(r[1]),
        "task_id": int(r[2]),
        "created_at": float(r[3]),
        "prompt": r[4],
        "attrs": attrs,
        "aspect_ratio": r[6],
        "width": int(r[7]),
        "height": int(r[8]),
        "seed": int(r[9]),
        "model": r[10],
        "webp_relpath": r[11],
        "webp_bytes": int(r[12]),
        "png_relpath": r[13],
        "png_bytes": int(r[14]),
        "archive_state": r[15],
        "critic_status": r[16],
        "critic_rejected": bool(r[17]),
        "critic": critic,
        "hf_repo": r[22],
        "hf_shard": r[23],
        "hf_member": r[24],
        "marked": bool(r[25]),
        "marked_at": float(r[26]) if r[26] is not None else None,
    }


def _item_to_params(it: dict) -> tuple:
    cr = it.get("critic") if isinstance(it.get("critic"), dict) else None
    critic_grade = str(cr.get("grade") or "") if cr else ""
    keep_score = float(cr["keep_score"]) if (cr and cr.get("keep_score") is not None) else None
    scored_at = None
    if cr:
        sa = cr.get("scored_at")
        scored_at = float(sa) if sa is not None else float(it.get("created_at") or 0.0)
    critic_json = json.dumps(cr, ensure_ascii=False, separators=(",", ":")) if cr else None
    attrs_json = json.dumps(it.get("attrs") or {}, ensure_ascii=False, separators=(",", ":"))
    return (
        str(it["id"]),
        int(it["seq"]),
        int(it.get("task_id") or 0),
        float(it.get("created_at") or 0.0),
        str(it.get("prompt") or ""),
        attrs_json,
        str(it.get("aspect_ratio") or ""),
        int(it.get("width") or 0),
        int(it.get("height") or 0),
        int(it.get("seed") or 0),
        str(it.get("model") or ""),
        str(it.get("webp_relpath") or ""),
        int(it.get("webp_bytes") or 0),
        str(it.get("png_relpath") or ""),
        int(it.get("png_bytes") or 0),
        str(it.get("archive_state") or "pending"),
        str(it.get("critic_status") or "unscored"),
        1 if it.get("critic_rejected") else 0,
        critic_grade,
        keep_score,
        scored_at,
        critic_json,
        str(it.get("hf_repo") or ""),
        str(it.get("hf_shard") or ""),
        str(it.get("hf_member") or ""),
        1 if it.get("marked") else 0,
        float(it["marked_at"]) if it.get("marked_at") is not None else None,
    )


class FeedDB:
    def __init__(self, db_path: str):
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.conn = SqliteConn(db_path)
        self.init_schema()

    @property
    def lock(self):
        return self.conn.lock

    def close(self):
        self.conn.close()

    def init_schema(self):
        self.conn.exec_script("""
        CREATE TABLE IF NOT EXISTS items (
            id TEXT PRIMARY KEY,
            seq INTEGER NOT NULL UNIQUE,
            task_id INTEGER NOT NULL,
            created_at REAL NOT NULL,
            prompt TEXT NOT NULL,
            attrs_json TEXT NOT NULL,
            aspect_ratio TEXT NOT NULL,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            seed INTEGER NOT NULL,
            model TEXT NOT NULL,
            webp_relpath TEXT NOT NULL DEFAULT '',
            webp_bytes INTEGER NOT NULL DEFAULT 0,
            png_relpath TEXT NOT NULL DEFAULT '',
            png_bytes INTEGER NOT NULL DEFAULT 0,
            archive_state TEXT NOT NULL DEFAULT 'pending',
            critic_status TEXT NOT NULL DEFAULT 'pending',
            critic_rejected INTEGER NOT NULL DEFAULT 0,
            critic_grade TEXT NOT NULL DEFAULT '',
            keep_score REAL,
            scored_at REAL,
            critic_json TEXT,
            hf_repo TEXT NOT NULL DEFAULT '',
            hf_shard TEXT NOT NULL DEFAULT '',
            hf_member TEXT NOT NULL DEFAULT '',
            marked INTEGER NOT NULL DEFAULT 0,
            marked_at REAL
        );
        CREATE INDEX IF NOT EXISTS idx_items_seq ON items(seq);
        CREATE INDEX IF NOT EXISTS idx_items_webp ON items(seq) WHERE webp_relpath != '';
        CREATE INDEX IF NOT EXISTS idx_items_png_pending ON items(seq) WHERE archive_state = 'pending' AND png_relpath != '';
        CREATE INDEX IF NOT EXISTS idx_items_critic_unscored ON items(seq DESC) WHERE critic_status != 'scored' AND png_relpath != '';
        CREATE INDEX IF NOT EXISTS idx_items_marked ON items(marked_at DESC, seq DESC) WHERE marked = 1;
        CREATE INDEX IF NOT EXISTS idx_items_scored_at ON items(scored_at) WHERE scored_at IS NOT NULL;
        """)

    def count_items(self) -> int:
        r = self.conn.query_one("SELECT COUNT(*) FROM items")
        return int(r[0]) if r else 0

    def next_seq(self) -> int:
        r = self.conn.query_one("SELECT COALESCE(MAX(seq), 0) FROM items")
        return (int(r[0]) if r else 0) + 1

    def insert_item(self, it: dict):
        sql = f"INSERT OR REPLACE INTO items ({ITEM_COLUMNS}) VALUES ({','.join(['?'] * 27)})"
        self.conn.execute(sql, _item_to_params(it))

    def insert_items_batch(self, items: list[dict]):
        if not items:
            return
        sql = f"INSERT OR REPLACE INTO items ({ITEM_COLUMNS}) VALUES ({','.join(['?'] * 27)})"
        self.conn.executemany(sql, [_item_to_params(it) for it in items])

    def get_item(self, item_id: str) -> dict | None:
        r = self.conn.query_one(f"SELECT {ITEM_COLUMNS} FROM items WHERE id = ?", (item_id,))
        return _row_to_item(r) if r else None

    def pick_newest_unscored_candidates(self, limit: int = 16) -> list[tuple]:
        return self.conn.query(
            "SELECT id, seq, png_relpath FROM items "
            "WHERE critic_status != 'scored' AND png_relpath != '' "
            "ORDER BY seq DESC LIMIT ?",
            (limit,),
        )

    def update_critic(self, item_id: str, score: dict, auto_drop: bool, skip_hf: bool) -> tuple[bool, list[str]]:
        """Update critic result atomically; returns (dropped, relpaths_to_remove)."""
        to_remove = []
        dropped = False
        with self.conn.lock:
            row = self.conn.query_one(
                "SELECT marked, webp_relpath, png_relpath, archive_state, created_at FROM items WHERE id = ?",
                (item_id,),
            )
            if not row:
                return False, []
            marked, wp, pp, astate, created_at = bool(row[0]), row[1], row[2], row[3], float(row[4])
            grade = str(score.get("grade") or "")
            keep_score = float(score["keep_score"]) if score.get("keep_score") is not None else None
            scored_at = float(score.get("scored_at") or created_at or time.time())
            cjson = json.dumps(score, ensure_ascii=False, separators=(",", ":"))
            rejected = 0
            new_wp, new_wb = wp, None
            new_pp, new_as = pp, astate
            if grade == "reject" and auto_drop and not marked:
                rejected = 1
                dropped = True
                if wp:
                    to_remove.append(wp)
                    new_wp = ""
                    new_wb = 0
                if skip_hf and astate == "pending":
                    if pp:
                        to_remove.append(pp)
                        new_pp = ""
                    new_as = "rejected"
            if new_wb is not None:
                self.conn.execute(
                    "UPDATE items SET critic_status='scored', critic_rejected=?, critic_grade=?, keep_score=?, "
                    "scored_at=?, critic_json=?, webp_relpath=?, webp_bytes=?, png_relpath=?, archive_state=? WHERE id=?",
                    (rejected, grade, keep_score, scored_at, cjson, new_wp, new_wb, new_pp, new_as, item_id),
                )
            else:
                self.conn.execute(
                    "UPDATE items SET critic_status='scored', critic_rejected=?, critic_grade=?, keep_score=?, "
                    "scored_at=?, critic_json=?, png_relpath=?, archive_state=? WHERE id=?",
                    (rejected, grade, keep_score, scored_at, cjson, new_pp, new_as, item_id),
                )
        return dropped, to_remove

    def enforce_product_ring_buffer(self, max_bytes: int) -> tuple[int, int, list[str]]:
        """Returns (pruned_count, remaining_bytes, webp_relpaths_to_remove)."""
        with self.conn.lock:
            r = self.conn.query_one("SELECT COALESCE(SUM(webp_bytes), 0) FROM items WHERE webp_relpath != ''")
            total = int(r[0]) if r else 0
            if total <= max_bytes:
                return 0, total, []
            rows = self.conn.query(
                "SELECT id, webp_relpath, webp_bytes FROM items WHERE webp_relpath != '' ORDER BY seq ASC"
            )
            to_prune_ids = []
            to_remove = []
            for iid, wp, wb in rows:
                if total <= max_bytes:
                    break
                total -= int(wb or 0)
                to_prune_ids.append((iid,))
                to_remove.append(wp)
            if to_prune_ids:
                self.conn.executemany(
                    "UPDATE items SET webp_relpath='', webp_bytes=0 WHERE id=?",
                    to_prune_ids,
                )
            return len(to_prune_ids), total, to_remove

    def prune_png_staging_if_needed(self, max_bytes: int) -> tuple[int, list[str]]:
        with self.conn.lock:
            r = self.conn.query_one(
                "SELECT COALESCE(SUM(png_bytes), 0) FROM items WHERE archive_state='pending' AND png_relpath != ''"
            )
            total = int(r[0]) if r else 0
            if total <= max_bytes:
                return 0, []
            rows = self.conn.query(
                "SELECT id, png_relpath, png_bytes FROM items "
                "WHERE archive_state='pending' AND png_relpath != '' ORDER BY seq ASC"
            )
            to_purge_ids = []
            to_remove = []
            for iid, pp, pb in rows:
                if total <= max_bytes:
                    break
                total -= int(pb or 0)
                to_purge_ids.append((iid,))
                to_remove.append(pp)
            if to_purge_ids:
                self.conn.executemany(
                    "UPDATE items SET png_relpath='', png_bytes=0, archive_state='purged' WHERE id=?",
                    to_purge_ids,
                )
            return len(to_purge_ids), to_remove

    def list_pending_pngs(self, limit: int = 500, critic_ok: bool = False, now_s: float = 0.0) -> list[dict]:
        if critic_ok and now_s > 0:
            rows = self.conn.query(
                f"SELECT {ITEM_COLUMNS} FROM items "
                "WHERE archive_state='pending' AND png_relpath != '' "
                "AND (critic_status = 'scored' OR (? - created_at) >= 60.0) "
                "ORDER BY seq ASC LIMIT ?",
                (now_s, limit),
            )
        else:
            rows = self.conn.query(
                f"SELECT {ITEM_COLUMNS} FROM items "
                "WHERE archive_state='pending' AND png_relpath != '' "
                "ORDER BY seq ASC LIMIT ?",
                (limit,),
            )
        return [_row_to_item(r) for r in rows]

    def mark_pngs_offloaded(self, ids: list[str]) -> tuple[int, list[str]]:
        if not ids:
            return 0, []
        to_remove = []
        updates = []
        with self.conn.lock:
            for iid in ids:
                r = self.conn.query_one("SELECT png_relpath, archive_state FROM items WHERE id = ?", (iid,))
                if not r:
                    continue
                if r[0]:
                    to_remove.append(r[0])
                new_as = "staged_remote" if r[1] == "pending" else r[1]
                updates.append((new_as, iid))
            if updates:
                self.conn.executemany(
                    "UPDATE items SET archive_state=?, png_relpath='', png_bytes=0 WHERE id=?",
                    updates,
                )
        return len(updates), to_remove

    def commit_shard_items(self, committed_items: list[dict], hf_repo: str, shard_name: str) -> list[str]:
        if not committed_items:
            return []
        to_remove = []
        updates = []
        with self.conn.lock:
            for ci in committed_items:
                iid = str(ci.get("id") or "")
                member = str(ci.get("member") or "")
                r = self.conn.query_one("SELECT png_relpath FROM items WHERE id = ?", (iid,))
                if not r:
                    continue
                if r[0]:
                    to_remove.append(r[0])
                updates.append((hf_repo, shard_name, member, iid))
            if updates:
                self.conn.executemany(
                    "UPDATE items SET archive_state='archived', hf_repo=?, hf_shard=?, hf_member=?, "
                    "png_relpath='', png_bytes=0 WHERE id=?",
                    updates,
                )
        return to_remove

    def set_marked(self, item_id: str, marked: bool) -> dict | None:
        ts = time.time() if marked else None
        with self.conn.lock:
            n = self.conn.execute(
                "UPDATE items SET marked=?, marked_at=? WHERE id=?",
                (1 if marked else 0, ts, item_id),
            )
            if n == 0:
                return None
            return self.get_item(item_id)

    def get_marks(self, limit: int = 500) -> list[dict]:
        rows = self.conn.query(
            f"SELECT {ITEM_COLUMNS} FROM items WHERE marked = 1 "
            "ORDER BY COALESCE(marked_at, 0) DESC, seq DESC LIMIT ?",
            (limit,),
        )
        return [_row_to_item(r) for r in rows]

    def get_all_marks(self) -> list[dict]:
        rows = self.conn.query(
            f"SELECT {ITEM_COLUMNS} FROM items WHERE marked = 1 ORDER BY seq ASC"
        )
        return [_row_to_item(r) for r in rows]

    def get_feed_manifest(
        self,
        after_seq: int,
        limit: int,
        desc: bool,
        include_pruned: bool,
        include_rejected: bool,
        only_keepers: bool,
        min_keep_explicit: bool,
        keep_th: float,
        hold_fresh: bool,
        now_s: float,
    ) -> tuple[int, int, list[dict]]:
        """Returns (eligible_latest_seq, total_product_bytes, matching_items)."""
        conds = []
        params = []
        if not include_pruned:
            conds.append("webp_relpath != ''")
        if not include_rejected:
            conds.append("critic_rejected = 0")
        if hold_fresh:
            conds.append("NOT (critic_status = 'pending' AND (? - created_at) < 30.0)")
            params.append(now_s)
        if only_keepers:
            conds.append("(marked = 1 OR (keep_score IS NOT NULL AND keep_score >= ?))")
            params.append(keep_th)
        elif min_keep_explicit:
            conds.append("(COALESCE(keep_score, 0.0) >= ?)")
            params.append(keep_th)

        where_elig = " AND ".join(conds) if conds else "1=1"
        order_dir = "DESC" if desc else "ASC"

        with self.conn.lock:
            r_max = self.conn.query_one(f"SELECT COALESCE(MAX(seq), 0) FROM items WHERE {where_elig}", tuple(params))
            elig_latest = int(r_max[0]) if r_max else 0

            r_pb = self.conn.query_one("SELECT COALESCE(SUM(webp_bytes), 0) FROM items WHERE webp_relpath != ''")
            pool_bytes = int(r_pb[0]) if r_pb else 0

            q_params = list(params)
            where_page = where_elig
            if after_seq > 0:
                where_page = f"({where_elig}) AND seq > ?"
                q_params.append(after_seq)
            q_params.append(limit)
            rows = self.conn.query(
                f"SELECT {ITEM_COLUMNS} FROM items WHERE {where_page} ORDER BY seq {order_dir} LIMIT ?",
                tuple(q_params),
            )
        return elig_latest, pool_bytes, [_row_to_item(r) for r in rows]

    def get_summary_metrics(self, keep_th: float, only_keepers: bool, now_s: float) -> dict:
        cutoff_24h = now_s - 86400.0
        with self.conn.lock:
            r_tot = self.conn.query_one("SELECT COUNT(*), COALESCE(MAX(seq), 0) FROM items")
            total_cnt, latest_seq = int(r_tot[0]), int(r_tot[1])

            r_prod = self.conn.query_one(
                "SELECT COUNT(*), COALESCE(SUM(webp_bytes), 0), COALESCE(MIN(seq), 0), COALESCE(MAX(seq), 0) "
                "FROM items WHERE webp_relpath != ''"
            )
            prod_cnt, prod_bytes, min_seq, max_seq = int(r_prod[0]), int(r_prod[1]), int(r_prod[2]), int(r_prod[3])

            r_png = self.conn.query_one(
                "SELECT COUNT(*), COALESCE(SUM(png_bytes), 0) FROM items WHERE archive_state='pending' AND png_relpath != ''"
            )
            png_cnt, png_bytes = int(r_png[0]), int(r_png[1])

            r_arch = self.conn.query_one(
                "SELECT "
                "SUM(CASE WHEN archive_state='archived' THEN 1 ELSE 0 END), "
                "SUM(CASE WHEN archive_state='purged' THEN 1 ELSE 0 END), "
                "SUM(CASE WHEN marked=1 THEN 1 ELSE 0 END), "
                "SUM(CASE WHEN critic_status='scored' THEN 1 ELSE 0 END), "
                "SUM(CASE WHEN critic_rejected=1 THEN 1 ELSE 0 END), "
                "SUM(CASE WHEN critic_rejected=0 AND keep_score IS NOT NULL AND keep_score >= ? THEN 1 ELSE 0 END), "
                "SUM(CASE WHEN critic_status != 'scored' AND png_relpath != '' THEN 1 ELSE 0 END) "
                "FROM items",
                (keep_th,),
            )
            archived_cnt = int(r_arch[0] or 0)
            purged_cnt = int(r_arch[1] or 0)
            marked_cnt = int(r_arch[2] or 0)
            critic_scored_cnt = int(r_arch[3] or 0)
            critic_rejected_cnt = int(r_arch[4] or 0)
            critic_keeper_cnt = int(r_arch[5] or 0)
            critic_pending_cnt = int(r_arch[6] or 0)

            r_24 = self.conn.query_one(
                "SELECT COUNT(*), "
                "SUM(CASE WHEN critic_rejected=1 OR critic_grade='reject' THEN 1 ELSE 0 END), "
                "SUM(CASE WHEN critic_rejected=0 AND critic_grade != 'reject' AND keep_score IS NOT NULL AND keep_score >= ? THEN 1 ELSE 0 END), "
                "AVG(COALESCE(keep_score, 0.0)) "
                "FROM items WHERE scored_at IS NOT NULL AND scored_at >= ?",
                (keep_th, cutoff_24h),
            )
            n24 = int(r_24[0] or 0)
            rej24 = int(r_24[1] or 0)
            keep24 = int(r_24[2] or 0)
            ok24 = max(0, n24 - rej24 - keep24)
            avg_keep24 = round(float(r_24[3]), 3) if (n24 and r_24[3] is not None) else 0.0

            if only_keepers:
                r_elig = self.conn.query_one(
                    "SELECT COUNT(*) FROM items WHERE webp_relpath != '' AND critic_rejected = 0 "
                    "AND (marked = 1 OR (keep_score IS NOT NULL AND keep_score >= ?))",
                    (keep_th,),
                )
            else:
                r_elig = self.conn.query_one(
                    "SELECT COUNT(*) FROM items WHERE webp_relpath != '' AND critic_rejected = 0"
                )
            eligible_prod_cnt = int(r_elig[0] or 0)

        return {
            "total_cnt": total_cnt,
            "latest_seq": latest_seq,
            "prod_cnt": prod_cnt,
            "prod_bytes": prod_bytes,
            "min_seq": min_seq,
            "max_seq": max_seq,
            "png_cnt": png_cnt,
            "png_bytes": png_bytes,
            "archived_cnt": archived_cnt,
            "purged_cnt": purged_cnt,
            "marked_cnt": marked_cnt,
            "critic_scored_cnt": critic_scored_cnt,
            "critic_rejected_cnt": critic_rejected_cnt,
            "critic_keeper_cnt": critic_keeper_cnt,
            "critic_pending_cnt": critic_pending_cnt,
            "n24": n24,
            "rej24": rej24,
            "keep24": keep24,
            "ok24": ok24,
            "avg_keep24": avg_keep24,
            "eligible_prod_cnt": eligible_prod_cnt,
        }

    def migrate_from_json(self, json_path: str) -> int:
        if not os.path.isfile(json_path):
            return 0
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not data:
            return 0
        t0 = time.time()
        self.insert_items_batch(data)
        print(f"[feed_db] migrated {len(data)} items from {json_path} in {time.time()-t0:.2f}s", flush=True)
        return len(data)
