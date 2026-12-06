import ctypes
import hashlib
import json
import logging
import os
import pickle
import re
import sqlite3
import unicodedata
from collections import OrderedDict
from contextlib import contextmanager
from copy import copy
from pathlib import Path
from threading import Lock, Thread
from time import monotonic, sleep, time

from nezubot_discrod.server_log import _date, embedding_text, text_hash
from nezubot_discrod.server_log_timing import stage

_BLAS_LOCK = Lock()
logger = logging.getLogger(__name__)


class DenseHits(list):
    def __init__(self, values, *, partial, coverage):
        super().__init__(values)
        self.partial = partial
        self.coverage = coverage


_MEANINGFUL_CHARS = re.compile(r"[0-9a-z\u3040-\u30ff\u3400-\u9fff]")


def embeddable_text(text):
    """Whether a message carries semantics worth learning as a dense vector.

    After NFKC normalization, fewer than two meaningful characters
    (alphanumerics, kana or kanji) means emoji-only, symbol-only,
    single-character or blank noise. Such messages stay out of the
    embedding queue and the pending count; the stored log row is untouched.
    """
    normalized = unicodedata.normalize("NFKC", text or "").casefold()
    return len(_MEANINGFUL_CHARS.findall(normalized)) >= 2


def embedding_prefix(model, *, query=False):
    """Instruction prefix for an embedding model lineage, or "".

    e5 models are trained with "query: "/"passage: " instructions and
    ruri-v3 with "検索クエリ: "/"検索文書: ". The prefix is part of the
    vector contract: stored document vectors were encoded with it, so
    queries (and newly embedded documents) must use the same one. An
    unknown lineage gets no prefix — never guess an instruction
    format, because a wrong prefix silently shifts every vector away
    from the stored ones.
    """
    name = (model or "").lower()
    if "e5" in name:
        return "query: " if query else "passage: "
    if name.startswith("cl-nagoya/ruri-v3"):
        return "検索クエリ: " if query else "検索文書: "
    return ""


def _blas_limiter(np):
    try:
        from threadpoolctl import threadpool_limits

        return threadpool_limits
    except ImportError:
        pass
    try:
        library = ctypes.CDLL(np._core._multiarray_umath.__file__)
    except (AttributeError, OSError):
        raise ImportError(
            "Install threadpoolctl to control this NumPy BLAS implementation"
        ) from None
    for prefix in ("scipy_openblas", "openblas"):
        for suffix in ("64_", "_64_", ""):
            get = getattr(library, f"{prefix}_get_num_threads{suffix}", None)
            set_threads = getattr(library, f"{prefix}_set_num_threads{suffix}", None)
            if get is None or set_threads is None:
                continue
            get.argtypes, get.restype = [], ctypes.c_int
            set_threads.argtypes, set_threads.restype = [ctypes.c_int], None

            @contextmanager
            def limit(*, limits, user_api, get=get, set_threads=set_threads):
                if user_api != "blas":
                    raise ValueError("Only BLAS thread limits are supported")
                previous = get()
                set_threads(limits)
                try:
                    yield
                finally:
                    set_threads(previous)

            return limit
    raise ImportError("Install threadpoolctl to control this NumPy BLAS implementation")


class DenseIndex:
    def __init__(self, store, embedder=None):
        import numpy as np

        self.np = np
        self.threadpool_limits = _blas_limiter(np)
        self.store = store
        if embedder is None:
            if getattr(store, "embedding_onnx_dir", None):
                from nezubot_discrod.local_embedder import LocalE5Embedder

                embedder = LocalE5Embedder(
                    store.embedding_onnx_dir, max_length=store.max_length
                )
            else:
                from fastembed import TextEmbedding

                embedder = TextEmbedding(store.model, threads=8, providers=["CPUExecutionProvider"])
                if "e5" in store.model.lower():
                    embedder.model.tokenizer.enable_truncation(max_length=store.max_length)
        self.embedder = embedder
        self.lock = Lock()
        self._query_gate = Lock()
        self._query_waiters = 0
        self.cache_lock = Lock()
        self.query_cache_lock = Lock()
        self.refresh_lock = Lock()
        self.refresh_thread = None
        self.last_refresh = 0
        self.snapshot = None
        self.snapshot_mode = False
        self.sequence = None
        self.model = store.model
        self.contextual = str(store.model or "").endswith("-ctx")
        # Seed from the store, like self.model above: starting at None
        # made the first sync of every process see a phantom static
        # model change and skip the disk-cache restore, so configuring
        # a static model forced a full rebuild on every start. The
        # restore itself re-validates the model pair from the cache
        # metadata, so seeding the comparison is safe.
        self.static_model = getattr(store, "static_model", None)
        # Hybrid retrieval: an optional second dense path (e.g. a
        # fine-tuned model) whose vectors live under aux_model. It needs
        # its own query encoder (an ONNX dir or an injected embedder);
        # without one it stays off and search is exactly as before.
        self.aux_model = getattr(store, "hybrid_model", None)
        self.aux_onnx_dir = getattr(store, "hybrid_onnx_dir", None)
        self._aux_embedder_arg = getattr(store, "_hybrid_embedder", None)
        if not (self.aux_model and (self.aux_onnx_dir or self._aux_embedder_arg)):
            self.aux_model = None
        self.aux_embedder = None
        self.aux_failed = False
        self.aux_ids = {}
        self.aux_matrix = None
        self.aux_size = 0
        self.aux_reserve_hint = 0
        self.aux_channels = np.empty(0, dtype=np.int32)
        self.aux_authors = np.empty(0, dtype=np.int32)
        self.aux_channel_names = np.empty(0, dtype=np.int32)
        self.aux_dates = np.empty(0, dtype="S32")
        self.aux_active = np.empty(0, dtype=bool)
        self.aux_message_ids = []
        self.aux_sort_keys = []
        self.aux_versions = []
        self.aux_sequence = None
        self.aux_queries = OrderedDict()
        self.rebuilds = 0
        self._disk_save_lock = Lock()
        self._disk_save_at = 0.0
        self._disk_save_sequence = None
        self.ids = {}
        self.matrix = None
        self.size = 0
        self.reserve_hint = 0
        self.channels = np.empty(0, dtype=np.int32)
        self.authors = np.empty(0, dtype=np.int32)
        self.channel_names = np.empty(0, dtype=np.int32)
        self.dates = np.empty(0, dtype="S32")
        self.active = np.empty(0, dtype=bool)
        self.channel_codes = {}
        self.author_codes = {}
        self.channel_name_codes = {}
        self.message_ids = []
        self.sort_keys = []
        self.versions = []
        self.queries = OrderedDict()
        self.scope_coverage = OrderedDict()
        self.query_cache_size = 128
        self.pending = sqlite3.connect(":memory:", check_same_thread=False)
        self.pending.executescript("""
            CREATE TABLE messages (
                id TEXT PRIMARY KEY, channel_id TEXT, channel_name TEXT, author_id TEXT,
                author_name TEXT, created_at TEXT, deleted INTEGER DEFAULT 0
            );
            CREATE INDEX pending_channel_date ON messages(channel_id, created_at);
            CREATE INDEX pending_author_id ON messages(channel_id, author_id, created_at);
            CREATE INDEX pending_author_name ON messages(channel_id, author_name, created_at);
            CREATE TABLE deleted_messages (id TEXT PRIMARY KEY);
        """)

    def encode(self, texts, *, query=False):
        return self._encode_with(self.embedder, self.store.model, texts, query=query)

    def _encode_with(self, embedder, model, texts, *, query=False):
        prefix = embedding_prefix(model, query=query)
        if query:
            # Register as a waiting query so passage (document) encoding
            # yields the embedder between batches instead of re-acquiring
            # the lock ahead of an interactive query (audit F3).
            with self._query_gate:
                self._query_waiters += 1
        elif self._query_waiters:
            while True:
                with self._query_gate:
                    if not self._query_waiters:
                        break
                sleep(0.005)
        try:
            with stage("query_lock_wait" if query else "passage_lock_wait"):
                self.lock.acquire()
        except BaseException:
            if query:
                with self._query_gate:
                    self._query_waiters -= 1
            raise
        try:
            vectors = self.np.asarray(
                list(embedder.embed([prefix + text for text in texts])),
                dtype=self.np.float32,
            )
        finally:
            self.lock.release()
            if query:
                with self._query_gate:
                    self._query_waiters -= 1
        if (
            vectors.ndim != 2
            or len(vectors) != len(texts)
            or not vectors.shape[1]
            or not self.np.isfinite(vectors).all()
        ):
            raise ValueError("Invalid embedding output")
        norms = self.np.linalg.norm(vectors, axis=1, keepdims=True)
        if (norms == 0).any():
            raise ValueError("Zero embedding output")
        return vectors / norms

    def _embedding_order(self, rows, texts=None):
        if texts is None:
            texts = [embedding_text(row) for row in rows]
            order = self._length_order(texts)
            return [rows[i] for i in order]
        texts = list(texts)
        if len(texts) != len(rows):
            raise ValueError("texts must align with rows")
        order = self._length_order(texts)
        return [rows[i] for i in order], [texts[i] for i in order]

    def _length_order(self, texts):
        tokenizer = getattr(getattr(self.embedder, "model", None), "tokenizer", None)
        if tokenizer is None:
            lengths = list(map(len, texts))
        else:
            prefix = embedding_prefix(self.store.model, query=False)
            with self.lock:
                lengths = [sum(value.attention_mask) for value in
                           tokenizer.encode_batch([prefix + text for text in texts])]
        return sorted(range(len(texts)), key=lengths.__getitem__)

    def _contextual_texts(self, rows, parent_by_id):
        texts = []
        for row in rows:
            parent = None
            reply_to = row["reply_to"] if "reply_to" in row.keys() else None
            if reply_to:
                parent = parent_by_id.get(str(reply_to))
            if parent is not None:
                texts.append(
                    f"{parent['author_name']}: {parent['text'][:100]}\n"
                    f"{row['author_name']}: {row['text']}"
                )
            else:
                texts.append(embedding_text(row))
        return texts

    def embed_pending(self, batch_size, progress, stop):
        total = 0
        limit = max(1024, batch_size)
        deferred = True
        while deferred and not stop.is_set():
            deferred = False
            cursor = None
            while not stop.is_set():
                with self.store.connect() as db:
                    query = """
                        SELECT m.* FROM messages m LEFT JOIN message_vectors v
                        ON v.message_id = m.id AND v.model = ?
                        WHERE m.deleted = 0
                        AND NOT EXISTS (SELECT 1 FROM deleted_messages d WHERE d.id = m.id)
                        AND m.is_bot = 0 AND length(trim(m.text)) >= 2
                        AND v.message_id IS NULL
                    """
                    params = [self.store.model]
                    if cursor is not None:
                        # Noise rows are never embedded, so page past every
                        # scanned row instead of refetching the same head.
                        # Pending rows are embedded newest first so recent
                        # conversations become searchable earliest.
                        query += ("AND (m.created_at < ? OR "
                                  "(m.created_at = ? AND m.id < ?)) ")
                        params += [cursor[0], cursor[0], cursor[1]]
                    query += "ORDER BY m.created_at DESC, m.id DESC LIMIT ?"
                    fetched = db.execute(query, (*params, limit)).fetchall()
                    parent_by_id = {}
                    if self.contextual and fetched:
                        parent_ids = sorted({
                            str(row["reply_to"]) for row in fetched
                            if row["reply_to"]
                        })
                        if parent_ids:
                            parent_by_id = {
                                str(parent["id"]): parent
                                for parent in db.execute(
                                    "SELECT * FROM messages WHERE id IN "
                                    f"({','.join('?' for _ in parent_ids)})",
                                    parent_ids,
                                ).fetchall()
                            }
                if not fetched:
                    break
                cursor = fetched[-1]["created_at"], fetched[-1]["id"]
                rows = [row for row in fetched if embeddable_text(row["text"])]
                if not rows:
                    if len(fetched) < limit:
                        break
                    continue
                if self.contextual:
                    texts = self._contextual_texts(rows, parent_by_id)
                    rows, texts = self._embedding_order(rows, texts)
                else:
                    rows = self._embedding_order(rows)
                    texts = None
                for start in range(0, len(rows), batch_size):
                    if stop.is_set():
                        break
                    batch = rows[start:start + batch_size]
                    if texts is not None:
                        batch_texts = texts[start:start + batch_size]
                    else:
                        batch_texts = [embedding_text(row) for row in batch]
                    vectors = self.encode(batch_texts)
                    with self.store.connect() as db:
                        db.execute("BEGIN IMMEDIATE")
                        written = 0
                        for row, vector in zip(batch, vectors, strict=True):
                            current = db.execute(
                                "SELECT m.*, v.text_hash AS vector_hash, "
                                "EXISTS (SELECT 1 FROM deleted_messages d WHERE d.id = m.id) "
                                "AS tombstoned FROM messages m LEFT JOIN message_vectors v "
                                "ON v.message_id = m.id AND v.model = ? WHERE m.id = ?",
                                (self.store.model, row["id"]),
                            ).fetchone()
                            if (
                                current is None or current["deleted"] or current["tombstoned"]
                                or current["is_bot"]
                            ):
                                continue
                            current_hash = text_hash(current)
                            if current_hash != text_hash(row):
                                # Edited while encoding; rescan afterwards
                                # so the new text is embedded by this call.
                                deferred = True
                                continue
                            if current["vector_hash"] == current_hash:
                                continue
                            db.execute(
                                "INSERT OR REPLACE INTO message_vectors VALUES (?, ?, ?, ?, ?)",
                                (
                                    row["id"], self.store.model, current_hash, len(vector),
                                    vector.astype("<f2").tobytes(),
                                ),
                            )
                            written += 1
                            total += 1
                        if written:
                            db.execute(
                                "UPDATE log_state SET generation = generation + 1 WHERE id = 1"
                            )
                    if progress is not None:
                        progress(total)
                    if self.snapshot_mode:
                        self.request_refresh()
                if len(fetched) < limit:
                    break
        return total

    def _reserve(self, count, dimensions):
        if self.matrix is not None and self.matrix.shape[1] != dimensions:
            raise ValueError("Inconsistent vector dimensions")
        if self.matrix is not None and len(self.matrix) >= count:
            return
        capacity = max(1024, count, self.reserve_hint, int(self.size * 1.5))
        self.reserve_hint = 0
        matrix = self.np.empty((capacity, dimensions), dtype=self.np.float32)
        channels = self.np.empty(capacity, dtype=self.np.int32)
        authors = self.np.empty(capacity, dtype=self.np.int32)
        channel_names = self.np.empty(capacity, dtype=self.np.int32)
        dates = self.np.empty(capacity, dtype="S32")
        active = self.np.zeros(capacity, dtype=bool)
        if self.matrix is not None:
            matrix[:self.size] = self.matrix[:self.size]
            channels[:self.size] = self.channels[:self.size]
            authors[:self.size] = self.authors[:self.size]
            channel_names[:self.size] = self.channel_names[:self.size]
            dates[:self.size] = self.dates[:self.size]
            active[:self.size] = self.active[:self.size]
        self.matrix, self.channels, self.authors, self.active = matrix, channels, authors, active
        self.channel_names, self.dates = channel_names, dates

    def _load(self, rows):
        for row in rows:
            message_id = row["id"]
            index = self.ids.get(message_id)
            if index is not None:
                self.active[index] = False
            self.pending.execute("DELETE FROM messages WHERE id = ?", (message_id,))
            if (
                row["deleted"] or row["tombstoned"] or row["is_bot"]
                or len(row["text"].strip()) < 2
            ):
                continue
            if row["vector"] is None or row["vector_hash"] != text_hash(row):
                if embeddable_text(row["text"]):
                    self.pending.execute(
                        "INSERT INTO messages VALUES (?, ?, ?, ?, ?, ?, 0)",
                        tuple(row[key] for key in (
                            "id", "channel_id", "channel_name", "author_id",
                            "author_name", "created_at"
                        )),
                    )
                continue
            vector = self.np.frombuffer(row["vector"], dtype="<f2").astype(self.np.float32)
            norm = self.np.linalg.norm(vector)
            if (
                len(vector) != row["dimensions"] or not len(vector)
                or not self.np.isfinite(vector).all() or norm == 0
            ):
                raise ValueError("Invalid stored vector")
            if self.snapshot_mode:
                # Published matrix rows are immutable; edits append a new version.
                index = None
            self._reserve(self.size + (index is None), len(vector))
            if index is None:
                index = self.size
                self.size += 1
                self.ids[message_id] = index
                self.message_ids.append(message_id)
                self.sort_keys.append(None)
                self.versions.append(None)
            self.matrix[index] = vector / norm
            self.versions[index] = (row["vector_hash"], row["dimensions"],
                                    hashlib.sha256(row["vector"]).digest())
            self.channels[index] = self.channel_codes.setdefault(
                row["channel_id"], len(self.channel_codes)
            )
            self.authors[index] = self.author_codes.setdefault(
                row["author_id"], len(self.author_codes)
            )
            self.channel_names[index] = self.channel_name_codes.setdefault(
                row["channel_name"], len(self.channel_name_codes)
            )
            self.dates[index] = row["created_at"].encode("ascii")
            self.sort_keys[index] = (row["channel_id"], row["created_at"], message_id)
            self.active[index] = True

    def _select_params(self, static_model):
        return (self.model, static_model) if static_model else (self.model,)

    def _sync(self, db):
        sequence = db.execute("SELECT sequence FROM dense_state WHERE id = 1").fetchone()[0]
        if self.sequence is not None and sequence < self.sequence:
            return False
        static_model = getattr(self.store, "static_model", None)
        static_changed = self.static_model != static_model
        if sequence != self.sequence or self.model != self.store.model or static_changed:
            self.scope_coverage.clear()
        if static_model:
            # Static-distillation cascade: the primary model's vector wins;
            # a static vector fills in only where the primary has none yet.
            select = """
                SELECT m.*, COALESCE(v.text_hash, vs.text_hash) AS vector_hash,
                    COALESCE(v.vector, vs.vector) AS vector,
                    COALESCE(v.dimensions, vs.dimensions) AS dimensions,
                    EXISTS (SELECT 1 FROM deleted_messages d WHERE d.id = m.id) AS tombstoned
                FROM messages m
                LEFT JOIN message_vectors v ON v.message_id = m.id AND v.model = ?
                LEFT JOIN message_vectors vs ON vs.message_id = m.id AND vs.model = ?
            """
        else:
            select = """
                SELECT m.*, v.text_hash AS vector_hash, v.vector, v.dimensions,
                    EXISTS (SELECT 1 FROM deleted_messages d WHERE d.id = m.id) AS tombstoned
                FROM messages m LEFT JOIN message_vectors v ON v.message_id = m.id AND v.model = ?
            """
        rebuilt = False
        if (self.sequence is None or self.model != self.store.model or static_changed
                or self.snapshot_mode and self.size > max(1024, len(self.ids) * 2)):
            restored = (
                self.sequence is None
                and self.model == self.store.model
                and not static_changed
                and self._restore_disk_cache()
            )
            if not restored:
                rebuilt = True
                self.ids.clear()
                self.message_ids.clear()
                self.sort_keys.clear()
                self.versions.clear()
                self.channel_codes.clear()
                self.author_codes.clear()
                self.channel_name_codes.clear()
                self.size = 0
                self.matrix = None
                if static_model:
                    self.reserve_hint = db.execute(
                        "SELECT count(*) FROM message_vectors WHERE model IN (?, ?)",
                        (self.store.model, static_model),
                    ).fetchone()[0] + 1024
                else:
                    self.reserve_hint = db.execute(
                        "SELECT count(*) FROM message_vectors WHERE model = ?",
                        (self.store.model,),
                    ).fetchone()[0] + 1024
                self.pending.execute("DELETE FROM messages")
                with self.query_cache_lock:
                    self.queries.clear()
                self.model = self.store.model
                self.static_model = static_model
                self.rebuilds += 1
                rows = db.execute(select + " ORDER BY m.channel_id, m.created_at, m.id",
                                  self._select_params(static_model))
                while batch := rows.fetchmany(512):
                    self._load(batch)
        if not rebuilt and sequence != self.sequence:
            changed = [row[0] for row in db.execute(
                "SELECT message_id FROM dense_changes WHERE version > ?", (self.sequence,)
            )]
            for start in range(0, len(changed), 500):
                batch = changed[start:start + 500]
                for message_id in batch:
                    if (index := self.ids.get(message_id)) is not None:
                        self.active[index] = False
                    self.pending.execute("DELETE FROM messages WHERE id = ?", (message_id,))
                self._load(db.execute(
                    select + f" WHERE m.id IN ({','.join('?' for _ in batch)})",
                    (*self._select_params(static_model), *batch),
                ))
        self.pending.commit()
        self.sequence = sequence
        return True

    # -- On-disk snapshot cache -------------------------------------------
    # A full snapshot build scans every stored vector (minutes under
    # load), which left dense search unavailable after every restart.
    # The published snapshot is therefore also written to a cache
    # directory next to the database; on the first sync of a new
    # process the index is restored from it in seconds and the normal
    # incremental dense_changes catch-up takes it from the saved
    # sequence to the current one. The cache is strictly best-effort:
    # any format, model or integrity mismatch falls back to the full
    # rebuild, and per-message version validation at search time still
    # filters entries that changed after the save.
    _DISK_FORMAT = 1
    _DISK_SAVE_MIN_INTERVAL = 600.0
    _DISK_SAVE_MIN_CHANGES = 20000

    def _disk_cache_dir(self):
        path = getattr(self.store, "path", None)
        if path is None:
            return None
        path = Path(path)
        return path.parent / (path.name + ".dense-cache")

    def _maybe_save_disk_cache(self, snapshot):
        if snapshot is None or snapshot.sequence is None or not snapshot.size:
            return
        last = self._disk_save_sequence
        if last is not None:
            if snapshot.sequence == last:
                return
            if (
                snapshot.sequence - last < self._DISK_SAVE_MIN_CHANGES
                and monotonic() - self._disk_save_at < self._DISK_SAVE_MIN_INTERVAL
            ):
                return
        if not self._disk_save_lock.acquire(blocking=False):
            return
        try:
            self._save_disk_cache(snapshot)
            self._disk_save_sequence = snapshot.sequence
            self._disk_save_at = monotonic()
        except Exception:
            logger.warning("Dense snapshot disk save failed", exc_info=True)
        finally:
            self._disk_save_lock.release()

    def _save_disk_cache(self, snap):
        np = self.np
        directory = self._disk_cache_dir()
        if directory is None:
            return
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock_path = directory / "save.lock"
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            # Another process is saving (or died mid-save): only a stale
            # lock may be taken over.
            try:
                if time() - lock_path.stat().st_mtime < 900:
                    return
                lock_path.unlink()
                fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except (FileNotFoundError, FileExistsError):
                return
        os.close(fd)
        tmp = directory / f".tmp-{os.getpid()}"
        try:
            tmp.mkdir(mode=0o700, exist_ok=True)
            names = []

            def put_array(name, array):
                with open(tmp / name, "wb") as handle:
                    np.save(handle, array, allow_pickle=False)
                names.append(name)

            put_array("matrix.npy", snap.matrix[:snap.size])
            put_array("channels.npy", snap.channels[:snap.size])
            put_array("authors.npy", snap.authors[:snap.size])
            put_array("channel_names.npy", snap.channel_names[:snap.size])
            put_array("dates.npy", snap.dates[:snap.size])
            put_array("active.npy", snap.active[:snap.size])
            aux = snap.aux_model is not None and snap.aux_matrix is not None \
                and snap.aux_size > 0
            if aux:
                put_array("aux_matrix.npy", snap.aux_matrix[:snap.aux_size])
                put_array("aux_channels.npy", snap.aux_channels[:snap.aux_size])
                put_array("aux_authors.npy", snap.aux_authors[:snap.aux_size])
                put_array("aux_channel_names.npy",
                          snap.aux_channel_names[:snap.aux_size])
                put_array("aux_dates.npy", snap.aux_dates[:snap.aux_size])
                put_array("aux_active.npy", snap.aux_active[:snap.aux_size])
            lists = {
                "message_ids": snap.message_ids,
                "versions": snap.versions,
                "aux_message_ids": snap.aux_message_ids if aux else [],
                "aux_versions": snap.aux_versions if aux else [],
                "channel_codes": snap.channel_codes,
                "author_codes": snap.author_codes,
                "channel_name_codes": snap.channel_name_codes,
                "pending_rows": [
                    tuple(row) for row in snap.pending.execute(
                        "SELECT id, channel_id, channel_name, author_id, "
                        "author_name, created_at, deleted FROM messages"
                    )
                ],
                "pending_deleted": [
                    row[0] for row in snap.pending.execute(
                        "SELECT id FROM deleted_messages"
                    )
                ],
            }
            with open(tmp / "lists.pkl", "wb") as handle:
                pickle.dump(lists, handle, protocol=4)
            names.append("lists.pkl")
            files = {}
            for name in names:
                target = tmp / name
                digest = hashlib.sha256()
                with open(target, "rb") as handle:
                    while chunk := handle.read(1 << 23):
                        digest.update(chunk)
                files[name] = {
                    "sha256": digest.hexdigest(),
                    "bytes": target.stat().st_size,
                }
            meta = {
                "format": self._DISK_FORMAT,
                "model": snap.model,
                "static_model": snap.static_model,
                "aux_model": snap.aux_model if aux else None,
                "sequence": snap.sequence,
                "size": snap.size,
                "aux_size": snap.aux_size if aux else 0,
                "dimensions": int(snap.matrix.shape[1]),
                "aux_dimensions": int(snap.aux_matrix.shape[1]) if aux else 0,
                "saved_at": time(),
                "files": files,
            }
            with open(tmp / "meta.json", "w") as handle:
                json.dump(meta, handle)
            # Data files first, meta last: a reader that sees the new
            # meta with old data (or vice versa) fails the hash check
            # and rebuilds instead of trusting a torn cache.
            for name in names:
                os.replace(tmp / name, directory / name)
            os.replace(tmp / "meta.json", directory / "meta.json")
        finally:
            try:
                tmp.rmdir()
            except OSError:
                pass
            try:
                lock_path.unlink()
            except FileNotFoundError:
                pass

    def _restore_disk_cache(self):
        """Populate this index from the on-disk cache. False on any
        mismatch or corruption; the caller then does the full rebuild."""
        np = self.np
        directory = self._disk_cache_dir()
        if directory is None:
            return False
        try:
            meta = json.loads((directory / "meta.json").read_text())
            if meta.get("format") != self._DISK_FORMAT:
                return False
            if meta.get("model") != self.store.model:
                return False
            if meta.get("static_model") != getattr(self.store, "static_model", None):
                return False
            if meta.get("aux_model") is not None \
                    and meta.get("aux_model") != self.aux_model:
                return False
            for name, info in meta["files"].items():
                target = directory / name
                if target.stat().st_size != info["bytes"]:
                    return False
                digest = hashlib.sha256()
                with open(target, "rb") as handle:
                    while chunk := handle.read(1 << 23):
                        digest.update(chunk)
                if digest.hexdigest() != info["sha256"]:
                    return False

            def load(name):
                with open(directory / name, "rb") as handle:
                    return np.load(handle, allow_pickle=False)

            size = int(meta["size"])
            matrix = load("matrix.npy")
            channels = load("channels.npy")
            authors = load("authors.npy")
            channel_names = load("channel_names.npy")
            dates = load("dates.npy")
            active = load("active.npy")
            if matrix.shape != (size, int(meta["dimensions"])):
                return False
            if not (len(channels) == len(authors) == len(channel_names)
                    == len(dates) == len(active) == size):
                return False
            with open(directory / "lists.pkl", "rb") as handle:
                lists = pickle.load(handle)  # noqa: S301 - own private cache file
            message_ids = [str(value) for value in lists["message_ids"]]
            versions = list(lists["versions"])
            if len(message_ids) != size or len(versions) != size:
                return False
            channel_codes = {str(k): int(v) for k, v in lists["channel_codes"].items()}
            author_codes = {str(k): int(v) for k, v in lists["author_codes"].items()}
            channel_name_codes = {
                str(k): int(v) for k, v in lists["channel_name_codes"].items()
            }
            inverse_channels = {code: cid for cid, code in channel_codes.items()}
            sort_keys = [
                (
                    inverse_channels[int(channels[i])],
                    dates[i].decode("ascii"),
                    message_ids[i],
                )
                for i in range(size)
            ]
            aux_size = int(meta["aux_size"])
            aux_state = None
            if aux_size and self.aux_model is not None:
                aux_matrix = load("aux_matrix.npy")
                aux_channels = load("aux_channels.npy")
                aux_authors = load("aux_authors.npy")
                aux_channel_names = load("aux_channel_names.npy")
                aux_dates = load("aux_dates.npy")
                aux_active = load("aux_active.npy")
                if aux_matrix.shape != (aux_size, int(meta["aux_dimensions"])):
                    return False
                if not (len(aux_channels) == len(aux_authors)
                        == len(aux_channel_names) == len(aux_dates)
                        == len(aux_active) == aux_size):
                    return False
                aux_message_ids = [str(v) for v in lists["aux_message_ids"]]
                aux_versions = list(lists["aux_versions"])
                if len(aux_message_ids) != aux_size or len(aux_versions) != aux_size:
                    return False
                aux_sort_keys = [
                    (
                        inverse_channels[int(aux_channels[i])],
                        aux_dates[i].decode("ascii"),
                        aux_message_ids[i],
                    )
                    for i in range(aux_size)
                ]
                aux_state = (
                    aux_matrix, aux_channels, aux_authors, aux_channel_names,
                    aux_dates, aux_active, aux_message_ids, aux_versions,
                    aux_sort_keys,
                )
        except Exception:
            logger.warning(
                "Dense snapshot disk cache unusable; rebuilding", exc_info=True
            )
            return False
        self.matrix = np.array(matrix, dtype=np.float32)
        self.channels = np.array(channels, dtype=np.int32)
        self.authors = np.array(authors, dtype=np.int32)
        self.channel_names = np.array(channel_names, dtype=np.int32)
        self.dates = np.array(dates, dtype="S32")
        self.active = np.array(active, dtype=bool)
        self.size = size
        self.ids = {message_id: i for i, message_id in enumerate(message_ids)}
        self.message_ids = message_ids
        self.versions = versions
        self.sort_keys = sort_keys
        self.channel_codes = channel_codes
        self.author_codes = author_codes
        self.channel_name_codes = channel_name_codes
        self.model = self.store.model
        self.static_model = getattr(self.store, "static_model", None)
        self.sequence = int(meta["sequence"])
        self.pending.execute("DELETE FROM messages")
        self.pending.execute("DELETE FROM deleted_messages")
        self.pending.executemany(
            "INSERT OR REPLACE INTO messages VALUES (?, ?, ?, ?, ?, ?, ?)",
            [tuple(row) for row in lists["pending_rows"]],
        )
        self.pending.executemany(
            "INSERT OR IGNORE INTO deleted_messages VALUES (?)",
            [(value,) for value in lists["pending_deleted"]],
        )
        self.pending.commit()
        if aux_state is not None:
            (
                aux_matrix, aux_channels, aux_authors, aux_channel_names,
                aux_dates, aux_active, aux_message_ids, aux_versions,
                aux_sort_keys,
            ) = aux_state
            self.aux_matrix = np.array(aux_matrix, dtype=np.float32)
            self.aux_channels = np.array(aux_channels, dtype=np.int32)
            self.aux_authors = np.array(aux_authors, dtype=np.int32)
            self.aux_channel_names = np.array(aux_channel_names, dtype=np.int32)
            self.aux_dates = np.array(aux_dates, dtype="S32")
            self.aux_active = np.array(aux_active, dtype=bool)
            self.aux_size = aux_size
            self.aux_ids = {
                message_id: i for i, message_id in enumerate(aux_message_ids)
            }
            self.aux_message_ids = aux_message_ids
            self.aux_versions = aux_versions
            self.aux_sort_keys = aux_sort_keys
            self.aux_sequence = int(meta["sequence"])
        logger.info(
            "Dense snapshot restored from disk cache: %d vectors at sequence %d",
            size, self.sequence,
        )
        return True

    def _query_vector(self, query):
        key = self.store.model, self.store.max_length, query
        with self.query_cache_lock:
            vector = self.queries.get(key)
        if vector is None:
            vector = self.encode([query], query=True)[0]
        with self.query_cache_lock:
            self.queries[key] = vector
            self.queries.move_to_end(key)
            while len(self.queries) > self.query_cache_size:
                self.queries.popitem(last=False)
        return vector

    def _aux_encoder(self):
        if self.aux_embedder is None and not self.aux_failed:
            try:
                if self._aux_embedder_arg is not None:
                    self.aux_embedder = self._aux_embedder_arg
                else:
                    from nezubot_discrod.local_embedder import LocalE5Embedder

                    self.aux_embedder = LocalE5Embedder(
                        self.aux_onnx_dir, max_length=self.store.max_length
                    )
            except Exception:
                self.aux_failed = True
                logger.warning(
                    "Hybrid embedder unavailable; hybrid search disabled", exc_info=True
                )
        return self.aux_embedder

    def _aux_query_vector(self, query):
        key = self.aux_model, self.store.max_length, query
        with self.query_cache_lock:
            vector = self.aux_queries.get(key)
        if vector is None:
            embedder = self._aux_encoder()
            if embedder is None:
                return None
            vector = self._encode_with(embedder, self.aux_model, [query], query=True)[0]
        with self.query_cache_lock:
            self.aux_queries[key] = vector
            self.aux_queries.move_to_end(key)
            while len(self.aux_queries) > self.query_cache_size:
                self.aux_queries.popitem(last=False)
        return vector

    def _aux_reserve(self, count, dimensions):
        if self.aux_matrix is not None and self.aux_matrix.shape[1] != dimensions:
            raise ValueError("Inconsistent hybrid vector dimensions")
        if self.aux_matrix is not None and len(self.aux_matrix) >= count:
            return
        capacity = max(1024, count, self.aux_reserve_hint, int(self.aux_size * 1.5))
        self.aux_reserve_hint = 0
        matrix = self.np.empty((capacity, dimensions), dtype=self.np.float32)
        channels = self.np.empty(capacity, dtype=self.np.int32)
        authors = self.np.empty(capacity, dtype=self.np.int32)
        channel_names = self.np.empty(capacity, dtype=self.np.int32)
        dates = self.np.empty(capacity, dtype="S32")
        active = self.np.zeros(capacity, dtype=bool)
        if self.aux_matrix is not None:
            matrix[:self.aux_size] = self.aux_matrix[:self.aux_size]
            channels[:self.aux_size] = self.aux_channels[:self.aux_size]
            authors[:self.aux_size] = self.aux_authors[:self.aux_size]
            channel_names[:self.aux_size] = self.aux_channel_names[:self.aux_size]
            dates[:self.aux_size] = self.aux_dates[:self.aux_size]
            active[:self.aux_size] = self.aux_active[:self.aux_size]
        self.aux_matrix, self.aux_channels, self.aux_authors = matrix, channels, authors
        self.aux_channel_names, self.aux_dates, self.aux_active = (
            channel_names, dates, active
        )

    def _aux_place(self, row):
        message_id = row["id"]
        index = self.aux_ids.get(message_id)
        if index is not None:
            self.aux_active[index] = False
        if (
            row["deleted"] or row["tombstoned"] or row["is_bot"]
            or len(row["text"].strip()) < 2
        ):
            return
        if row["vector"] is None or row["vector_hash"] != text_hash(row):
            # No hybrid vector (or a stale one): the message is simply
            # absent from the hybrid path until the embedder catches up.
            return
        vector = self.np.frombuffer(row["vector"], dtype="<f2").astype(self.np.float32)
        norm = self.np.linalg.norm(vector)
        if (
            len(vector) != row["dimensions"] or not len(vector)
            or not self.np.isfinite(vector).all() or norm == 0
        ):
            raise ValueError("Invalid stored hybrid vector")
        if self.snapshot_mode:
            index = None
        self._aux_reserve(self.aux_size + (index is None), len(vector))
        if index is None:
            index = self.aux_size
            self.aux_size += 1
            self.aux_ids[message_id] = index
            self.aux_message_ids.append(message_id)
            self.aux_sort_keys.append(None)
            self.aux_versions.append(None)
        self.aux_matrix[index] = vector / norm
        self.aux_versions[index] = (row["vector_hash"], row["dimensions"],
                                    hashlib.sha256(row["vector"]).digest())
        self.aux_channels[index] = self.channel_codes.setdefault(
            row["channel_id"], len(self.channel_codes)
        )
        self.aux_authors[index] = self.author_codes.setdefault(
            row["author_id"], len(self.author_codes)
        )
        self.aux_channel_names[index] = self.channel_name_codes.setdefault(
            row["channel_name"], len(self.channel_name_codes)
        )
        self.aux_dates[index] = row["created_at"].encode("ascii")
        self.aux_sort_keys[index] = (row["channel_id"], row["created_at"], message_id)
        self.aux_active[index] = True

    _AUX_SELECT = """
        SELECT m.*, v.text_hash AS vector_hash, v.vector, v.dimensions,
            EXISTS (SELECT 1 FROM deleted_messages d WHERE d.id = m.id) AS tombstoned
        FROM messages m JOIN message_vectors v ON v.message_id = m.id AND v.model = ?
    """

    def _aux_sync(self, db):
        if self.aux_model is None:
            return
        sequence = db.execute(
            "SELECT sequence FROM dense_state WHERE id = 1"
        ).fetchone()[0]
        if self.aux_sequence is not None and sequence == self.aux_sequence:
            return
        full = (
            self.aux_sequence is None
            or self.snapshot_mode and self.aux_size > max(1024, len(self.aux_ids) * 2)
        )
        if full:
            self.aux_ids.clear()
            self.aux_message_ids.clear()
            self.aux_sort_keys.clear()
            self.aux_versions.clear()
            self.aux_size = 0
            self.aux_matrix = None
            self.aux_reserve_hint = db.execute(
                "SELECT count(*) FROM message_vectors WHERE model = ?",
                (self.aux_model,),
            ).fetchone()[0] + 1024
            rows = db.execute(
                self._AUX_SELECT + " ORDER BY m.channel_id, m.created_at, m.id",
                (self.aux_model,),
            )
            while batch := rows.fetchmany(512):
                for row in batch:
                    self._aux_place(row)
        else:
            changed = [row[0] for row in db.execute(
                "SELECT message_id FROM dense_changes WHERE version > ?",
                (self.aux_sequence,),
            )]
            for start in range(0, len(changed), 500):
                batch = changed[start:start + 500]
                for message_id in batch:
                    if (index := self.aux_ids.get(message_id)) is not None:
                        self.aux_active[index] = False
                rows = db.execute(
                    self._AUX_SELECT
                    + f" WHERE m.id IN ({','.join('?' for _ in batch)})",
                    (self.aux_model, *batch),
                )
                for row in rows:
                    self._aux_place(row)
        self.aux_sequence = sequence

    def search_aux_snapshot(self, *args, **kwargs):
        snapshot = self.snapshot
        self.request_refresh()
        if snapshot is None or snapshot.aux_model is None or snapshot.aux_matrix is None:
            return None
        return snapshot.search_aux(*args, **kwargs, synchronize=False)

    def search_aux(
        self, db, query, channel_ids, where, args, limit, *, author_ids=None,
        channel=None, after=None, before=None, synchronize=True,
    ):
        """Dense search over the hybrid (aux) model's vectors.

        Mirrors search() scope and validation semantics. Returns None
        whenever the hybrid path has nothing usable; the caller then
        fuses the primary paths exactly as before.
        """
        if self.aux_model is None:
            return None
        with stage("cache_lock_wait"):
            self.cache_lock.acquire()
        try:
            try:
                if synchronize:
                    with stage("cache_sync"):
                        self._aux_sync(db)
            except ValueError:
                self.aux_sequence = None
                raise
            if self.aux_matrix is None or not self.aux_size:
                return None
            codes = [self.channel_codes[str(c)] for c in channel_ids
                     if str(c) in self.channel_codes]
            permitted = self.np.isin(
                self.aux_channels[:self.aux_size], codes
            ) & self.aux_active[:self.aux_size]
            if author_ids is not None:
                authors = [self.author_codes[a] for a in author_ids
                           if a in self.author_codes]
                permitted &= self.np.isin(self.aux_authors[:self.aux_size], authors)
            count = int(permitted.sum())
            if not count:
                return None
            with stage("aux_query_embedding"):
                vector = self._aux_query_vector(query)
            if vector is None:
                return None
            with _BLAS_LOCK, self.threadpool_limits(limits=1, user_api="blas"):
                scores = self.aux_matrix[:self.aux_size] @ vector
            scores[~permitted] = -self.np.inf
            fetch = min(count, max(200, limit * 4))
            while True:
                top = self.np.argpartition(scores, -fetch)[-fetch:]
                cutoff = scores[top].min()
                top = self.np.flatnonzero(scores >= cutoff)
                top = sorted(
                    top, key=lambda i: (-float(scores[i]), self.aux_sort_keys[i])
                )[:fetch]
                ids = [self.aux_message_ids[i] for i in top]
                if synchronize:
                    valid = {row[0] for row in db.execute(
                        f"SELECT m.id FROM messages m WHERE {where} AND m.is_bot = 0 "
                        "AND m.id IN (SELECT value FROM json_each(?))",
                        [*args, json.dumps(ids)],
                    )}
                else:
                    versions = {self.aux_message_ids[i]: self.aux_versions[i]
                                for i in top}
                    valid = set()
                    for row in db.execute(
                        "SELECT m.*, v.text_hash AS vector_hash, v.dimensions, v.vector "
                        "FROM messages m JOIN message_vectors v ON v.message_id = m.id "
                        f"AND v.model = ? WHERE {where} AND m.is_bot = 0 "
                        "AND m.id IN (SELECT value FROM json_each(?))",
                        [self.aux_model, *args, json.dumps(ids)],
                    ):
                        version = (row["vector_hash"], row["dimensions"],
                                   hashlib.sha256(row["vector"]).digest())
                        if (version == versions[row["id"]]
                                and text_hash(row) == row["vector_hash"]):
                            valid.add(row["id"])
                result = [message_id for message_id in ids if message_id in valid]
                if len(result) >= limit or fetch == count:
                    # Coverage attributes are informational only here;
                    # fusion mode is driven by the primary path's hits.
                    return DenseHits(result[:limit], partial=False, coverage=1.0)
                fetch = min(count, fetch * 2)
        finally:
            self.cache_lock.release()

    def refresh_snapshot(self):
        self.snapshot_mode = True
        with self.cache_lock, self.store.connect() as db:
            db.execute("BEGIN")
            sequence = db.execute("SELECT sequence FROM dense_state WHERE id = 1").fetchone()[0]
            if (self.snapshot is not None and sequence == self.snapshot.sequence
                    and self.snapshot.model == self.store.model):
                return
            try:
                if not self._sync(db):
                    return
                self._aux_sync(db)
            except ValueError:
                self.sequence = None
                self.aux_sequence = None
                raise
            snapshot = copy(self)
            snapshot.snapshot = None
            snapshot.cache_lock = Lock()
            snapshot.active = self.active.copy()
            snapshot.aux_active = self.aux_active.copy()
            snapshot.aux_message_ids = self.aux_message_ids[:]
            snapshot.aux_sort_keys = self.aux_sort_keys[:]
            snapshot.aux_versions = self.aux_versions[:]
            snapshot.aux_queries = OrderedDict()
            snapshot.channel_codes = self.channel_codes.copy()
            snapshot.author_codes = self.author_codes.copy()
            snapshot.channel_name_codes = self.channel_name_codes.copy()
            snapshot.message_ids = self.message_ids[:]
            snapshot.sort_keys = self.sort_keys[:]
            snapshot.versions = self.versions[:]
            snapshot.scope_coverage = OrderedDict(self.scope_coverage)
            snapshot.pending = sqlite3.connect(":memory:", check_same_thread=False)
            self.pending.backup(snapshot.pending)
            self.snapshot = snapshot
            self._maybe_save_disk_cache(snapshot)

    def request_refresh(self):
        self.snapshot_mode = True
        if not self.refresh_lock.acquire(blocking=False):
            return
        if monotonic() - self.last_refresh < 1:
            self.refresh_lock.release()
            return
        self.last_refresh = monotonic()

        def refresh():
            try:
                self.refresh_snapshot()
            except Exception:
                logger.warning("Dense snapshot refresh unavailable", exc_info=True)
            finally:
                self.refresh_lock.release()

        self.refresh_thread = Thread(target=refresh, name="dense-snapshot-refresh", daemon=True)
        self.refresh_thread.start()

    def search_snapshot(self, *args, **kwargs):
        snapshot = self.snapshot
        self.request_refresh()
        if snapshot is None or snapshot.model != self.store.model:
            return None
        return snapshot.search(*args, **kwargs, synchronize=False)

    def _coverage(self, permitted, where, args, *, channel, after, before):
        key = where, tuple(args)
        if key not in self.scope_coverage:
            pending = self.pending.execute(
                f"SELECT count(*) FROM messages m WHERE {where}", args
            ).fetchone()[0]
            coverage = 1.0
            if pending:
                scoped = permitted.copy()
                if channel is not None:
                    code = self.channel_codes.get(str(channel), -1)
                    name = self.channel_name_codes.get(str(channel).removeprefix("#"), -1)
                    scoped &= ((self.channels[:self.size] == code)
                               | (self.channel_names[:self.size] == name))
                for operator, value in [(self.np.greater, after), (self.np.less, before)]:
                    if value is not None:
                        scoped &= operator(self.dates[:self.size], _date(value).encode("ascii"))
                embedded = int(scoped.sum())
                coverage = embedded / (embedded + pending)
            self.scope_coverage[key] = coverage
        self.scope_coverage.move_to_end(key)
        coverage = self.scope_coverage[key]
        while len(self.scope_coverage) > self.query_cache_size:
            self.scope_coverage.popitem(last=False)
        return coverage

    def search(
        self, db, query, channel_ids, where, args, limit, *, author_ids=None,
        channel=None, after=None, before=None, synchronize=True,
    ):
        with stage("cache_lock_wait"):
            self.cache_lock.acquire()
        try:
            try:
                if synchronize:
                    with stage("cache_sync"):
                        if not self._sync(db):
                            return None
            except ValueError:
                self.sequence = None
                raise
            if self.matrix is None:
                return None
            codes = [self.channel_codes[str(c)] for c in channel_ids
                     if str(c) in self.channel_codes]
            permitted = self.np.isin(self.channels[:self.size], codes) & self.active[:self.size]
            if author_ids is not None:
                authors = [self.author_codes[a] for a in author_ids if a in self.author_codes]
                permitted &= self.np.isin(self.authors[:self.size], authors)
            count = int(permitted.sum())
            if not count:
                return None
            coverage = self._coverage(
                permitted, where, args, channel=channel, after=after, before=before
            )
            if not synchronize:
                sequence = db.execute("SELECT sequence FROM dense_state WHERE id = 1").fetchone()[0]
                if sequence != self.sequence:
                    coverage = None
            with stage("query_embedding"):
                vector = self._query_vector(query)
            with _BLAS_LOCK, self.threadpool_limits(limits=1, user_api="blas"):
                scores = self.matrix[:self.size] @ vector
            scores[~permitted] = -self.np.inf
            fetch = min(count, max(200, limit * 4))
            while True:
                top = self.np.argpartition(scores, -fetch)[-fetch:]
                cutoff = scores[top].min()
                top = self.np.flatnonzero(scores >= cutoff)
                top = sorted(top, key=lambda i: (-float(scores[i]), self.sort_keys[i]))[:fetch]
                ids = [self.message_ids[i] for i in top]
                if synchronize:
                    valid = {row[0] for row in db.execute(
                        f"SELECT m.id FROM messages m WHERE {where} AND m.is_bot = 0 "
                        "AND m.id IN (SELECT value FROM json_each(?))", [*args, json.dumps(ids)]
                    )}
                else:
                    versions = {self.message_ids[i]: self.versions[i] for i in top}
                    valid = set()
                    for row in db.execute(
                        "SELECT m.*, v.text_hash AS vector_hash, v.dimensions, v.vector "
                        "FROM messages m JOIN message_vectors v ON v.message_id = m.id "
                        f"AND v.model = ? WHERE {where} AND m.is_bot = 0 "
                        "AND m.id IN (SELECT value FROM json_each(?))",
                        [self.model, *args, json.dumps(ids)],
                    ):
                        version = (row["vector_hash"], row["dimensions"],
                                   hashlib.sha256(row["vector"]).digest())
                        if version == versions[row["id"]] and text_hash(row) == row["vector_hash"]:
                            valid.add(row["id"])
                result = [message_id for message_id in ids if message_id in valid]
                if len(result) >= limit or fetch == count:
                    return DenseHits(result[:limit], partial=coverage is None or coverage < 1,
                                     coverage=coverage)
                fetch = min(count, fetch * 2)
        finally:
            self.cache_lock.release()
