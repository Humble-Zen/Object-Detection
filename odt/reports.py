"""CSV report generation (streamed, so large sessions don't need to fit in memory)."""
from __future__ import annotations

import csv
import io
from typing import Iterable, Iterator

from .storage import Storage

REPORTS = {
    "detections": "Every tracked object in every processed frame",
    "events": "Line crossings, zone entries/exits, stationary alerts, track start/end",
    "tracks": "One row per track: class, first/last seen, duration, crossings",
    "summary": "Session totals and per-class counts",
    "plates": "Number plates: one row per vehicle, with the reading, confidence and votes",
}


def _csv_rows(header: list[str], rows: Iterable[Iterable]) -> Iterator[str]:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(header)
    for i, r in enumerate(rows, 1):
        w.writerow(r)
        if i % 500 == 0:
            yield buf.getvalue()
            buf.seek(0)
            buf.truncate()
    yield buf.getvalue()


def detections_csv(db: Storage, sid: str) -> Iterator[str]:
    header = ["frame_idx", "t_seconds", "track_id", "class_name", "confidence", "x1", "y1", "x2", "y2"]
    rows = db.iter_query(f"SELECT {', '.join(header).replace('t_seconds', 't')} FROM track_records "
                         "WHERE session_id=? ORDER BY frame_idx, track_id", (sid,))
    return _csv_rows(header, rows)


def events_csv(db: Storage, sid: str) -> Iterator[str]:
    header = ["t_seconds", "frame_idx", "type", "track_id", "class_name", "ref_id", "direction", "value"]
    rows = db.iter_query("SELECT t, frame_idx, type, track_id, class_name, ref_id, direction, value "
                         "FROM events WHERE session_id=? ORDER BY t, rowid", (sid,))
    return _csv_rows(header, rows)


def tracks_csv(db: Storage, sid: str) -> Iterator[str]:
    header = ["track_id", "class_name", "first_seen_s", "last_seen_s", "duration_s", "frames",
              "avg_confidence", "line_crossings_in", "line_crossings_out", "zone_entries"]
    sql = """
    WITH r AS (
        SELECT track_id, MIN(t) AS t0, MAX(t) AS t1, COUNT(*) AS n, AVG(confidence) AS conf,
               MAX(frame_idx) AS last_frame
        FROM track_records WHERE session_id=:sid GROUP BY track_id),
    e AS (
        SELECT track_id,
               SUM(type='line_cross' AND direction='in')  AS cin,
               SUM(type='line_cross' AND direction='out') AS cout,
               SUM(type='zone_enter') AS zin
        FROM events WHERE session_id=:sid GROUP BY track_id)
    SELECT r.track_id,
           (SELECT class_name FROM track_records x
             WHERE x.session_id=:sid AND x.track_id=r.track_id AND x.frame_idx=r.last_frame),
           ROUND(r.t0, 3), ROUND(r.t1, 3), ROUND(r.t1 - r.t0, 3), r.n, ROUND(r.conf, 3),
           COALESCE(e.cin, 0), COALESCE(e.cout, 0), COALESCE(e.zin, 0)
    FROM r LEFT JOIN e ON e.track_id = r.track_id ORDER BY r.track_id
    """
    return _csv_rows(header, db.iter_query(sql, {"sid": sid}))  # type: ignore[arg-type]


def summary_csv(db: Storage, sid: str) -> Iterator[str]:
    s = db.get_session(sid) or {}
    summ = s.get("summary") or {}
    perf = s.get("perf") or {}
    rows: list[list] = [
        ["session", "id", sid],
        ["session", "source", s.get("source_name")],
        ["session", "source_type", s.get("source_type")],
        ["session", "model", s.get("model")],
        ["session", "resolution", f"{s.get('width')}x{s.get('height')}"],
        ["session", "duration_s", s.get("duration_s")],
        ["session", "frames_processed", s.get("frames_processed")],
    ]
    rows += [["performance", k, v] for k, v in perf.items()]
    rows += [["totals", "unique_objects", summ.get("unique_total")],
             ["totals", "zone_entries", summ.get("entries_total")],
             ["totals", "zone_exits", summ.get("exits_total")],
             ["totals", "stationary_events", summ.get("stationary_events")],
             ["totals", "avg_track_duration_s", summ.get("avg_track_duration_s")],
             ["totals", "avg_speed_kmh", summ.get("avg_speed_kmh") if summ.get("speed_calibrated") else "not calibrated"]]
    rows += [["unique_by_class", k, v] for k, v in (summ.get("unique_by_class") or {}).items()]
    rows += [["category", k, v] for k, v in (summ.get("groups") or {}).items()]
    for ln in summ.get("lines") or []:
        for d in ("in", "out"):
            rows.append([f"line:{ln['name']}", f"{d}_total", ln[f"{d}_total"]])
            rows += [[f"line:{ln['name']}", f"{d}:{k}", v] for k, v in ln[d].items()]
    for z in summ.get("zones") or []:
        rows.append([f"zone:{z['name']}", "avg_dwell_s", z.get("avg_dwell_s")])
        rows += [[f"zone:{z['name']}", f"entries:{k}", v] for k, v in z["entries"].items()]
        rows += [[f"zone:{z['name']}", f"exits:{k}", v] for k, v in z["exits"].items()]
    rows += [["plates", k, v] for k, v in (summ.get("plates") or {}).items()]
    return _csv_rows(["section", "metric", "value"], rows)


def plates_csv(db: Storage, sid: str) -> Iterator[str]:
    header = ["track_id", "class_name", "plate", "confidence", "reads", "agreeing", "lines",
              "first_seen_s", "last_seen_s", "best_frame_s", "other_readings", "image", "image_enhanced"]
    rows = ([p["track_id"], p["class_name"], p["text"], p["confidence"], p["reads"], p["agreeing"], p["lines"],
             p["first_t"], p["last_t"], p["best_t"],
             "; ".join(f"{k} x{v}" for k, v in p["candidates"].items() if k != p["text"]),
             p["image"], p["image_enhanced"]] for p in db.list_plates(sid))
    return _csv_rows(header, rows)


GENERATORS = {"detections": detections_csv, "events": events_csv, "tracks": tracks_csv, "summary": summary_csv,
              "plates": plates_csv}
