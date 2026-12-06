<?php
# -*- coding: utf-8 -*-

require_once __DIR__ . "/config.php";

function db_conn() {
    static $pdo = null;
    if ($pdo !== null) return $pdo;

    $pdo = new PDO("sqlite:" . DB_FILE);
    $pdo->setAttribute(PDO::ATTR_ERRMODE, PDO::ERRMODE_EXCEPTION);
    $pdo->exec("PRAGMA journal_mode = WAL;");
    $pdo->exec("PRAGMA foreign_keys = ON;");

    return $pdo;
}

function db_init() {
    $pdo = db_conn();

    $pdo->exec("
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            pass_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'teacher',
            created_at TEXT NOT NULL
        );
    ");

    $pdo->exec("
        CREATE TABLE IF NOT EXISTS students (
            ma_hs TEXT PRIMARY KEY,
            ten_hs TEXT NOT NULL,
            lop TEXT NOT NULL,
            ghi_chu TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
    ");

    $pdo->exec("
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ma_hs TEXT,
            ten_hs TEXT,
            lop TEXT,
            hanh_vi TEXT NOT NULL,
            confidence REAL NOT NULL DEFAULT 0,
            thoi_gian TEXT NOT NULL,
            image_path TEXT,
            device_id TEXT DEFAULT '',
            teacher_ok INTEGER,
            teacher_note TEXT DEFAULT '',
            created_at TEXT NOT NULL
        );
    ");

    $pdo->exec("CREATE INDEX IF NOT EXISTS idx_events_time ON events(thoi_gian);");
    $pdo->exec("CREATE INDEX IF NOT EXISTS idx_events_class ON events(lop);");
    $pdo->exec("CREATE INDEX IF NOT EXISTS idx_events_student ON events(ma_hs);");
    $pdo->exec("CREATE INDEX IF NOT EXISTS idx_events_behavior ON events(hanh_vi);");

    $stmt = $pdo->prepare("SELECT COUNT(*) FROM users;");
    $stmt->execute();
    $cnt = (int)$stmt->fetchColumn();

    if ($cnt <= 0) {
        $now = date("c");
        $hash = password_hash(DEFAULT_ADMIN_PASS, PASSWORD_DEFAULT);

        $stmt = $pdo->prepare("
            INSERT INTO users(username, pass_hash, role, created_at)
            VALUES(?, ?, 'admin', ?);
        ");
        $stmt->execute([DEFAULT_ADMIN_USER, $hash, $now]);
    }
}

function db_user_get($username) {
    $pdo = db_conn();
    $stmt = $pdo->prepare("SELECT * FROM users WHERE username = ? LIMIT 1;");
    $stmt->execute([$username]);
    $row = $stmt->fetch(PDO::FETCH_ASSOC);
    return $row ? $row : null;
}

function db_user_create($username, $pass_plain, $role) {
    $pdo = db_conn();
    $now = date("c");
    $hash = password_hash($pass_plain, PASSWORD_DEFAULT);

    $stmt = $pdo->prepare("
        INSERT INTO users(username, pass_hash, role, created_at)
        VALUES(?, ?, ?, ?);
    ");
    $stmt->execute([$username, $hash, $role, $now]);
}

function db_students_upsert($ma_hs, $ten_hs, $lop, $ghi_chu) {
    $pdo = db_conn();
    $now = date("c");

    $stmt = $pdo->prepare("SELECT ma_hs FROM students WHERE ma_hs = ? LIMIT 1;");
    $stmt->execute([$ma_hs]);
    $exists = $stmt->fetchColumn();

    if ($exists) {
        $stmt = $pdo->prepare("
            UPDATE students
            SET ten_hs = ?, lop = ?, ghi_chu = ?, updated_at = ?
            WHERE ma_hs = ?;
        ");
        $stmt->execute([$ten_hs, $lop, $ghi_chu, $now, $ma_hs]);
    } else {
        $stmt = $pdo->prepare("
            INSERT INTO students(ma_hs, ten_hs, lop, ghi_chu, created_at, updated_at)
            VALUES(?, ?, ?, ?, ?, ?);
        ");
        $stmt->execute([$ma_hs, $ten_hs, $lop, $ghi_chu, $now, $now]);
    }
}

function db_students_list($q = "", $lop = "") {
    $pdo = db_conn();

    $where = [];
    $params = [];

    if ($q !== "") {
        $where[] = "(ma_hs LIKE ? OR ten_hs LIKE ?)";
        $params[] = "%" . $q . "%";
        $params[] = "%" . $q . "%";
    }
    if ($lop !== "") {
        $where[] = "lop = ?";
        $params[] = $lop;
    }

    $sql = "SELECT * FROM students";
    if (count($where) > 0) {
        $sql .= " WHERE " . implode(" AND ", $where);
    }
    $sql .= " ORDER BY lop ASC, ten_hs ASC;";

    $stmt = $pdo->prepare($sql);
    $stmt->execute($params);
    return $stmt->fetchAll(PDO::FETCH_ASSOC);
}

function db_events_insert($ma_hs, $ten_hs, $lop, $hanh_vi, $confidence, $thoi_gian, $image_path, $device_id) {
    $pdo = db_conn();
    $now = date("c");

    $stmt = $pdo->prepare("
        INSERT INTO events(ma_hs, ten_hs, lop, hanh_vi, confidence, thoi_gian, image_path, device_id, created_at)
        VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?);
    ");
    $stmt->execute([
        $ma_hs, $ten_hs, $lop, $hanh_vi, (float)$confidence, $thoi_gian, $image_path, $device_id, $now
    ]);

    return (int)$pdo->lastInsertId();
}

function db_events_list($filters = []) {
    $pdo = db_conn();

    $q = isset($filters["q"]) ? trim($filters["q"]) : "";
    $lop = isset($filters["lop"]) ? trim($filters["lop"]) : "";
    $hanh_vi = isset($filters["hanh_vi"]) ? trim($filters["hanh_vi"]) : "";
    $ngay = isset($filters["ngay"]) ? trim($filters["ngay"]) : "";
    $teacher_ok = isset($filters["teacher_ok"]) ? trim((string)$filters["teacher_ok"]) : "";

    $where = [];
    $params = [];

    if ($q !== "") {
        $where[] = "(ma_hs LIKE ? OR ten_hs LIKE ?)";
        $params[] = "%" . $q . "%";
        $params[] = "%" . $q . "%";
    }
    if ($lop !== "") {
        $where[] = "lop = ?";
        $params[] = $lop;
    }
    if ($hanh_vi !== "") {
        $where[] = "hanh_vi = ?";
        $params[] = $hanh_vi;
    }
    if ($ngay !== "") {
        $where[] = "substr(thoi_gian, 1, 10) = ?";
        $params[] = $ngay;
    }
    if ($teacher_ok !== "" && ($teacher_ok === "0" || $teacher_ok === "1")) {
        $where[] = "teacher_ok = ?";
        $params[] = (int)$teacher_ok;
    }

    $sql = "SELECT * FROM events";
    if (count($where) > 0) {
        $sql .= " WHERE " . implode(" AND ", $where);
    }
    $sql .= " ORDER BY thoi_gian DESC, id DESC LIMIT 2000;";

    $stmt = $pdo->prepare($sql);
    $stmt->execute($params);
    return $stmt->fetchAll(PDO::FETCH_ASSOC);
}

function db_event_feedback($event_id, $teacher_ok, $teacher_note) {
    $pdo = db_conn();

    $stmt = $pdo->prepare("
        UPDATE events
        SET teacher_ok = ?, teacher_note = ?
        WHERE id = ?;
    ");
    $stmt->execute([(int)$teacher_ok, $teacher_note, (int)$event_id]);
}

function db_report_daily($ngay, $lop = "") {
    $pdo = db_conn();

    $where = "substr(thoi_gian, 1, 10) = ?";
    $params = [$ngay];

    if ($lop !== "") {
        $where .= " AND lop = ?";
        $params[] = $lop;
    }

    $stmt = $pdo->prepare("
        SELECT hanh_vi, COUNT(*) as so_lan
        FROM events
        WHERE $where
        GROUP BY hanh_vi
        ORDER BY so_lan DESC;
    ");
    $stmt->execute($params);
    $by_behavior = $stmt->fetchAll(PDO::FETCH_ASSOC);

    $stmt = $pdo->prepare("
        SELECT ma_hs, ten_hs, lop, hanh_vi, COUNT(*) as so_lan, MAX(thoi_gian) as lan_gan_nhat
        FROM events
        WHERE $where
        GROUP BY ma_hs, ten_hs, lop, hanh_vi
        ORDER BY lop ASC, ten_hs ASC, so_lan DESC;
    ");
    $stmt->execute($params);
    $rows = $stmt->fetchAll(PDO::FETCH_ASSOC);

    return [
        "ngay" => $ngay,
        "lop" => $lop,
        "by_behavior" => $by_behavior,
        "rows" => $rows
    ];
}

db_init();
