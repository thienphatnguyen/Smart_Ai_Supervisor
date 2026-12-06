<?php
# -*- coding: utf-8 -*-

require_once __DIR__ . "/db.php";

session_name(SESSION_NAME);
session_start();

header("Content-Type: application/json; charset=utf-8");

function json_ok($data = []) {
    echo json_encode(["ok" => true, "data" => $data], JSON_UNESCAPED_UNICODE);
    exit;
}

function json_err($msg = "Lỗi", $code = 400, $extra = []) {
    http_response_code($code);
    echo json_encode(["ok" => false, "error" => $msg, "extra" => $extra], JSON_UNESCAPED_UNICODE);
    exit;
}

function require_login() {
    if (!isset($_SESSION["user"]) || !is_array($_SESSION["user"])) {
        json_err("Chưa đăng nhập", 401);
    }
}

function require_admin() {
    require_login();
    $role = $_SESSION["user"]["role"] ?? "";
    if ($role !== "admin") {
        json_err("Không đủ quyền", 403);
    }
}

function get_body_json() {
    $raw = file_get_contents("php://input");
    if (!$raw) return [];
    $obj = json_decode($raw, true);
    if (!is_array($obj)) return [];
    return $obj;
}

function safe_text($s, $max = 255) {
    $s = trim((string)$s);
    if (mb_strlen($s, "UTF-8") > $max) {
        $s = mb_substr($s, 0, $max, "UTF-8");
    }
    return $s;
}

function save_base64_image($base64, $prefix = "event") {
    $base64 = trim((string)$base64);
    if ($base64 === "") return "";

    if (strpos($base64, "data:image") === 0) {
        $parts = explode(",", $base64, 2);
        if (count($parts) === 2) {
            $base64 = $parts[1];
        }
    }

    $bin = base64_decode($base64, true);
    if ($bin === false) return "";

    if (strlen($bin) > MAX_UPLOAD_MB * 1024 * 1024) {
        return "";
    }

    $date_dir = date("Ymd");
    $dir = UPLOAD_DIR . "/" . $date_dir;
    if (!is_dir($dir)) {
        @mkdir($dir, 0777, true);
    }

    $name = $prefix . "_" . date("His") . "_" . rand(1000, 9999) . ".jpg";
    $path = $dir . "/" . $name;

    $ok = @file_put_contents($path, $bin);
    if ($ok === false) return "";

    $rel = $date_dir . "/" . $name;
    return $rel;
}

$action = isset($_GET["action"]) ? $_GET["action"] : "";
if ($action === "") {
    $action = isset($_POST["action"]) ? $_POST["action"] : "";
}
if ($action === "") {
    $body = get_body_json();
    if (isset($body["action"])) $action = $body["action"];
}

# ================== AUTH ==================

if ($action === "login") {
    $body = get_body_json();
    $username = safe_text($body["username"] ?? ($_POST["username"] ?? ""), 64);
    $password = (string)($body["password"] ?? ($_POST["password"] ?? ""));

    if ($username === "" || $password === "") {
        json_err("Thiếu tài khoản hoặc mật khẩu");
    }

    $u = db_user_get($username);
    if (!$u) {
        json_err("Sai tài khoản hoặc mật khẩu", 401);
    }

    if (!password_verify($password, $u["pass_hash"])) {
        json_err("Sai tài khoản hoặc mật khẩu", 401);
    }

    $_SESSION["user"] = [
        "id" => (int)$u["id"],
        "username" => $u["username"],
        "role" => $u["role"]
    ];

    json_ok(["user" => $_SESSION["user"]]);
}

if ($action === "logout") {
    $_SESSION = [];
    @session_destroy();
    json_ok(["message" => "Đã đăng xuất"]);
}

if ($action === "me") {
    if (!isset($_SESSION["user"])) {
        json_ok(["user" => null]);
    }
    json_ok(["user" => $_SESSION["user"]]);
}

if ($action === "admin_create_user") {
    require_admin();

    $body = get_body_json();
    $username = safe_text($body["username"] ?? ($_POST["username"] ?? ""), 64);
    $password = (string)($body["password"] ?? ($_POST["password"] ?? ""));
    $role = safe_text($body["role"] ?? ($_POST["role"] ?? "teacher"), 20);

    if ($username === "" || $password === "") {
        json_err("Thiếu username hoặc password");
    }
    if ($role !== "admin" && $role !== "teacher") {
        $role = "teacher";
    }

    try {
        db_user_create($username, $password, $role);
    } catch (Exception $e) {
        json_err("Không tạo được tài khoản", 400, ["detail" => $e->getMessage()]);
    }

    json_ok(["message" => "Tạo tài khoản thành công"]);
}

# ================== STUDENTS ==================

if ($action === "upsert_student") {
    require_login();

    $body = get_body_json();
    $ma_hs = safe_text($body["ma_hs"] ?? ($_POST["ma_hs"] ?? ""), 40);
    $ten_hs = safe_text($body["ten_hs"] ?? ($_POST["ten_hs"] ?? ""), 120);
    $lop = safe_text($body["lop"] ?? ($_POST["lop"] ?? ""), 40);
    $ghi_chu = safe_text($body["ghi_chu"] ?? ($_POST["ghi_chu"] ?? ""), 255);

    if ($ma_hs === "" || $ten_hs === "" || $lop === "") {
        json_err("Thiếu mã học sinh, tên hoặc lớp");
    }

    db_students_upsert($ma_hs, $ten_hs, $lop, $ghi_chu);
    json_ok(["message" => "Lưu học sinh thành công"]);
}

if ($action === "list_students") {
    require_login();

    $q = safe_text($_GET["q"] ?? "", 120);
    $lop = safe_text($_GET["lop"] ?? "", 40);

    $rows = db_students_list($q, $lop);
    json_ok(["items" => $rows]);
}

# ================== EVENTS ==================

if ($action === "upload_event") {
    $body = get_body_json();

    $ma_hs = safe_text($body["ma_hs"] ?? ($_POST["ma_hs"] ?? ""), 40);
    $ten_hs = safe_text($body["ten_hs"] ?? ($_POST["ten_hs"] ?? ""), 120);
    $lop = safe_text($body["lop"] ?? ($_POST["lop"] ?? ""), 40);

    $hanh_vi = safe_text($body["hanh_vi"] ?? ($_POST["hanh_vi"] ?? ""), 80);
    $confidence = (float)($body["confidence"] ?? ($_POST["confidence"] ?? 0));
    $thoi_gian = safe_text($body["thoi_gian"] ?? ($_POST["thoi_gian"] ?? ""), 40);
    $device_id = safe_text($body["device_id"] ?? ($_POST["device_id"] ?? ""), 80);

    if ($thoi_gian === "") {
        $thoi_gian = date("c");
    }

    if ($hanh_vi === "") {
        json_err("Thiếu hành vi");
    }

    $image_rel = "";

    if (isset($_FILES["image"]) && is_uploaded_file($_FILES["image"]["tmp_name"])) {
        $tmp = $_FILES["image"]["tmp_name"];
        $size = (int)($_FILES["image"]["size"] ?? 0);

        if ($size > MAX_UPLOAD_MB * 1024 * 1024) {
            json_err("Ảnh quá lớn");
        }

        $date_dir = date("Ymd");
        $dir = UPLOAD_DIR . "/" . $date_dir;
        if (!is_dir($dir)) {
            @mkdir($dir, 0777, true);
        }

        $name = "event_" . date("His") . "_" . rand(1000, 9999) . ".jpg";
        $path = $dir . "/" . $name;

        if (!@move_uploaded_file($tmp, $path)) {
            json_err("Không lưu được ảnh");
        }

        $image_rel = $date_dir . "/" . $name;
    } else {
        $b64 = (string)($body["image_base64"] ?? ($_POST["image_base64"] ?? ""));
        if ($b64 !== "") {
            $image_rel = save_base64_image($b64, "event");
            if ($image_rel === "") {
                json_err("Ảnh base64 không hợp lệ hoặc quá lớn");
            }
        }
    }

    $id = db_events_insert(
        $ma_hs, $ten_hs, $lop,
        $hanh_vi, $confidence, $thoi_gian,
        $image_rel, $device_id
    );

    $image_url = "";
    if ($image_rel !== "") {
        $image_url = UPLOAD_URL_PREFIX . "/" . $image_rel;
    }

    json_ok([
        "event_id" => $id,
        "image_url" => $image_url
    ]);
}

if ($action === "list_events") {
    require_login();

    $filters = [
        "q" => safe_text($_GET["q"] ?? "", 120),
        "lop" => safe_text($_GET["lop"] ?? "", 40),
        "hanh_vi" => safe_text($_GET["hanh_vi"] ?? "", 80),
        "ngay" => safe_text($_GET["ngay"] ?? "", 20),
        "teacher_ok" => safe_text($_GET["teacher_ok"] ?? "", 5),
    ];

    $rows = db_events_list($filters);

    for ($i = 0; $i < count($rows); $i++) {
        $rel = $rows[$i]["image_path"] ?? "";
        $rows[$i]["image_url"] = $rel ? (UPLOAD_URL_PREFIX . "/" . $rel) : "";
    }

    json_ok(["items" => $rows]);
}

if ($action === "feedback") {
    require_login();

    $body = get_body_json();
    $event_id = (int)($body["event_id"] ?? ($_POST["event_id"] ?? 0));
    $teacher_ok = (int)($body["teacher_ok"] ?? ($_POST["teacher_ok"] ?? -1));
    $teacher_note = safe_text($body["teacher_note"] ?? ($_POST["teacher_note"] ?? ""), 255);

    if ($event_id <= 0) {
        json_err("Thiếu event_id");
    }
    if ($teacher_ok !== 0 && $teacher_ok !== 1) {
        json_err("teacher_ok phải là 0 hoặc 1");
    }

    db_event_feedback($event_id, $teacher_ok, $teacher_note);
    json_ok(["message" => "Đã lưu phản hồi"]);
}

if ($action === "report_daily") {
    require_login();

    $ngay = safe_text($_GET["ngay"] ?? "", 20);
    $lop = safe_text($_GET["lop"] ?? "", 40);

    if ($ngay === "") {
        $ngay = date("Y-m-d");
    }

    $rp = db_report_daily($ngay, $lop);
    json_ok($rp);
}

json_err("Action không hợp lệ", 404, ["action" => $action]);
