<?php
date_default_timezone_set("Asia/Ho_Chi_Minh");

define("APP_NAME", "Giám sát vi phạm học sinh");
define("DB_FILE", __DIR__ . "/data.sqlite");

define("UPLOAD_DIR", __DIR__ . "/uploads");
define("UPLOAD_URL_PREFIX", "uploads");

define("SESSION_NAME", "GIAMSAT_HS_SESS");

define("DEFAULT_ADMIN_USER", "admin");
define("DEFAULT_ADMIN_PASS", "admin1234");

define("MAX_UPLOAD_MB", 8);
define("SCHOOL_LOGO", "school_logo.png");

if (!is_dir(UPLOAD_DIR)) {
    @mkdir(UPLOAD_DIR, 0777, true);
}

session_name(SESSION_NAME);
session_start();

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
            role TEXT NOT NULL DEFAULT 'admin',
            created_at TEXT NOT NULL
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
        $where[] = "hanh_vi LIKE ?";
        $params[] = "%" . $hanh_vi . "%";
    }
    if ($ngay !== "") {
        $where[] = "substr(thoi_gian, 1, 10) = ?";
        $params[] = $ngay;
    }

    $sql = "SELECT * FROM events";
    if (count($where) > 0) {
        $sql .= " WHERE " . implode(" AND ", $where);
    }
    $sql .= " ORDER BY thoi_gian DESC, id DESC LIMIT 3000;";

    $stmt = $pdo->prepare($sql);
    $stmt->execute($params);
    return $stmt->fetchAll(PDO::FETCH_ASSOC);
}

db_init();

function json_ok($data = []) {
    header("Content-Type: application/json; charset=utf-8");
    echo json_encode(["ok" => true, "data" => $data], JSON_UNESCAPED_UNICODE);
    exit;
}

function json_err($msg = "Loi", $code = 400, $extra = []) {
    header("Content-Type: application/json; charset=utf-8");
    http_response_code($code);
    echo json_encode(["ok" => false, "error" => $msg, "extra" => $extra], JSON_UNESCAPED_UNICODE);
    exit;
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

function require_login_api() {
    if (!isset($_SESSION["user"]) || !is_array($_SESSION["user"])) {
        json_err("Chua dang nhap", 401);
    }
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

    return $date_dir . "/" . $name;
}

$action = isset($_GET["action"]) ? $_GET["action"] : "";
if ($action === "") $action = isset($_POST["action"]) ? $_POST["action"] : "";
if ($action === "") {
    $body_tmp = get_body_json();
    if (isset($body_tmp["action"])) $action = $body_tmp["action"];
}

if ($action !== "") {

    if ($action === "login") {
        $body = get_body_json();
        $username = safe_text($body["username"] ?? ($_POST["username"] ?? ""), 64);
        $password = (string)($body["password"] ?? ($_POST["password"] ?? ""));

        if ($username === "" || $password === "") {
            json_err("Thieu tai khoan hoac mat khau");
        }

        $u = db_user_get($username);
        if (!$u) {
            json_err("Sai tai khoan hoac mat khau", 401);
        }

        if (!password_verify($password, $u["pass_hash"])) {
            json_err("Sai tai khoan hoac mat khau", 401);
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
        json_ok(["message" => "Da dang xuat"]);
    }

    if ($action === "me") {
        if (!isset($_SESSION["user"])) {
            json_ok(["user" => null]);
        }
        json_ok(["user" => $_SESSION["user"]]);
    }

    if ($action === "upload_event") {
        $body = get_body_json();

        $ma_hs = safe_text($body["ma_hs"] ?? ($_POST["ma_hs"] ?? ""), 40);
        $ten_hs = safe_text($body["ten_hs"] ?? ($_POST["ten_hs"] ?? ""), 120);
        $lop = safe_text($body["lop"] ?? ($_POST["lop"] ?? ""), 40);

        $hanh_vi = safe_text($body["hanh_vi"] ?? ($_POST["hanh_vi"] ?? ""), 120);
        $confidence = (float)($body["confidence"] ?? ($_POST["confidence"] ?? 0));
        $thoi_gian = safe_text($body["thoi_gian"] ?? ($_POST["thoi_gian"] ?? ""), 40);
        $device_id = safe_text($body["device_id"] ?? ($_POST["device_id"] ?? ""), 80);

        if ($thoi_gian === "") {
            $thoi_gian = date("c");
        }

        if ($hanh_vi === "") {
            json_err("Thieu hanh vi");
        }

        $image_rel = "";

        if (isset($_FILES["image"]) && is_uploaded_file($_FILES["image"]["tmp_name"])) {
            $tmp = $_FILES["image"]["tmp_name"];
            $size = (int)($_FILES["image"]["size"] ?? 0);

            if ($size > MAX_UPLOAD_MB * 1024 * 1024) {
                json_err("Anh qua lon");
            }

            $date_dir = date("Ymd");
            $dir = UPLOAD_DIR . "/" . $date_dir;
            if (!is_dir($dir)) {
                @mkdir($dir, 0777, true);
            }

            $name = "event_" . date("His") . "_" . rand(1000, 9999) . ".jpg";
            $path = $dir . "/" . $name;

            if (!@move_uploaded_file($tmp, $path)) {
                json_err("Khong luu duoc anh");
            }

            $image_rel = $date_dir . "/" . $name;
        } else {
            $b64 = (string)($body["image_base64"] ?? ($_POST["image_base64"] ?? ""));
            if ($b64 !== "") {
                $image_rel = save_base64_image($b64, "event");
                if ($image_rel === "") {
                    json_err("Anh base64 khong hop le hoac qua lon");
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
        require_login_api();

        $filters = [
            "q" => safe_text($_GET["q"] ?? "", 120),
            "lop" => safe_text($_GET["lop"] ?? "", 40),
            "hanh_vi" => safe_text($_GET["hanh_vi"] ?? "", 120),
            "ngay" => safe_text($_GET["ngay"] ?? "", 20),
        ];

        $rows = db_events_list($filters);

        for ($i = 0; $i < count($rows); $i++) {
            $rel = $rows[$i]["image_path"] ?? "";
            $rows[$i]["image_url"] = $rel ? (UPLOAD_URL_PREFIX . "/" . $rel) : "";
        }

        json_ok(["items" => $rows]);
    }

    json_err("Action khong hop le", 404, ["action" => $action]);
}

$user = $_SESSION["user"] ?? null;
?>
<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
    <title><?php echo APP_NAME; ?></title>
    <style>
        :root{
            --bg: #f6f8fc;
            --card: #ffffff;
            --text: #0f172a;
            --muted: #64748b;
            --primary: #2563eb;
            --primary-2: #1d4ed8;
            --border: #e5e7eb;
            --shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
            --radius: 14px;
            --ok: #10b981;
        }
        *{box-sizing:border-box}
        body{
            margin:0;
            font-family: Arial, Helvetica, sans-serif;
            background: var(--bg);
            color: var(--text);
        }
        .wrap{
            max-width: 1280px;
            margin: 0 auto;
            padding: 18px;
        }
        .topbar{
            display:flex;
            align-items:center;
            justify-content:space-between;
            gap:12px;
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: var(--radius);
            box-shadow: var(--shadow);
            padding: 14px 16px;
        }
        .brand{
            display:flex;
            align-items:center;
            gap:10px;
        }
        .brand-badge{
            width: 40px;
            height: 40px;
            border-radius: 10px;
            border: 1px solid var(--border);
            background: #f8fafc;
            display:flex;
            align-items:center;
            justify-content:center;
            overflow:hidden;
        }
        .brand-logo{
            width: 34px;
            height: 34px;
            object-fit: contain;
            display:block;
        }
        .brand-title{
            font-size: 18px;
            font-weight: 800;
        }
        .user-pill{
            display:flex;
            align-items:center;
            gap:8px;
            padding: 6px 10px;
            border: 1px solid var(--border);
            border-radius: 999px;
            background: #f8fafc;
            font-size: 12.5px;
            font-weight: 600;
        }
        .btn{
            background: var(--primary);
            color: white;
            border: none;
            padding: 9px 12px;
            border-radius: 10px;
            font-weight: 700;
            cursor: pointer;
        }
        .btn:hover{ background: var(--primary-2); }
        .btn-ghost{
            background: #f1f5f9;
            color: #0f172a;
            border: 1px solid var(--border);
        }
        .card{
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: var(--radius);
            box-shadow: var(--shadow);
            padding: 14px;
            margin-top: 14px;
        }
        .row{
            display:flex;
            gap: 10px;
            flex-wrap: wrap;
        }
        .col{ flex: 1 1 200px; }
        label{
            display:block;
            font-size: 12px;
            color: var(--muted);
            margin-bottom: 6px;
            font-weight: 700;
        }
        input, select{
            width: 100%;
            padding: 9px 10px;
            border: 1px solid var(--border);
            border-radius: 10px;
            outline: none;
            background: white;
            font-size: 14px;
        }
        .muted{ color: var(--muted); }
        .section-title{
            font-size: 16px;
            font-weight: 800;
            margin: 0 0 10px 0;
        }
        .table{
            width:100%;
            border-collapse: collapse;
            font-size: 13.5px;
        }
        .table th, .table td{
            border-bottom: 1px solid var(--border);
            padding: 8px 8px;
            text-align:left;
            vertical-align: top;
        }
        .table th{
            background: #f8fafc;
            font-weight: 800;
        }
        .badge{
            display:inline-block;
            padding: 2px 8px;
            border-radius: 999px;
            font-size: 11px;
            font-weight: 800;
            border: 1px solid var(--border);
            background: #f8fafc;
        }
        .badge-ok{
            background: #ecfdf5;
            border-color: #a7f3d0;
            color: #065f46;
        }
        .img-thumb{
            width: 92px;
            height: 70px;
            object-fit: cover;
            border-radius: 8px;
            border: 1px solid var(--border);
            background: #f8fafc;
        }
        .login-wrap{
            max-width: 420px;
            margin: 80px auto;
            padding: 0 16px;
        }
        .login-card{
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: var(--radius);
            box-shadow: var(--shadow);
            padding: 22px;
        }
        .login-logo{
            width: 88px;
            height: 88px;
            border-radius: 18px;
            border: 1px solid var(--border);
            background: #f8fafc;
            object-fit: contain;
            padding: 8px;
        }
        .center{
            display:flex;
            align-items:center;
            justify-content:center;
        }
        .hr{
            height:1px;
            background: var(--border);
            margin: 10px 0;
        }
        .small{ font-size: 12px; }
        .toolbar{
            display:flex;
            gap:8px;
            align-items:center;
            flex-wrap: wrap;
        }

        .img-click{
            display:inline-flex;
            border:none;
            padding:0;
            background: transparent;
            cursor: zoom-in;
        }
        .img-click:focus{
            outline: 2px solid #93c5fd;
            outline-offset: 2px;
            border-radius: 10px;
        }

        .img-modal{
            position: fixed;
            inset: 0;
            background: rgba(2, 6, 23, 0.72);
            display: none;
            align-items: center;
            justify-content: center;
            padding: 18px;
            z-index: 9999;
        }
        .img-modal.show{
            display: flex;
        }
        .img-modal-card{
            background: #0b1220;
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 14px;
            max-width: min(1100px, 96vw);
            max-height: 94vh;
            width: auto;
            box-shadow: 0 18px 60px rgba(0,0,0,0.45);
            position: relative;
            overflow: hidden;
        }
        .img-modal-toolbar{
            display:flex;
            align-items:center;
            justify-content: space-between;
            gap: 10px;
            padding: 10px 12px;
            background: rgba(255,255,255,0.04);
            border-bottom: 1px solid rgba(255,255,255,0.06);
            color: #e5e7eb;
            font-size: 12.5px;
            font-weight: 700;
        }
        .img-modal-title{
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            max-width: 70vw;
        }
        .img-modal-close{
            background: rgba(255,255,255,0.08);
            color: #ffffff;
            border: 1px solid rgba(255,255,255,0.12);
            padding: 6px 10px;
            border-radius: 10px;
            font-weight: 800;
            cursor: pointer;
        }
        .img-modal-close:hover{
            background: rgba(255,255,255,0.14);
        }
        .img-modal-body{
            display:flex;
            align-items:center;
            justify-content:center;
            background: #050915;
        }
        .img-modal-body img{
            display:block;
            max-width: 96vw;
            max-height: 86vh;
            width: auto;
            height: auto;
            object-fit: contain;
        }
    </style>
</head>
<body>
<?php if (!$user): ?>
    <div class="login-wrap">
        <div class="login-card">
            <div class="center" style="margin-bottom: 10px;">
                <img class="login-logo" src="<?php echo SCHOOL_LOGO; ?>">
            </div>
            <div class="center">
                <div class="brand-title"><?php echo APP_NAME; ?></div>
            </div>
            <div class="hr"></div>

            <div class="row">
                <div class="col">
                    <label>Tài khoản</label>
                    <input id="login_user" placeholder="admin">
                </div>
            </div>
            <div class="row">
                <div class="col">
                    <label>Mật khẩu</label>
                    <input id="login_pass" type="password" placeholder="admin1234">
                </div>
            </div>
            <div class="row" style="margin-top: 6px;">
                <button class="btn" style="width:100%;" onclick="doLogin()">Đăng nhập</button>
            </div>

            <div class="row" style="margin-top: 10px;">
                <div class="muted small">
                    Tài khoản mặc định: <b>admin / admin1234</b>
                </div>
            </div>
        </div>
    </div>

    <script>
        async function doLogin(){
            const username = document.getElementById("login_user").value.trim();
            const password = document.getElementById("login_pass").value;

            if(!username || !password){
                alert("Nhập tài khoản và mật khẩu");
                return;
            }

            const res = await fetch("?action=login", {
                method: "POST",
                headers: {"Content-Type":"application/json"},
                body: JSON.stringify({username, password})
            });
            const j = await res.json();
            if(!j.ok){
                alert(j.error || "Đăng nhập thất bại");
                return;
            }
            location.reload();
        }
    </script>
<?php else: ?>
    <div class="wrap">
        <div class="topbar">
            <div class="brand">
                <div class="brand-badge">
                    <img class="brand-logo" src="<?php echo SCHOOL_LOGO; ?>">
                </div>
                <div class="brand-title"><?php echo APP_NAME; ?></div>
            </div>
            <div class="toolbar">
                <span class="user-pill">
                    <b><?php echo htmlspecialchars($user["username"]); ?></b>
                    <span class="badge badge-ok">Đã đăng nhập</span>
                </span>
                <button class="btn btn-ghost" onclick="loadEvents()">Tải lại</button>
                <button class="btn" onclick="doLogout()">Đăng xuất</button>
            </div>
        </div>

        <div class="card">
            <div class="section-title">Danh sách học sinh vi phạm</div>

            <div class="row">
                <div class="col">
                    <label>Ngày</label>
                    <input id="ev_ngay" type="date" onchange="loadEvents()">
                </div>
                <div class="col">
                    <label>Lớp</label>
                    <input id="ev_lop" placeholder="Ví dụ: 10A1" oninput="debounceLoadEvents()">
                </div>
                <div class="col">
                    <label>Tìm học sinh</label>
                    <input id="ev_q" placeholder="Mã hoặc họ tên" oninput="debounceLoadEvents()">
                </div>
                <div class="col">
                    <label>Hành vi</label>
                    <input id="ev_hanh_vi" placeholder="Ví dụ: dùng điện thoại" oninput="debounceLoadEvents()">
                </div>
            </div>

            <div class="row">
                <div class="col">
                    <table class="table">
                        <thead>
                            <tr>
                                <th>Ảnh</th>
                                <th>Học sinh</th>
                                <th>Lớp</th>
                                <th>Hành vi</th>
                                <th>% AI</th>
                                <th>Thời gian</th>
                                <th>Thiết bị</th>
                            </tr>
                        </thead>
                        <tbody id="ev_tbody"></tbody>
                    </table>
                </div>
            </div>
        </div>
    </div>

    <div id="img_modal" class="img-modal" onclick="onModalBackdropClick(event)">
        <div class="img-modal-card">
            <div class="img-modal-toolbar">
                <div id="img_modal_title" class="img-modal-title">Ảnh sự kiện</div>
                <button class="img-modal-close" onclick="closeImageViewer()">Đóng</button>
            </div>
            <div class="img-modal-body">
                <img id="img_modal_img" src="" alt="Ảnh full">
            </div>
        </div>
    </div>

    <script>
        let debounce_timer_events = null;

        function setToday(){
            const today = new Date();
            const y = today.getFullYear();
            const m = String(today.getMonth()+1).padStart(2,"0");
            const d = String(today.getDate()).padStart(2,"0");
            const s = `${y}-${m}-${d}`;
            const evNgay = document.getElementById("ev_ngay");
            if(evNgay && !evNgay.value) evNgay.value = s;
        }

        function debounceLoadEvents(){
            if(debounce_timer_events) clearTimeout(debounce_timer_events);
            debounce_timer_events = setTimeout(loadEvents, 220);
        }

        async function doLogout(){
            await fetch("?action=logout");
            location.reload();
        }

        function openImageViewer(url, titleText){
            const modal = document.getElementById("img_modal");
            const img = document.getElementById("img_modal_img");
            const title = document.getElementById("img_modal_title");

            if(!modal || !img) return;

            img.src = url || "";
            title.textContent = titleText || "Ảnh sự kiện";

            modal.classList.add("show");
            document.body.style.overflow = "hidden";
        }

        function closeImageViewer(){
            const modal = document.getElementById("img_modal");
            const img = document.getElementById("img_modal_img");

            if(modal) modal.classList.remove("show");
            if(img) img.src = "";

            document.body.style.overflow = "";
        }

        function onModalBackdropClick(e){
            const card = document.querySelector(".img-modal-card");
            if(!card) return;
            if(!card.contains(e.target)){
                closeImageViewer();
            }
        }

        window.addEventListener("keydown", function(e){
            if(e.key === "Escape"){
                const modal = document.getElementById("img_modal");
                if(modal && modal.classList.contains("show")){
                    closeImageViewer();
                }
            }
        });

        async function loadEvents(){
            const ngay = document.getElementById("ev_ngay").value;
            const lop = document.getElementById("ev_lop").value.trim();
            const hanh_vi = document.getElementById("ev_hanh_vi").value.trim();
            const q = document.getElementById("ev_q").value.trim();

            const url = new URL(location.href);
            url.searchParams.set("action","list_events");
            if(ngay) url.searchParams.set("ngay", ngay);
            if(lop) url.searchParams.set("lop", lop);
            if(hanh_vi) url.searchParams.set("hanh_vi", hanh_vi);
            if(q) url.searchParams.set("q", q);

            const res = await fetch(url.toString());
            const j = await res.json();
            const tb = document.getElementById("ev_tbody");

            if(!j.ok){
                tb.innerHTML = "";
                if(j.error) alert(j.error);
                return;
            }

            const items = j.data.items || [];
            let html = "";

            for(const it of items){
                const ma = it.ma_hs || "";
                const ten = it.ten_hs || "";
                const lp = it.lop || "";
                const hv = it.hanh_vi || "";
                const cf = Number(it.confidence ?? 0);
                const tg = it.thoi_gian || "";
                const img = it.image_url || "";
                const dev = it.device_id || "";

                const titleText = `${ten || "Học sinh"}${lp ? " - " + lp : ""}${tg ? " - " + tg : ""}`;

                const imgTag = img
                    ? `<button class="img-click" title="Xem ảnh lớn" onclick="openImageViewer('${escapeAttr(img)}','${escapeAttr(titleText)}')">
                           <img class="img-thumb" src="${escapeAttr(img)}">
                       </button>`
                    : `<div class="img-thumb center muted small">Không có ảnh</div>`;

                html += `
                    <tr>
                        <td>${imgTag}</td>
                        <td>
                            <div><b>${escapeHtml(ten)}</b></div>
                            <div class="muted small">${escapeHtml(ma)}</div>
                        </td>
                        <td>${escapeHtml(lp)}</td>
                        <td><span class="badge">${escapeHtml(hv)}</span></td>
                        <td><b>${cf.toFixed(1)}%</b></td>
                        <td class="muted">${escapeHtml(tg)}</td>
                        <td class="muted">${escapeHtml(dev)}</td>
                    </tr>
                `;
            }

            tb.innerHTML = html;
        }

        function escapeHtml(s){
            s = String(s ?? "");
            return s
                .replaceAll("&","&amp;")
                .replaceAll("<","&lt;")
                .replaceAll(">","&gt;")
                .replaceAll('"',"&quot;")
                .replaceAll("'","&#039;");
        }
        function escapeAttr(s){
            return escapeHtml(s);
        }

        setToday();
        loadEvents();
    </script>
<?php endif; ?>
</body>
</html>
