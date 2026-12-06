<?php
# -*- coding: utf-8 -*-

date_default_timezone_set("Asia/Ho_Chi_Minh");

define("APP_NAME", "Giám sát học sinh");

define("DB_FILE", __DIR__ . "/data.sqlite");

define("UPLOAD_DIR", __DIR__ . "/uploads");
define("UPLOAD_URL_PREFIX", "uploads");

define("SESSION_NAME", "GIAMSAT_HS_SESS");

define("DEFAULT_ADMIN_USER", "admin");
define("DEFAULT_ADMIN_PASS", "admin123");

define("MAX_UPLOAD_MB", 8);

if (!is_dir(UPLOAD_DIR)) {
    @mkdir(UPLOAD_DIR, 0777, true);
}
