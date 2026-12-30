//! Ed25519 签名/验签与项目内置公钥。
//!
//! 对齐参考实现 `src/pack_signing.py`（v1.16.4）：清单签名覆盖去掉
//! `signature` 字段后的**紧凑排序 JSON**（`,`/`:` 分隔符、按码点排序、
//! `ensure_ascii=False`），与 `python_json_dumps` 的默认空格分隔符不同。
//!
//! 信任来源：内置 [`PINNED_PUBKEYS`]、`DECISION_PACK_PUBKEY`（base64/hex/PEM）、
//! `DECISION_PACK_PUBKEY_FILE`（多行，`#` 注释，PEM 块）；未知 key_id 和验签
//! 失败恒为错误，`require=true` 时未签名清单也是错误。
//!
//! 契约锚：REQ-PACK-SIGN-3。

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use ed25519_dalek::pkcs8::spki::der::pem::LineEnding;
use ed25519_dalek::pkcs8::{DecodePrivateKey, DecodePublicKey, EncodePrivateKey, EncodePublicKey};
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::error::GscDecisionError;
use crate::pack::{err_internal, err_request, expand_user_path};

/// 清单签名算法名（REQ-PACK-SIGN-3-AC01）。
pub const SIGNATURE_ALG: &str = "Ed25519";
/// 清单中的签名字段名。
pub const SIGNATURE_FIELD: &str = "signature";
/// key_id 取 `sha256(raw_pubkey)` 的字节数（hex 长度为其两倍）。
pub const KEY_ID_BYTES: usize = 8;

/// 项目内置公钥：`(key_id, raw Ed25519 public key base64)`。
///
/// 私钥不随仓库分发；轮换时新增一行并保留旧键，直到旧键签名的包全部下线。
pub const PINNED_PUBKEYS: [(&str, &str); 1] = [(
    "b862ead024018e5e",
    "PoP6XcTi0jYTutNBJplktYEEkr7sa4feVcHBcE2/JBI=",
)];

/// 把 `serde_json::Value` 序列化为 Python 兼容的紧凑排序 JSON 字符串。
///
/// 规则：对象键按码点（UTF-8 字节序）升序；`,`/`:` 无空格；非 ASCII 原样输出；
/// 控制字符 `< 0x20` 转义为 `\b`/`\f`/`\n`/`\r`/`\t`/`\u00XX`。
///
/// 说明：浮点数采用 serde_json 的最短表示，与 Python `repr` 在极端指数上可能
/// 有差异（如 `1e20` vs `1e+20`）；清单中的 sha256/字符串不受影响。
pub fn canonical_json(value: &Value) -> String {
    let mut out = String::new();
    write_canonical(value, &mut out);
    out
}

fn write_canonical(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(number) => out.push_str(&number.to_string()),
        Value::String(text) => write_json_string(text, out),
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_canonical(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by(|a, b| a.0.cmp(b.0));
            out.push('{');
            for (index, (key, item)) in entries.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_json_string(key, out);
                out.push(':');
                write_canonical(item, out);
            }
            out.push('}');
        }
    }
}

fn write_json_string(text: &str, out: &mut String) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            ch if (ch as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", ch as u32)),
            ch => out.push(ch),
        }
    }
    out.push('"');
}

/// 清单签名负载：去掉顶层 `signature` 键后的规范化 JSON 的 UTF-8 字节。
///
/// 契约锚：REQ-PACK-SIGN-3-AC02（紧凑分隔符、sort_keys、ensure_ascii=False）。
pub fn canonical_payload(manifest: &Value) -> Vec<u8> {
    let Some(map) = manifest.as_object() else {
        return canonical_json(manifest).into_bytes();
    };
    let mut entries: Vec<(&String, &Value)> = map
        .iter()
        .filter(|(key, _)| key.as_str() != SIGNATURE_FIELD)
        .collect();
    entries.sort_by(|a, b| a.0.cmp(b.0));
    let mut out = String::new();
    out.push('{');
    for (index, (key, item)) in entries.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        write_json_string(key, &mut out);
        out.push(':');
        write_canonical(item, &mut out);
    }
    out.push('}');
    out.into_bytes()
}

/// 公钥原始 32 字节的 SHA-256 前 `KEY_ID_BYTES` 字节的 hex（REQ-PACK-SIGN-3-AC03）。
pub fn key_id(public_key: &VerifyingKey) -> String {
    let digest = Sha256::digest(public_key.to_bytes());
    hex::encode(digest)[..KEY_ID_BYTES * 2].to_string()
}

fn decode_raw(value: &str, what: &str) -> Result<[u8; 32], GscDecisionError> {
    let text = value.trim();
    if text.chars().count() == 64 {
        if let Ok(raw) = hex::decode(text) {
            if raw.len() == 32 {
                let mut out = [0u8; 32];
                out.copy_from_slice(&raw);
                return Ok(out);
            }
        }
    }
    let raw = STANDARD
        .decode(text.as_bytes())
        .map_err(|_| err_request(format!("{what}: expected base64 or hex")))?;
    if raw.len() != 32 {
        return Err(err_request(format!("{what}: expected 32 bytes")));
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(&raw);
    Ok(out)
}

/// 解析公钥：base64/hex（32 字节原始公钥）或 PEM/SPKI（REQ-PACK-SIGN-3-AC04）。
pub fn parse_public_key(value: &str) -> Result<VerifyingKey, GscDecisionError> {
    let text = value.trim();
    if text.starts_with("-----BEGIN") {
        return VerifyingKey::from_public_key_pem(text)
            .map_err(|_| err_request("public key is not Ed25519"));
    }
    let raw = decode_raw(text, "public key")?;
    VerifyingKey::from_bytes(&raw).map_err(|_| err_request("public key is not Ed25519"))
}

/// 解析私钥：base64/hex（32 字节 seed）或 PKCS#8 PEM。
pub fn parse_private_key(value: &str) -> Result<SigningKey, GscDecisionError> {
    let text = value.trim();
    if text.starts_with("-----BEGIN") {
        return SigningKey::from_pkcs8_pem(text)
            .map_err(|_| err_request("private key is not Ed25519"));
    }
    let raw = decode_raw(text, "private key")?;
    Ok(SigningKey::from_bytes(&raw))
}

/// 从文件读取签名私钥：必须是普通文件且无 group/world 权限位。
///
/// 契约锚：REQ-PACK-SIGN-3-AC05。
pub fn load_private_key(path: &Path) -> Result<SigningKey, GscDecisionError> {
    let path = expand_user_path(&path.to_string_lossy());
    let metadata = fs::metadata(&path).map_err(|error| {
        err_request(format!(
            "cannot read signing key {}: {error}",
            path.display()
        ))
    })?;
    if !metadata.is_file() {
        return Err(err_request(format!(
            "signing key is not a regular file: {}",
            path.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if metadata.permissions().mode() & 0o077 != 0 {
            return Err(err_request(format!(
                "signing key must not be group/world accessible: {}",
                path.display()
            )));
        }
    }
    let text = fs::read_to_string(&path).map_err(|error| {
        err_request(format!(
            "cannot read signing key {}: {error}",
            path.display()
        ))
    })?;
    parse_private_key(&text)
}

fn add_keys(
    keys: &mut BTreeMap<String, VerifyingKey>,
    text: &str,
    source: &str,
) -> Result<(), GscDecisionError> {
    let mut pending: Vec<String> = Vec::new();
    let mut in_block = false;
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if !in_block {
            if line.starts_with("-----BEGIN") && line.ends_with("-----") {
                in_block = true;
                pending.push(line.to_string());
                continue;
            }
        } else {
            pending.push(line.to_string());
            if line.starts_with("-----END") && line.ends_with("-----") {
                in_block = false;
                let block = pending.join("\n");
                pending.clear();
                let key = parse_public_key(&block)
                    .map_err(|error| err_request(format!("{source}: {}", error.message)))?;
                keys.insert(key_id(&key), key);
                continue;
            }
            continue;
        }
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let key = parse_public_key(line)
            .map_err(|error| err_request(format!("{source}: {}", error.message)))?;
        keys.insert(key_id(&key), key);
    }
    if in_block {
        return Err(err_request(format!("{source}: unterminated PEM block")));
    }
    Ok(())
}

/// 读取环境：内置公钥 + `DECISION_PACK_PUBKEY` + `DECISION_PACK_PUBKEY_FILE`。
///
/// 契约锚：REQ-PACK-SIGN-3-AC06。
pub fn load_public_keys_from_env() -> Result<BTreeMap<String, VerifyingKey>, GscDecisionError> {
    load_public_keys(&|name| std::env::var(name).ok())
}

/// 与 [`load_public_keys_from_env`] 相同，但环境变量由回调注入（测试/嵌入用）。
pub fn load_public_keys(
    get: &dyn Fn(&str) -> Option<String>,
) -> Result<BTreeMap<String, VerifyingKey>, GscDecisionError> {
    let mut keys: BTreeMap<String, VerifyingKey> = BTreeMap::new();
    for (kid, value) in PINNED_PUBKEYS {
        let key = parse_public_key(value)
            .map_err(|error| err_request(format!("pinned key {kid}: {}", error.message)))?;
        keys.insert(kid.to_string(), key);
    }
    let inline = get("DECISION_PACK_PUBKEY").unwrap_or_default();
    let inline = inline.trim();
    if !inline.is_empty() {
        add_keys(&mut keys, inline, "DECISION_PACK_PUBKEY")?;
    }
    let file_value = get("DECISION_PACK_PUBKEY_FILE").unwrap_or_default();
    let file_value = file_value.trim();
    if !file_value.is_empty() {
        let path = expand_user_path(file_value);
        let text = fs::read_to_string(&path).map_err(|error| {
            err_request(format!(
                "cannot read public key file {}: {error}",
                path.display()
            ))
        })?;
        add_keys(&mut keys, &text, &path.to_string_lossy())?;
    }
    Ok(keys)
}

/// `DECISION_PACK_REQUIRE_SIGNATURE` 是否为真（`1`/`true`/`yes`，大小写不敏感）。
pub fn require_signatures() -> bool {
    require_signatures_from(&|name| std::env::var(name).ok())
}

/// 与 [`require_signatures`] 相同，但环境变量由回调注入。
pub fn require_signatures_from(get: &dyn Fn(&str) -> Option<String>) -> bool {
    let value = get("DECISION_PACK_REQUIRE_SIGNATURE").unwrap_or_else(|| "0".to_string());
    matches!(value.trim().to_lowercase().as_str(), "1" | "true" | "yes")
}

fn py_repr(value: Option<&Value>) -> String {
    match value {
        None => "None".to_string(),
        Some(Value::Null) => "None".to_string(),
        Some(Value::Bool(true)) => "True".to_string(),
        Some(Value::Bool(false)) => "False".to_string(),
        Some(Value::String(text)) => format!("'{text}'"),
        Some(other) => other.to_string(),
    }
}

/// 给清单加上 Ed25519 签名，返回带 `signature` 字段的新清单。
///
/// 契约锚：REQ-PACK-SIGN-3-AC07。
pub fn sign_manifest(
    manifest: &Value,
    private_key: &SigningKey,
) -> Result<Value, GscDecisionError> {
    let map = manifest
        .as_object()
        .ok_or_else(|| err_request("manifest must be an object"))?;
    let mut unsigned = Map::new();
    for (key, value) in map {
        if key != SIGNATURE_FIELD {
            unsigned.insert(key.clone(), value.clone());
        }
    }
    let unsigned_value = Value::Object(unsigned);
    let payload = canonical_payload(&unsigned_value);
    let signature = private_key.sign(&payload);
    let public_key = private_key.verifying_key();
    let mut signature_map = Map::new();
    signature_map.insert("alg".to_string(), Value::String(SIGNATURE_ALG.to_string()));
    signature_map.insert("key_id".to_string(), Value::String(key_id(&public_key)));
    signature_map.insert(
        "value".to_string(),
        Value::String(STANDARD.encode(signature.to_bytes())),
    );
    let mut signed = match unsigned_value {
        Value::Object(map) => map,
        _ => Map::new(),
    };
    signed.insert(SIGNATURE_FIELD.to_string(), Value::Object(signature_map));
    Ok(Value::Object(signed))
}

/// 验证清单签名，返回签名者 `key_id`；未签名返回 `None`。
///
/// 语义逐字对齐 `pack_signing.py::verify_manifest_signature`：
/// - 无签名：`require=true` 报错，否则 `Ok(None)`；
/// - 未知 key_id、alg 非 Ed25519、验签失败恒报错。
///
/// 契约锚：REQ-PACK-SIGN-3-AC08。
pub fn verify_manifest_signature(
    manifest: &Value,
    keys: Option<&BTreeMap<String, VerifyingKey>>,
    require: bool,
) -> Result<Option<String>, GscDecisionError> {
    let map = manifest
        .as_object()
        .ok_or_else(|| err_request("pack manifest is not an object"))?;
    let signature = match map.get(SIGNATURE_FIELD) {
        None | Some(Value::Null) => {
            if require {
                return Err(err_request("pack manifest is unsigned"));
            }
            return Ok(None);
        }
        Some(value) => value,
    };
    let sig_map = signature
        .as_object()
        .ok_or_else(|| err_request("signature must be an object"))?;
    let alg = sig_map.get("alg");
    if alg.and_then(Value::as_str) != Some(SIGNATURE_ALG) {
        return Err(err_request(format!(
            "unsupported signature alg: {}",
            py_repr(alg)
        )));
    }
    let kid = sig_map.get("key_id").and_then(Value::as_str);
    let value = sig_map.get("value").and_then(Value::as_str);
    let kid = match kid {
        Some(kid) if !kid.is_empty() => kid,
        _ => return Err(err_request("signature has no key_id")),
    };
    let value = match value {
        Some(value) if !value.is_empty() => value,
        _ => return Err(err_request("signature has no value")),
    };
    let raw = STANDARD
        .decode(value.as_bytes())
        .map_err(|_| err_request("signature value is not base64"))?;
    let keyring = match keys {
        Some(keys) => keys.clone(),
        None => load_public_keys_from_env()?,
    };
    let public_key = keyring
        .get(kid)
        .ok_or_else(|| err_request(format!("unknown pack signing key: {kid}")))?;
    let sig = Signature::from_slice(&raw)
        .map_err(|_| err_request("pack manifest signature is invalid"))?;
    let payload = canonical_payload(manifest);
    public_key
        .verify_strict(&payload, &sig)
        .map_err(|_| err_request("pack manifest signature is invalid"))?;
    Ok(Some(kid.to_string()))
}

/// 生成新的 Ed25519 签名密钥（OS RNG）。
pub fn generate_signing_key() -> SigningKey {
    let mut rng = rand::rngs::OsRng;
    SigningKey::generate(&mut rng)
}

/// 私钥导出为 PKCS#8 PEM（UTF-8 文本，LF 换行）。
pub fn private_key_pem(private_key: &SigningKey) -> Result<String, GscDecisionError> {
    private_key
        .to_pkcs8_pem(LineEnding::LF)
        .map(|text| text.to_string())
        .map_err(|error| err_internal(format!("cannot encode private key: {error}")))
}

/// 公钥原始 32 字节的 base64（紧凑，用于 env 与 `PINNED_PUBKEYS`）。
pub fn public_key_text(public_key: &VerifyingKey) -> String {
    STANDARD.encode(public_key.to_bytes())
}

/// 公钥导出为 SPKI PEM（UTF-8，LF 换行）。
pub fn public_key_pem(public_key: &VerifyingKey) -> Result<String, GscDecisionError> {
    public_key
        .to_public_key_pem(LineEnding::LF)
        .map_err(|error| err_internal(format!("cannot encode public key: {error}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let mut path = std::env::temp_dir();
        path.push(format!(
            "gsc-pack-sign-{}-{}-{}",
            tag,
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::SeqCst)
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        path
    }

    fn sha256_hex(bytes: &[u8]) -> String {
        hex::encode(Sha256::digest(bytes))
    }

    #[test]
    fn canonical_payload_matches_python_fixture() {
        let manifest = json!({
            "packs": [{"name": "demo", "files": {"heads.pt": {"sha256": sha256_hex(b"x")}}}],
            "schema_version": "1",
            "notes": "Привет",
            "signature": {"alg": "Ed25519", "key_id": "x", "value": "y"},
            "nested": {"b": 1, "a": {"z": true, "k": [1.5, null, "é"]}, "": 2},
            "esc": "a\"b\\c\nd\te\u{01}f",
        });
        // 由 Python `pack_signing.canonical_payload` 生成的逐字 fixture。
        let fixture = r#"{"esc":"a\"b\\c\nd\te\u0001f","nested":{"":2,"a":{"k":[1.5,null,"é"],"z":true},"b":1},"notes":"Привет","packs":[{"files":{"heads.pt":{"sha256":"__SHA__"}},"name":"demo"}],"schema_version":"1"}"#;
        let expected = fixture.replace("__SHA__", &sha256_hex(b"x"));
        assert_eq!(
            String::from_utf8(canonical_payload(&manifest)).unwrap(),
            expected
        );
    }

    #[test]
    fn canonical_payload_drops_signature_key() {
        let with_sig = json!({"b": 2, "schema_version": "1", "signature": {"alg": "Ed25519"}});
        let without = json!({"b": 2, "schema_version": "1"});
        assert_eq!(canonical_payload(&with_sig), canonical_payload(&without));
        assert_eq!(
            String::from_utf8(canonical_payload(&without)).unwrap(),
            r#"{"b":2,"schema_version":"1"}"#
        );
    }

    #[test]
    fn pinned_pubkey_key_id_matches_constant() {
        for (kid, value) in PINNED_PUBKEYS {
            let key = parse_public_key(value).unwrap();
            assert_eq!(key_id(&key), kid);
        }
        let key = parse_public_key("PoP6XcTi0jYTutNBJplktYEEkr7sa4feVcHBcE2/JBI=").unwrap();
        let digest = Sha256::digest(key.to_bytes());
        assert_eq!(&hex::encode(digest)[..16], "b862ead024018e5e");
    }

    #[test]
    fn sign_and_verify_roundtrip() {
        let signing = generate_signing_key();
        let verifying = signing.verifying_key();
        let manifest = json!({"schema_version": "1", "packs": []});
        let signed = sign_manifest(&manifest, &signing).unwrap();
        let mut keys = BTreeMap::new();
        let kid = key_id(&verifying);
        keys.insert(kid.clone(), verifying);
        let verified = verify_manifest_signature(&signed, Some(&keys), true).unwrap();
        assert_eq!(verified, Some(kid));
        // Signature field is alg/key_id/value object.
        let sig = signed.get("signature").unwrap().as_object().unwrap();
        assert_eq!(sig.get("alg").unwrap(), SIGNATURE_ALG);
        assert!(sig.get("value").unwrap().as_str().is_some());
    }

    #[test]
    fn verify_rejects_tampered_manifest() {
        let signing = generate_signing_key();
        let mut keys = BTreeMap::new();
        keys.insert(key_id(&signing.verifying_key()), signing.verifying_key());
        let manifest = json!({"schema_version": "1", "packs": []});
        let mut signed = sign_manifest(&manifest, &signing).unwrap();
        signed["schema_version"] = json!("2");
        let error = verify_manifest_signature(&signed, Some(&keys), true).unwrap_err();
        assert_eq!(error.message, "pack manifest signature is invalid");
    }

    #[test]
    fn verify_unsigned_respects_require_flag() {
        let manifest = json!({"schema_version": "1"});
        assert_eq!(
            verify_manifest_signature(&manifest, None, false).unwrap(),
            None
        );
        let error = verify_manifest_signature(&manifest, None, true).unwrap_err();
        assert_eq!(error.message, "pack manifest is unsigned");
    }

    #[test]
    fn verify_rejects_unknown_key_and_bad_alg() {
        let signing = generate_signing_key();
        let manifest = json!({"schema_version": "1"});
        let signed = sign_manifest(&manifest, &signing).unwrap();
        let empty: BTreeMap<String, VerifyingKey> = BTreeMap::new();
        let error = verify_manifest_signature(&signed, Some(&empty), false).unwrap_err();
        assert!(error.message.starts_with("unknown pack signing key: "));

        let mut bad_alg = json!({"signature": {"alg": "RSA", "key_id": "x", "value": "y"}});
        let error = verify_manifest_signature(&bad_alg, Some(&empty), false).unwrap_err();
        assert_eq!(error.message, "unsupported signature alg: 'RSA'");
        bad_alg["signature"]["alg"] = json!("Ed25519");
        bad_alg["signature"]["value"] = json!("!!!not-base64!!!");
        let error = verify_manifest_signature(&bad_alg, Some(&empty), false).unwrap_err();
        assert_eq!(error.message, "signature value is not base64");
    }

    #[test]
    fn parse_public_key_accepts_base64_hex_and_pem() {
        let signing = generate_signing_key();
        let verifying = signing.verifying_key();
        let b64 = public_key_text(&verifying);
        assert_eq!(
            parse_public_key(&b64).unwrap().to_bytes(),
            verifying.to_bytes()
        );
        let hex_text = hex::encode(verifying.to_bytes());
        assert_eq!(
            parse_public_key(&hex_text).unwrap().to_bytes(),
            verifying.to_bytes()
        );
        let pem = public_key_pem(&verifying).unwrap();
        assert!(pem.starts_with("-----BEGIN PUBLIC KEY-----"));
        assert_eq!(
            parse_public_key(&pem).unwrap().to_bytes(),
            verifying.to_bytes()
        );
        assert!(parse_public_key("short").is_err());
    }

    #[test]
    fn private_key_pem_roundtrip_and_permissions() {
        let signing = generate_signing_key();
        let pem = private_key_pem(&signing).unwrap();
        assert!(pem.starts_with("-----BEGIN PRIVATE KEY-----"));
        let parsed = parse_private_key(&pem).unwrap();
        assert_eq!(
            parsed.verifying_key().to_bytes(),
            signing.verifying_key().to_bytes()
        );

        let dir = temp_dir("key");
        let path = dir.join("signing.pem");
        fs::write(&path, &pem).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
            let error = load_private_key(&path).unwrap_err();
            assert!(error.message.contains("group/world accessible"));
            fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
        }
        let loaded = load_private_key(&path).unwrap();
        assert_eq!(
            loaded.verifying_key().to_bytes(),
            signing.verifying_key().to_bytes()
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_public_keys_reads_inline_and_file() {
        let k_inline = generate_signing_key().verifying_key();
        let k_file_b64 = generate_signing_key().verifying_key();
        let k_file_pem = generate_signing_key().verifying_key();
        let dir = temp_dir("pubkeys");
        let file_path = dir.join("keys.pub");
        let file_content = format!(
            "# comment line\n{}\n{}\n",
            public_key_text(&k_file_pem),
            public_key_text(&k_file_b64)
        );
        fs::write(&file_path, file_content).unwrap();
        let mut env: BTreeMap<String, String> = BTreeMap::new();
        env.insert(
            "DECISION_PACK_PUBKEY".to_string(),
            public_key_text(&k_inline),
        );
        env.insert(
            "DECISION_PACK_PUBKEY_FILE".to_string(),
            file_path.to_string_lossy().to_string(),
        );
        let keys = load_public_keys(&|name| env.get(name).cloned()).unwrap();
        assert!(keys.contains_key(&key_id(&k_inline)));
        assert!(keys.contains_key(&key_id(&k_file_b64)));
        assert!(keys.contains_key(&key_id(&k_file_pem)));
        assert!(keys.contains_key(&key_id(&parse_public_key(PINNED_PUBKEYS[0].1).unwrap())));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn require_signatures_parses_truthy_values() {
        let truthy = |value: &str| {
            let map = BTreeMap::from([(
                "DECISION_PACK_REQUIRE_SIGNATURE".to_string(),
                value.to_string(),
            )]);
            require_signatures_from(&|name| map.get(name).cloned())
        };
        assert!(truthy("1"));
        assert!(truthy("TRUE"));
        assert!(truthy(" yes "));
        assert!(!truthy("0"));
        assert!(!truthy("no"));
        assert!(!require_signatures_from(&|_| None));
    }
}
