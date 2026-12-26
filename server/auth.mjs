import crypto from 'node:crypto';
import { db } from './db.mjs';

const SESSION_COOKIE = 'edda_sid';
const SESSION_TTL_MS = 14 * 24 * 60 * 60 * 1000;

export function hashPassword(password) {
  const salt = crypto.randomBytes(16).toString('hex');
  const derived = crypto.scryptSync(password, salt, 64).toString('hex');
  return `${salt}:${derived}`;
}

export function verifyPassword(password, storedHash) {
  const [salt, expectedHex] = String(storedHash || '').split(':');
  if (!salt || !expectedHex) return false;
  const actual = crypto.scryptSync(password, salt, 64);
  const expected = Buffer.from(expectedHex, 'hex');
  if (actual.length !== expected.length) return false;
  return crypto.timingSafeEqual(actual, expected);
}

export function countUsers() {
  const row = db.prepare('SELECT COUNT(*) AS cnt FROM users').get();
  return Number(row?.cnt || 0);
}

export function bootstrapEnvAdminIfNeeded() {
  if (countUsers() > 0) return;
  const u = process.env.EDDA_ADMIN_USER?.trim();
  const p = process.env.EDDA_ADMIN_PASS?.trim();
  if (!u || !p) return;
  const id = `usr_${crypto.randomBytes(6).toString('hex')}`;
  db.prepare(
    'INSERT INTO users (id, username, display_name, password_hash, role, created_at) VALUES (?, ?, ?, ?, ?, ?)'
  ).run(id, u.toLowerCase(), u, hashPassword(p), 'admin', Date.now());
  console.log(`[Edda Auth] Bootstrapped admin user '${u}' from environment.`);
}

export function createSession(userId) {
  const token = crypto.randomBytes(32).toString('hex');
  const now = Date.now();
  const expiresAt = now + SESSION_TTL_MS;
  db.prepare('INSERT INTO sessions (token, user_id, expires_at, created_at) VALUES (?, ?, ?, ?)').run(
    token,
    userId,
    expiresAt,
    now
  );
  return { token, expiresAt };
}

export function deleteSession(token) {
  if (!token) return;
  db.prepare('DELETE FROM sessions WHERE token = ?').run(token);
}

export function parseCookies(req) {
  const raw = req.headers?.cookie || '';
  const out = {};
  for (const part of raw.split(';')) {
    const idx = part.indexOf('=');
    if (idx === -1) continue;
    const k = part.slice(0, idx).trim();
    const v = decodeURIComponent(part.slice(idx + 1).trim());
    out[k] = v;
  }
  return out;
}

export function getAuthUser(req) {
  const cookies = parseCookies(req);
  const token = cookies[SESSION_COOKIE];
  if (!token) return null;
  const row = db
    .prepare(
      `SELECT u.id, u.username, u.display_name, u.role, s.expires_at
       FROM sessions s JOIN users u ON u.id = s.user_id
       WHERE s.token = ?`
    )
    .get(token);
  if (!row) return null;
  if (row.expires_at < Date.now()) {
    deleteSession(token);
    return null;
  }
  return {
    id: row.id,
    username: row.username,
    displayName: row.display_name,
    role: row.role,
    sessionToken: token,
  };
}

export function makeSessionCookie(token, clear = false) {
  if (clear) {
    return `${SESSION_COOKIE}=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0`;
  }
  const maxAge = Math.floor(SESSION_TTL_MS / 1000);
  return `${SESSION_COOKIE}=${encodeURIComponent(token)}; Path=/; HttpOnly; SameSite=Lax; Max-Age=${maxAge}`;
}

export function createInviteCode(adminUserId) {
  const code = `EDDA-${crypto.randomBytes(3).toString('hex').toUpperCase()}-${crypto
    .randomBytes(2)
    .toString('hex')
    .toUpperCase()}`;
  db.prepare('INSERT INTO invite_codes (code, created_by, created_at) VALUES (?, ?, ?)').run(
    code,
    adminUserId,
    Date.now()
  );
  return code;
}

export function registerUser({ username, displayName, password, inviteCode }) {
  const cleanUser = String(username || '').trim().toLowerCase();
  const cleanName = String(displayName || username || '').trim();
  const cleanPass = String(password || '');

  if (!/^[a-z0-9_.-]{3,32}$/.test(cleanUser)) {
    throw new Error('用户名需为 3–32 位字母、数字、下划线或连字符');
  }
  if (cleanPass.length < 6) {
    throw new Error('密码至少 6 位');
  }

  const existing = db.prepare('SELECT id FROM users WHERE username = ?').get(cleanUser);
  if (existing) {
    throw new Error('该用户名已被注册');
  }

  const isFirstUser = countUsers() === 0;
  let role = 'collaborator';

  if (isFirstUser) {
    role = 'admin';
  } else {
    const cleanCode = String(inviteCode || '').trim().toUpperCase();
    const inv = db
      .prepare('SELECT code, used_by FROM invite_codes WHERE code = ?')
      .get(cleanCode);
    if (!inv || inv.used_by) {
      throw new Error('邀请码无效或已被使用，请联系管理员获取新邀请码');
    }
  }

  const id = `usr_${crypto.randomBytes(6).toString('hex')}`;
  const now = Date.now();
  db.prepare(
    'INSERT INTO users (id, username, display_name, password_hash, role, created_at) VALUES (?, ?, ?, ?, ?, ?)'
  ).run(id, cleanUser, cleanName || cleanUser, hashPassword(cleanPass), role, now);

  if (!isFirstUser) {
    const cleanCode = String(inviteCode || '').trim().toUpperCase();
    db.prepare('UPDATE invite_codes SET used_by = ?, used_at = ? WHERE code = ?').run(
      id,
      now,
      cleanCode
    );
  }

  return { id, username: cleanUser, displayName: cleanName || cleanUser, role };
}

export function loginUser({ username, password }) {
  const cleanUser = String(username || '').trim().toLowerCase();
  const row = db
    .prepare('SELECT id, username, display_name, password_hash, role FROM users WHERE username = ?')
    .get(cleanUser);
  if (!row || !verifyPassword(String(password || ''), row.password_hash)) {
    throw new Error('用户名或密码错误');
  }
  return {
    id: row.id,
    username: row.username,
    displayName: row.display_name,
    role: row.role,
  };
}
